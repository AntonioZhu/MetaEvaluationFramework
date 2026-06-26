import os
import sys
from pathlib import Path

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parents[1]  # .../MetaEvaluationFramework
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
    
from omegaconf import OmegaConf
import numpy as np
import torch
from scipy.linalg import sqrtm
from scipy.signal import resample

from datetime import datetime
import argparse
from SimMTM.model import TFC


# Args selections
start_time = datetime.now()
parser = argparse.ArgumentParser()

home_dir = os.getcwd()
parser.add_argument('--run_description', default='run1', type=str, help='Experiment Description')
parser.add_argument('--seed', default=2023, type=int, help='seed value')

parser.add_argument('--training_mode', default='pre_train', type=str, help='pre_train, fine_tune')
parser.add_argument('--pretrain_dataset', default='SleepEEG', type=str,
                    help='Dataset of choice: SleepEEG, FD_A, HAR, ECG')
parser.add_argument('--target_dataset', default='Epilepsy', type=str,
                    help='Dataset of choice: Epilepsy, FD_B, Gesture, EMG')

parser.add_argument('--logs_save_dir', default='experiments_logs', type=str, help='saving directory')
parser.add_argument('--device', default='cuda', type=str, help='cpu or cuda')
parser.add_argument('--home_path', default=home_dir, type=str, help='Project home directory')
parser.add_argument('--subset', action='store_true', default=False, help='use the subset of datasets')
parser.add_argument('--log_epoch', default=5, type=int, help='print loss and metrix')
parser.add_argument('--draw_similar_matrix', default=10, type=int, help='draw similarity matrix')
parser.add_argument('--pretrain_lr', default=0.0001, type=float, help='pretrain learning rate')
parser.add_argument('--lr', default=0.0001, type=float, help='learning rate')
parser.add_argument('--use_pretrain_epoch_dir', default=None, type=str,
                    help='choose the pretrain checkpoint to finetune')
parser.add_argument('--pretrain_epoch', default=10, type=int, help='pretrain epochs')
parser.add_argument('--finetune_epoch', default=300, type=int, help='finetune epochs')

parser.add_argument('--masking_ratio', default=0.5, type=float, help='masking ratio')
parser.add_argument('--positive_nums', default=3, type=int, help='positive series numbers')
parser.add_argument('--lm', default=3, type=int, help='average masked lenght')

parser.add_argument('--finetune_result_file_name', default="finetune_result.json", type=str,
                    help='finetune result json name')
parser.add_argument('--temperature', type=float, default=0.2, help='temperature')


def build_model(args, configs, device, ckpt_path):
    # Model Backbone
    model = TFC(configs, args).to(device)
    checkpoint = torch.load(ckpt_path)

    pretrained_dict = checkpoint["model_state_dict"]
    model_dict = model.state_dict()
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)

    return model


# Compute Fréchet Distance using PyTorch
def calculate_fid(mu1, sigma1, mu2, sigma2):
    """Calculates the Fréchet distance between two multivariate Gaussians."""
    diff = mu1 - mu2
    eps = 1e-6
    sigma1 += np.eye(sigma1.shape[0]) * eps
    sigma2 += np.eye(sigma2.shape[0]) * eps
    product = sigma1.dot(sigma2)

    covmean, _ = sqrtm(product, disp=False)

    # Numerical stability issues can cause imaginary component in covmean
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fid

from scipy.linalg import eigh

def stable_sqrtm_sym(matrix, eps=1e-10):
    """Efficient and stable square root of a symmetric positive-definite matrix using eigendecomposition."""
    vals, vecs = eigh(matrix)
    vals = np.clip(vals, eps, None)  # Ensure positive values
    sqrt_matrix = vecs @ np.diag(np.sqrt(vals)) @ vecs.T
    return sqrt_matrix


def calculate_tempral_MSE(signal1, signal2):
    """Calculates the temporal MSE between two signals."""
    if signal1.shape != signal2.shape:
        raise ValueError("Input signals must have the same shape.")
    mse = np.mean((signal1 - signal2) ** 2)
    return mse

from scipy.signal import stft
from scipy import stats

# sample_freq = 250
# clip_fs = 40
# nperseg = 200
# noverlap = 190
def get_stft_stanford(x, fs=250, clip_fs=40, normalizing=None, **kwargs):
    f, t, Zxx = stft(x, fs, **kwargs)
    Zxx = Zxx[:, :clip_fs, :]
    f = f[:clip_fs]
    Zxx = np.abs(Zxx)
    clip = 5  # To handle boundary effects
    if normalizing == "zscore":
        Zxx = Zxx[:, :, clip:-clip]
        Zxx = stats.zscore(Zxx, axis=-1)
        t = t[clip:-clip]
        Zxx = np.nan_to_num(Zxx, nan=0)
    if np.isnan(Zxx).any():
        import pdb
        pdb.set_trace()
    return f, t, Zxx

def calculate_MSE(signal1, signal2, temp_mse):
    """Calculates the STFT MSE between two signals."""
    if signal1.shape != signal2.shape:
        raise ValueError("Input signals must have the same shape.")
    _,_,stft1 = get_stft_stanford(signal1, clip_fs=40,
                                  nperseg=200,noverlap=190,
                                  normalizing="zscore", return_onesided=True)
    _,_,stft2 = get_stft_stanford(signal2, clip_fs=40,
                                  nperseg=200,noverlap=190,
                                  normalizing="zscore", return_onesided=True)
    mse = np.mean((stft1 - stft2) ** 2)
    # final_mse = 0.5 * (temp_mse + mse)
    return mse#final_mse


def hjorth_features_ndarray(data: np.ndarray) -> np.ndarray:
    """
    Compute Hjorth Activity, Mobility, and Complexity for each sample in a 2D ndarray.

    Parameters
    ----------
    data : np.ndarray
        2D array of shape (N, D), where N is the number of samples and D is the time series length.

    Returns
    -------
    np.ndarray
        2D array of shape (N, 3), where each row is [Activity, Mobility, Complexity] for the corresponding sample.
    """
    if data.ndim != 2:
        data = data.reshape(-1, data.shape[-1])
    def compute_hjorth(X):
        activity = np.var(X)
        D = np.diff(X, prepend=X[0])  # prepend to keep length the same
        M2 = np.sum(D ** 2) / len(X)
        TP = np.sum(X ** 2)

        D2 = np.diff(D)
        M4 = np.sum(D2 ** 2) / len(X)

        mobility = np.sqrt(M2 / (TP + 1e-8))  # Adding a small value to avoid division by zero
        complexity = np.sqrt((M4 * TP) / (M2 ** 2 + 1e-8))
        return activity, mobility, complexity

    return np.array([compute_hjorth(sample) for sample in data])


def line_length(x):
    """
    x: torch.Tensor or np.ndarray of shape (N, D)
    fs: sampling frequency (Hz)
    gamma_band: tuple defining high gamma band (Hz)

    Returns:
        features: torch.Tensor of shape (N, 4)
    """
    if x.ndim != 2:
        x = x.reshape(-1, x.shape[-1])

    if isinstance(x, torch.Tensor):
        x_np = x.detach().cpu().numpy()
    else:
        x_np = x

    # 1. Line Length
    line_length = np.sum(np.abs(np.diff(x_np, axis=1)), axis=1)
    line_length = np.nan_to_num(line_length, nan=0.0)
    line_length = np.expand_dims(line_length, axis=1)
    return line_length

from scipy.signal import butter, filtfilt
    # 4. High Gamma Power (using Butterworth bandpass filter)
def bandpass_filter_batch(data, low_freq, high_freq, fs, order=4):
    """
    Applies a Butterworth bandpass filter to the input data.
    :param data: Input data to be filtered.
    :param low_freq: Low cutoff frequency.
    :param high_freq: High cutoff frequency.
    :param fs: Sampling frequency.
    :param order: Order of the Butterworth filter.
    :return: Filtered data.
    """

    nyq = 0.5 * fs
    low = low_freq / nyq
    high = high_freq / nyq
    b, a = butter(order, [low, high], btype='band')
    # 使用 axis=-1 指定对时间轴滤波
    return filtfilt(b, a, data, axis=-1)

def gamma_highgamma(signal,fs=250, low_freq=30, high_freq=100, order=4):
    """
    Computes the gamma and high gamma energy of a signal.

    Parameters
    ----------
    signal : np.ndarray
        Input signal of shape (N, T), where N is the number of samples and T is the length of each sample.

    Returns
    -------
    np.ndarray
        Feature matrix of shape (N, 2), where each row contains [gamma_energy, high_gamma_energy].
    """

    # 批量滤波
    if signal.ndim != 2:
        X = signal.reshape(-1, signal.shape[-1])
    else:
        X = signal
    # 批量滤波
    X_gamma = bandpass_filter_batch(X, 30, 60, fs)
    X_high_gamma = bandpass_filter_batch(X, 60, 100, fs)

    # 批量能量计算（平均平方值）
    gamma_energy = np.mean(X_gamma ** 2, axis=1)         # shape [N]
    high_gamma_energy = np.mean(X_high_gamma ** 2, axis=1)  # shape [N]

    # 拼接为最终特征矩阵 [N, 2]
    features = np.stack([gamma_energy, high_gamma_energy], axis=1)
    return features

def count_spikes(data, threshold_factor=3.0):
    """
    data: [N, 1000] numpy array
    threshold_factor: spike 阈值 = mean + threshold_factor * std
    return: [N] spike 数组
    """
    if data.ndim != 2:
        data = data.reshape(-1, data.shape[-1])
    N, T = data.shape
    spike_counts = np.zeros(N, dtype=int)

    for i in range(N):
        signal = data[i]
        mean = np.mean(signal)
        std = np.std(signal)
        threshold = mean + threshold_factor * std

        # 一阶差分检测突变点（optional）
        diff_signal = np.abs(np.diff(signal))

        # 简单阈值检测（超过上阈值或下阈值）
        spike_locs = np.where(np.abs(signal - mean) > threshold)[0]

        # 可选去重：避免连续多个点被算作多个 spike
        if len(spike_locs) > 0:
            clean_spikes = [spike_locs[0]]
            for j in range(1, len(spike_locs)):
                if spike_locs[j] - clean_spikes[-1] > 10:  # 至少间隔 10 个采样点
                    clean_spikes.append(spike_locs[j])
            spike_counts[i] = len(clean_spikes)

    return np.expand_dims(spike_counts, axis=1)

def calculate_fid_gpu_exact(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """
    Calculates FID on GPU using Eigenvalue decomposition.
    This matches scipy.linalg.sqrtm values more closely than Newton-Schulz.
    """
    # 1. Use Double Precision (Float64)
    # FID is very sensitive to precision errors. Float32 will give wrong results.
    if mu1.dtype != torch.float64:
        mu1 = mu1.double()
        sigma1 = sigma1.double()
        mu2 = mu2.double()
        sigma2 = sigma2.double()

    # 2. Add epsilon for stability (Matches your original CPU code)
    # This prevents eigenvalues from becoming slightly negative due to noise
    sigma1 += torch.eye(sigma1.shape[0], device=sigma1.device, dtype=torch.float64) * eps
    sigma2 += torch.eye(sigma2.shape[0], device=sigma2.device, dtype=torch.float64) * eps

    diff = mu1 - mu2
    
    # 3. Compute the product of covariances
    cov_dot = sigma1 @ sigma2
    
    # 4. Compute the Trace of the Square Root using Eigenvalues
    # Formula: Tr(sqrt(A)) = sum(sqrt(eigenvalues(A)))
    # This avoids calculating the full matrix square root, which is slow and unstable.
    lambdas = torch.linalg.eigvals(cov_dot)
    
    # Take the square root of eigenvalues
    # If there are small imaginary parts due to noise, discard them (.real)
    sqrt_lambdas = lambdas.sqrt().real
    
    # Sum them to get the trace
    tr_covmean = torch.sum(sqrt_lambdas)

    # 5. Final FID calculation
    fid = (diff @ diff) + torch.trace(sigma1) + torch.trace(sigma2) - 2 * tr_covmean
    
    return fid

# --- Helper to compute statistics on GPU ---
def compute_statistics_gpu(images_features):
    """
    Computes mean and covariance of features on GPU efficiently.
    """
    # Expected shape: [Batch_Size, Feature_Dim]
    mu = torch.mean(images_features, dim=0)
    
    # Unbiased covariance calculation
    n = images_features.shape[0]
    diff = images_features - mu
    sigma = torch.mm(diff.t(), diff) / (n - 1)
    
    return mu, sigma

def MMD(x, y, bandwidth=10):
    """Emprical maximum mean discrepancy. The lower the result
       the more evidence that distributions are the same.

    Args:
        x: first sample, distribution P
        y: second sample, distribution Q
        kernel: kernel type such as "multiscale" or "rbf"
    """
    xx, yy, zz = torch.mm(x, x.T), torch.mm(y, y.T), torch.mm(x, y.T)
    rx = (xx.diag().unsqueeze(0).expand_as(xx))
    ry = (yy.diag().unsqueeze(0).expand_as(yy))

    dxx = rx.T + rx - 2. * xx # Used for A in (1)
    dyy = ry.T + ry - 2. * yy # Used for B in (1)
    dxy = rx.T + ry - 2. * zz # Used for C in (1)

    XX, YY, XY = (torch.zeros(xx.shape).to(device),
                  torch.zeros(xx.shape).to(device),
                  torch.zeros(xx.shape).to(device))


    # bandwidth_range = [10, 15, 20, 50]
    # for a in bandwidth_range:
    XX += torch.exp(-0.5*dxx/bandwidth)
    YY += torch.exp(-0.5*dyy/bandwidth)
    XY += torch.exp(-0.5*dxy/bandwidth)

    return torch.mean(XX + YY - 2. * XY)



## Load the model ########################################################
# print('GPU available:', torch.cuda.is_available())
if torch.cuda.is_available():
    device = torch.device("cuda:1")
    print('Using GPU')
else:
    device = torch.device("cpu")
    print('Using CPU')

ckpt_path = "MetaEvaluationFramework/SimMTM/checkpoints/classification/SleepEEG_2_Epilepsy/ckpt_best.pt"

args, unknown = parser.parse_known_args()
exec(f'from SimMTM.config_files.{args.pretrain_dataset}_Configs import Config as Configs')
configs = Configs()
model = build_model(args, configs, device, ckpt_path)
model.to(device)

# Evaluate FND ##############################################################################
model.eval()  # Set model to evaluation mode

SUBSET_SIZE = 300

#A.BCIC2A
#2. Bursty Gaussian Noise
path = f"MetaEvaluationFramework/Data/EEG/BCIC2A/BurstyGaussian/BCIC2A_randomized_bursty_500uV.npz"
#3. Frequency Masked
# path = f"MetaEvaluationFramework/Data/EEG/BCIC2A/FrequencyMasked/BCIC2A_freq_masked_500uV.npz"

#B. SleepEDF
#1. Bursty Gaussian Noise
# path = f"MetaEvaluationFramework/Data/EEG/SleepEDF/BurstyGaussian/SleepEDF_randomized_bursty_500uV.npz"
#2. Frequency Masked
# path = f"MetaEvaluationFramework/Data/EEG/SleepEDF/FrequencyMasked/SleepEDF_freq_masked_500uV.npz"
data = np.load(path, allow_pickle=True)

clean_data = data['data']
artifact = data['artifact']

wav_move = (clean_data + artifact)[:SUBSET_SIZE, :, :]

total_fd = 0
    
for N in range(1, 51):

    idx = np.random.randint(SUBSET_SIZE, clean_data.shape[0] - SUBSET_SIZE + 1)
    
    wav_rest = clean_data[idx : idx + SUBSET_SIZE, :, :]
     
    wav_move = wav_move.reshape(-1, wav_move.shape[-1])  # Reshape to [N, 1, T]
    wav_rest = wav_rest.reshape(-1, wav_rest.shape[-1])  # Reshape to [N, 1, T]
    
    input_move = torch.FloatTensor(wav_move).to(device).unsqueeze(1)
    with torch.no_grad():
        out_clean1_move, out_clean2_move, out_clean_move = model.forward(input_move)

    input_rest = torch.FloatTensor(wav_rest).to(device).unsqueeze(1)
    with torch.no_grad():
        out_clean1_rest, out_clean2_rest, out_clean_rest = model.forward(input_rest)
    

    mu_move_model, sigma_move_model = compute_statistics_gpu(out_clean_move)
    mu_rest_model, sigma_rest_model = compute_statistics_gpu(out_clean_rest)

    fid_value = calculate_fid_gpu_exact(mu_move_model, sigma_move_model, mu_rest_model, sigma_rest_model)
    print(f"FD SimMTM {SUBSET_SIZE} samples: {fid_value.item()}")
    total_fd += fid_value.item()
    
average_fd = total_fd / 50
print(f"Average FD SimMTM {SUBSET_SIZE} samples over 50 runs: {average_fd}")