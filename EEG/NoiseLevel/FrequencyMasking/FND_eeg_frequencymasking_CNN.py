import os
import sys

module_path = os.path.abspath(os.path.join('..'))
if module_path not in sys.path:
    sys.path.append(module_path)
from omegaconf import OmegaConf
import numpy as np
import torch
from scipy.linalg import sqrtm
from scipy.signal import resample

from datetime import datetime
import argparse
# from utils.utils import _logger
from SimMTM.model import TFC
# from mne.decoding import CSP
from SimMTM.models.EEGNet import EEGNetModel
from scipy.signal import resample_poly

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

TARGET_SIZE = 1152  # Total samples desired
NUM_CLASSES = 4     # Left, Right, Foot, Tongue
LABEL_MAP = {769: 0, 770: 1, 771: 2, 772: 3}
CLASS_MAP = {'769': 0, '770': 1, '771': 2, '772': 3}
RANDOM_SEED = 42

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

def calculate_fid_optimized(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Efficient FID calculation for large covariance matrices using eigendecomposition-based square root."""
    diff = mu1 - mu2

    # Add small value to the diagonal to ensure numerical stability
    sigma1 += np.eye(sigma1.shape[0]) * eps
    sigma2 += np.eye(sigma2.shape[0]) * eps

    # Compute square root of the covariance product using eigendecomposition
    product = sigma1.dot(sigma2)
    covmean = stable_sqrtm_sym(product, eps)

    # Numerical stability check for imaginary values (which can occur due to computation issues)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    # Calculate FID score
    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fid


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

def load_subject(data_dict):
    # Initialize a deterministic random number generator
    
    data = {'X': [], 'y': []}
    

    for key, label_int in CLASS_MAP.items():
        if key not in data_dict:
            continue
            
        X_class = data_dict[key]
        n_trials = X_class.shape[0]
        

        
        # --- Slice using the shuffled indices ---
        # Train
        data['X'].append(X_class[:])
        data['y'].append(np.full(n_trials, label_int))
        

    # Concatenate final arrays
    final_subject_data = {
            'X': np.concatenate(data['X'], axis=0),
            'y': np.concatenate(data['y'], axis=0)
        }
        
    return final_subject_data


# Set the parameters
sample_freq = 250
SCALE = 1000

## Load the model ########################################################
print('GPU available:', torch.cuda.is_available())
if torch.cuda.is_available():
    device = torch.device("cuda")
    print('Using GPU')
else:
    device = torch.device("cpu")
    print('Using CPU')

# ckpt_path = "data_augmentation/SimMTM/checkpoints/classification/SleepEEG_2_Epilepsy/ckpt_best.pt"

# args, unknown = parser.parse_known_args()
# exec(f'from config_files.{args.pretrain_dataset}_Configs import Config as Configs')
# configs = Configs()
# model = build_model(args, configs, device, ckpt_path)
# model.to(device)

# # Evaluate FND ##############################################################################
# model.eval()  # Set model to evaluation mode


# Use EEGNet model as feature extractor, dropping the final fc layer
model = EEGNetModel(chans=1, classes=1, time_points=512).to(device)

ckpt_path = '/net/inltitan1.epfl.ch/scratch2/yuhxie/BrainBERT/BrainBERT/checkpoints/save_models_True_data/rate_0/EEGNet/T_1/EEGNet_checkpoint_bcimulti.pt'

state_dict = torch.load(ckpt_path, map_location=device)

# If the checkpoint is wrapped: e.g. {'model_state_dict': ...}
if "model_state_dict" in state_dict:
    state_dict = state_dict["model_state_dict"]

# Drop the final fc parameters
state_dict.pop("fc.weight", None)
state_dict.pop("fc.bias", None)

missing, unexpected = model.load_state_dict(state_dict, strict=False)
print("Missing keys:", missing)
print("Unexpected keys:", unexpected)

model.eval()

real_train_X = []
real_train_y = []

# Load augmented and clean data
# data_folder = "data_augmentation/SimMTM/MyData/"
# path_clean = data_folder + "Validation_processed_1k.npy"
# path_clean_train = data_folder + "Train.npy"
# path_clean_val = data_folder + "Val.npy"
# path_clean_test = data_folder + "Test.npy"

filename = '/net/inltitan3.epfl.ch/scratch/tzhu/BrainBERT/A01_processed_1k.npy'
data_dict = np.load(filename, allow_pickle=True).item()
subject_data = load_subject(data_dict)
real_train_X.append(subject_data['X'])
real_train_y.append(subject_data['y'])
real_train_X = np.concatenate(real_train_X, axis=0)

# model_folder = "/net/inltitan1/scratch2/rpeng/"



# # # resample
# wav_clean = resample(wav_clean_val, 2000, axis=2)
# wav_clean_test = resample(wav_clean_test, 2000, axis=2)
# wav_artifact = resample(wav_artifact, 2000, axis=2)


# inputs_clean = torch.FloatTensor(wav_clean).to(device)
# with torch.no_grad():
#     out_clean1, out_clean2, out_clean = model.forward(inputs_clean)
#     out_clean1 = out_clean1.cpu().numpy()
#     out_clean2 = out_clean2.cpu().numpy()
#     out_clean = out_clean.cpu().numpy()


MASK_RATIOS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75] 
paths = []

for r in MASK_RATIOS:
    path_artifact = f'/net/inltitan3.epfl.ch/scratch/tzhu/Frequency_masking_data/A01_freq_mask_{r}.npy'
    paths.append(path_artifact)



for path_artifact in paths:

    cumulative_fid_train = 0
    cumulative_fid_val = 0
    cumulative_fid_test = 0
    
    cumulative_fid_train_artifact = 0
    cumulative_fid_val_artifact = 0
    cumulative_fid_test_artifact = 0
    
    cumulative_mmd_train = 0
    cumulative_mmd_val = 0
    cumulative_mmd_test = 0

    for run in range(0,10):
        print(f"Run {run} ---------------------")
        # path_artifact = UNet_data_folder + "UNet_generated_data.npy"
        # path_artifact = DiT_data_folder + "DiT_generated_data.npy"
        # path_artifact = CycleGAN_data_folder + "CycleGAN_generated_data.npy"
        # path_artifact = train_data_folder + "TrainData.npy"
        wav_clean_train = real_train_X

        wav_artifact = []

        print(path_artifact)
        artifact = np.load(path_artifact, allow_pickle=True).item()
        artifact_data = load_subject(artifact)
        wav_artifact.append(artifact_data['X'])
        wav_artifact = np.concatenate(wav_artifact, axis=0)
        print(wav_artifact.shape)
        
        length1_train = wav_clean_train.shape[0]
        length2 = wav_artifact.shape[0]
        sampler_size = min(length1_train, length2)
        
        #对两个数据集进行采样
        sample_idx1_train = np.random.choice(length1_train, size=sampler_size, replace=False)
        sample_idx2 = np.random.choice(length2, size=sampler_size, replace=False)
        wav_clean_train = wav_clean_train[sample_idx1_train,:, :]
        wav_artifact = wav_artifact[sample_idx2,:, :]
        

        print(wav_clean_train.shape)


        # # resample for EEGNet
        wav_clean_train = resample(wav_clean_train, 2000, axis=2)
        wav_clean_train = wav_clean_train.reshape(-1, wav_clean_train.shape[2])
        
        # wav_clean_val = resample(wav_clean_val, 2000, axis=2)
        # wav_clean_val = wav_clean_val.reshape(-1, wav_clean_val.shape[2])
        
        # wav_clean_test = resample(wav_clean_test, 2000, axis=2)
        # wav_clean_test = wav_clean_test.reshape(-1, wav_clean_test.shape[2])
        
        wav_artifact = resample(wav_artifact, 2000, axis=2)
        wav_artifact = wav_artifact.reshape(-1, wav_artifact.shape[2])
        
        print(wav_clean_train.shape)
        # print(wav_clean_val.shape)
        # print(wav_clean_test.shape)
        print(wav_artifact.shape)


        # #特征提取 Handcrafted Features
        # wav_clean_hjorth_val = hjorth_features_ndarray(wav_clean_val)
        # wav_clean_hjorth_test = hjorth_features_ndarray(wav_clean_test)
        # wav_artifact_hjorth = hjorth_features_ndarray(wav_artifact)
        
        # wav_clean_linelength_val = line_length(wav_clean_val)
        # wav_clean_linelength_test = line_length(wav_clean_test)
        # wav_artifact_linelength = line_length(wav_artifact)
        
        # wav_clean_gamma_val = gamma_highgamma(wav_clean_val)
        # wav_clean_gamma_test = gamma_highgamma(wav_clean_test)
        # wav_artifact_gamma = gamma_highgamma(wav_artifact)
        
        # wav_clean_spike_val = count_spikes(wav_clean_val)
        # wav_clean_spike_test = count_spikes(wav_clean_test)
        # wav_artifact_spike = count_spikes(wav_artifact)

        # _, _, wav_clean_stft_val = get_stft_stanford(wav_clean_val, clip_fs=40,
        #                                 nperseg=200, noverlap=190,
        #                                 normalizing="zscore", return_onesided=True)
        # wav_clean_stft_val = wav_clean_stft_val.reshape(wav_clean_stft_val.shape[0],-1)
        # _, _, wav_clean_stft_test = get_stft_stanford(wav_clean_test, clip_fs=40,
        #                                 nperseg=200, noverlap=190,
        #                                 normalizing="zscore", return_onesided=True)
        # wav_clean_stft_test = wav_clean_stft_test.reshape(wav_clean_stft_test.shape[0],-1)
        # _, _, wav_artifact_stft = get_stft_stanford(wav_artifact, clip_fs=40,
        #                                 nperseg=200, noverlap=190,
        #                                 normalizing="zscore", return_onesided=True)
        # wav_artifact_stft = wav_artifact_stft.reshape(wav_artifact_stft.shape[0],-1)
        
        # full_features_clean_val = np.concatenate((wav_clean_hjorth_val, wav_clean_linelength_val,wav_clean_gamma_val, wav_clean_spike_val,wav_clean_stft_val), axis=1)
        # full_features_clean_test = np.concatenate((wav_clean_hjorth_test, wav_clean_linelength_test,wav_clean_gamma_test, wav_clean_spike_test,wav_clean_stft_test), axis=1)
        # full_features_artifact = np.concatenate((wav_artifact_hjorth, wav_artifact_linelength,wav_artifact_gamma, wav_artifact_spike,wav_artifact_stft), axis=1)
        # #
        # print(wav_clean_val.shape)#N,1,1000
        # print(wav_clean_test.shape)#N,1,1000
        # print(wav_artifact.shape)#N,1,1000
        # print(full_features_clean_val.shape)#N,1,1000
        # print(full_features_clean_test.shape)#N,1,1000
        # print(full_features_artifact.shape)#N,1,1000

        # hjorth_sme = calculate_tempral_MSE(wav_clean_hjorth, wav_artifact_hjorth)
        # print(f"Handcrafted Features Hjorth: {hjorth_sme}")
        #
        # linelength_sme = calculate_tempral_MSE(wav_clean_linelength, wav_artifact_linelength)
        # print(f"Handcrafted Features LineLength: {linelength_sme}")
        #
        # gamma_sme = calculate_tempral_MSE(wav_clean_gamma, wav_artifact_gamma)
        # print(f"Handcrafted Features GAMMA: {gamma_sme}")
        #
        # spike_sme = calculate_tempral_MSE(wav_clean_spike, wav_artifact_spike)
        # print(f"Handcrafted Features SPIKE: {spike_sme}")
        #
        # mymse = calculate_MSE(wav_clean, wav_artifact, 0)
        # print(f"Handcrafted Features STFT: {mymse}")

        # feature_sme = calculate_tempral_MSE(full_features_clean, full_features_artifact)
        # print(f"Handcrafted Features Full: {feature_sme}")

        # gt_sme = calculate_tempral_MSE(wav_clean, wav_artifact)
        # print(f"Handcrafted Features GT: {gt_sme}")

        # mu_clean = np.mean(wav_clean, axis=0)
        # sigma_clean = np.cov(wav_clean, rowvar=False)

        # mu_artifact = np.mean(wav_artifact, axis=0)
        # sigma_artifact = np.cov(wav_artifact, rowvar=False)

        # # Compute the Fréchet Neural Distance
        # fid = calculate_fid(mu_clean, sigma_clean, mu_artifact, sigma_artifact)
        # print(f"Fréchet Neural Distance (FND): {fid}")

        # mu_clean_hand_val = np.mean(full_features_clean_val, axis=0)
        # sigma_clean_hand_val = np.cov(full_features_clean_val, rowvar=False)

        # mu_clean_hand_test = np.mean(full_features_clean_test, axis=0)
        # sigma_clean_hand_test = np.cov(full_features_clean_test, rowvar=False)

        # mu_artifact_hand = np.mean(full_features_artifact, axis=0)
        # sigma_artifact_hand = np.cov(full_features_artifact, rowvar=False)

        # # Compute the Fréchet Neural Distance
        # fid = calculate_fid(mu_clean_hand_val, sigma_clean_hand_val, mu_artifact_hand, sigma_artifact_hand)
        # print(f"Fréchet Neural Distance Hand Crafted (FND Hand Val): {fid}")
        # cumulative_fid_val += fid

        # fid = calculate_fid(mu_clean_hand_test, sigma_clean_hand_test, mu_artifact_hand, sigma_artifact_hand)
        # print(f"Fréchet Neural Distance Hand Crafted (FND Hand Test): {fid}")
        # cumulative_fid_test += fid
        
        # full_features_clean_val = torch.from_numpy(full_features_clean_val).float()
        # full_features_clean_test = torch.from_numpy(full_features_clean_test).float()
        # full_features_artifact = torch.from_numpy(full_features_artifact).float()
        
        # print(full_features_clean_val.shape, full_features_clean_test.shape, full_features_artifact.shape)
        # mmd  = SCALE * MMD(full_features_clean_val, full_features_artifact)
        # print(f"Maximum Mean Discrepancy (MMD Hand Val): {mmd}")
        # cumulative_mmd_val += mmd
        
        # mmd  = SCALE * MMD(full_features_clean_test, full_features_artifact)
        # print(f"Maximum Mean Discrepancy (MMD Hand Test): {mmd}")
        # cumulative_mmd_test += mmd
        
       
       # #特征提取 EEGNet
        with torch.no_grad():
            out_clean_model_train = model(
                torch.tensor(resample_poly(wav_clean_train, up=512, down=2000, axis=-1),
                            dtype=torch.float32, device=device
                ).view(-1, 1, 1, 512)
            )
       
            # out_clean_model_val = model(
            #     torch.tensor(resample_poly(wav_clean_val, up=512, down=2000, axis=-1),
            #                 dtype=torch.float32, device=device
            #     ).view(-1, 1, 1, 512)  # adjust shape as you need
            # )

            # out_clean_model_test = model(
            #     torch.tensor(resample_poly(wav_clean_test, up=512, down=2000, axis=-1),
            #                 dtype=torch.float32, device=device
            #     ).view(-1, 1, 1, 512)
            # )

            out_artifact_model = model(
                torch.tensor(resample_poly(wav_artifact, up=512, down=2000, axis=-1),
                            dtype=torch.float32, device=device
                ).view(-1, 1, 1, 512)
            )

        # 👉 Convert to NumPy if FID, not convert and remain PyTorch if MMD
        # out_clean_model_train = out_clean_model_train.detach().cpu().numpy()
        # out_clean_model_val = out_clean_model_val.detach().cpu().numpy()
        # out_clean_model_test = out_clean_model_test.detach().cpu().numpy()
        # out_artifact_model   = out_artifact_model.detach().cpu().numpy()

        # out_clean_model_train = model(torch.tensor(resample_poly(wav_clean_train, up=512, down=2000, axis=-1), dtype = torch.float32, device=device).unsqueeze(1).unsqueeze(1)) 
        # out_clean_model_val = model(torch.tensor(resample_poly(wav_clean_val, up=512, down=2000, axis=-1), dtype = torch.float32, device=device).unsqueeze(1).unsqueeze(1))
        # out_clean_model_test = model(torch.tensor(resample_poly(wav_clean_test, up=512, down=2000, axis=-1), dtype = torch.float32, device=device).unsqueeze(1).unsqueeze(1))
        # out_artifact_model = model(torch.tensor(resample_poly(wav_artifact, up=512, down=2000, axis=-1), dtype = torch.float32, device=device).unsqueeze(1).unsqueeze(1))

        # mu_clean_eeg_train = np.mean(out_clean_model_train, axis=0)
        # sigma_clean_eeg_train = np.cov(out_clean_model_train, rowvar=False)
        
        # mu_clean_eeg_val = np.mean(out_clean_model_val, axis=0)
        # sigma_clean_eeg_val = np.cov(out_clean_model_val, rowvar=False)

        # mu_clean_eeg_test = np.mean(out_clean_model_test, axis=0)
        # sigma_clean_eeg_test = np.cov(out_clean_model_test, rowvar=False)

        # mu_artifact_eeg = np.mean(out_artifact_model, axis=0)
        # sigma_artifact_eeg = np.cov(out_artifact_model, rowvar=False)

        # # # Compute the Fréchet Neural Distance
        # fid = calculate_fid(mu_clean_eeg_train, sigma_clean_eeg_train, mu_artifact_eeg, sigma_artifact_eeg)
        # print(f"Fréchet Neural Distance EEG (FND EEG Train): {fid}")
        # cumulative_fid_train += fid
        
        # fid = calculate_fid(mu_clean_eeg_val, sigma_clean_eeg_val, mu_artifact_eeg, sigma_artifact_eeg)
        # print(f"Fréchet Neural Distance EEG(FND EEG Val): {fid}")
        # cumulative_fid_val += fid

        # fid = calculate_fid(mu_clean_eeg_test, sigma_clean_eeg_test, mu_artifact_eeg, sigma_artifact_eeg)
        # print(f"Fréchet Neural Distance EEG (FND EEG Test): {fid}")
        # cumulative_fid_test += fid
    
        mu_train, sigma_train = compute_statistics_gpu(out_clean_model_train)
        # mu_val, sigma_val = compute_statistics_gpu(out_clean_model_val)
        # mu_test, sigma_test = compute_statistics_gpu(out_clean_model_test)
        mu_artifact, sigma_artifact = compute_statistics_gpu(out_artifact_model)
        
        fid_train_artifact = calculate_fid_gpu_exact(mu_train, sigma_train, mu_artifact, sigma_artifact)
        print(f"Fréchet Neural Distance SimMTM Train-Artifact: {fid_train_artifact}")
        cumulative_fid_train += fid_train_artifact.item()
        
        # fid_val_artifact = calculate_fid_gpu_exact(mu_val, sigma_val, mu_artifact, sigma_artifact)
        # print(f"Fréchet Neural Distance SimMTM Val-Artifact: {fid_val_artifact}")
        # cumulative_fid_val += fid_val_artifact.item()
        
        # fid_test_artifact = calculate_fid_gpu_exact(mu_test, sigma_test, mu_artifact, sigma_artifact)
        # print(f"Fréchet Neural Distance SimMTM Test-Artifact: {fid_test_artifact}")
        # cumulative_fid_test += fid_test_artifact.item()
        
        
        # out_clean_model_train = torch.from_numpy(out_clean_model_train).float()
        # out_clean_model_val = torch.from_numpy(out_clean_model_val).float()
        # out_clean_model_test = torch.from_numpy(out_clean_model_test).float()
        # out_artifact_model = torch.from_numpy(out_artifact_model).float()
        # print(out_clean_model_val.shape, out_clean_model_test.shape, out_artifact_model.shape)
        
        # mmd = SCALE * MMD(out_clean_model_train, out_artifact_model)
        # print(f"Maximum Mean Discrepancy EEG (MMD EEG Train): {mmd}")
        # cumulative_mmd_train += mmd
        
        # mmd  = SCALE * MMD(out_clean_model_val, out_artifact_model)
        # print(f"Maximum Mean Discrepancy EEG (MMD EEG Val): {mmd}")
        # cumulative_mmd_val += mmd
        
        # mmd  = SCALE * MMD(out_clean_model_test, out_artifact_model)
        # print(f"Maximum Mean Discrepancy EEG (MMD EEG Test): {mmd}")
        # cumulative_mmd_test += mmd
        
        # #特征提取 LNM
        
        # input_clean_train = torch.FloatTensor(wav_clean_train).to(device)
        # with torch.no_grad():
        #     out_clean1_train, out_clean2_train, out_clean_train = model.forward(input_clean_train)
        #     # out_clean1_train = out_clean1_train.cpu().numpy()
        #     # out_clean2_train = out_clean2_train.cpu().numpy()
        #     # out_clean_train = out_clean_train.cpu().numpy()

        # inputs_clean_val = torch.FloatTensor(wav_clean_val).to(device)
        # with torch.no_grad():
        #     out_clean1, out_clean2, out_clean = model.forward(inputs_clean_val)
        #     # out_clean1 = out_clean1.cpu().numpy()
        #     # out_clean2 = out_clean2.cpu().numpy()
        #     # out_clean = out_clean.cpu().numpy()

        # inputs_clean_test = torch.FloatTensor(wav_clean_test).to(device)
        # with torch.no_grad():
        #     out_clean1_test, out_clean2_test, out_clean_test = model.forward(inputs_clean_test)
        #     # out_clean1_test = out_clean1_test.cpu().numpy()
        #     # out_clean2_test = out_clean2_test.cpu().numpy()
        #     # out_clean_test = out_clean_test.cpu().numpy()


        # inputs_artifact = torch.FloatTensor(wav_artifact).to(device)
        # with torch.no_grad():
        #     out_artifact1, out_artifact2, out_artifact = model.forward(inputs_artifact)
        #     # out_artifact1 = out_artifact1.cpu().numpy()
        #     # out_artifact2 = out_artifact2.cpu().numpy()
        #     # out_artifact = out_artifact.cpu().numpy()

        # ### FND
        # # Flatten last two dimensions (combine the 40 and 768)

        
        # test_last_layer = True
        # if test_last_layer:
        #     print("test last layer")
        #     # out_clean = out_clean.mean(dim=1)
        #     # out_artifact = out_artifact.mean(dim=1)
        #     out_clean_train_flattened = out_clean_train.reshape(out_clean_train.shape[0], -1)
        #     out_clean_flattened = out_clean.reshape(out_clean.shape[0], -1)
        #     out_clean_test_flattened = out_clean_test.reshape(out_clean_test.shape[0], -1)
        #     out_artifact_flattened = out_artifact.reshape(out_artifact.shape[0], -1)
        # else:
        #     print("test 2nd layer")
        #     print(out_clean2.shape)
        #     # out_clean2 = np.mean(out_clean2, axis=1)
        #     # out_artifact2 = np.mean(out_artifact2, axis=1)
        #     out_clean_train_flattened = out_clean2_train.reshape(out_clean2_train.shape[0], -1)
        #     out_clean_flattened = out_clean2.reshape(out_clean2.shape[0], -1)
        #     out_clean_test_flattened = out_clean2_test.reshape(out_clean2_test.shape[0], -1)
        #     out_artifact_flattened = out_artifact2.reshape(out_artifact2.shape[0], -1)
        
        # print(out_clean_train_flattened.shape)
        # print(out_clean_flattened.shape)
        # print(out_clean_test_flattened.shape)
        # print(out_artifact_flattened.shape)
        
        # # visualize_tsne(out_clean_flattened, out_artifact_flattened, label1 = 'seizure', label2 = 'nonseizure', layer = 'first' if test_first_layer else 'last')
        
        # # Calculate the means and covariances of the encoded datasets
        # mu_clean_lnm_train = np.mean(out_clean_train_flattened, axis=0)
        # sigma_clean_lnm_train = np.cov(out_clean_train_flattened, rowvar=False)
        
        # mu_clean_lnm_val = np.mean(out_clean_flattened, axis=0)
        # sigma_clean_lnm_val = np.cov(out_clean_flattened, rowvar=False)

        # mu_clean_lnm_test = np.mean(out_clean_test_flattened, axis=0)
        # sigma_clean_lnm_test = np.cov(out_clean_test_flattened, rowvar=False)
        
        # mu_artifact = np.mean(out_artifact_flattened, axis=0)
        # sigma_artifact = np.cov(out_artifact_flattened, rowvar=False)
        
        # # Compute the Fréchet Neural Distance
        # fid = calculate_fid(mu_clean_lnm_train, sigma_clean_lnm_train, mu_artifact, sigma_artifact)
        # print(f"Fréchet Neural Distance LNM (FND LNM Train): {fid}")
        # cumulative_fid_train += fid
        
        # fid = calculate_fid(mu_clean_lnm_val, sigma_clean_lnm_val, mu_artifact, sigma_artifact)
        # print(f"Fréchet Neural Distance LNM (FND LNM Val): {fid}")
        # cumulative_fid_val += fid

        # fid = calculate_fid(mu_clean_lnm_test, sigma_clean_lnm_test, mu_artifact, sigma_artifact)
        # print(f"Fréchet Neural Distance LNM (FND LNM Test): {fid}")
        # cumulative_fid_test += fid
        
        # print(out_clean_train_flattened.shape, out_artifact_flattened.shape)
        # mmd = SCALE * MMD(out_clean_train_flattened, out_artifact_flattened)
        # print(f"Maximum Mean Discrepancy LNM (MMD LNM Train): {mmd}")
        # cumulative_mmd_train += mmd
              
        # print(out_clean_flattened.shape, out_clean_test_flattened.shape, out_artifact_flattened.shape)
        # mmd  = SCALE * MMD(out_clean_flattened, out_artifact_flattened)
        # print(f"Maximum Mean Discrepancy LNM (MMD LNM Val): {mmd}")
        # cumulative_mmd_val += mmd
        
        # mmd  = SCALE * MMD(out_clean_test_flattened, out_artifact_flattened)
        # print(f"Maximum Mean Discrepancy LNM (MMD LNM Test): {mmd}")
        # cumulative_mmd_test += mmd
        
        
        # mu_clean = np.mean(full_features_clean, axis=0)
        # sigma_clean = np.cov(full_features_clean, rowvar=False)
        
        # mu_artifact = np.mean(full_features_artifact, axis=0)
        # sigma_artifact = np.cov(full_features_artifact, rowvar=False)
        
        # # Compute the Fréchet Neural Distance
        # fid = calculate_fid(mu_clean, sigma_clean, mu_artifact, sigma_artifact)
        # print(f"Fréchet Neural Distance (FND): {fid}")

    average_fid_train = cumulative_fid_train / 10
    # print(f"Average Fréchet Neural Distance EEG (FND EEG Train): {average_fid_train}")
    # average_fid_val = cumulative_fid_val / 10
    # print(f"Average Fréchet Neural Distance EEG (FND EEG Val): {average_fid_val}")
    # average_fid_test = cumulative_fid_test / 10
    # print(f"Average Fréchet Neural Distance EEG (FND EEG Test): {average_fid_test}")
    
    # print(path_artifact)
    # average_all = (average_fid_train + average_fid_val + average_fid_test)/3
    print(f"Average Fréchet Neural Distance EEGNet: {average_fid_train}")
    # average_fid_hand_val = cumulative_fid_val / 10
    # print(f"Average Fréchet Neural Distance Hand Crafted (FND Hand Val): {average_fid_hand_val}")
    # average_fid_hand_test = cumulative_fid_test / 10
    # print(f"Average Fréchet Neural Distance Hand Crafted (FND Hand Test): {average_fid_hand_test}")
    # normalised_diff = (average_fid_hand_test - average_fid_hand_val)/average_fid_hand_test
    # print(f"Normalised Difference between Val and Test FND Hand Crafted: {normalised_diff}")
    
    # average_mmd_train = cumulative_mmd_train / 10
    # print(f"Average Maximum Mean Discrepancy EEG (MMD EEG Train): {average_mmd_train}")
    # average_mmd_val = cumulative_mmd_val / 10
    # print(f"Average Maximum Mean Discrepancy EEG (MMD EEG Val): {average_mmd_val}")
    # average_mmd_test = cumulative_mmd_test / 10
    # print(f"Average Maximum Mean Discrepancy EEG (MMD EEG Test): {average_mmd_test}")
    # normalised_diff = (average_mmd_test - average_mmd_val)/average_mmd_test
    # print(f"Normalised Difference between Val and Test MMD LNM: {normalised_diff}")

