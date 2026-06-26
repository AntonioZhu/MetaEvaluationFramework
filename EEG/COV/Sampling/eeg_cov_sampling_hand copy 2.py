import sys
from pathlib import Path

# 1. Get the absolute path of the directory containing this script
current_dir = Path(__file__).resolve().parent

# 2. Go up two levels to get the 'root' MetaEvaluationFramework directory
root_dir = str(current_dir.parents[1])

# 3. INSERT the root directory at the front of the sys.path list
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
from omegaconf import OmegaConf
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, stats
import torch
from scipy.linalg import sqrtm
from sklearn.manifold import TSNE
from scipy.signal import resample
from scipy.signal import resample_poly
from scipy.signal import butter, filtfilt
import scipy
import random
from scipy.signal import stft
from scipy import stats


# ==========================================
# FEATURE EXTRACTION (Hand-Crafted)
# ==========================================

def standardize_data(data):
    """Z-score standardization."""
    mean = np.mean(data)
    std = np.std(data)
    if std == 0: std = 1.0
    return (data - mean) / std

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

def compute_statistics_gpu(features):
    mu = torch.mean(features, dim=0)
    n = features.shape[0]
    diff = features - mu
    sigma = torch.mm(diff.t(), diff) / (n - 1)
    return mu, sigma

def calculate_fid_gpu_exact(mu1, sigma1, mu2, sigma2, eps=1e-6):
    if mu1.dtype != torch.float64:
        mu1 = mu1.double(); sigma1 = sigma1.double()
        mu2 = mu2.double(); sigma2 = sigma2.double()

    sigma1 += torch.eye(sigma1.shape[0], device=sigma1.device, dtype=torch.float64) * eps
    sigma2 += torch.eye(sigma2.shape[0], device=sigma2.device, dtype=torch.float64) * eps

    diff = mu1 - mu2
    cov_dot = sigma1 @ sigma2
    lambdas = torch.linalg.eigvals(cov_dot)
    sqrt_lambdas = lambdas.sqrt().real
    tr_covmean = torch.sum(sqrt_lambdas)

    fid = (diff @ diff) + torch.trace(sigma1) + torch.trace(sigma2) - 2 * tr_covmean
    return fid


# ==========================================
# EXECUTION
# ==========================================
SUBSET_SIZE = 300

print('GPU available:', torch.cuda.is_available())
if torch.cuda.is_available():
    device = torch.device("cuda:1")
    print('Using GPU')
else:
    device = torch.device("cpu")
    print('Using CPU')


#A.BCIC2A
#2. Bursty Gaussian Noise
# path = f"MetaEvaluationFramework/Data/EEG/BCIC2A/BurstyGaussian/BCIC2A_randomized_bursty_500uV.npz"
#3. Frequency Masked
path = f"MetaEvaluationFramework/Data/EEG/BCIC2A/FrequencyMasked/BCIC2A_freq_masked_500uV.npz"

#B. SleepEDF
#1. Bursty Gaussian Noise
# path = f"MetaEvaluationFramework/Data/EEG/SleepEDF/BurstyGaussian/SleepEDF_randomized_bursty_500uV.npz"
#2. Frequency Masked
# path = f"MetaEvaluationFramework/Data/EEG/SleepEDF/FrequencyMasked/SleepEDF_freq_masked_500uV.npz"
data = np.load(path, allow_pickle=True)

clean_data = data['data']
artifact = data['artifact']

total_fd = 0
    
wav_artifact = (clean_data + artifact)[:SUBSET_SIZE, :, :]

for N in range(1, 51):

    idx = np.random.randint(SUBSET_SIZE, clean_data.shape[0] - SUBSET_SIZE + 1)
    
    wav_clean = clean_data[idx : idx + SUBSET_SIZE, :, :]

    wav_clean = wav_clean.reshape(-1, wav_clean.shape[-1])
    wav_artifact = wav_artifact.reshape(-1, wav_artifact.shape[-1])
    
    wav_clean_hjorth_train = hjorth_features_ndarray(wav_clean)
    wav_artifact_hjorth = hjorth_features_ndarray(wav_artifact)
    
    wav_clean_linelength_train = line_length(wav_clean)
    wav_artifact_linelength = line_length(wav_artifact)
    
    wav_clean_gamma_train = gamma_highgamma(wav_clean)
    wav_artifact_gamma = gamma_highgamma(wav_artifact)
    
    wav_clean_spike_train = count_spikes(wav_clean)
    wav_artifact_spike = count_spikes(wav_artifact)

    _, _, wav_clean_stft_train = get_stft_stanford(wav_clean, clip_fs=40,
                                    nperseg=200, noverlap=190,
                                    normalizing="zscore", return_onesided=True)
    wav_clean_stft_train = wav_clean_stft_train.reshape(wav_clean_stft_train.shape[0],-1)

    _, _, wav_artifact_stft = get_stft_stanford(wav_artifact, clip_fs=40,
                                    nperseg=200, noverlap=190,
                                    normalizing="zscore", return_onesided=True)
    wav_artifact_stft = wav_artifact_stft.reshape(wav_artifact_stft.shape[0],-1)
    
    full_features_clean_train = np.concatenate((wav_clean_hjorth_train, wav_clean_linelength_train,wav_clean_gamma_train, wav_clean_spike_train,wav_clean_stft_train), axis=1)
    full_features_artifact = np.concatenate((wav_artifact_hjorth, wav_artifact_linelength,wav_artifact_gamma, wav_artifact_spike,wav_artifact_stft), axis=1)    
    
    mu_clean, sigma_clean = compute_statistics_gpu(torch.tensor(full_features_clean_train, dtype=torch.float32).to(device))
    mu_artifact, sigma_artifact = compute_statistics_gpu(torch.tensor(full_features_artifact, dtype=torch.float32).to(device))
    fid_value = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_artifact, sigma_artifact)
    print(f"FD Hand {SUBSET_SIZE} Samples: {fid_value.item()}")
    total_fd += fid_value.item()
    
    
average_fd = total_fd / 50
print(f"Average FD Hand {SUBSET_SIZE} Samples over 50 runs: {average_fd}")
        