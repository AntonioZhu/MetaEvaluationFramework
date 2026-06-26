import os
import sys
from pathlib import Path
module_path = os.path.abspath(os.path.join('..'))
if module_path not in sys.path:
    sys.path.append(module_path)
from omegaconf import OmegaConf
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, stats
import torch
from scipy.linalg import sqrtm
from scipy.signal import resample

from scipy.signal import resample_poly
from scipy.signal import butter, filtfilt
import scipy
import random


# ==========================================
# FEATURE EXTRACTION (Hand-Crafted)
# ==========================================

current_dir = Path(__file__).resolve().parent

def standardize_data(data):
    """Z-score standardization."""
    mean = np.mean(data)
    std = np.std(data)
    if std == 0: std = 1.0
    return (data - mean) / std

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

def compute_features(x, fs=1000, gamma_band=(70, 150)):
    """
    x: torch.Tensor or np.ndarray of shape (N, D)
    fs: sampling frequency (Hz)
    gamma_band: tuple defining high gamma band (Hz)

    Returns:
        features: torch.Tensor of shape (N, 4)
    """
    if isinstance(x, torch.Tensor):
        x_np = x.detach().cpu().numpy()
    else:
        x_np = x

    # 1. Line Length
    line_length = np.sum(np.abs(np.diff(x_np, axis=-1)), axis=-1)
    line_length = np.nan_to_num(line_length, nan=0.0)

    # 2. Skewness
    skewness = scipy.stats.skew(x_np, axis=-1)
    skewness = np.nan_to_num(skewness, nan=0.0)

    # 3. Kurtosis
    kurtosis = scipy.stats.kurtosis(x_np, axis=-1)
    kurtosis = np.nan_to_num(kurtosis, nan=0.0)

    # 4. High Gamma Power (using Butterworth bandpass filter)
    def bandpower(signal, fs, band):
        b, a = butter(N=4, Wn=[band[0]/(fs/2), band[1]/(fs/2)], btype='band')
        filtered = filtfilt(b, a, signal)
        return np.mean(filtered ** 2, axis=-1)

    hfo_power = bandpower(x_np, fs=fs, band=gamma_band)
    hfo_power = np.nan_to_num(hfo_power, nan=0.0)

    # Stack into N×4 feature matrix
    features = np.stack([line_length, skewness, kurtosis, hfo_power], axis=1)

    return torch.tensor(features, dtype=torch.float32)

def get_stft_stanford(x, fs, clip_fs=-1, normalizing=None, **kwargs):
    f, t, Zxx = signal.stft(x, fs, **kwargs)

    Zxx = Zxx[:,:clip_fs,:]
    f = f[:clip_fs]

    Zxx = np.abs(Zxx)
    clip = 5 #To handle boundary effects
    if normalizing=="zscore":
        Zxx = Zxx[:,:,clip:-clip]
        Zxx = stats.zscore(Zxx, axis=-1)
        t = t[clip:-clip]
        Zxx = np.nan_to_num(Zxx, nan=0)  # nan=0.0 or 1e6 depending on intent

    if np.isnan(Zxx).any():
        import pdb; pdb.set_trace()

    return f, t, Zxx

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

def log(md_path, line):
    print(line)
    with open(md_path, 'a') as f:
        f.write(line + '\n')


# ==========================================
# EXECUTION
# ==========================================
sample_freq = 512
clip_fs = 40
nperseg = 1200
noverlap = 1100

print('GPU available:', torch.cuda.is_available())
if torch.cuda.is_available():
    device = torch.device("cuda")
    print('Using GPU')
else:
    device = torch.device("cpu")
    print('Using CPU')

configs = [
    # {
    #     "name": "SWEC_BurstyGaussian",
    #     "path": "MetaEvaluationFramework/Data/iEEG/SWECETHZ/BurstyGaussian/SEWCETHZ_4s_randomized_bursty_500uV_1000trials.npz",
    #     "subset_size": 30,
    #     "md_file": current_dir / "cov_sampling_SWEC_ Bursty_Gaussian.md",
    # },
    # {
    #     "name": "SWEC_FrequencyMasked",
    #     "path": "MetaEvaluationFramework/Data/iEEG/SWECETHZ/FrequencyMasked/SEWCETHZ_4s_freq_masked_500uV_1000trials.npz",
    #     "subset_size": 30,
    #     "md_file": current_dir / "cov_sampling_SWEC_Frequency_Masked.md",
    # },
    {
        "name": "HUP_BurstyGaussian",
        "path": "MetaEvaluationFramework/Data/iEEG/HUPiEEGEpilepsyDataset/BurstyGaussian/HUP_3s_randomized_bursty_500uV_small_536trials.npz",
        "subset_size": 100,
        "md_file": current_dir / "cov_sampling_HUP_ Bursty_Gaussian.md",
    },
    {
        "name": "HUP_FrequencyMasked",
        "path": "MetaEvaluationFramework/Data/iEEG/HUPiEEGEpilepsyDataset/FrequencyMasked/HUP_3s_freq_masked_500uV_small_536trials.npz",
        "subset_size": 100,
        "md_file": current_dir / "cov_sampling_HUP_Frequency_Masked.md",
    },
]

for cfg in configs:
    SUBSET_SIZE = cfg["subset_size"]
    md_path = cfg["md_file"]
    print(f"\n=== {cfg['name']} | SUBSET_SIZE={SUBSET_SIZE} ===")

    data = np.load(cfg["path"], allow_pickle=True)
    clean_non_seizure = data['non_seizure_data']
    artifact_non_seizure = data['non_seizure_artifact']

    wav_clean_full = standardize_data(clean_non_seizure)
    wav_artifact_full = standardize_data(clean_non_seizure + artifact_non_seizure)

    # Fixed artifact set: first SUBSET_SIZE trials
    wav_artifact = wav_artifact_full[:SUBSET_SIZE].reshape(-1, wav_artifact_full.shape[-1])

    f_artifact, t_artifact, linear_artifact = get_stft_stanford(
        wav_artifact, sample_freq, clip_fs=clip_fs,
        nperseg=nperseg, noverlap=noverlap, normalizing="zscore", return_onesided=True
    )
    out_artifact_stft = linear_artifact.reshape(linear_artifact.shape[0], -1)
    out_artifact_hjorth = hjorth_features_ndarray(wav_artifact)
    out_artifact_features = compute_features(wav_artifact, fs=sample_freq, gamma_band=(70, 150))
    out_artifact_flattened = np.concatenate((out_artifact_stft, out_artifact_hjorth, out_artifact_features), axis=1)

    total_fd = 0

    for N in range(1, 51):
        # Random disjoint clean: sample trials from beyond the fixed artifact set
        idx = np.random.randint(SUBSET_SIZE, wav_clean_full.shape[0] - SUBSET_SIZE + 1)
        wav_clean = wav_clean_full[idx : idx + SUBSET_SIZE].reshape(-1, wav_clean_full.shape[-1])

        f_clean, t_clean, linear_clean = get_stft_stanford(
            wav_clean, sample_freq, clip_fs=clip_fs,
            nperseg=nperseg, noverlap=noverlap, normalizing="zscore", return_onesided=True
        )
        out_clean_stft = linear_clean.reshape(linear_clean.shape[0], -1)
        out_clean_hjorth = hjorth_features_ndarray(wav_clean)
        out_clean_features = compute_features(wav_clean, fs=sample_freq, gamma_band=(70, 150))
        out_clean_flattened = np.concatenate((out_clean_stft, out_clean_hjorth, out_clean_features), axis=1)

        mu_clean, sigma_clean = compute_statistics_gpu(torch.tensor(out_clean_flattened, dtype=torch.float32).to(device))
        mu_artifact, sigma_artifact = compute_statistics_gpu(torch.tensor(out_artifact_flattened, dtype=torch.float32).to(device))
        fid_value = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_artifact, sigma_artifact)
        line = f"FD Hand {SUBSET_SIZE} Trials: {fid_value.item()}"
        log(md_path, line)
        total_fd += fid_value.item()

    average_fd = total_fd / 50
    log(md_path, f"Average FD Hand {SUBSET_SIZE} Trials over 50 runs: {average_fd}")
