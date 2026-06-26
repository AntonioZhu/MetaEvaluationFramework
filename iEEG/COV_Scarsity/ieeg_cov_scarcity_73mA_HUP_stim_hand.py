import sys
import os
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = str(current_dir.parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import torch
from scipy import signal, stats
from scipy.signal import butter, filtfilt
import scipy

def hjorth_features_ndarray(data: np.ndarray) -> np.ndarray:
    def compute_hjorth(X):
        activity = np.var(X)
        D = np.diff(X, prepend=X[0])
        M2 = np.sum(D ** 2) / len(X)
        TP = np.sum(X ** 2)
        D2 = np.diff(D)
        M4 = np.sum(D2 ** 2) / len(X)
        mobility = np.sqrt(M2 / (TP + 1e-8))
        complexity = np.sqrt((M4 * TP) / (M2 ** 2 + 1e-8))
        return activity, mobility, complexity
    return np.array([compute_hjorth(sample) for sample in data])

def compute_features(x, fs=512, gamma_band=(70, 150)):
    if isinstance(x, torch.Tensor):
        x_np = x.detach().cpu().numpy()
    else:
        x_np = x
    line_length = np.sum(np.abs(np.diff(x_np, axis=-1)), axis=-1)
    line_length = np.nan_to_num(line_length, nan=0.0)
    skewness = scipy.stats.skew(x_np, axis=-1)
    skewness = np.nan_to_num(skewness, nan=0.0)
    kurtosis = scipy.stats.kurtosis(x_np, axis=-1)
    kurtosis = np.nan_to_num(kurtosis, nan=0.0)
    def bandpower(sig, fs, band):
        b, a = butter(N=4, Wn=[band[0]/(fs/2), band[1]/(fs/2)], btype='band')
        filtered = filtfilt(b, a, sig)
        return np.mean(filtered ** 2, axis=-1)
    hfo_power = bandpower(x_np, fs=fs, band=gamma_band)
    hfo_power = np.nan_to_num(hfo_power, nan=0.0)
    features = np.stack([line_length, skewness, kurtosis, hfo_power], axis=1)
    return torch.tensor(features, dtype=torch.float32)

def get_stft(x, fs, clip_fs=-1, normalizing=None, **kwargs):
    f, t, Zxx = signal.stft(x, fs, **kwargs)
    Zxx = Zxx[:, :clip_fs, :]
    f = f[:clip_fs]
    Zxx = np.abs(Zxx)
    clip = 5
    if normalizing == "zscore":
        Zxx = Zxx[:, :, clip:-clip]
        Zxx = stats.zscore(Zxx, axis=-1)
        t = t[clip:-clip]
        Zxx = np.nan_to_num(Zxx, nan=0)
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

data_path = os.path.join(root_dir, "Data/iEEG/HUPiEEGEpilepsyDataset/Stimulation/HUP_3s_stimulation_73mA_536trials.npz")
data = np.load(data_path, allow_pickle=True)

n_trials = data['non_seizure_data'].shape[0]
test_Ns = list(range(5, 101, 5))

for N in test_Ns:
    n = min(N, n_trials)
    clean_nd = data['non_seizure_data'][:n, :, :]       # (n, 88, 2048)
    artifact_nd = data['non_seizure_artifact'][:n, :, :]

    wav_clean = clean_nd.reshape(-1, clean_nd.shape[-1])
    wav_artifact = (clean_nd + artifact_nd).reshape(-1, clean_nd.shape[-1])

    f_clean, t_clean, linear_clean = get_stft(wav_clean, sample_freq, clip_fs=clip_fs,
                                               nperseg=nperseg, noverlap=noverlap,
                                               normalizing="zscore", return_onesided=True)
    out_clean_stft = linear_clean.reshape(linear_clean.shape[0], -1)
    out_clean_hjorth = hjorth_features_ndarray(wav_clean)
    out_clean_features = compute_features(wav_clean, fs=sample_freq).numpy()
    out_clean_flattened = np.concatenate((out_clean_stft, out_clean_hjorth, out_clean_features), axis=1)

    f_art, t_art, linear_art = get_stft(wav_artifact, sample_freq, clip_fs=clip_fs,
                                         nperseg=nperseg, noverlap=noverlap,
                                         normalizing="zscore", return_onesided=True)
    out_art_stft = linear_art.reshape(linear_art.shape[0], -1)
    out_art_hjorth = hjorth_features_ndarray(wav_artifact)
    out_art_features = compute_features(wav_artifact, fs=sample_freq).numpy()
    out_art_flattened = np.concatenate((out_art_stft, out_art_hjorth, out_art_features), axis=1)

    mu_clean, sigma_clean = compute_statistics_gpu(torch.tensor(out_clean_flattened, dtype=torch.float32).to(device))
    mu_art, sigma_art = compute_statistics_gpu(torch.tensor(out_art_flattened, dtype=torch.float32).to(device))
    fid_value = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_art, sigma_art)
    print(f"FD Hand Stimulation {N} trials: {fid_value.item()}")
