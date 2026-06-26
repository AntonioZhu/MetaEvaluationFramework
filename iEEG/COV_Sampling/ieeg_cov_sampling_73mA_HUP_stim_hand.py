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

def standardize_data(data):
    mean = np.mean(data); std = np.std(data)
    if std == 0: std = 1.0
    return (data - mean) / std

def hjorth_features_ndarray(data):
    def compute_hjorth(X):
        activity = np.var(X)
        D = np.diff(X, prepend=X[0])
        M2 = np.sum(D**2) / len(X); TP = np.sum(X**2)
        M4 = np.sum(np.diff(D)**2) / len(X)
        mobility = np.sqrt(M2 / (TP + 1e-8))
        complexity = np.sqrt((M4 * TP) / (M2**2 + 1e-8))
        return activity, mobility, complexity
    return np.array([compute_hjorth(s) for s in data])

def compute_features(x, fs=512, gamma_band=(70, 150)):
    x_np = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
    ll = np.nan_to_num(np.sum(np.abs(np.diff(x_np, axis=-1)), axis=-1))
    sk = np.nan_to_num(scipy.stats.skew(x_np, axis=-1))
    ku = np.nan_to_num(scipy.stats.kurtosis(x_np, axis=-1))
    b, a = butter(N=4, Wn=[gamma_band[0]/(fs/2), gamma_band[1]/(fs/2)], btype='band')
    hfo = np.nan_to_num(np.mean(filtfilt(b, a, x_np)**2, axis=-1))
    return torch.tensor(np.stack([ll, sk, ku, hfo], axis=1), dtype=torch.float32)

def get_stft(x, fs, clip_fs=-1, normalizing=None, **kwargs):
    f, t, Zxx = signal.stft(x, fs, **kwargs)
    Zxx = np.abs(Zxx[:, :clip_fs, :])
    clip = 5
    if normalizing == "zscore":
        Zxx = np.nan_to_num(stats.zscore(Zxx[:, :, clip:-clip], axis=-1))
    return f, t, Zxx

def compute_statistics_gpu(features):
    mu = torch.mean(features, dim=0)
    diff = features - mu
    sigma = torch.mm(diff.t(), diff) / (features.shape[0] - 1)
    return mu, sigma

def calculate_fid_gpu_exact(mu1, sigma1, mu2, sigma2, eps=1e-6):
    if mu1.dtype != torch.float64:
        mu1 = mu1.double(); sigma1 = sigma1.double()
        mu2 = mu2.double(); sigma2 = sigma2.double()
    sigma1 += torch.eye(sigma1.shape[0], device=sigma1.device, dtype=torch.float64) * eps
    sigma2 += torch.eye(sigma2.shape[0], device=sigma2.device, dtype=torch.float64) * eps
    diff = mu1 - mu2
    tr_covmean = torch.sum(torch.linalg.eigvals(sigma1 @ sigma2).sqrt().real)
    return (diff @ diff) + torch.trace(sigma1) + torch.trace(sigma2) - 2 * tr_covmean

def log(md_path, line):
    print(line)
    with open(md_path, 'a') as f:
        f.write(line + '\n')

sample_freq = 512; clip_fs = 40; nperseg = 1200; noverlap = 1100

print('GPU available:', torch.cuda.is_available())
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print('Using', device)

SUBSET_SIZE = 100
md_path = current_dir / "cov_sampling_HUP_Stimulation_73mA.md"
data_path = os.path.join(root_dir, "Data/iEEG/HUPiEEGEpilepsyDataset/Stimulation/HUP_3s_stimulation_73mA_536trials.npz")

data = np.load(data_path, allow_pickle=True)
clean_full = data['non_seizure_data']
artifact_full = data['non_seizure_artifact']

wav_clean_full = standardize_data(clean_full)
wav_artifact_full = standardize_data(clean_full + artifact_full)

print(f"\n=== SWEC_Stimulation_73mA Hand | SUBSET_SIZE={SUBSET_SIZE} ===")

# Pre-compute fixed artifact embedding
wav_artifact = wav_artifact_full[:SUBSET_SIZE].reshape(-1, wav_artifact_full.shape[-1])
_, _, lin_art = get_stft(wav_artifact, sample_freq, clip_fs=clip_fs, nperseg=nperseg,
                         noverlap=noverlap, normalizing="zscore", return_onesided=True)
out_art_flat = np.concatenate([
    lin_art.reshape(lin_art.shape[0], -1),
    hjorth_features_ndarray(wav_artifact),
    compute_features(wav_artifact, fs=sample_freq).numpy()
], axis=1)

total_fd = 0
for N in range(1, 51):
    idx = np.random.randint(SUBSET_SIZE, wav_clean_full.shape[0] - SUBSET_SIZE + 1)
    wav_clean = wav_clean_full[idx : idx + SUBSET_SIZE].reshape(-1, wav_clean_full.shape[-1])
    _, _, lin_clean = get_stft(wav_clean, sample_freq, clip_fs=clip_fs, nperseg=nperseg,
                               noverlap=noverlap, normalizing="zscore", return_onesided=True)
    out_clean_flat = np.concatenate([
        lin_clean.reshape(lin_clean.shape[0], -1),
        hjorth_features_ndarray(wav_clean),
        compute_features(wav_clean, fs=sample_freq).numpy()
    ], axis=1)

    mu_c, sig_c = compute_statistics_gpu(torch.tensor(out_clean_flat, dtype=torch.float32).to(device))
    mu_a, sig_a = compute_statistics_gpu(torch.tensor(out_art_flat, dtype=torch.float32).to(device))
    fid_value = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a)
    line = f"FD Hand {SUBSET_SIZE} Trials: {fid_value.item()}"
    log(md_path, line)
    total_fd += fid_value.item()

log(md_path, f"Average FD Hand {SUBSET_SIZE} Trials over 50 runs: {total_fd / 50}")
