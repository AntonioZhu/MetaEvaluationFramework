"""EEG COV Scarcity – Hand-crafted embedding, extended trial sizes."""
import sys
from pathlib import Path
import numpy as np
import torch
import scipy
from scipy import signal, stats
from scipy.signal import butter, filtfilt

current_dir = Path(__file__).resolve().parent
root_dir = Path(current_dir.parents[2])
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

def get_stft_stanford(x, fs=250, clip_fs=40, normalizing=None, **kwargs):
    f, t, Zxx = signal.stft(x, fs, **kwargs)
    Zxx = Zxx[:, :clip_fs, :]
    Zxx = np.abs(Zxx)
    clip = 5
    if normalizing == "zscore":
        Zxx = Zxx[:, :, clip:-clip]
        Zxx = stats.zscore(Zxx, axis=-1)
        Zxx = np.nan_to_num(Zxx)
    return f, t, Zxx

def hjorth_features_ndarray(data):
    if data.ndim != 2:
        data = data.reshape(-1, data.shape[-1])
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
    return np.array([compute_hjorth(s) for s in data])

def line_length(x):
    if x.ndim != 2:
        x = x.reshape(-1, x.shape[-1])
    ll = np.sum(np.abs(np.diff(x, axis=1)), axis=1)
    return np.nan_to_num(ll)[:, np.newaxis]

def bandpass_filter_batch(data, low_freq, high_freq, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [low_freq / nyq, high_freq / nyq], btype='band')
    return filtfilt(b, a, data, axis=-1)

def gamma_highgamma(sig, fs=250):
    X = sig.reshape(-1, sig.shape[-1]) if sig.ndim != 2 else sig
    nyq = fs / 2.0
    # Clamp filter bands to be below Nyquist
    gamma_low, gamma_high = 30, min(60, nyq - 1)
    hgamma_low, hgamma_high = 60, min(100, nyq - 1)
    if gamma_low >= gamma_high:
        return np.zeros((X.shape[0], 2))
    X_gamma = bandpass_filter_batch(X, gamma_low, gamma_high, fs)
    if hgamma_low >= hgamma_high:
        high_gamma_energy = np.zeros(X.shape[0])
    else:
        X_high_gamma = bandpass_filter_batch(X, hgamma_low, hgamma_high, fs)
        high_gamma_energy = np.mean(X_high_gamma ** 2, axis=1)
    return np.stack([np.mean(X_gamma**2, axis=1), high_gamma_energy], axis=1)

def count_spikes(data, threshold_factor=3.0):
    if data.ndim != 2:
        data = data.reshape(-1, data.shape[-1])
    N, T = data.shape
    spike_counts = np.zeros(N, dtype=int)
    for i in range(N):
        sig = data[i]
        mean, std = np.mean(sig), np.std(sig)
        threshold = mean + threshold_factor * std
        locs = np.where(np.abs(sig - mean) > threshold)[0]
        if len(locs) > 0:
            clean = [locs[0]]
            for j in range(1, len(locs)):
                if locs[j] - clean[-1] > 10:
                    clean.append(locs[j])
            spike_counts[i] = len(clean)
    return spike_counts[:, np.newaxis]

def compute_statistics_gpu(features):
    mu = torch.mean(features, dim=0)
    diff = features - mu
    sigma = torch.mm(diff.t(), diff) / (features.shape[0] - 1)
    return mu, sigma

def calculate_fid_gpu_exact(mu1, sigma1, mu2, sigma2, eps=1e-6):
    if mu1.dtype != torch.float64:
        mu1, sigma1 = mu1.double(), sigma1.double()
        mu2, sigma2 = mu2.double(), sigma2.double()
    sigma1 += torch.eye(sigma1.shape[0], device=sigma1.device, dtype=torch.float64) * eps
    sigma2 += torch.eye(sigma2.shape[0], device=sigma2.device, dtype=torch.float64) * eps
    diff = mu1 - mu2
    lambdas = torch.linalg.eigvals(sigma1 @ sigma2).sqrt().real
    fid = (diff @ diff) + torch.trace(sigma1) + torch.trace(sigma2) - 2 * lambdas.sum()
    return fid

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("GPU:", torch.cuda.is_available(), flush=True)

def embed_hand(wav, fs=250):
    _, _, Z = get_stft_stanford(wav, fs=fs, clip_fs=40, nperseg=200, noverlap=190,
                                 normalizing="zscore", return_onesided=True)
    stft_feat = Z.reshape(Z.shape[0], -1)
    hjorth = hjorth_features_ndarray(wav)
    ll = line_length(wav)
    gh = gamma_highgamma(wav, fs=fs)
    spk = count_spikes(wav)
    return np.concatenate([stft_feat, hjorth, ll, gh, spk], axis=1)

test_Ns = [5, 10, 15, 30, 60, 120, 250, 500, 1000, 2000]

datasets = [
    # BCIC2A already completed in previous run
    # ("BCIC2A Bursty Gaussian", root_dir / "Data/EEG/BCIC2A/BurstyGaussian/BCIC2A_randomized_bursty_500uV.npz", 250),
    # ("BCIC2A Frequency Masked", root_dir / "Data/EEG/BCIC2A/FrequencyMasked/BCIC2A_freq_masked_500uV.npz", 250),
    ("SleepEDF Bursty Gaussian", root_dir / "Data/EEG/SleepEDF/BurstyGaussian/SleepEDF_randomized_bursty_500uV.npz", 100),
    ("SleepEDF Frequency Masked", root_dir / "Data/EEG/SleepEDF/FrequencyMasked/SleepEDF_freq_masked_500uV.npz", 100),
]

for label, path, fs in datasets:
    print(f"\n{label}", flush=True)
    d = np.load(str(path), allow_pickle=True)
    clean = d['data']
    artifact = d['artifact']
    for N in test_Ns:
        c = clean[:N].reshape(-1, clean.shape[-1]).astype(np.float32)
        n = (clean + artifact)[:N].reshape(-1, clean.shape[-1]).astype(np.float32)
        feat_c = torch.tensor(embed_hand(c, fs=fs), dtype=torch.float32, device=device)
        feat_n = torch.tensor(embed_hand(n, fs=fs), dtype=torch.float32, device=device)
        mu_c, sig_c = compute_statistics_gpu(feat_c)
        mu_n, sig_n = compute_statistics_gpu(feat_n)
        fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_n, sig_n)
        print(f"FD hand COV {N} samples: {fid.item()}", flush=True)
