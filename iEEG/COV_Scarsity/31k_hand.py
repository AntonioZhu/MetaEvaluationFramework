"""
COV Scarcity – Hand-crafted embedding (STFT + Hjorth + spectral), full HUP trials (31624).
"""
import sys
from pathlib import Path
import numpy as np
import torch
import scipy
from scipy import signal, stats
from scipy.signal import resample, butter, filtfilt

current_dir = Path(__file__).resolve().parent
root_dir = Path(current_dir.parents[1])
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

# ─── Feature helpers ──────────────────────────────────────────────────────────
def hjorth_features_ndarray(data):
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

def compute_features(x, fs=512, gamma_band=(70, 150)):
    x_np = x if isinstance(x, np.ndarray) else x.detach().cpu().numpy()
    line_length = np.sum(np.abs(np.diff(x_np, axis=-1)), axis=-1)
    line_length = np.nan_to_num(line_length)
    skewness = np.nan_to_num(scipy.stats.skew(x_np, axis=-1))
    kurtosis = np.nan_to_num(scipy.stats.kurtosis(x_np, axis=-1))
    b, a = butter(4, [gamma_band[0] / (fs / 2), gamma_band[1] / (fs / 2)], btype='band')
    hfo_power = np.mean(filtfilt(b, a, x_np) ** 2, axis=-1)
    hfo_power = np.nan_to_num(hfo_power)
    return torch.tensor(np.stack([line_length, skewness, kurtosis, hfo_power], axis=1), dtype=torch.float32)

def get_stft_stanford(x, fs, clip_fs=-1, normalizing=None, **kwargs):
    f, t, Zxx = signal.stft(x, fs, **kwargs)
    Zxx = Zxx[:, :clip_fs, :]
    f = f[:clip_fs]
    Zxx = np.abs(Zxx)
    clip = 5
    if normalizing == "zscore":
        Zxx = Zxx[:, :, clip:-clip]
        Zxx = stats.zscore(Zxx, axis=-1)
        Zxx = np.nan_to_num(Zxx)
    return f, t, Zxx

# ─── FID helpers ──────────────────────────────────────────────────────────────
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
print("GPU:", torch.cuda.is_available())

sample_freq = 512
clip_fs = 40
nperseg = 1200
noverlap = 1100

# ─── Data loader ──────────────────────────────────────────────────────────────
def load_flat(path):
    d = np.load(path, allow_pickle=True)
    clean = d['non_seizure_data']
    artifact = d['non_seizure_artifact']
    noisy = clean + artifact
    clean = clean.reshape(-1, clean.shape[-1]).astype(np.float32)
    noisy = noisy.reshape(-1, noisy.shape[-1]).astype(np.float32)
    if clean.shape[-1] == 8000:
        clean = resample(clean, 2048, axis=-1).astype(np.float32)
        noisy = resample(noisy, 2048, axis=-1).astype(np.float32)
    return clean, noisy

def embed_hand(wav):
    f, t, Z = get_stft_stanford(wav, sample_freq, clip_fs=clip_fs,
                                 nperseg=nperseg, noverlap=noverlap,
                                 normalizing="zscore", return_onesided=True)
    stft_feat = Z.reshape(Z.shape[0], -1)
    hjorth = hjorth_features_ndarray(wav)
    other = compute_features(wav, fs=sample_freq).numpy()
    return np.concatenate([stft_feat, hjorth, other], axis=1)

# ─── Config ───────────────────────────────────────────────────────────────────
test_Ns = [5, 10, 15, 30, 60, 120, 250, 500, 1000, 2000, 3000,
           5000, 8000, 12000, 16000, 20000, 25000, 31000]

datasets = [
    ("HUP Bursty Gaussian (singlechannel)",
     root_dir / "Data/iEEG/HUPiEEGEpilepsyDataset/BurstyGaussian/HUP_3s_randomized_bursty_500uV_alltrials_singlechannel.npz"),
    ("HUP Frequency Masked (singlechannel)",
     root_dir / "Data/iEEG/HUPiEEGEpilepsyDataset/FrequencyMasked/HUP_3s_freq_masked_500uV_alltrials_singlechannel.npz"),
    ("HUP Stimulation 73mA (singlechannel)",
     root_dir / "Data/iEEG/HUPiEEGEpilepsyDataset/Stimulation/HUP_3s_stimulation_73mA_alltrials_singlechannel.npz"),
]

# ─── Run ──────────────────────────────────────────────────────────────────────
for label, path in datasets:
    print(f"\n{label}")
    clean, noisy = load_flat(path)
    for N in test_Ns:
        if N > clean.shape[0]:
            break
        feat_c = torch.tensor(embed_hand(clean[:N]), dtype=torch.float32, device=device)
        feat_n = torch.tensor(embed_hand(noisy[:N]), dtype=torch.float32, device=device)
        mu_c, sig_c = compute_statistics_gpu(feat_c)
        mu_n, sig_n = compute_statistics_gpu(feat_n)
        fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_n, sig_n)
        print(f"FD Hand {N} samples: {fid.item()}")
