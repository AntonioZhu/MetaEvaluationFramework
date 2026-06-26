"""
COV Scarcity – Raw embedding, full HUP trials (31624).
"""
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.signal import resample

current_dir = Path(__file__).resolve().parent
root_dir = Path(current_dir.parents[1])
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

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

# ─── Data loader ──────────────────────────────────────────────────────────────
def load_flat(path):
    """Returns (clean, noisy) as (M, T) float32. Downsamples SWEC 8000→2048."""
    d = np.load(path, allow_pickle=True)
    clean = d['non_seizure_data']          # (M, ch, T)
    artifact = d['non_seizure_artifact']   # (M, ch, T)
    noisy = clean + artifact
    clean = clean.reshape(-1, clean.shape[-1]).astype(np.float32)
    noisy = noisy.reshape(-1, noisy.shape[-1]).astype(np.float32)
    if clean.shape[-1] == 8000:            # SWEC at 2000 Hz → downsample to 512 Hz
        clean = resample(clean, 2048, axis=-1).astype(np.float32)
        noisy = resample(noisy, 2048, axis=-1).astype(np.float32)
    return clean, noisy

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
        c = torch.tensor(clean[:N], device=device)
        n = torch.tensor(noisy[:N], device=device)
        mu_c, sig_c = compute_statistics_gpu(c)
        mu_n, sig_n = compute_statistics_gpu(n)
        fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_n, sig_n)
        print(f"FD Raw {N} samples: {fid.item()}")
