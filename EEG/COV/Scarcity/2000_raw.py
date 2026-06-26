"""EEG COV Scarcity – Raw embedding, extended trial sizes."""
import sys
from pathlib import Path
import numpy as np
import torch

current_dir = Path(__file__).resolve().parent
root_dir = Path(current_dir.parents[2])
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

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

test_Ns = [5, 10, 15, 30, 60, 120, 250, 500, 1000, 2000]

datasets = [
    ("BCIC2A Bursty Gaussian", root_dir / "Data/EEG/BCIC2A/BurstyGaussian/BCIC2A_randomized_bursty_500uV.npz"),
    ("BCIC2A Frequency Masked", root_dir / "Data/EEG/BCIC2A/FrequencyMasked/BCIC2A_freq_masked_500uV.npz"),
    ("SleepEDF Bursty Gaussian", root_dir / "Data/EEG/SleepEDF/BurstyGaussian/SleepEDF_randomized_bursty_500uV.npz"),
    ("SleepEDF Frequency Masked", root_dir / "Data/EEG/SleepEDF/FrequencyMasked/SleepEDF_freq_masked_500uV.npz"),
]

for label, path in datasets:
    print(f"\n{label}", flush=True)
    d = np.load(str(path), allow_pickle=True)
    clean = d['data']
    artifact = d['artifact']
    for N in test_Ns:
        c = clean[:N]
        n = (clean + artifact)[:N]
        c = c.reshape(-1, c.shape[-1]).astype(np.float32)
        n = n.reshape(-1, n.shape[-1]).astype(np.float32)
        mu_c, sig_c = compute_statistics_gpu(torch.tensor(c, device=device))
        mu_n, sig_n = compute_statistics_gpu(torch.tensor(n, device=device))
        fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_n, sig_n)
        print(f"FD raw COV {N} samples: {fid.item()}", flush=True)
