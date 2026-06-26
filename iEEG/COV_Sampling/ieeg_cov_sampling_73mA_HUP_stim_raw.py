import sys
import os
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = str(current_dir.parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import torch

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
    tr_covmean = torch.sum(lambdas.sqrt().real)
    return (diff @ diff) + torch.trace(sigma1) + torch.trace(sigma2) - 2 * tr_covmean

def log(md_path, line):
    print(line)
    with open(md_path, 'a') as f:
        f.write(line + '\n')

print('GPU available:', torch.cuda.is_available())
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print('Using', device)

SUBSET_SIZE = 100
md_path = current_dir / "cov_sampling_HUP_Stimulation_73mA.md"
data_path = os.path.join(root_dir, "Data/iEEG/HUPiEEGEpilepsyDataset/Stimulation/HUP_3s_stimulation_73mA_536trials.npz")

data = np.load(data_path, allow_pickle=True)
clean_full = data['non_seizure_data']          # (111, 88, 2048)
artifact_full = data['non_seizure_artifact']

wav_clean_full = clean_full
wav_artifact_full = clean_full + artifact_full

print(f"\n=== SWEC_Stimulation_73mA | SUBSET_SIZE={SUBSET_SIZE} ===")
print(f"Data shape: {wav_clean_full.shape}")

# Fixed artifact: first SUBSET_SIZE trials, all channels
wav_artifact = wav_artifact_full[:SUBSET_SIZE].reshape(-1, wav_artifact_full.shape[-1])

total_fd = 0
for N in range(1, 51):
    idx = np.random.randint(SUBSET_SIZE, wav_clean_full.shape[0] - SUBSET_SIZE + 1)
    wav_clean = wav_clean_full[idx : idx + SUBSET_SIZE].reshape(-1, wav_clean_full.shape[-1])

    mu_clean, sigma_clean = compute_statistics_gpu(torch.tensor(wav_clean, dtype=torch.float32).to(device))
    mu_artifact, sigma_artifact = compute_statistics_gpu(torch.tensor(wav_artifact, dtype=torch.float32).to(device))
    fid_value = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_artifact, sigma_artifact)
    line = f"FD Raw {SUBSET_SIZE} Trials: {fid_value.item()}"
    log(md_path, line)
    total_fd += fid_value.item()

log(md_path, f"Average FD Raw {SUBSET_SIZE} Trials over 50 runs: {total_fd / 50}")
