import sys
import os
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = str(current_dir.parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import torch
from scipy.signal import butter, filtfilt
import scipy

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

    mu_clean, sigma_clean = compute_statistics_gpu(torch.tensor(wav_clean, dtype=torch.float32).to(device))
    mu_artifact, sigma_artifact = compute_statistics_gpu(torch.tensor(wav_artifact, dtype=torch.float32).to(device))
    fid_value = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_artifact, sigma_artifact)
    print(f"FD Raw Stimulation {N} trials: {fid_value.item()}")
