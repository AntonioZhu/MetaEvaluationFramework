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
    device = torch.device("cuda")
    print('Using GPU')
else:
    device = torch.device("cpu")
    print('Using CPU')

#A.BCIC2A
#2. Bursty Gaussian Noise
path = f"MetaEvaluationFramework/Data/EEG/BCIC2A/BurstyGaussian/BCIC2A_randomized_bursty_500uV.npz"
#3. Frequency Masked
# path = f"MetaEvaluationFramework/Data/EEG/BCIC2A/FrequencyMasked/BCIC2A_freq_masked_500uV.npz"

#B. SleepEDF
#1. Bursty Gaussian Noise
# path = f"MetaEvaluationFramework/Data/EEG/SleepEDF/BurstyGaussian/SleepEDF_randomized_bursty_500uV.npz"
#2. Frequency Masked
# path = f"MetaEvaluationFramework/Data/EEG/SleepEDF/FrequencyMasked/SleepEDF_freq_masked_500uV.npz"
data = np.load(path, allow_pickle=True)

clean_data = data['data']
artifact = data['artifact']

wav_artifact = (clean_data + artifact)[:SUBSET_SIZE, :, :]

total_fd = 0

for N in range(1, 51):
    
    idx = np.random.randint(SUBSET_SIZE, clean_data.shape[0] - SUBSET_SIZE + 1)
    
    wav_clean = clean_data[idx : idx + SUBSET_SIZE, :, :]
    
    wav_clean = wav_clean.reshape(-1, wav_clean.shape[-1])
    wav_artifact = wav_artifact.reshape(-1, wav_artifact.shape[-1])
    
    
    mu_clean, sigma_clean = compute_statistics_gpu(torch.tensor(wav_clean, dtype=torch.float32).to(device))
    mu_artifact, sigma_artifact = compute_statistics_gpu(torch.tensor(wav_artifact, dtype=torch.float32).to(device))
    fid_value = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_artifact, sigma_artifact)
    print(f"FD Raw {SUBSET_SIZE} Samples: {fid_value.item()}")
    total_fd += fid_value.item()
    
   
average_fd = total_fd / 50
print(f"Average FD Raw {SUBSET_SIZE} Samples over 50 runs: {average_fd}")
        