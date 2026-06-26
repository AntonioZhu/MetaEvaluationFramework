import sys
import os
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = str(current_dir.parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import torch
from FND.artifact_cancellation.models.EEGNet import EEGNetModel

def standardize_data(data):
    mean = np.mean(data); std = np.std(data)
    if std == 0: std = 1.0
    return (data - mean) / std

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

print('GPU available:', torch.cuda.is_available())
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print('Using', device)

model = EEGNetModel(chans=1, classes=1, time_points=512).to(device)
ckpt_path = '/net/inltitan1.epfl.ch/scratch2/yuhxie/BrainBERT/BrainBERT/checkpoints/save_models_True_data/rate_0/EEGNet/T_1/pat_01_EEGNet_checkpoint_singlechannel2.pt'
model.load_state_dict(torch.load(ckpt_path))
model.eval()

SUBSET_SIZE = 100
md_path = current_dir / "cov_sampling_HUP_Stimulation_73mA.md"
data_path = os.path.join(root_dir, "Data/iEEG/HUPiEEGEpilepsyDataset/Stimulation/HUP_3s_stimulation_73mA_536trials.npz")

data = np.load(data_path, allow_pickle=True)
clean_full = data['non_seizure_data']
artifact_full = data['non_seizure_artifact']

wav_clean_full = standardize_data(clean_full)
wav_artifact_full = standardize_data(clean_full + artifact_full)

print(f"\n=== SWEC_Stimulation_73mA EEGNet | SUBSET_SIZE={SUBSET_SIZE} ===")

# Pre-compute fixed artifact embedding
wav_artifact = wav_artifact_full[:SUBSET_SIZE].reshape(-1, wav_artifact_full.shape[-1])
with torch.no_grad():
    out_artifact = model(torch.tensor(wav_artifact, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1))

total_fd = 0
for N in range(1, 51):
    idx = np.random.randint(SUBSET_SIZE, wav_clean_full.shape[0] - SUBSET_SIZE + 1)
    wav_clean = wav_clean_full[idx : idx + SUBSET_SIZE].reshape(-1, wav_clean_full.shape[-1])
    with torch.no_grad():
        out_clean = model(torch.tensor(wav_clean, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1))

    mu_c, sig_c = compute_statistics_gpu(out_clean)
    mu_a, sig_a = compute_statistics_gpu(out_artifact)
    fid_value = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a)
    line = f"FD EEGNet {SUBSET_SIZE} Trials: {fid_value.item()}"
    log(md_path, line)
    total_fd += fid_value.item()

log(md_path, f"Average FD EEGNet {SUBSET_SIZE} Trials over 50 runs: {total_fd / 50}")
