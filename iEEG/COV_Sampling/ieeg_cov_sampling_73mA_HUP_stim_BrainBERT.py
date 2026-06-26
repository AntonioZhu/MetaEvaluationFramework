import sys
import os
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = str(current_dir.parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import FND.artifact_cancellation.models as models
from omegaconf import OmegaConf
import numpy as np
import torch
from scipy import signal, stats

def standardize_data(data):
    mean = np.mean(data); std = np.std(data)
    if std == 0: std = 1.0
    return (data - mean) / std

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

def build_model(cfg):
    init_state = torch.load(cfg.upstream_ckpt, map_location=device, weights_only=False)
    upstream = models.build_model(init_state["model_cfg"])
    return upstream

sample_freq = 512; clip_fs = 40; nperseg = 1200; noverlap = 1100

print('GPU available:', torch.cuda.is_available())
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print('Using', device)

ckpt_path = os.path.join(root_dir, "FND/artifact_cancellation/weights/stft_large_pretrained.pth")
cfg = OmegaConf.create({"upstream_ckpt": ckpt_path})
model = build_model(cfg)
model.to(device)
init_state = torch.load(ckpt_path, map_location=device, weights_only=False)
model.load_weights(init_state['model'])
model.eval()

SUBSET_SIZE = 100
md_path = current_dir / "cov_sampling_HUP_Stimulation_73mA.md"
data_path = os.path.join(root_dir, "Data/iEEG/HUPiEEGEpilepsyDataset/Stimulation/HUP_3s_stimulation_73mA_536trials.npz")

data = np.load(data_path, allow_pickle=True)
clean_full = data['non_seizure_data']
artifact_full = data['non_seizure_artifact']

wav_clean_full = standardize_data(clean_full)
wav_artifact_full = standardize_data(clean_full + artifact_full)

print(f"\n=== SWEC_Stimulation_73mA BrainBERT | SUBSET_SIZE={SUBSET_SIZE} ===")

# Pre-compute fixed artifact embedding
wav_artifact = wav_artifact_full[:SUBSET_SIZE].reshape(-1, wav_artifact_full.shape[-1])
_, _, lin_art = get_stft(wav_artifact, sample_freq, clip_fs=clip_fs, nperseg=nperseg,
                         noverlap=noverlap, normalizing="zscore", return_onesided=True)
inputs_art = torch.FloatTensor(lin_art).transpose(1, 2).to(device)
mask_art = torch.zeros(inputs_art.shape[:2]).bool().to(device)
with torch.no_grad():
    _, out_artifact = model.forward(inputs_art, mask_art, intermediate_rep=True)
out_artifact = out_artifact.mean(dim=1)

total_fd = 0
for N in range(1, 51):
    idx = np.random.randint(SUBSET_SIZE, wav_clean_full.shape[0] - SUBSET_SIZE + 1)
    wav_clean = wav_clean_full[idx : idx + SUBSET_SIZE].reshape(-1, wav_clean_full.shape[-1])
    _, _, lin_clean = get_stft(wav_clean, sample_freq, clip_fs=clip_fs, nperseg=nperseg,
                               noverlap=noverlap, normalizing="zscore", return_onesided=True)
    inputs_clean = torch.FloatTensor(lin_clean).transpose(1, 2).to(device)
    mask_clean = torch.zeros(inputs_clean.shape[:2]).bool().to(device)
    with torch.no_grad():
        _, out_clean = model.forward(inputs_clean, mask_clean, intermediate_rep=True)
    out_clean = out_clean.mean(dim=1)

    mu_c, sig_c = compute_statistics_gpu(out_clean)
    mu_a, sig_a = compute_statistics_gpu(out_artifact)
    fid_value = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a)
    line = f"FD BrainBERT {SUBSET_SIZE} Trials: {fid_value.item()}"
    log(md_path, line)
    total_fd += fid_value.item()

log(md_path, f"Average FD BrainBERT {SUBSET_SIZE} Trials over 50 runs: {total_fd / 50}")
