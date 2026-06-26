"""
Compare COV sampling stability of EEGNet with SWEC vs HUP checkpoints.

SWEC checkpoint: single-channel EEGNetModel(chans=1, time_points=512)
  → channels are flattened into independent samples
HUP checkpoint: EEGNetWithHead(chans=59, time_points=500)
  → 59 channels processed together per trial
  → For SWEC data (88 channels), first 59 channels are used (noted as limitation)
"""

import sys
import os
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = str(current_dir.parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import torch
import torch.nn as nn
from FND.artifact_cancellation.models.EEGNet import EEGNetModel

# Import BrainBERT EEGNet separately to avoid path collision
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "brainbert_eegnet",
    "/net/inltitan2.epfl.ch/scratch2/tzhu/BrainBERT/models/EEGNet.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
BrainBERTEEGNet = _mod.EEGNetModel

torch.manual_seed(42)
np.random.seed(42)

# ==========================================
# HELPERS
# ==========================================

class EEGNetWithHead(nn.Module):
    """Must match the training architecture for loading HUP checkpoint."""
    def __init__(self, chans, time_points, classes=1):
        super().__init__()
        self.eegnet = BrainBERTEEGNet(chans=chans, classes=classes, time_points=time_points)
        f2, pk1, pk2 = 16, 8, 16
        linear_size = (time_points // (pk1 * pk2)) * f2
        self.classifier = nn.Linear(linear_size, classes)

    def forward(self, x):
        features = self.eegnet(x)
        return features  # Return features, not classifier output


def standardize_data(data):
    mean = np.mean(data)
    std = np.std(data)
    if std == 0: std = 1.0
    return (data - mean) / std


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
    tr_covmean = torch.sum(torch.linalg.eigvals(sigma1 @ sigma2).sqrt().real)
    return (diff @ diff) + torch.trace(sigma1) + torch.trace(sigma2) - 2 * tr_covmean


def run_cov_test(model, data_path, subset_size, n_runs, device, multichannel=False, n_chans=None):
    """Run COV sampling test. Returns list of FD values.

    multichannel=False: flatten channels into samples (single-channel model)
    multichannel=True: keep n_chans channels together (multi-channel model)
    """
    data = np.load(data_path, allow_pickle=True)
    clean_full = data['non_seizure_data']
    artifact_full = data['non_seizure_artifact']

    wav_clean_full = standardize_data(clean_full)
    wav_artifact_full = standardize_data(clean_full + artifact_full)

    if multichannel:
        # Keep channels: (trials, chans, samples) → (trials, chans, 1, samples)
        if n_chans and wav_artifact_full.shape[1] > n_chans:
            wav_artifact_full = wav_artifact_full[:, :n_chans, :]
            wav_clean_full = wav_clean_full[:, :n_chans, :]

        wav_artifact_sub = wav_artifact_full[:subset_size]  # (subset, chans, samples)
        wav_artifact_input = torch.tensor(
            wav_artifact_sub[:, :, np.newaxis, :],  # (subset, chans, 1, samples)
            dtype=torch.float32, device=device
        )
    else:
        # Flatten channels: (trials, chans, samples) → (trials*chans, samples)
        wav_artifact_sub = wav_artifact_full[:subset_size].reshape(-1, wav_artifact_full.shape[-1])
        wav_artifact_input = torch.tensor(
            wav_artifact_sub, dtype=torch.float32, device=device
        ).unsqueeze(1).unsqueeze(1)  # (N, 1, 1, samples)

    with torch.no_grad():
        out_artifact = model(wav_artifact_input)

    fds = []
    for _ in range(n_runs):
        idx = np.random.randint(subset_size, wav_clean_full.shape[0] - subset_size + 1)
        wav_clean_sub = wav_clean_full[idx: idx + subset_size]

        if multichannel:
            if n_chans and wav_clean_sub.shape[1] > n_chans:
                wav_clean_sub = wav_clean_sub[:, :n_chans, :]
            wav_clean_input = torch.tensor(
                wav_clean_sub[:, :, np.newaxis, :],
                dtype=torch.float32, device=device
            )
        else:
            wav_clean_sub = wav_clean_sub.reshape(-1, wav_clean_full.shape[-1])
            wav_clean_input = torch.tensor(
                wav_clean_sub, dtype=torch.float32, device=device
            ).unsqueeze(1).unsqueeze(1)

        with torch.no_grad():
            out_clean = model(wav_clean_input)

        mu_c, sig_c = compute_statistics_gpu(out_clean)
        mu_a, sig_a = compute_statistics_gpu(out_artifact)
        fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a)
        fds.append(fid.item())

    return fds


# ==========================================
# MAIN
# ==========================================

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
print(f'Using device: {device}')

# Load SWEC checkpoint (single-channel)
swec_model = EEGNetModel(chans=1, classes=1, time_points=512).to(device)
swec_ckpt = '/net/inltitan1.epfl.ch/scratch2/yuhxie/BrainBERT/BrainBERT/checkpoints/save_models_True_data/rate_0/EEGNet/T_1/pat_01_EEGNet_checkpoint_singlechannel2.pt'
swec_model.load_state_dict(torch.load(swec_ckpt, map_location=device))
swec_model.eval()
print('Loaded SWEC checkpoint')

# Load HUP checkpoint (59-channel)
hup_model = EEGNetWithHead(chans=59, time_points=500, classes=1).to(device)
hup_ckpt = '/net/inltitan2.epfl.ch/scratch2/tzhu/BrainBERT/checkpoints/save_models_HUP/EEGNet/HUP060_EEGNet_checkpoint.pt'
hup_model.load_state_dict(torch.load(hup_ckpt, map_location=device))
hup_model.eval()
print('Loaded HUP checkpoint')

N_RUNS = 50

configs = [
    # HUP tests
    {
        "name": "H1 (Freq.Masked)",
        "path": os.path.join(root_dir, "Data/iEEG/HUPiEEGEpilepsyDataset/FrequencyMasked/HUP_3s_freq_masked_500uV_small_536trials.npz"),
        "subset_size": 100,
        "dataset": "HUP",
    },
    {
        "name": "H2 (BurstyGauss)",
        "path": os.path.join(root_dir, "Data/iEEG/HUPiEEGEpilepsyDataset/BurstyGaussian/HUP_3s_randomized_bursty_500uV_small_536trials.npz"),
        "subset_size": 100,
        "dataset": "HUP",
    },
    {
        "name": "H3 (Stimulation)",
        "path": os.path.join(root_dir, "Data/iEEG/HUPiEEGEpilepsyDataset/Stimulation/HUP_3s_stimulation_73mA_536trials.npz"),
        "subset_size": 100,
        "dataset": "HUP",
    },
    # SWEC tests
    {
        "name": "W1 (Freq.Masked)",
        "path": os.path.join(root_dir, "Data/iEEG/SWECETHZ/FrequencyMasked/SEWCETHZ_4s_freq_masked_500uV_1000trials.npz"),
        "subset_size": 30,
        "dataset": "SWEC",
    },
    {
        "name": "W2 (BurstyGauss)",
        "path": os.path.join(root_dir, "Data/iEEG/SWECETHZ/BurstyGaussian/SEWCETHZ_4s_randomized_bursty_500uV_1000trials.npz"),
        "subset_size": 30,
        "dataset": "SWEC",
    },
    {
        "name": "W3 (Stimulation)",
        "path": os.path.join(root_dir, "Data/iEEG/SWECETHZ/Stimulation/SEWCETHZ_4s_stimulation_73mA_alltrials.npz"),
        "subset_size": 30,
        "dataset": "SWEC",
    },
]

print(f"\n{'='*80}")
print(f"{'Test':<20} {'SWEC ckpt CV':>15} {'HUP ckpt CV':>15} {'SWEC ckpt mean':>15} {'HUP ckpt mean':>15}")
print(f"{'='*80}")

for cfg in configs:
    # --- SWEC checkpoint (single-channel, flatten channels) ---
    fds_swec = run_cov_test(
        swec_model, cfg["path"], cfg["subset_size"], N_RUNS, device,
        multichannel=False
    )
    mean_swec = np.mean(fds_swec)
    std_swec = np.std(fds_swec)
    cv_swec = (std_swec / abs(mean_swec) * 100) if mean_swec != 0 else 0

    # --- HUP checkpoint (59-channel) ---
    n_chans = 59 if cfg["dataset"] == "SWEC" else None  # subsample SWEC 88→59
    fds_hup = run_cov_test(
        hup_model, cfg["path"], cfg["subset_size"], N_RUNS, device,
        multichannel=True, n_chans=59
    )
    mean_hup = np.mean(fds_hup)
    std_hup = np.std(fds_hup)
    cv_hup = (std_hup / abs(mean_hup) * 100) if mean_hup != 0 else 0

    note = " *" if cfg["dataset"] == "SWEC" else ""
    print(f"{cfg['name']:<20} {cv_swec:>14.3f}% {cv_hup:>14.3f}%{note} {mean_swec:>15.4f} {mean_hup:>15.4f}")

print(f"\n* SWEC data uses first 59 of 88 channels for HUP checkpoint (architecture requires 59 channels)")
print(f"\nDone.")
