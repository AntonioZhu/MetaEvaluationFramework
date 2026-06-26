import sys
import os
from pathlib import Path
from collections import OrderedDict

current_dir = Path(__file__).resolve().parent
root_dir = str(current_dir.parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import torch
from Brant.Brant_src.pretrain.pre_model import TimeEncoder, ChannelEncoder
from Brant.Brant_src.pretrain.pre_utils import compute_power
from Brant.Brant_src.utils import get_emb

def standardize_data(data):
    mean = np.mean(data); std = np.std(data)
    if std == 0: std = 1.0
    return (data - mean) / std

def rewindow_data(data, seg_len=1500, seq_len=15):
    if data.ndim == 2:
        data = np.expand_dims(data, axis=0)
    batch_size, ch_num, time_len = data.shape
    required_len = seq_len * seg_len
    n_seqs = time_len // required_len
    if n_seqs == 0:
        data = np.pad(data, ((0,0),(0,0),(0, required_len - time_len)), mode='constant')
        n_seqs = 1
    data = data[:, :, :n_seqs * required_len].reshape(batch_size, ch_num, n_seqs, seq_len, seg_len)
    data = np.swapaxes(data, 1, 2).reshape(-1, ch_num, seq_len, seg_len)
    return torch.tensor(data, dtype=torch.float32)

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

sample_freq = 512; WINDOW_SIZE = 1500

print('GPU available:', torch.cuda.is_available())
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print('Using', device)

def load_encoder(path, model):
    raw = torch.load(path, map_location=device)
    state = OrderedDict((k[7:] if k.startswith('module.') else k, v) for k, v in raw.items())
    model.load_state_dict(state, strict=True)
    return model

time_model = TimeEncoder(in_dim=1500, d_model=2048, dim_feedforward=3072, seq_len=15,
                         n_layer=12, nhead=8, band_num=8, project_mode='linear',
                         learnable_mask=False).to(device)
channel_model = ChannelEncoder(out_dim=1500, d_model=2048, dim_feedforward=3072,
                               n_layer=5, nhead=8).to(device)

time_model = load_encoder(os.path.join(root_dir, 'Brant/time_encoder.pt'), time_model)
channel_model = load_encoder(os.path.join(root_dir, 'Brant/channel_encoder.pt'), channel_model)
time_model.eval(); channel_model.eval()

SUBSET_SIZE = 100
md_path = current_dir / "cov_sampling_HUP_Stimulation_73mA.md"
data_path = os.path.join(root_dir, "Data/iEEG/HUPiEEGEpilepsyDataset/Stimulation/HUP_3s_stimulation_73mA_536trials.npz")

data = np.load(data_path, allow_pickle=True)
clean_full = data['non_seizure_data']
artifact_full = data['non_seizure_artifact']

wav_clean_full = standardize_data(clean_full)
wav_artifact_full = standardize_data(clean_full + artifact_full)

print(f"\n=== SWEC_Stimulation_73mA Brant | SUBSET_SIZE={SUBSET_SIZE} ===")

# Pre-compute fixed artifact embedding (first SUBSET_SIZE trials, all channels)
wav_artifact_fixed = rewindow_data(wav_artifact_full[:SUBSET_SIZE])
power_artifact = compute_power(wav_artifact_fixed, fs=sample_freq)

total_fd = 0
for N in range(1, 51):
    idx = np.random.randint(SUBSET_SIZE, wav_clean_full.shape[0] - SUBSET_SIZE + 1)
    wav_clean = rewindow_data(wav_clean_full[idx : idx + SUBSET_SIZE])
    power_clean = compute_power(wav_clean, fs=sample_freq)

    with torch.no_grad():
        out_clean = get_emb(wav_clean.to(device), torch.tensor(power_clean, dtype=torch.float32).to(device),
                            time_model, channel_model)
        out_artifact = get_emb(wav_artifact_fixed.to(device), torch.tensor(power_artifact, dtype=torch.float32).to(device),
                               time_model, channel_model)

    mu_c, sig_c = compute_statistics_gpu(out_clean.mean(dim=(1, 2)))
    mu_a, sig_a = compute_statistics_gpu(out_artifact.mean(dim=(1, 2)))
    fid_value = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a)
    line = f"FD Brant {SUBSET_SIZE} Trials: {fid_value.item()}"
    log(md_path, line)
    total_fd += fid_value.item()

log(md_path, f"Average FD Brant {SUBSET_SIZE} Trials over 50 runs: {total_fd / 50}")
