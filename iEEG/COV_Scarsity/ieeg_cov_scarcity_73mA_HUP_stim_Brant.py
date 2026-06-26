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

def rewindow_data(data, seg_len=1500, seq_len=15):
    if data.ndim == 2:
        data = np.expand_dims(data, axis=0)
    elif data.ndim != 3:
        raise ValueError(f"Expected 2D or 3D array, got {data.ndim}D")
    batch_size, ch_num, time_len = data.shape
    required_len = seq_len * seg_len
    n_seqs = time_len // required_len
    if n_seqs == 0:
        pad_amount = required_len - time_len
        data = np.pad(data, ((0, 0), (0, 0), (0, pad_amount)), mode='constant')
        n_seqs = 1
        time_len = required_len
    data = data[:, :, :n_seqs * required_len]
    data = data.reshape(batch_size, ch_num, n_seqs, seq_len, seg_len)
    data = np.swapaxes(data, 1, 2)
    out_data = data.reshape(-1, ch_num, seq_len, seg_len)
    return torch.tensor(out_data, dtype=torch.float32)

sample_freq = 512
WINDOW_SIZE = 1500

print('GPU available:', torch.cuda.is_available())
if torch.cuda.is_available():
    device = torch.device("cuda")
    print('Using GPU')
else:
    device = torch.device("cpu")
    print('Using CPU')

time_model = TimeEncoder(
    in_dim=1500, d_model=2048, dim_feedforward=3072,
    seq_len=15, n_layer=12, nhead=8, band_num=8,
    project_mode='linear', learnable_mask=False
).to(device)
channel_model = ChannelEncoder(
    out_dim=1500, d_model=2048, dim_feedforward=3072,
    n_layer=5, nhead=8
).to(device)

time_ckpt = os.path.join(root_dir, 'Brant/time_encoder.pt')
channel_ckpt = os.path.join(root_dir, 'Brant/channel_encoder.pt')

raw_state_time = torch.load(time_ckpt, map_location=device)
clean_state_time = OrderedDict()
for k, v in raw_state_time.items():
    clean_state_time[k[7:] if k.startswith('module.') else k] = v
time_model.load_state_dict(clean_state_time, strict=True)

raw_state_channel = torch.load(channel_ckpt, map_location=device)
clean_state_channel = OrderedDict()
for k, v in raw_state_channel.items():
    clean_state_channel[k[7:] if k.startswith('module.') else k] = v
channel_model.load_state_dict(clean_state_channel, strict=True)

time_model.eval()
channel_model.eval()

data_path = os.path.join(root_dir, "Data/iEEG/HUPiEEGEpilepsyDataset/Stimulation/HUP_3s_stimulation_73mA_536trials.npz")
data = np.load(data_path, allow_pickle=True)

n_trials = data['non_seizure_data'].shape[0]
test_Ns = list(range(5, 101, 5))

for N in test_Ns:
    n = min(N, n_trials)
    # Slice N trials first, keeping all 88 channels: shape (n, 88, 2048)
    clean_nd = data['non_seizure_data'][:n, :, :]
    artifact_nd = data['non_seizure_artifact'][:n, :, :]

    wav_clean = rewindow_data(clean_nd, WINDOW_SIZE)
    wav_artifact = rewindow_data(clean_nd + artifact_nd, WINDOW_SIZE)

    power_clean = compute_power(wav_clean.numpy(), fs=sample_freq)
    power_artifact = compute_power(wav_artifact.numpy(), fs=sample_freq)

    with torch.no_grad():
        out_clean = get_emb(wav_clean.to(device), torch.tensor(power_clean).to(device),
                            time_model, channel_model)
        out_art = get_emb(wav_artifact.to(device), torch.tensor(power_artifact).to(device),
                          time_model, channel_model)

    out_clean_pooled = out_clean.mean(dim=(1, 2))
    out_art_pooled = out_art.mean(dim=(1, 2))

    mu_clean, sigma_clean = compute_statistics_gpu(out_clean_pooled)
    mu_art, sigma_art = compute_statistics_gpu(out_art_pooled)
    fid_value = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_art, sigma_art)
    print(f"FD Brant HUP Stimulation {N} trials: {fid_value.item()}")
