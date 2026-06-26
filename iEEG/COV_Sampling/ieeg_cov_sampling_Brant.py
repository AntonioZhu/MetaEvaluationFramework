import sys
import os
from pathlib import Path
import torch
import numpy as np
from collections import OrderedDict

# Add MetaEvaluationFramework root so `Brant` is importable as a package.
current_dir = Path(__file__).resolve().parent
root_dir = str(current_dir.parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from Brant.Brant_src.pretrain.pre_model import TimeEncoder as TimeEncoder
from Brant.Brant_src.pretrain.pre_model import ChannelEncoder as ChannelEncoder
from Brant.Brant_src.pretrain.pre_utils import compute_power
from Brant.Brant_src.utils import get_emb


# ==========================================
# HELPERS
# ==========================================

def standardize_data(data):
    """Z-score standardization."""
    mean = np.mean(data)
    std = np.std(data)
    if std == 0: std = 1.0
    return (data - mean) / std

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
    """
    Reshapes EEG data into the 4D format expected by Brant:
    (Batch, Channels, seq_len, seg_len).
    Pads with zeros if the input data is shorter than seq_len * seg_len.
    """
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

def log(md_path, line):
    print(line)
    with open(md_path, 'a') as f:
        f.write(line + '\n')


# ==========================================
# EXECUTION
# ==========================================
sample_freq = 512

print('GPU available:', torch.cuda.is_available())
if torch.cuda.is_available():
    device = torch.device("cuda:1")
    print('Using GPU')
else:
    device = torch.device("cpu")
    print('Using CPU')

time_model = TimeEncoder(
    in_dim=1500,
    d_model=2048,
    dim_feedforward=3072,
    seq_len=15,
    n_layer=12,
    nhead=8,
    band_num=8,
    project_mode='linear',
    learnable_mask=False
    ).to(device)
channel_model = ChannelEncoder(
    out_dim=1500,
    d_model=2048,
    dim_feedforward=3072,
    n_layer=5,
    nhead=8
    ).to(device)

raw_state_dict_time = torch.load(str(Path(root_dir) / 'Brant' / 'time_encoder.pt'), map_location=device)
clean_state_dict = OrderedDict()
for k, v in raw_state_dict_time.items():
    name = k[7:] if k.startswith('module.') else k
    clean_state_dict[name] = v
time_model.load_state_dict(clean_state_dict, strict=True)

raw_state_dict_channel = torch.load(str(Path(root_dir) / 'Brant' / 'channel_encoder.pt'), map_location=device)
clean_state_dict_channel = OrderedDict()
for k, v in raw_state_dict_channel.items():
    name = k[7:] if k.startswith('module.') else k
    clean_state_dict_channel[name] = v
channel_model.load_state_dict(clean_state_dict_channel, strict=True)

time_model.eval()
channel_model.eval()

configs = [
    # {
    #     "name": "SWEC_BurstyGaussian",
    #     "path": "MetaEvaluationFramework/Data/iEEG/SWECETHZ/BurstyGaussian/SEWCETHZ_4s_randomized_bursty_500uV_1000trials.npz",
    #     "subset_size": 30,
    #     "md_file": current_dir / "cov_sampling_SWEC_ Bursty_Gaussian.md",
    # },
    # {
    #     "name": "SWEC_FrequencyMasked",
    #     "path": "MetaEvaluationFramework/Data/iEEG/SWECETHZ/FrequencyMasked/SEWCETHZ_4s_freq_masked_500uV_1000trials.npz",
    #     "subset_size": 30,
    #     "md_file": current_dir / "cov_sampling_SWEC_Frequency_Masked.md",
    # },
    {
        "name": "HUP_BurstyGaussian",
        "path": "MetaEvaluationFramework/Data/iEEG/HUPiEEGEpilepsyDataset/BurstyGaussian/HUP_3s_randomized_bursty_500uV_small_536trials.npz",
        "subset_size": 100,
        "md_file": current_dir / "cov_sampling_HUP_ Bursty_Gaussian.md",
    },
    # {
    #     "name": "HUP_FrequencyMasked",
    #     "path": "MetaEvaluationFramework/Data/iEEG/HUPiEEGEpilepsyDataset/FrequencyMasked/HUP_3s_freq_masked_500uV_small_536trials.npz",
    #     "subset_size": 100,
    #     "md_file": current_dir / "cov_sampling_HUP_Frequency_Masked.md",
    # },
]

for cfg in configs:
    SUBSET_SIZE = cfg["subset_size"]
    md_path = cfg["md_file"]
    print(f"\n=== {cfg['name']} | SUBSET_SIZE={SUBSET_SIZE} ===")

    data = np.load(cfg["path"], allow_pickle=True)
    clean_non_seizure = data['non_seizure_data']
    artifact_non_seizure = data['non_seizure_artifact']

    wav_clean_full = standardize_data(clean_non_seizure)
    wav_artifact_full = standardize_data(clean_non_seizure + artifact_non_seizure)

    # Fixed artifact set: first SUBSET_SIZE trials
    wav_artifact_fixed = rewindow_data(wav_artifact_full[:SUBSET_SIZE])
    power_artifact = compute_power(wav_artifact_fixed, fs=sample_freq)

    total_fd = 0

    for N in range(1, 51):
        # Random disjoint clean: sample trials from beyond the fixed artifact set
        idx = np.random.randint(SUBSET_SIZE, wav_clean_full.shape[0] - SUBSET_SIZE + 1)
        wav_clean = rewindow_data(wav_clean_full[idx : idx + SUBSET_SIZE])
        power_clean = compute_power(wav_clean, fs=sample_freq)

        with torch.no_grad():
            out_clean = get_emb(wav_clean.to(device), torch.tensor(power_clean, dtype=torch.float32).to(device), time_model, channel_model)
            out_artifact = get_emb(wav_artifact_fixed.to(device), torch.tensor(power_artifact, dtype=torch.float32).to(device), time_model, channel_model)

        out_clean_pooled = out_clean.mean(dim=(1, 2))
        out_artifact_pooled = out_artifact.mean(dim=(1, 2))

        mu_clean, sigma_clean = compute_statistics_gpu(out_clean_pooled)
        mu_artifact, sigma_artifact = compute_statistics_gpu(out_artifact_pooled)
        fid_value = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_artifact, sigma_artifact)
        line = f"FD Brant {SUBSET_SIZE} Trials: {fid_value.item()}"
        log(md_path, line)
        total_fd += fid_value.item()

    average_fd = total_fd / 50
    log(md_path, f"Average FD Brant {SUBSET_SIZE} Trials over 50 runs: {average_fd}")
