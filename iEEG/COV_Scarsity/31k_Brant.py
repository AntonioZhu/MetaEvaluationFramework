"""
COV Scarcity – Brant embedding, full HUP trials (31624).
"""
import sys
from pathlib import Path
import numpy as np
import torch
from collections import OrderedDict
from scipy.signal import resample

current_dir = Path(__file__).resolve().parent
root_dir = Path(current_dir.parents[1])
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from Brant.Brant_src.pretrain.pre_model import TimeEncoder, ChannelEncoder
from Brant.Brant_src.pretrain.pre_utils import compute_power
from Brant.Brant_src.utils import get_emb

# ─── FID helpers ──────────────────────────────────────────────────────────────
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

def rewindow_data(data, seg_len=1500, seq_len=15):
    """Reshapes EEG data into 4D format for Brant: (Batch, Channels, seq_len, seg_len)."""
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
    return torch.tensor(data.reshape(-1, ch_num, seq_len, seg_len), dtype=torch.float32)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("GPU:", torch.cuda.is_available())

sample_freq = 512
WINDOW_SIZE = 1500

# ─── Model ────────────────────────────────────────────────────────────────────
time_model = TimeEncoder(
    in_dim=1500, d_model=2048, dim_feedforward=3072,
    seq_len=15, n_layer=12, nhead=8, band_num=8,
    project_mode='linear', learnable_mask=False
).to(device)
channel_model = ChannelEncoder(
    out_dim=1500, d_model=2048, dim_feedforward=3072,
    n_layer=5, nhead=8
).to(device)

def clean_state_dict(raw):
    cleaned = OrderedDict()
    for k, v in raw.items():
        cleaned[k[7:] if k.startswith('module.') else k] = v
    return cleaned

raw_time = torch.load(str(root_dir / 'Brant/time_encoder.pt'), map_location=device)
raw_channel = torch.load(str(root_dir / 'Brant/channel_encoder.pt'), map_location=device)
time_model.load_state_dict(clean_state_dict(raw_time), strict=True)
channel_model.load_state_dict(clean_state_dict(raw_channel), strict=True)
time_model.eval()
channel_model.eval()

# ─── Data loader ──────────────────────────────────────────────────────────────
def load_3d(path):
    """Returns (clean, noisy) as 3D arrays (M, 1, T). Downsamples SWEC 8000→2048."""
    d = np.load(path, allow_pickle=True)
    clean = d['non_seizure_data']
    artifact = d['non_seizure_artifact']
    noisy = clean + artifact
    # Ensure 3D: (M, ch, T)
    if clean.ndim == 2:
        clean = clean[:, np.newaxis, :]
        noisy = noisy[:, np.newaxis, :]
    clean = clean.astype(np.float32)
    noisy = noisy.astype(np.float32)
    if clean.shape[-1] == 8000:
        clean = resample(clean, 2048, axis=-1).astype(np.float32)
        noisy = resample(noisy, 2048, axis=-1).astype(np.float32)
    return clean, noisy

@torch.no_grad()
def embed_brant(data_3d, batch_size=3000):
    """data_3d: (N, ch, T) → Brant pooled embeddings (N, E). Batched to avoid OOM."""
    all_out = []
    for i in range(0, data_3d.shape[0], batch_size):
        chunk = data_3d[i:i+batch_size]
        windowed = rewindow_data(chunk, WINDOW_SIZE)
        power = compute_power(windowed.numpy(), fs=sample_freq)
        out = get_emb(windowed.to(device), torch.tensor(power).to(device), time_model, channel_model)
        all_out.append(out.mean(dim=(1, 2)).cpu())
        torch.cuda.empty_cache()
    return torch.cat(all_out, dim=0).to(device)

# ─── Config ───────────────────────────────────────────────────────────────────
test_Ns = [5, 10, 15, 30, 60, 120, 250, 500, 1000, 2000, 3000,
           5000, 8000, 12000, 16000, 20000, 25000, 31000]

datasets = [
    ("HUP Bursty Gaussian (singlechannel)",
     root_dir / "Data/iEEG/HUPiEEGEpilepsyDataset/BurstyGaussian/HUP_3s_randomized_bursty_500uV_alltrials_singlechannel.npz"),
    ("HUP Frequency Masked (singlechannel)",
     root_dir / "Data/iEEG/HUPiEEGEpilepsyDataset/FrequencyMasked/HUP_3s_freq_masked_500uV_alltrials_singlechannel.npz"),
    ("HUP Stimulation 73mA (singlechannel)",
     root_dir / "Data/iEEG/HUPiEEGEpilepsyDataset/Stimulation/HUP_3s_stimulation_73mA_alltrials_singlechannel.npz"),
]

# ─── Run ──────────────────────────────────────────────────────────────────────
for label, path in datasets:
    print(f"\n{label}")
    clean, noisy = load_3d(path)
    for N in test_Ns:
        if N > clean.shape[0]:
            break
        emb_c = embed_brant(clean[:N])
        emb_n = embed_brant(noisy[:N])
        mu_c, sig_c = compute_statistics_gpu(emb_c)
        mu_n, sig_n = compute_statistics_gpu(emb_n)
        fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_n, sig_n)
        print(f"FD Brant {N} samples: {fid.item()}")
