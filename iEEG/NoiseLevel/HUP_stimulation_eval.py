"""
HUP Stimulation Noise Level Evaluation
Runs all models (Raw, Hand, EEGNet, BrainBERT, Brant) on HUP iEEG Stimulation data.
FD is computed between:
  - clean:    non_seizure_data
  - artifact: non_seizure_data + non_seizure_artifact
Data shape: (536 trials, 59 channels, 1500 time-points @ 500 Hz)

Two settings:
  - Non-scarce: all 536 trials  → (536*59, 1500) = (31624, 1500) flat
  - Scarce:     10 trials        → (10*59, 1500)  = (590, 1500)  flat
"""

import sys
from pathlib import Path
from collections import OrderedDict

current_dir = Path(__file__).resolve().parent
root_dir = Path(current_dir.parents[1])   # MetaEvaluationFramework/
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import numpy as np
from scipy import signal, stats
from scipy.signal import butter, filtfilt
import scipy
import torch

# ═══════════════════════════════════════════
# COMMON HELPERS
# ═══════════════════════════════════════════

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


def hjorth_features_ndarray(data: np.ndarray) -> np.ndarray:
    def compute_hjorth(X):
        activity = np.var(X)
        D = np.diff(X, prepend=X[0])
        M2 = np.sum(D ** 2) / len(X)
        TP = np.sum(X ** 2)
        D2 = np.diff(D)
        M4 = np.sum(D2 ** 2) / len(X)
        mobility = np.sqrt(M2 / (TP + 1e-8))
        complexity = np.sqrt((M4 * TP) / (M2 ** 2 + 1e-8))
        return activity, mobility, complexity
    return np.array([compute_hjorth(sample) for sample in data])


def compute_features(x, fs=500, gamma_band=(70, 150)):
    x_np = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
    line_length = np.nan_to_num(np.sum(np.abs(np.diff(x_np, axis=-1)), axis=-1))
    skewness    = np.nan_to_num(scipy.stats.skew(x_np, axis=-1))
    kurtosis    = np.nan_to_num(scipy.stats.kurtosis(x_np, axis=-1))
    def bandpower(sig, fs, band):
        b, a = butter(N=4, Wn=[band[0]/(fs/2), band[1]/(fs/2)], btype='band')
        return np.mean(filtfilt(b, a, sig) ** 2, axis=-1)
    hfo_power = np.nan_to_num(bandpower(x_np, fs, gamma_band))
    return torch.tensor(np.stack([line_length, skewness, kurtosis, hfo_power], axis=1), dtype=torch.float32)


def get_stft_stimulation(x, fs=500, clip_fs=40, nperseg=512, noverlap=448, clip=3):
    """
    STFT for 1500-sample signals at 500 Hz.
    nperseg=512, noverlap=448 → step=64 → 16 frames → 10 usable after [3:-3].
    clip_fs=40  → 0-40 Hz frequency bins.
    """
    f, t, Zxx = signal.stft(x, fs, nperseg=nperseg, noverlap=noverlap, return_onesided=True)
    Zxx = np.abs(Zxx[:, :clip_fs, :])
    Zxx = Zxx[:, :, clip:-clip]
    Zxx = stats.zscore(Zxx, axis=-1)
    Zxx = np.nan_to_num(Zxx, nan=0)
    return f[:clip_fs], t, Zxx


def rewindow_data(data: np.ndarray, seg_len=1500, seq_len=15) -> torch.Tensor:
    """
    Reshape (batch, ch, time) → (batch', ch, seq_len, seg_len).
    Zero-pads if time < seq_len * seg_len.
    """
    if data.ndim == 2:
        data = data[np.newaxis]
    batch_size, ch_num, time_len = data.shape
    required_len = seq_len * seg_len
    n_seqs = time_len // required_len
    if n_seqs == 0:
        data = np.pad(data, ((0,0),(0,0),(0, required_len - time_len)), mode='constant')
        n_seqs = 1
    data = data[:, :, :n_seqs * required_len]
    data = data.reshape(batch_size, ch_num, n_seqs, seq_len, seg_len)
    data = np.swapaxes(data, 1, 2)
    return torch.tensor(data.reshape(-1, ch_num, seq_len, seg_len), dtype=torch.float32)


# ═══════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════

sample_freq = 500
test_cases  = [40, 44, 48, 52, 56, 61, 67, 73]
STIM_DIR    = root_dir / "Data" / "iEEG" / "HUPiEEGEpilepsyDataset" / "Stimulation"


def load_stimulation(test_ma):
    """
    Returns:
        wav_clean    : (31624, 1500)  – non_seizure_data flat  (536*59)
        wav_artifact : (31624, 1500)  – (non_seizure_data + non_seizure_artifact) flat
        clean_3d     : (536, 59, 1500)
        artifact_3d  : (536, 59, 1500)
    """
    path = STIM_DIR / f"HUP_3s_stimulation_{int(test_ma)}mA_536trials.npz"
    data = np.load(path, allow_pickle=True)
    clean    = data['non_seizure_data'].astype(np.float32)      # (536, 59, 1500)
    artifact = data['non_seizure_artifact'].astype(np.float32)  # (536, 59, 1500)
    noisy    = clean + artifact
    return (
        clean.reshape(-1, clean.shape[-1]),   # (31624, 1500)
        noisy.reshape(-1, clean.shape[-1]),   # (31624, 1500)
        clean,                                # (536, 59, 1500)
        noisy,                                # (536, 59, 1500)
    )


def load_stimulation_scarce(test_ma, selected_indices):
    """
    Returns subset of trials (selected_indices out of 536).
    wav shapes: (10*59, 1500) = (590, 1500)
    """
    path = STIM_DIR / f"HUP_3s_stimulation_{int(test_ma)}mA_536trials.npz"
    data = np.load(path, allow_pickle=True)
    clean    = data['non_seizure_data'].astype(np.float32)[selected_indices]    # (10, 59, 1500)
    artifact = data['non_seizure_artifact'].astype(np.float32)[selected_indices]
    noisy    = clean + artifact
    return (
        clean.reshape(-1, clean.shape[-1]),   # (590, 1500)
        noisy.reshape(-1, clean.shape[-1]),   # (590, 1500)
        clean,                                # (10, 59, 1500)
        noisy,                                # (10, 59, 1500)
    )


# ═══════════════════════════════════════════
# DEVICE
# ═══════════════════════════════════════════

print('GPU available:', torch.cuda.is_available())
device = torch.device("cuda:1") if torch.cuda.is_available() else torch.device("cpu")
print(f'Using: {device}')

# Fix scarce indices upfront (same for all models)
import random
random.seed(42)
np.random.seed(42)
selected_indices = sorted(random.sample(range(536), 10))
print(f"\nScarce selected_indices (seed=42): {selected_indices}")

results_nonscarce = {}
results_scarce    = {}

# ═══════════════════════════════════════════
# 1. RAW FD
# ═══════════════════════════════════════════
print("\n=== Raw FD (Non-Scarce) ===")
for test in test_cases:
    wav_c, wav_a, _, _ = load_stimulation(test)
    mu_c, sig_c = compute_statistics_gpu(torch.tensor(wav_c).to(device))
    mu_a, sig_a = compute_statistics_gpu(torch.tensor(wav_a).to(device))
    fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a).item()
    results_nonscarce[f"FD Raw Stimulation {test}mA"] = fid
    print(f"FD Raw Stimulation {test}mA: {fid}")

print("\n=== Raw FD (Scarce) ===")
for test in test_cases:
    wav_c, wav_a, _, _ = load_stimulation_scarce(test, selected_indices)
    mu_c, sig_c = compute_statistics_gpu(torch.tensor(wav_c).to(device))
    mu_a, sig_a = compute_statistics_gpu(torch.tensor(wav_a).to(device))
    fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a).item()
    results_scarce[f"FD Raw Stimulation {test}mA"] = fid
    print(f"FD Raw Stimulation {test}mA: {fid}")

# ═══════════════════════════════════════════
# 2. HAND-CRAFTED FD
# ═══════════════════════════════════════════
print("\n=== Hand-Crafted FD (Non-Scarce) ===")
for test in test_cases:
    wav_c, wav_a, _, _ = load_stimulation(test)

    _, _, Zxx_c = get_stft_stimulation(wav_c, fs=sample_freq)
    feat_c = np.concatenate([
        Zxx_c.reshape(Zxx_c.shape[0], -1),
        hjorth_features_ndarray(wav_c),
        compute_features(wav_c, fs=sample_freq).numpy(),
    ], axis=1)

    _, _, Zxx_a = get_stft_stimulation(wav_a, fs=sample_freq)
    feat_a = np.concatenate([
        Zxx_a.reshape(Zxx_a.shape[0], -1),
        hjorth_features_ndarray(wav_a),
        compute_features(wav_a, fs=sample_freq).numpy(),
    ], axis=1)

    mu_c, sig_c = compute_statistics_gpu(torch.tensor(feat_c, dtype=torch.float32).to(device))
    mu_a, sig_a = compute_statistics_gpu(torch.tensor(feat_a, dtype=torch.float32).to(device))
    fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a).item()
    results_nonscarce[f"FD Hand Stimulation {test}mA"] = fid
    print(f"FD Hand Stimulation {test}mA: {fid}")

print("\n=== Hand-Crafted FD (Scarce) ===")
for test in test_cases:
    wav_c, wav_a, _, _ = load_stimulation_scarce(test, selected_indices)

    _, _, Zxx_c = get_stft_stimulation(wav_c, fs=sample_freq)
    feat_c = np.concatenate([
        Zxx_c.reshape(Zxx_c.shape[0], -1),
        hjorth_features_ndarray(wav_c),
        compute_features(wav_c, fs=sample_freq).numpy(),
    ], axis=1)

    _, _, Zxx_a = get_stft_stimulation(wav_a, fs=sample_freq)
    feat_a = np.concatenate([
        Zxx_a.reshape(Zxx_a.shape[0], -1),
        hjorth_features_ndarray(wav_a),
        compute_features(wav_a, fs=sample_freq).numpy(),
    ], axis=1)

    mu_c, sig_c = compute_statistics_gpu(torch.tensor(feat_c, dtype=torch.float32).to(device))
    mu_a, sig_a = compute_statistics_gpu(torch.tensor(feat_a, dtype=torch.float32).to(device))
    fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a).item()
    results_scarce[f"FD Hand Stimulation {test}mA"] = fid
    print(f"FD Hand Stimulation {test}mA: {fid}")

# ═══════════════════════════════════════════
# 3. EEGNet FD
# ═══════════════════════════════════════════
print("\n=== EEGNet FD ===")
from FND.artifact_cancellation.models.EEGNet import EEGNetModel

model_eegnet = EEGNetModel(chans=1, classes=1, time_points=512).to(device)
ckpt_eegnet  = (
    "/net/inltitan1.epfl.ch/scratch2/yuhxie/BrainBERT/BrainBERT/"
    "checkpoints/save_models_True_data/rate_0/EEGNet/T_1/"
    "pat_01_EEGNet_checkpoint_singlechannel2.pt"
)
model_eegnet.load_state_dict(torch.load(ckpt_eegnet, map_location=device))
model_eegnet.eval()

print("EEGNet (Non-Scarce)")
for test in test_cases:
    wav_c, wav_a, _, _ = load_stimulation(test)
    # 1500 samples → 2 × 512-sample windows (rest discarded to match training)
    # Actually: use full 1500-sample waveform fed directly as (N,1,1,1500)
    # per task spec: unsqueeze(1).unsqueeze(1) → (N, 1, 1, 1500); output (N, 176)
    with torch.no_grad():
        emb_c = model_eegnet(torch.tensor(wav_c, dtype=torch.float32).to(device).unsqueeze(1).unsqueeze(1))
        emb_a = model_eegnet(torch.tensor(wav_a, dtype=torch.float32).to(device).unsqueeze(1).unsqueeze(1))
    emb_c = emb_c.view(emb_c.shape[0], -1).float()
    emb_a = emb_a.view(emb_a.shape[0], -1).float()
    mu_c, sig_c = compute_statistics_gpu(emb_c)
    mu_a, sig_a = compute_statistics_gpu(emb_a)
    fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a).item()
    results_nonscarce[f"FD EEGNet Stimulation {test}mA"] = fid
    print(f"FD EEGNet Stimulation {test}mA: {fid}")

print("EEGNet (Scarce)")
for test in test_cases:
    wav_c, wav_a, _, _ = load_stimulation_scarce(test, selected_indices)
    with torch.no_grad():
        emb_c = model_eegnet(torch.tensor(wav_c, dtype=torch.float32).to(device).unsqueeze(1).unsqueeze(1))
        emb_a = model_eegnet(torch.tensor(wav_a, dtype=torch.float32).to(device).unsqueeze(1).unsqueeze(1))
    emb_c = emb_c.view(emb_c.shape[0], -1).float()
    emb_a = emb_a.view(emb_a.shape[0], -1).float()
    mu_c, sig_c = compute_statistics_gpu(emb_c)
    mu_a, sig_a = compute_statistics_gpu(emb_a)
    fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a).item()
    results_scarce[f"FD EEGNet Stimulation {test}mA"] = fid
    print(f"FD EEGNet Stimulation {test}mA: {fid}")

del model_eegnet

# ═══════════════════════════════════════════
# 4. BrainBERT FD
# ═══════════════════════════════════════════
print("\n=== BrainBERT FD ===")
import FND.artifact_cancellation.models as brainbert_models
from omegaconf import OmegaConf

ckpt_bb = str(root_dir / "FND" / "artifact_cancellation" / "weights" / "stft_large_pretrained.pth")
init_state_bb = torch.load(ckpt_bb, map_location=device, weights_only=False)
model_bb = brainbert_models.build_model(init_state_bb["model_cfg"])
model_bb.to(device)
model_bb.load_weights(init_state_bb['model'])
model_bb.eval()

print("BrainBERT (Non-Scarce)")
for test in test_cases:
    wav_c, wav_a, _, _ = load_stimulation(test)

    _, _, Zxx_c = get_stft_stimulation(wav_c, fs=sample_freq)
    inp_c  = torch.FloatTensor(Zxx_c).transpose(1, 2).to(device)   # (N, T, F)
    mask_c = torch.zeros(inp_c.shape[:2], dtype=torch.bool).to(device)
    with torch.no_grad():
        _, out_c = model_bb.forward(inp_c, mask_c, intermediate_rep=True)
    emb_c = out_c.mean(dim=1)

    _, _, Zxx_a = get_stft_stimulation(wav_a, fs=sample_freq)
    inp_a  = torch.FloatTensor(Zxx_a).transpose(1, 2).to(device)
    mask_a = torch.zeros(inp_a.shape[:2], dtype=torch.bool).to(device)
    with torch.no_grad():
        _, out_a = model_bb.forward(inp_a, mask_a, intermediate_rep=True)
    emb_a = out_a.mean(dim=1)

    mu_c, sig_c = compute_statistics_gpu(emb_c)
    mu_a, sig_a = compute_statistics_gpu(emb_a)
    fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a).item()
    results_nonscarce[f"FD BrainBERT Stimulation {test}mA"] = fid
    print(f"FD BrainBERT Stimulation {test}mA: {fid}")

print("BrainBERT (Scarce)")
for test in test_cases:
    wav_c, wav_a, _, _ = load_stimulation_scarce(test, selected_indices)

    _, _, Zxx_c = get_stft_stimulation(wav_c, fs=sample_freq)
    inp_c  = torch.FloatTensor(Zxx_c).transpose(1, 2).to(device)
    mask_c = torch.zeros(inp_c.shape[:2], dtype=torch.bool).to(device)
    with torch.no_grad():
        _, out_c = model_bb.forward(inp_c, mask_c, intermediate_rep=True)
    emb_c = out_c.mean(dim=1)

    _, _, Zxx_a = get_stft_stimulation(wav_a, fs=sample_freq)
    inp_a  = torch.FloatTensor(Zxx_a).transpose(1, 2).to(device)
    mask_a = torch.zeros(inp_a.shape[:2], dtype=torch.bool).to(device)
    with torch.no_grad():
        _, out_a = model_bb.forward(inp_a, mask_a, intermediate_rep=True)
    emb_a = out_a.mean(dim=1)

    mu_c, sig_c = compute_statistics_gpu(emb_c)
    mu_a, sig_a = compute_statistics_gpu(emb_a)
    fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a).item()
    results_scarce[f"FD BrainBERT Stimulation {test}mA"] = fid
    print(f"FD BrainBERT Stimulation {test}mA: {fid}")

del model_bb

# ═══════════════════════════════════════════
# 5. Brant FD
# ═══════════════════════════════════════════
print("\n=== Brant FD ===")
from Brant.Brant_src.pretrain.pre_model import TimeEncoder, ChannelEncoder
from Brant.Brant_src.pretrain.pre_utils import compute_power

# get_emb defined inline to avoid broken sklearn import in Brant_src/utils.py
def get_emb_inline(x, power, encoder_t, encoder_ch):
    bat_size, ch_num, seq_len, seg_len = x.shape
    time_z = encoder_t(mask=None, data=x, power=power, need_mask=False)
    _, _, d_model = time_z.shape
    time_z = time_z.reshape(bat_size, ch_num, seq_len, d_model)
    time_z = torch.transpose(time_z, 1, 2)
    time_z = time_z.reshape(bat_size * seq_len, ch_num, d_model)
    emb, _ = encoder_ch(time_z)
    emb = emb.reshape(bat_size, seq_len, ch_num, d_model)
    emb = torch.transpose(emb, 1, 2)
    return emb

time_model = TimeEncoder(
    in_dim=1500, d_model=2048, dim_feedforward=3072,
    seq_len=15, n_layer=12, nhead=8,
    band_num=8, project_mode='linear', learnable_mask=False,
).to(device)
channel_model = ChannelEncoder(
    out_dim=1500, d_model=2048, dim_feedforward=3072,
    n_layer=5, nhead=8,
).to(device)

def _load_clean_state(path, device):
    raw = torch.load(path, map_location=device)
    return OrderedDict({(k[7:] if k.startswith('module.') else k): v for k, v in raw.items()})

time_model.load_state_dict(
    _load_clean_state(str(root_dir / "Brant" / "time_encoder.pt"), device), strict=True)
channel_model.load_state_dict(
    _load_clean_state(str(root_dir / "Brant" / "channel_encoder.pt"), device), strict=True)
time_model.eval(); channel_model.eval()

def brant_embed_batched(data_3d, time_model, channel_model, batch_size=32):
    """
    Process (N, 59, 1500) in trial-batches to avoid GPU OOM.
    Returns pooled embeddings of shape (N, d_model).
    """
    N = data_3d.shape[0]
    all_embs = []
    for start in range(0, N, batch_size):
        batch = data_3d[start:start + batch_size]   # (b, 59, 1500)
        wav_b = rewindow_data(batch, seg_len=1500, seq_len=15).to(device)  # (b, 59, 15, 1500)
        pow_b = torch.tensor(compute_power(wav_b.cpu().numpy(), fs=sample_freq)).to(device)
        with torch.no_grad():
            emb = get_emb_inline(wav_b, pow_b, time_model, channel_model)  # (b, 59, 15, d)
        emb_pooled = emb.mean(dim=(1, 2)).cpu()   # (b, d)
        all_embs.append(emb_pooled)
    return torch.cat(all_embs, dim=0)  # (N, d)

print("Brant (Non-Scarce)")
for test in test_cases:
    _, _, clean_3d, noisy_3d = load_stimulation(test)
    # rewindow: 1500 samples < 22500 (15 × 1500), so pads to 22500.
    # Process in batches of 32 trials to avoid GPU OOM.
    emb_c_pooled = brant_embed_batched(clean_3d, time_model, channel_model).to(device)
    emb_a_pooled = brant_embed_batched(noisy_3d, time_model, channel_model).to(device)

    mu_c, sig_c = compute_statistics_gpu(emb_c_pooled)
    mu_a, sig_a = compute_statistics_gpu(emb_a_pooled)
    fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a).item()
    results_nonscarce[f"FD Brant Stimulation {test}mA"] = fid
    print(f"FD Brant Stimulation {test}mA: {fid}")

print("Brant (Scarce)")
for test in test_cases:
    _, _, clean_3d, noisy_3d = load_stimulation_scarce(test, selected_indices)
    # Only 10 trials → fits in GPU directly
    wav_c_b = rewindow_data(clean_3d, seg_len=1500, seq_len=15).to(device)   # (10, 59, 15, 1500)
    wav_a_b = rewindow_data(noisy_3d, seg_len=1500, seq_len=15).to(device)

    power_c = torch.tensor(compute_power(wav_c_b.cpu().numpy(), fs=sample_freq)).to(device)
    power_a = torch.tensor(compute_power(wav_a_b.cpu().numpy(), fs=sample_freq)).to(device)

    with torch.no_grad():
        emb_c = get_emb_inline(wav_c_b, power_c, time_model, channel_model)  # (10, 59, 15, d)
        emb_a = get_emb_inline(wav_a_b, power_a, time_model, channel_model)

    emb_c_pooled = emb_c.mean(dim=(1, 2))   # (10, d)
    emb_a_pooled = emb_a.mean(dim=(1, 2))

    mu_c, sig_c = compute_statistics_gpu(emb_c_pooled)
    mu_a, sig_a = compute_statistics_gpu(emb_a_pooled)
    fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a).item()
    results_scarce[f"FD Brant Stimulation {test}mA"] = fid
    print(f"FD Brant Stimulation {test}mA: {fid}")

del time_model, channel_model

# ═══════════════════════════════════════════
# PRINT SUMMARY
# ═══════════════════════════════════════════
print("\n\n========= SUMMARY =========")
print(f"Scarce selected_indices: {selected_indices}")
print("\nNon-Scarce: 536 Trials")
models_list = ["Raw", "Hand", "EEGNet", "BrainBERT", "Brant"]
for model in models_list:
    for test in test_cases:
        key = f"FD {model} Stimulation {test}mA"
        val = results_nonscarce.get(key, "N/A")
        print(f"FD {model} Stimulation {test}mA: {val}")
    print()

print("Scarce: 10 Trials")
for model in models_list:
    for test in test_cases:
        key = f"FD {model} Stimulation {test}mA"
        val = results_scarce.get(key, "N/A")
        print(f"FD {model} Stimulation {test}mA: {val}")
    print()

# ═══════════════════════════════════════════
# WRITE MARKDOWN
# ═══════════════════════════════════════════
md_path = current_dir / "HUP_stimulation.md"

lines = [
    "# HUP iEEG Stimulation — Noise Level Results",
    "",
    "**Dataset:** `Data/iEEG/HUPiEEGEpilepsyDataset/Stimulation/HUP_3s_stimulation_{X}mA_536trials.npz`  ",
    "**Shape:** (536 trials, 59 channels, 1500 samples @ 500 Hz)  ",
    "**FD computed between:** `non_seizure_data` (clean) vs `non_seizure_data + non_seizure_artifact` (artifact)",
    "",
    "## Notes",
    "- EEGNet: full 1500-sample window fed as (N, 1, 1, 1500); output (N, 176) since 1500//128=11, 11×16=176",
    "- BrainBERT / Hand: STFT with nperseg=512, noverlap=448, clip_fs=40, boundary_clip=3 → 10 usable frames",
    "- Brant: 1500-sample signals zero-padded to 22 500 (15 × 1500) before rewindowing",
    f"- Scarce: 10 trials randomly selected with seed=42, indices = {selected_indices}",
    "",
    "## Non-Scarce: 536 Trials",
    "",
]

for model in models_list:
    lines.append(f"### {model}")
    for test in test_cases:
        key = f"FD {model} Stimulation {test}mA"
        val = results_nonscarce.get(key, "N/A")
        lines.append(f"FD {model} Stimulation {test}mA: {val}")
    lines.append("")

lines += [
    "## Scarce: 10 Trials",
    "",
]

for model in models_list:
    lines.append(f"### {model}")
    for test in test_cases:
        key = f"FD {model} Stimulation {test}mA"
        val = results_scarce.get(key, "N/A")
        lines.append(f"FD {model} Stimulation {test}mA: {val}")
    lines.append("")

md_path.write_text("\n".join(lines))
print(f"\nResults written to {md_path}")
