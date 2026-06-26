"""
SWEC Stimulation — Brant + EEGWaveNet FD only.
Avoids the broken sklearn import in Brant_src/utils.py by inlining get_emb.
"""

import sys
from pathlib import Path
from collections import OrderedDict

current_dir = Path(__file__).resolve().parent
root_dir    = Path(current_dir.parents[1])
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import numpy as np
from scipy.signal import butter, filtfilt
import torch

sample_freq = 512
test_cases  = [40, 44, 48, 52, 56, 61, 67, 73]
STIM_DIR    = root_dir / "Data" / "iEEG" / "SWECETHZ" / "Stimulation"

print('GPU available:', torch.cuda.is_available())
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(f'Using: {device}')

# ─── helpers ───────────────────────────────────────────────────────────────

def compute_statistics_gpu(features):
    mu    = torch.mean(features, dim=0)
    diff  = features - mu
    sigma = torch.mm(diff.t(), diff) / (features.shape[0] - 1)
    return mu, sigma


def calculate_fid_gpu_exact(mu1, sigma1, mu2, sigma2, eps=1e-6):
    if mu1.dtype != torch.float64:
        mu1 = mu1.double(); sigma1 = sigma1.double()
        mu2 = mu2.double(); sigma2 = sigma2.double()
    sigma1 += torch.eye(sigma1.shape[0], device=sigma1.device, dtype=torch.float64) * eps
    sigma2 += torch.eye(sigma2.shape[0], device=sigma2.device, dtype=torch.float64) * eps
    diff = mu1 - mu2
    lambdas = torch.linalg.eigvals(sigma1 @ sigma2)
    tr_covmean = torch.sum(lambdas.sqrt().real)
    return (diff @ diff) + torch.trace(sigma1) + torch.trace(sigma2) - 2 * tr_covmean


def load_stimulation(test_ma):
    path  = STIM_DIR / f"SEWCETHZ_4s_stimulation_{int(test_ma)}mA_10trials.npz"
    data  = np.load(path, allow_pickle=True)
    clean = data['non_seizure_data'].astype(np.float32)
    noisy = (clean + data['non_seizure_artifact'].astype(np.float32))
    return clean, noisy   # (10, 88, 2048) each


def rewindow_data(data: np.ndarray, seg_len=1500, seq_len=15) -> torch.Tensor:
    if data.ndim == 2:
        data = data[np.newaxis]
    batch_size, ch_num, time_len = data.shape
    required_len = seq_len * seg_len
    n_seqs = time_len // required_len
    if n_seqs == 0:
        data   = np.pad(data, ((0,0),(0,0),(0, required_len - time_len)), mode='constant')
        n_seqs = 1
    data = data[:, :, :n_seqs * required_len]
    data = data.reshape(batch_size, ch_num, n_seqs, seq_len, seg_len)
    data = np.swapaxes(data, 1, 2)
    return torch.tensor(data.reshape(-1, ch_num, seq_len, seg_len), dtype=torch.float32)


def get_emb_inline(x, power, encoder_t, encoder_ch):
    """Inlined from Brant_src/utils.py — avoids broken sklearn dependency."""
    bat_size, ch_num, seq_len, seg_len = x.shape
    time_z = encoder_t(mask=None, data=x, power=power, need_mask=False)
    _, _, d_model = time_z.shape
    time_z = time_z.reshape(bat_size, ch_num, seq_len, d_model)
    time_z = torch.transpose(time_z, 1, 2)
    time_z = time_z.reshape(bat_size * seq_len, ch_num, d_model)
    emb, _ = encoder_ch(time_z)
    emb    = emb.reshape(bat_size, seq_len, ch_num, d_model)
    emb    = torch.transpose(emb, 1, 2)
    return emb


# ─── Brant ─────────────────────────────────────────────────────────────────

print("\n=== Brant FD ===")
from Brant.Brant_src.pretrain.pre_model import TimeEncoder, ChannelEncoder
from Brant.Brant_src.pretrain.pre_utils import compute_power

time_model = TimeEncoder(
    in_dim=1500, d_model=2048, dim_feedforward=3072,
    seq_len=15, n_layer=12, nhead=8,
    band_num=8, project_mode='linear', learnable_mask=False,
).to(device)
channel_model = ChannelEncoder(
    out_dim=1500, d_model=2048, dim_feedforward=3072, n_layer=5, nhead=8,
).to(device)

def _clean_state(path):
    raw = torch.load(str(path), map_location=device)
    return OrderedDict({(k[7:] if k.startswith('module.') else k): v for k, v in raw.items()})

time_model.load_state_dict(_clean_state(root_dir / "Brant" / "time_encoder.pt"),   strict=True)
channel_model.load_state_dict(_clean_state(root_dir / "Brant" / "channel_encoder.pt"), strict=True)
time_model.eval(); channel_model.eval()

brant_results = {}
for test in test_cases:
    clean_3d, noisy_3d = load_stimulation(test)
    wav_c = rewindow_data(clean_3d).to(device)   # (10, 88, 15, 1500) — zero-padded
    wav_a = rewindow_data(noisy_3d).to(device)

    pow_c = torch.tensor(compute_power(wav_c.cpu().numpy(), fs=sample_freq)).to(device)
    pow_a = torch.tensor(compute_power(wav_a.cpu().numpy(), fs=sample_freq)).to(device)

    with torch.no_grad():
        emb_c = get_emb_inline(wav_c, pow_c, time_model, channel_model)
        emb_a = get_emb_inline(wav_a, pow_a, time_model, channel_model)

    emb_c_p = emb_c.mean(dim=(1, 2))
    emb_a_p = emb_a.mean(dim=(1, 2))

    mu_c, sig_c = compute_statistics_gpu(emb_c_p)
    mu_a, sig_a = compute_statistics_gpu(emb_a_p)
    fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a).item()
    brant_results[test] = fid
    print(f"FD Brant Stimulation {test}mA: {fid}")

del time_model, channel_model

# ─── EEGWaveNet ────────────────────────────────────────────────────────────

print("\n=== EEGWaveNet FD ===")
from FND.artifact_cancellation.models.EEGwavnet import EEGwavenet

class EEGWaveNetEmbedder(EEGwavenet):
    def forward(self, x, training=True):
        x   = x.squeeze()
        tx  = self.temp_conv1(x)
        w1_ = self.temp_conv2(tx)
        w2_ = self.temp_conv3(w1_)
        w3_ = self.temp_conv4(w2_)
        w4_ = self.temp_conv5(w3_)
        w5_ = self.temp_conv6(w4_)
        w1  = self.chpool1(w1_).mean(dim=-1)
        w2  = self.chpool2(w2_).mean(dim=-1)
        w3  = self.chpool3(w3_).mean(dim=-1)
        w4  = self.chpool4(w4_).mean(dim=-1)
        w5  = self.chpool5(w5_).mean(dim=-1)
        return torch.cat([w1, w2, w3, w4, w5], dim=1)  # (batch, 160)

model_wn = EEGWaveNetEmbedder(n_chans=88, n_classes=1).to(device)
sd = torch.load(str(root_dir / "iEEG" / "checkpoint" / "pat_1_EEGWavNet_checkpoint.pt"),
                map_location=device)
if "model_state_dict" in sd:
    sd = sd["model_state_dict"]
missing, unexpected = model_wn.load_state_dict(sd, strict=False)
print(f"  Missing: {missing}\n  Unexpected: {unexpected}")
model_wn.eval()

wavenet_results = {}
for test in test_cases:
    clean_3d, noisy_3d = load_stimulation(test)
    with torch.no_grad():
        emb_c = model_wn(torch.tensor(clean_3d).to(device))
        emb_a = model_wn(torch.tensor(noisy_3d).to(device))
    mu_c, sig_c = compute_statistics_gpu(emb_c.float())
    mu_a, sig_a = compute_statistics_gpu(emb_a.float())
    fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_a, sig_a).item()
    wavenet_results[test] = fid
    print(f"FD EEGWaveNet Stimulation {test}mA: {fid}")

# ─── print summary ─────────────────────────────────────────────────────────

print("\n=== Summary ===")
print("Brant:", brant_results)
print("EEGWaveNet:", wavenet_results)
