"""
COV Scarcity – BrainBERT embedding, full HUP trials (31624).
Precomputes STFT once per dataset, batches the model forward pass.
"""
import sys
from pathlib import Path
import numpy as np
import torch
from scipy import signal, stats
from scipy.signal import resample

current_dir = Path(__file__).resolve().parent
root_dir = Path(current_dir.parents[1])
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from omegaconf import OmegaConf
import FND.artifact_cancellation.models as models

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

def get_stft_stanford(x, fs, clip_fs=-1, normalizing=None, **kwargs):
    f, t, Zxx = signal.stft(x, fs, **kwargs)
    Zxx = Zxx[:, :clip_fs, :]
    f = f[:clip_fs]
    Zxx = np.abs(Zxx)
    clip = 5
    if normalizing == "zscore":
        Zxx = Zxx[:, :, clip:-clip]
        Zxx = stats.zscore(Zxx, axis=-1)
        Zxx = np.nan_to_num(Zxx)
    return f, t, Zxx

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("GPU:", torch.cuda.is_available(), flush=True)

# ─── Model ────────────────────────────────────────────────────────────────────
sample_freq = 512
clip_fs = 40
nperseg = 1200
noverlap = 1100

def build_model(cfg):
    ckpt_path = cfg.upstream_ckpt
    init_state = torch.load(ckpt_path, map_location=device, weights_only=False)
    upstream_cfg = init_state["model_cfg"]
    upstream = models.build_model(upstream_cfg)
    return upstream

def load_model_weights(model, states, multi_gpu):
    if multi_gpu:
        model.module.load_weights(states)
    else:
        model.load_weights(states)

ckpt_path = str(root_dir / "FND/artifact_cancellation/weights/stft_large_pretrained.pth")
cfg = OmegaConf.create({"upstream_ckpt": ckpt_path})
model = build_model(cfg)
model.to(device)
init_state = torch.load(ckpt_path, map_location=device, weights_only=False)
load_model_weights(model, init_state['model'], False)
model.eval()
print("Model loaded.", flush=True)

# ─── Data loader ──────────────────────────────────────────────────────────────
def load_flat(path):
    d = np.load(path, allow_pickle=True)
    clean = d['non_seizure_data']
    artifact = d['non_seizure_artifact']
    noisy = clean + artifact
    clean = clean.reshape(-1, clean.shape[-1]).astype(np.float32)
    noisy = noisy.reshape(-1, noisy.shape[-1]).astype(np.float32)
    if clean.shape[-1] == 8000:
        clean = resample(clean, 2048, axis=-1).astype(np.float32)
        noisy = resample(noisy, 2048, axis=-1).astype(np.float32)
    return clean, noisy

@torch.no_grad()
def embed_brainbert_batched(stft_data, batch_size=256):
    """stft_data: numpy array (N, freq, time) → BrainBERT embeddings (N, E)."""
    all_out = []
    for i in range(0, stft_data.shape[0], batch_size):
        batch = stft_data[i:i+batch_size]
        inputs = torch.FloatTensor(batch).transpose(1, 2).to(device)
        mask = torch.zeros(inputs.shape[:2]).bool().to(device)
        _, out = model.forward(inputs, mask, intermediate_rep=True)
        all_out.append(out.reshape(out.shape[0], -1).cpu())
    return torch.cat(all_out, dim=0).to(device)

def compute_stft_all(wav_np):
    """Compute STFT for all trials at once."""
    f, t, Z = get_stft_stanford(wav_np, sample_freq, clip_fs=clip_fs,
                                 nperseg=nperseg, noverlap=noverlap,
                                 normalizing="zscore", return_onesided=True)
    return Z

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
    print(f"\n{label}", flush=True)
    clean, noisy = load_flat(path)
    print(f"  Data loaded: {clean.shape}", flush=True)

    # Precompute STFT for all trials (up to max N)
    max_N = min(test_Ns[-1], clean.shape[0])
    stft_clean = compute_stft_all(clean[:max_N])
    stft_noisy = compute_stft_all(noisy[:max_N])
    print(f"  STFT computed: {stft_clean.shape}", flush=True)

    for N in test_Ns:
        if N > max_N:
            break
        emb_c = embed_brainbert_batched(stft_clean[:N])
        emb_n = embed_brainbert_batched(stft_noisy[:N])
        mu_c, sig_c = compute_statistics_gpu(emb_c)
        mu_n, sig_n = compute_statistics_gpu(emb_n)
        fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_n, sig_n)
        print(f"FD BrainBERT {N} samples: {fid.item()}", flush=True)
