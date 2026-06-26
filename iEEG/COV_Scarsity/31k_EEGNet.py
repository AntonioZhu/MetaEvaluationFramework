"""
COV Scarcity – EEGNet embedding, full HUP trials (31624).
FC layer is commented out in EEGNetModel.forward → variable-length inputs OK.
"""
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.signal import resample

current_dir = Path(__file__).resolve().parent
root_dir = Path(current_dir.parents[1])
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from FND.artifact_cancellation.models.EEGNet import EEGNetModel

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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("GPU:", torch.cuda.is_available())

# ─── Model ────────────────────────────────────────────────────────────────────
model = EEGNetModel(chans=1, classes=1, time_points=512).to(device)
ckpt_path = ('/net/inltitan1.epfl.ch/scratch2/yuhxie/BrainBERT/BrainBERT/'
             'checkpoints/save_models_True_data/rate_0/EEGNet/T_1/'
             'pat_01_EEGNet_checkpoint_singlechannel2.pt')
model.load_state_dict(torch.load(ckpt_path, map_location=device))
model.eval()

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
def embed_eegnet(wav_np):
    """wav_np: (N, T) → EEGNet embeddings (N, E)."""
    t = torch.tensor(wav_np, device=device).unsqueeze(1).unsqueeze(1)
    out = model(t)
    if out.dim() == 1:
        out = out.unsqueeze(0)
    return out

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
    clean, noisy = load_flat(path)
    for N in test_Ns:
        if N > clean.shape[0]:
            break
        emb_c = embed_eegnet(clean[:N])
        emb_n = embed_eegnet(noisy[:N])
        mu_c, sig_c = compute_statistics_gpu(emb_c)
        mu_n, sig_n = compute_statistics_gpu(emb_n)
        fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_n, sig_n)
        print(f"FD EEGNet {N} samples: {fid.item()}")
