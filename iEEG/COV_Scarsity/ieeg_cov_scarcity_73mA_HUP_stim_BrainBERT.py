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

def get_stft(x, fs, clip_fs=-1, normalizing=None, **kwargs):
    f, t, Zxx = signal.stft(x, fs, **kwargs)
    Zxx = Zxx[:, :clip_fs, :]
    f = f[:clip_fs]
    Zxx = np.abs(Zxx)
    clip = 5
    if normalizing == "zscore":
        Zxx = Zxx[:, :, clip:-clip]
        Zxx = stats.zscore(Zxx, axis=-1)
        t = t[clip:-clip]
        Zxx = np.nan_to_num(Zxx, nan=0)
    return f, t, Zxx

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

sample_freq = 512
clip_fs = 40
nperseg = 1200
noverlap = 1100

print('GPU available:', torch.cuda.is_available())
if torch.cuda.is_available():
    device = torch.device("cuda")
    print('Using GPU')
else:
    device = torch.device("cpu")
    print('Using CPU')

ckpt_path = os.path.join(root_dir, "FND/artifact_cancellation/weights/stft_large_pretrained.pth")
cfg = OmegaConf.create({"upstream_ckpt": ckpt_path})
model = build_model(cfg)
model.to(device)
init_state = torch.load(ckpt_path, map_location=device, weights_only=False)
load_model_weights(model, init_state['model'], False)
model.eval()

data_path = os.path.join(root_dir, "Data/iEEG/HUPiEEGEpilepsyDataset/Stimulation/HUP_3s_stimulation_73mA_536trials.npz")
data = np.load(data_path, allow_pickle=True)

n_trials = data['non_seizure_data'].shape[0]
test_Ns = list(range(5, 101, 5))

for N in test_Ns:
    n = min(N, n_trials)
    clean_nd = data['non_seizure_data'][:n, :, :]       # (n, 88, 2048)
    artifact_nd = data['non_seizure_artifact'][:n, :, :]

    wav_clean = clean_nd.reshape(-1, clean_nd.shape[-1])
    wav_artifact = (clean_nd + artifact_nd).reshape(-1, clean_nd.shape[-1])

    f_clean, t_clean, linear_clean = get_stft(wav_clean, sample_freq, clip_fs=clip_fs,
                                               nperseg=nperseg, noverlap=noverlap,
                                               normalizing="zscore", return_onesided=True)
    inputs_clean = torch.FloatTensor(linear_clean).transpose(1, 2).to(device)
    mask_clean = torch.zeros(inputs_clean.shape[:2]).bool().to(device)
    with torch.no_grad():
        _, out_clean = model.forward(inputs_clean, mask_clean, intermediate_rep=True)
    out_clean_flat = out_clean.reshape(out_clean.shape[0], -1)

    f_art, t_art, linear_art = get_stft(wav_artifact, sample_freq, clip_fs=clip_fs,
                                         nperseg=nperseg, noverlap=noverlap,
                                         normalizing="zscore", return_onesided=True)
    inputs_art = torch.FloatTensor(linear_art).transpose(1, 2).to(device)
    mask_art = torch.zeros(inputs_art.shape[:2]).bool().to(device)
    with torch.no_grad():
        _, out_art = model.forward(inputs_art, mask_art, intermediate_rep=True)
    out_art_flat = out_art.reshape(out_art.shape[0], -1)

    mu_clean, sigma_clean = compute_statistics_gpu(out_clean_flat)
    mu_art, sigma_art = compute_statistics_gpu(out_art_flat)
    fid_value = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_art, sigma_art)
    print(f"FD BrainBERT HUP Stimulation {N} trials: {fid_value.item()}")
