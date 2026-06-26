import os
from pathlib import Path
import sys

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parents[2]  # .../MetaEvaluationFramework
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


from omegaconf import OmegaConf
import numpy as np
import torch
from SimMTM.models.EEGNet import EEGNetModel

from scipy.signal import stft
from scipy import stats

# sample_freq = 250
# clip_fs = 40
# nperseg = 200
# noverlap = 190
def get_stft_stanford(x, fs=250, clip_fs=40, normalizing=None, **kwargs):
    f, t, Zxx = stft(x, fs, **kwargs)
    Zxx = Zxx[:, :clip_fs, :]
    f = f[:clip_fs]
    Zxx = np.abs(Zxx)
    clip = 5  # To handle boundary effects
    if normalizing == "zscore":
        Zxx = Zxx[:, :, clip:-clip]
        Zxx = stats.zscore(Zxx, axis=-1)
        t = t[clip:-clip]
        Zxx = np.nan_to_num(Zxx, nan=0)
    if np.isnan(Zxx).any():
        import pdb
        pdb.set_trace()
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

# Set the parameters
sample_freq = 250
SCALE = 1000

## Load the model ########################################################
print('GPU available:', torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    device = torch.device("cuda")
    print('Using GPU', flush=True)
else:
    device = torch.device("cpu")
    print('Using CPU', flush=True)



# Use EEGNet model as feature extractor, dropping the final fc layer
model = EEGNetModel(chans=1, classes=1, time_points=512).to(device)

ckpt_path = '/net/inltitan1.epfl.ch/scratch2/yuhxie/BrainBERT/BrainBERT/checkpoints/save_models_True_data/rate_0/EEGNet/T_1/EEGNet_checkpoint_bcimulti.pt'

state_dict = torch.load(ckpt_path, map_location=device)

# If the checkpoint is wrapped: e.g. {'model_state_dict': ...}
if "model_state_dict" in state_dict:
    state_dict = state_dict["model_state_dict"]

# Drop the final fc parameters
state_dict.pop("fc.weight", None)
state_dict.pop("fc.bias", None)

missing, unexpected = model.load_state_dict(state_dict, strict=False)
print("Missing keys:", missing, flush=True)
print("Unexpected keys:", unexpected, flush=True)

model.eval()

test_Ns = [5, 10, 15, 30, 60, 120, 250, 500, 1000, 2000]

datasets = [
    ("BCIC2A Bursty Gaussian", project_root / "Data/EEG/BCIC2A/BurstyGaussian/BCIC2A_randomized_bursty_500uV.npz"),
    ("BCIC2A Frequency Masked", project_root / "Data/EEG/BCIC2A/FrequencyMasked/BCIC2A_freq_masked_500uV.npz"),
    ("SleepEDF Bursty Gaussian", project_root / "Data/EEG/SleepEDF/BurstyGaussian/SleepEDF_randomized_bursty_500uV.npz"),
    ("SleepEDF Frequency Masked", project_root / "Data/EEG/SleepEDF/FrequencyMasked/SleepEDF_freq_masked_500uV.npz"),
]

for label, path in datasets:
    print(f"\n{label}", flush=True)
    data = np.load(str(path), allow_pickle=True)
    clean_data = data['data']
    artifact = data['artifact']
    for test_N in test_Ns:
        wav_clean = clean_data[:test_N]
        wav_noisy = (clean_data + artifact)[:test_N]

        wav_clean = wav_clean.reshape(-1, wav_clean.shape[-1])
        wav_noisy = wav_noisy.reshape(-1, wav_noisy.shape[-1])

        with torch.no_grad():
            out_model_clean = model(
                torch.tensor(wav_clean, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1)
            )
            out_model_noisy = model(
                torch.tensor(wav_noisy, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1)
            )

        mu_c, sig_c = compute_statistics_gpu(out_model_clean)
        mu_n, sig_n = compute_statistics_gpu(out_model_noisy)
        fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_n, sig_n)
        print(f"FD EEGNet COV {test_N} samples: {fid.item()}", flush=True)
