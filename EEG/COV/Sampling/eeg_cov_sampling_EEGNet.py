import os
from pathlib import Path
import sys

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parents[1]  # .../MetaEvaluationFramework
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
SUBSET_SIZE = 300

## Load the model ########################################################
print('GPU available:', torch.cuda.is_available())
if torch.cuda.is_available():
    device = torch.device("cuda")
    print('Using GPU')
else:
    device = torch.device("cpu")
    print('Using CPU')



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
print("Missing keys:", missing)
print("Unexpected keys:", unexpected)

model.eval()

#A.BCIC2A
#2. Bursty Gaussian Noise
# path = f"MetaEvaluationFramework/Data/EEG/BCIC2A/BurstyGaussian/BCIC2A_randomized_bursty_500uV.npz"
#3. Frequency Masked
# path = f"MetaEvaluationFramework/Data/EEG/BCIC2A/FrequencyMasked/BCIC2A_freq_masked_500uV.npz"

#B. SleepEDF
#1. Bursty Gaussian Noise
# path = f"MetaEvaluationFramework/Data/EEG/SleepEDF/BurstyGaussian/SleepEDF_randomized_bursty_500uV.npz"
#2. Frequency Masked
path = f"MetaEvaluationFramework/Data/EEG/SleepEDF/FrequencyMasked/SleepEDF_freq_masked_500uV.npz"
data = np.load(path, allow_pickle=True)

clean_data = data['data']
artifact = data['artifact']


wav_artifact = (clean_data + artifact)[:SUBSET_SIZE, :, :]


total_fd = 0
    
for N in range(1, 51):
  
    idx = np.random.randint(SUBSET_SIZE, clean_data.shape[0] - SUBSET_SIZE + 1)
    
    wav_clean = clean_data[idx : idx + SUBSET_SIZE, :, :]
    
    wav_move = wav_clean.reshape(-1, wav_clean.shape[-1])
    wav_rest = wav_artifact.reshape(-1, wav_artifact.shape[-1])
    
    # #特征提取 EEGNet
    with torch.no_grad():
        out_model_move = model(
            torch.tensor(wav_move, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1)
        )
    
        out_model_rest = model(
            torch.tensor(wav_rest, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1)
        )

    mu_move, sigma_move = compute_statistics_gpu(out_model_move)
    mu_rest, sigma_rest = compute_statistics_gpu(out_model_rest)
    fid_value = calculate_fid_gpu_exact(mu_move, sigma_move, mu_rest, sigma_rest)
    print(f"FD EEGNet {SUBSET_SIZE} samples: {fid_value.item()}")
    total_fd += fid_value.item()

average_fd = total_fd / 50
print(f"Average FD EEGNet {SUBSET_SIZE} samples over 50 runs: {average_fd}")
