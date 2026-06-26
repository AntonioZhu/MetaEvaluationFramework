import numpy as np
from scipy.io import loadmat
import torch
import sys
from pathlib import Path

# 1. Get the absolute path of the directory containing this script
current_dir = Path(__file__).resolve().parent

# 2. Go up two levels to get the 'root' MetaEvaluationFramework directory
root_dir = str(current_dir.parents[1])

# 3. INSERT the root directory at the front of the sys.path list
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
from FND.artifact_cancellation.models.EEGNet import EEGNetModel

def standardize_to_baseline(data, base_mean, base_std):
    """Z-score standardization using baseline statistics."""
    if base_std == 0: base_std = 1.0
    return (data - base_mean) / base_std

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

print('GPU available:', torch.cuda.is_available())
if torch.cuda.is_available():
    device = torch.device("cuda")
    print('Using GPU')
else:
    device = torch.device("cpu")
    print('Using CPU')

model = EEGNetModel(chans=1, classes=1, time_points=512).to(device)

ckpt_path = '/net/inltitan1.epfl.ch/scratch2/yuhxie/BrainBERT/BrainBERT/checkpoints/save_models_True_data/rate_0/EEGNet/T_1/pat_01_EEGNet_checkpoint_singlechannel2.pt'

model.load_state_dict(torch.load(ckpt_path))
model.eval()

mat_path = 'MetaEvaluationFramework/Data/ERAASR/exampleDataTensor.mat'
data = loadmat(mat_path)
X_origin = data['data_trials_by_time_by_channels']  # shape (n_samples, n_timepoints, n_channels)

# Reshape to (n_samples, n_channels, n_timepoints)
X_origin = np.transpose(X_origin, (0, 2, 1)) 




files = ["adaptive_filtering_32_0.05_1.0_cleaned", "eraasr_ch4_pu2_tr2_omit2_pu1_tr0_pca_omitted_cleaned", "hard_fft_comb_bw5.0_cleaned", "ica_cleaned", "linear_interpolation_1.5_0.5_cleaned", "smooth_fft_comb_bw5.0_cleaned", "svd_cleaned_k3"]

for file in files:
    print(f"Processing {file}")
    wav_artifact = np.load(f"MetaEvaluationFramework/Data/Stanford/{file}.npy")

    
    

    if file == "eraasr_ch4_pu2_tr2_omit2_pu1_tr0_pca_omitted_cleaned":
        wav_clean = X_origin[:, :, :1530]
        wav_stimulation = X_origin[:, :, 1600:3130]
        
    else:
        # Extract only the stim period (1600 timepoints)
        wav_clean = X_origin[:, :, :1600]
        wav_stimulation = X_origin[:, :, 1600:3200] 
        
    clean_mean = np.mean(wav_clean)
    clean_std = np.std(wav_clean)
    
    
    wav_clean = standardize_to_baseline(wav_clean, clean_mean, clean_std)
    wav_clean = wav_clean.reshape(-1, wav_clean.shape[-1])
    wav_stimulation = standardize_to_baseline(wav_stimulation, clean_mean, clean_std)
    wav_stimulation = wav_stimulation.reshape(-1, wav_stimulation.shape[-1])
    wav_artifact = standardize_to_baseline(wav_artifact, clean_mean, clean_std)
    wav_artifact = wav_artifact.reshape(-1, wav_artifact.shape[-1])
    
    out_clean_model = model(torch.tensor(wav_clean, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1))
    out_artifact_model = model(torch.tensor(wav_artifact, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1))
    out_stim_model = model(torch.tensor(wav_stimulation, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1))
        

    mu_clean, sigma_clean = compute_statistics_gpu(torch.tensor(out_clean_model).to(device))
    mu_stim, sigma_stim = compute_statistics_gpu(torch.tensor(out_stim_model).to(device))
    mu_artifact, sigma_artifact = compute_statistics_gpu(torch.tensor(out_artifact_model).to(device))
    fid = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_artifact, sigma_artifact)
    print(f"FD EEGNet Clean-Artifact = {fid.item():.4f}")
    fid_stim = calculate_fid_gpu_exact(mu_stim, sigma_stim, mu_artifact, sigma_artifact)
    print(f"FD EEGNet Stimulation-Artifact = {fid_stim.item():.4f}")