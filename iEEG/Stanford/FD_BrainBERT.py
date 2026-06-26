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
import FND.artifact_cancellation.models as models
from omegaconf import OmegaConf
from scipy import signal, stats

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

def get_stft_stanford(x, fs, clip_fs=-1, normalizing=None, **kwargs):
    f, t, Zxx = signal.stft(x, fs, **kwargs)
   
    Zxx = Zxx[:,:clip_fs,:]
    f = f[:clip_fs]

    Zxx = np.abs(Zxx)
    clip = 5 #To handle boundary effects
    if normalizing=="zscore":
        Zxx = Zxx[:,:,clip:-clip]
        Zxx = stats.zscore(Zxx, axis=-1)
        t = t[clip:-clip]
        Zxx = np.nan_to_num(Zxx, nan=0)  # nan=0.0 or 1e6 depending on intent

    if np.isnan(Zxx).any():
        import pdb; pdb.set_trace()

    return f, t, Zxx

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

ckpt_path = "MetaEvaluationFramework/FND/artifact_cancellation/weights/stft_large_pretrained.pth"
cfg = OmegaConf.create({"upstream_ckpt": ckpt_path})
model = build_model(cfg)
model.to(device)
init_state = torch.load(ckpt_path, map_location=device, weights_only=False)
load_model_weights(model, init_state['model'], False)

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
    
    f_clean,t_clean,linear_clean = get_stft_stanford(wav_clean, sample_freq, clip_fs=clip_fs, nperseg=nperseg, noverlap=noverlap, normalizing="zscore", return_onesided=True)
    inputs_clean = torch.FloatTensor(linear_clean).transpose(1,2).to(device)
    mask_clean = torch.zeros((inputs_clean.shape[:2])).bool().to(device)
    with torch.no_grad():
        firstlayer_clean, out_clean = model.forward(inputs_clean, mask_clean, intermediate_rep=True)
    out_clean_flattened = out_clean.reshape(out_clean.shape[0], -1)

    f_artifact,t_artifact,linear_artifact = get_stft_stanford(wav_artifact, sample_freq, clip_fs=clip_fs, nperseg=nperseg, noverlap=noverlap, normalizing="zscore", return_onesided=True) #TODO hardcode sampling rate
    inputs_artifact = torch.FloatTensor(linear_artifact).transpose(1,2).to(device)
    mask_artifact = torch.zeros((inputs_artifact.shape[:2])).bool().to(device)
    with torch.no_grad():
        firstlayer_artifact, out_artifact = model.forward(inputs_artifact, mask_artifact, intermediate_rep=True)
    out_artifact_flattened = out_artifact.reshape(out_artifact.shape[0], -1)
    
    f_stim,t_stim,linear_stim = get_stft_stanford(wav_stimulation, sample_freq, clip_fs=clip_fs, nperseg=nperseg, noverlap=noverlap, normalizing="zscore", return_onesided=True) #TODO hardcode sampling rate
    inputs_stim = torch.FloatTensor(linear_stim).transpose(1,2).to(device)
    mask_stim = torch.zeros((inputs_stim.shape[:2])).bool().to(device)
    with torch.no_grad():
        firstlayer_stim, out_stim = model.forward(inputs_stim, mask_stim, intermediate_rep=True)
    out_stim_flattened = out_stim.reshape(out_stim.shape[0], -1)

    mu_clean, sigma_clean = compute_statistics_gpu(out_clean_flattened)
    mu_stim, sigma_stim = compute_statistics_gpu(out_stim_flattened)
    mu_artifact, sigma_artifact = compute_statistics_gpu(out_artifact_flattened)
    fid = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_artifact, sigma_artifact)
    print(f"FD BrainBERT Clean-Artifact = {fid.item():.4f}")
    fid_stim = calculate_fid_gpu_exact(mu_stim, sigma_stim, mu_artifact, sigma_artifact)
    print(f"FD BrainBERT Stimulation-Artifact = {fid_stim.item():.4f}")