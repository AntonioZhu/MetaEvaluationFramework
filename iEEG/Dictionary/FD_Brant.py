import numpy as np
from scipy.io import loadmat
import torch
import sys
from pathlib import Path
from collections import OrderedDict

# Add MetaEvaluationFramework root so `Brant` is importable as a package.
current_dir = Path(__file__).resolve().parent
root_dir = str(current_dir.parents[1])
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
    
from Brant.Brant_src.pretrain.pre_model import TimeEncoder as TimeEncoder
from Brant.Brant_src.pretrain.pre_model import ChannelEncoder as ChannelEncoder
from Brant.Brant_src.pretrain.pre_utils import compute_power
from Brant.Brant_src.utils import get_emb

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

def rewindow_data(data, seg_len=1500, seq_len=15):
    """
    Reshapes EEG data into the 4D format expected by Brant: 
    (Batch, Channels, seq_len, seg_len).
    Pads with zeros if the input data is shorter than seq_len * seg_len.
    """
    # 1. Force data into 3D (batch, channels, time)
    if data.ndim == 2:
        data = np.expand_dims(data, axis=0)
    elif data.ndim != 3:
        raise ValueError(f"Expected 2D or 3D array, got {data.ndim}D")
        
    batch_size, ch_num, time_len = data.shape
    required_len = seq_len * seg_len
    
    # 2. Calculate how many full sequences we can extract per batch
    n_seqs = time_len // required_len
    
    if n_seqs == 0:
        # We don't have enough data for even one full sequence. We must pad.
        pad_amount = required_len - time_len
        data = np.pad(data, ((0, 0), (0, 0), (0, pad_amount)), mode='constant')
        n_seqs = 1
        time_len = required_len
        
    # 3. Truncate any trailing samples that don't fit into a perfect sequence
    data = data[:, :, :n_seqs * required_len]
    
    # 4. Reshape into (batch, channels, n_seqs, seq_len, seg_len)
    data = data.reshape(batch_size, ch_num, n_seqs, seq_len, seg_len)
    
    # 5. Combine the original batch dimension with our new sequence chunks
    # Swap so n_seqs is next to batch: (batch, n_seqs, channels, seq_len, seg_len)
    data = np.swapaxes(data, 1, 2)
    
    # Flatten the first two dims: (batch * n_seqs, channels, seq_len, seg_len)
    out_data = data.reshape(-1, ch_num, seq_len, seg_len)
    
    # Return as a PyTorch tensor since it's going into a neural net
    return torch.tensor(out_data, dtype=torch.float32)

sample_freq = 512
clip_fs = 40
nperseg = 1200
noverlap = 1100
WINDOW_SIZE = 1500

print('GPU available:', torch.cuda.is_available())
if torch.cuda.is_available():
    device = torch.device("cuda")
    print('Using GPU')
else:
    device = torch.device("cpu")
    print('Using CPU')
    
time_model = TimeEncoder(
    in_dim=1500,               # seg_len (e.g., 512 for 1-second patches at 512Hz)
    d_model=2048,              # Hidden dimension
    dim_feedforward=3072,     # Feedforward network dimension
    seq_len=15,               # Number of patches in your sequence
    n_layer=12,                # Number of Transformer layers (depth)
    nhead=8,                  # Number of attention heads
    band_num=8,               # Number of frequency bands for spectral power
    project_mode='linear',    # input_emb_mode
    learnable_mask=False
    ).to(device)
channel_model = ChannelEncoder(
    out_dim=1500,           # out_dim (Usually matches your seg_len, e.g., 512 for 1-second patches)
    d_model=2048,           # Hidden dimension (MUST match the TimeEncoder's d_model)
    dim_feedforward=3072,  # Feedforward network dimension
    n_layer=5,     # Number of Transformer layers (ch_ar_layer)
    nhead=8
    ).to(device)

raw_state_dict_time = torch.load('MetaEvaluationFramework/Brant/time_encoder.pt', map_location=device)

clean_state_dict = OrderedDict()
for k, v in raw_state_dict_time.items():
    if k.startswith('module.'):
        name = k[7:]  # Remove the first 7 characters ('module.')
    else:
        name = k
    clean_state_dict[name] = v
    
raw_state_dict_channel = torch.load('MetaEvaluationFramework/Brant/channel_encoder.pt', map_location=device)

clean_state_dict_channel = OrderedDict()
for k, v in raw_state_dict_channel.items():
    if k.startswith('module.'):
        name = k[7:]  # Remove the first 7 characters ('module.')
    else:
        name = k
    clean_state_dict_channel[name] = v
    
time_model.load_state_dict(clean_state_dict, strict=True)
channel_model.load_state_dict(clean_state_dict_channel, strict=True)

time_model.eval()
channel_model.eval()

mat_path = '/net/inltitan2.epfl.ch/scratch2/Xiaoyong/artifact_cancellation/benchmarks/datasets/dictionary-learning/+data/50ad9_paramSweep4.mat'
data = loadmat(mat_path)
# Scale to microvolts
X_origin = 4 * 1e3 * data['dataInt']  # shape (n_timepoints, n_channels, n_samples)

# Extract Sampling Rate (Handle MATLAB scalar wrapping)
fs = int(np.squeeze(data['fs_data']))

# Reshape to (n_samples, n_channels, n_timepoints)
X_origin = np.transpose(X_origin, (2, 1, 0)) 

files = ["adaptive_filtering_16_0.1_1.0_cleaned", "adaptive_filtering_16_0.01_1.0_cleaned", "adaptive_filtering_16_0.01_10.0_cleaned", 
         "eraasr_ch4_pu6_tr2_omit2_pu1_tr0_pca_omitted_cleaned", "hard_fft_comb_bw10.0_cleaned", "ica_cleaned", 
         "linear_interpolation_2.0_1.0_cleaned", "smooth_fft_comb_bw10.0_cleaned", "svd_cleaned_k4"]

for file in files:
    print(f"Processing {file}")
    wav_artifact = np.load(f"MetaEvaluationFramework/Data/Dictionary/{file}.npy")
    
    

    if file == "eraasr_ch4_pu6_tr2_omit2_pu1_tr0_pca_omitted_cleaned":
        wav_clean = X_origin[:, :, 0:19800]
        # wav_stimulation = X_origin[:, :, 50000:69800]
        
    else:
        
        wav_clean = X_origin[:, :, 0:20000]
        # wav_stimulation = X_origin[:, :, 50000:70000]
    
    
    clean_mean = np.mean(wav_clean)
    clean_std = np.std(wav_clean)

    # 2. Apply the CLEAN statistics to ALL signals
    wav_clean = standardize_to_baseline(wav_clean, clean_mean, clean_std)
    wav_artifact = standardize_to_baseline(wav_artifact, clean_mean, clean_std)
    # wav_stimulation = standardize_to_baseline(wav_stimulation, clean_mean, clean_std)
    
    wav_clean = rewindow_data(wav_clean, WINDOW_SIZE)
    wav_artifact = rewindow_data(wav_artifact, WINDOW_SIZE)
    # wav_stimulation = rewindow_data(wav_stimulation, WINDOW_SIZE)
    
    power_clean = compute_power(wav_clean.numpy(), fs=sample_freq)
    power_artifact = compute_power(wav_artifact.numpy(), fs=sample_freq)
    # power_stimulation = compute_power(wav_stimulation.numpy(), fs=sample_freq)
   
    
    with torch.no_grad():
        out_clean = get_emb(wav_clean.to(device), torch.tensor(power_clean).to(device), time_model, channel_model)
        out_artifact = get_emb(wav_artifact.to(device), torch.tensor(power_artifact).to(device), time_model, channel_model)
        # out_stim = get_emb(wav_stimulation.to(device), torch.tensor(power_stimulation).to(device), time_model, channel_model)
    
    out_clean_pooled = out_clean.mean(dim=(1, 2))
    out_artifact_pooled = out_artifact.mean(dim=(1, 2))
    # out_stim_pooled = out_stim.mean(dim=(1, 2))
    

    mu_clean, sigma_clean = compute_statistics_gpu(out_clean_pooled)
    # mu_stim, sigma_stim = compute_statistics_gpu(out_stim_pooled)
    mu_artifact, sigma_artifact = compute_statistics_gpu(out_artifact_pooled)
    fid = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_artifact, sigma_artifact)
    print(f"FD Brant Clean-Artifact = {fid.item():.4f}")
    # fid_stim = calculate_fid_gpu_exact(mu_stim, sigma_stim, mu_artifact, sigma_artifact)
    # print(f"FD Brant Stimulation-Artifact = {fid_stim.item():.4f}")