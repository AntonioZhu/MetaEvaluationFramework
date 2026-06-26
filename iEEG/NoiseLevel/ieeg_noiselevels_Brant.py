import random
import sys
import os
from pathlib import Path
import torch
import numpy as np
from scipy.signal import welch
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

# ==========================================
# FEATURE EXTRACTION (Hand-Crafted)
# ==========================================

def standardize_data(data):
    """Z-score standardization."""
    mean = np.mean(data)
    std = np.std(data)
    if std == 0: std = 1.0
    return (data - mean) / std

def hjorth_features_ndarray(data: np.ndarray) -> np.ndarray:
    """
    Compute Hjorth Activity, Mobility, and Complexity for each sample in a 2D ndarray.

    Parameters
    ----------
    data : np.ndarray
        2D array of shape (N, D), where N is the number of samples and D is the time series length.

    Returns
    -------
    np.ndarray
        2D array of shape (N, 3), where each row is [Activity, Mobility, Complexity] for the corresponding sample.
    """
    def compute_hjorth(X):
        activity = np.var(X)
        D = np.diff(X, prepend=X[0])  # prepend to keep length the same
        M2 = np.sum(D ** 2) / len(X)
        TP = np.sum(X ** 2)

        D2 = np.diff(D)
        M4 = np.sum(D2 ** 2) / len(X)

        mobility = np.sqrt(M2 / (TP + 1e-8))  # Adding a small value to avoid division by zero
        complexity = np.sqrt((M4 * TP) / (M2 ** 2 + 1e-8))
        return activity, mobility, complexity

    return np.array([compute_hjorth(sample) for sample in data])

def compute_features(x, fs=1000, gamma_band=(70, 150)):
    """
    x: torch.Tensor or np.ndarray of shape (N, D)
    fs: sampling frequency (Hz)
    gamma_band: tuple defining high gamma band (Hz)
    
    Returns:
        features: torch.Tensor of shape (N, 4)
    """
    if isinstance(x, torch.Tensor):
        x_np = x.detach().cpu().numpy()
    else:
        x_np = x

    # 1. Line Length
    line_length = np.sum(np.abs(np.diff(x_np, axis=-1)), axis=-1)
    line_length = np.nan_to_num(line_length, nan=0.0)

    # 2. Skewness
    skewness = scipy.stats.skew(x_np, axis=-1)
    skewness = np.nan_to_num(skewness, nan=0.0)

    # 3. Kurtosis
    kurtosis = scipy.stats.kurtosis(x_np, axis=-1)
    kurtosis = np.nan_to_num(kurtosis, nan=0.0)

    # 4. High Gamma Power (using Butterworth bandpass filter)
    def bandpower(signal, fs, band):
        b, a = butter(N=4, Wn=[band[0]/(fs/2), band[1]/(fs/2)], btype='band')
        filtered = filtfilt(b, a, signal)
        return np.mean(filtered ** 2, axis=-1)

    hfo_power = bandpower(x_np, fs=fs, band=gamma_band)
    hfo_power = np.nan_to_num(hfo_power, nan=0.0)

    # Stack into N×4 feature matrix
    features = np.stack([line_length, skewness, kurtosis, hfo_power], axis=1)

    return torch.tensor(features, dtype=torch.float32)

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
        
# ==========================================
# EXECUTION
# ==========================================
sample_freq = 512
clip_fs = 40
nperseg = 1200
noverlap = 1100
WINDOW_SIZE = 1500
N_trials = 10
N_total = 33
test_scarce = True

print('GPU available:', torch.cuda.is_available())
if torch.cuda.is_available():
    device = torch.device("cuda:1")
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

raw_state_dict_time = torch.load('Brant/time_encoder.pt', map_location=device)

clean_state_dict = OrderedDict()
for k, v in raw_state_dict_time.items():
    if k.startswith('module.'):
        name = k[7:]  # Remove the first 7 characters ('module.')
    else:
        name = k
    clean_state_dict[name] = v
    
raw_state_dict_channel = torch.load('Brant/channel_encoder.pt', map_location=device)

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

#1. Stimulation
# test_cases = [40, 44, 48, 52, 56, 61, 67, 73]
#2. Bursty Gaussian Noise
# test_cases = [10.0, 25.0, 50.0, 100.0, 250.0, 500.0]
#3. Frequency Masked
test_cases = [10.0, 25.0, 50.0, 100.0, 175.0, 250.0, 375.0, 500.0]

if test_scarce:
    selected_indices = random.sample(range(N_total), N_trials)
    
for test in test_cases:
    #A.SWECETHZ
    #1. Stimulation
    # path = f"/net/inltitan3.epfl.ch/scratch/Xiaoyong/sparc-main/data/Tianyi/SEWCETHZ_4s_Artifact_Stim129Hz_{int(test)}mA_fpulse2500_fixstimch.npz"
    #2. Bursty Gaussian Noise
    # path = f"MetaEvaluationFramework/Data/iEEG/BurstyGaussian/SEWCETHZ_4s_randomized_bursty_{int(test)}uV.npz"
    #3. Frequency Masked
    # path = f"MetaEvaluationFramework/Data/iEEG/FrequencyMasked/SEWCETHZ_4s_freq_masked_{int(test)}uV.npz"

    #B.HUP
    #1. Bursty Gaussian Noise
    # path = f"Data/HUPiEEGEpilepsyDataset/BurstyGaussian/HUP_3s_randomized_bursty_{int(test)}uV.npz"
    #2. Frequency Masked
    path = f"Data/HUPiEEGEpilepsyDataset/FrequencyMasked/HUP_3s_freq_masked_{int(test)}uV.npz"
    data = np.load(path, allow_pickle=True)

    clean_non_seizure = data['non_seizure_data'] 
    print(f"Loaded data for test case {test}uV: clean_non_seizure shape = {clean_non_seizure.shape}")

    artifact_non_seizure = data['non_seizure_artifact']
    
    if test_scarce:
        clean_non_seizure = clean_non_seizure[selected_indices]
        artifact_non_seizure = artifact_non_seizure[selected_indices]
        
    wav_clean = rewindow_data(clean_non_seizure, WINDOW_SIZE)
    wav_artifact = rewindow_data(clean_non_seizure + artifact_non_seizure, WINDOW_SIZE)
    
    power_clean = compute_power(wav_clean.numpy(), fs=sample_freq)
    power_artifact = compute_power(wav_artifact.numpy(), fs=sample_freq)
    
    with torch.no_grad():
        out_clean = get_emb(wav_clean.to(device), torch.tensor(power_clean).to(device), time_model, channel_model)
        out_artifact = get_emb(wav_artifact.to(device), torch.tensor(power_artifact).to(device), time_model, channel_model)
    
    out_clean_pooled = out_clean.mean(dim=(1, 2))
    out_artifact_pooled = out_artifact.mean(dim=(1, 2))
    
    mu_clean, sigma_clean = compute_statistics_gpu(out_clean_pooled)
    mu_artifact, sigma_artifact = compute_statistics_gpu(out_artifact_pooled)
    fid_value = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_artifact, sigma_artifact)
    print(f"FD Brant {test}uV: {fid_value.item()}")
    
    
        