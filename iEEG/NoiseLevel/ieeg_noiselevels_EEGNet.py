import sys
from pathlib import Path

# 1. Get the absolute path of the directory containing this script
current_dir = Path(__file__).resolve().parent

# 2. Go up two levels to get the 'root' MetaEvaluationFramework directory
root_dir = str(current_dir.parents[1])

# 3. INSERT the root directory at the front of the sys.path list
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, stats
import torch
from scipy.linalg import sqrtm
from sklearn.manifold import TSNE
from scipy.signal import resample
from FND.artifact_cancellation.models.EEGNet import EEGNetModel
from scipy.signal import resample_poly
from scipy.signal import butter, filtfilt
import scipy
import random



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


# ==========================================
# EXECUTION
# ==========================================
sample_freq = 512
clip_fs = 40
nperseg = 1200
noverlap = 1100
test_first_layer = False
N_trials = 10
N_total = 100
test_scarce = True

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
    # path = f"MetaEvaluationFramework/Data/HUPiEEGEpilepsyDataset/BurstyGaussian/HUP_3s_randomized_bursty_{int(test)}uV_small.npz"
    #2. Frequency Masked
    path = f"MetaEvaluationFramework/Data/HUPiEEGEpilepsyDataset/FrequencyMasked/HUP_3s_freq_masked_{int(test)}uV_small.npz"
    data = np.load(path, allow_pickle=True)

    clean_non_seizure = data['non_seizure_data'] 
    # print(f"Loaded clean non-seizure data shape: {clean_non_seizure.shape}")

    # 3. Extract the non-seizure artifact
    artifact_non_seizure = data['non_seizure_artifact']
    
    if test_scarce:
        clean_non_seizure = clean_non_seizure[selected_indices]
        artifact_non_seizure = artifact_non_seizure[selected_indices]
    
      # Your current shape: (33, 59, 22500)

   
    wav_clean = clean_non_seizure.reshape(-1, clean_non_seizure.shape[-1])
    wav_artifact = (clean_non_seizure + artifact_non_seizure).reshape(-1, clean_non_seizure.shape[-1])
    # print(f"Loaded data shapes: {clean_non_seizure.shape}, {artifact_non_seizure.shape}")
    
    
    out_clean_model = model(torch.tensor(wav_clean, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1))
    out_artifact_model = model(torch.tensor(wav_artifact, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1))
    # print(f"Extracted features shape: {out_clean_model.shape}, {out_artifact_model.shape}")
        
    
    mu_clean, sigma_clean = compute_statistics_gpu(torch.tensor(out_clean_model, dtype=torch.float32).to(device))
    mu_artifact, sigma_artifact = compute_statistics_gpu(torch.tensor(out_artifact_model, dtype=torch.float32).to(device))
    fid_value = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_artifact, sigma_artifact)
    print(f"FD EEGNet {test}uV: {fid_value.item()}")
    
    
        