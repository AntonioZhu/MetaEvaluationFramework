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
from scipy import signal, stats
from scipy.signal import butter, filtfilt
import scipy

def standardize_to_baseline(data, base_mean, base_std):
    """Z-score standardization using baseline statistics."""
    if base_std == 0: base_std = 1.0
    return (data - base_mean) / base_std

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
    out_clean_stft = linear_clean.reshape(linear_clean.shape[0], -1)
    out_clean_hjorth = hjorth_features_ndarray(wav_clean)
    out_clean_features = compute_features(wav_clean, fs=sample_freq, gamma_band=(70, 150))
    out_clean_flattened = np.concatenate((out_clean_stft, out_clean_hjorth, out_clean_features), axis=1)
    
    f_artifact,t_artifact,linear_artifact = get_stft_stanford(wav_artifact, sample_freq, clip_fs=clip_fs, nperseg=nperseg, noverlap=noverlap, normalizing="zscore", return_onesided=True)
    out_artifact_stft = linear_artifact.reshape(linear_artifact.shape[0], -1)
    out_artifact_hjorth = hjorth_features_ndarray(wav_artifact)
    out_artifact_features = compute_features(wav_artifact, fs=sample_freq, gamma_band=(70, 150))
    out_artifact_flattened = np.concatenate((out_artifact_stft, out_artifact_hjorth, out_artifact_features), axis=1)
    
    f_stim,t_stim,linear_stim = get_stft_stanford(wav_stimulation, sample_freq, clip_fs=clip_fs, nperseg=nperseg, noverlap=noverlap, normalizing="zscore", return_onesided=True)
    out_stim_stft = linear_stim.reshape(linear_stim.shape[0], -1)
    out_stim_hjorth = hjorth_features_ndarray(wav_stimulation)
    out_stim_features = compute_features(wav_stimulation, fs=sample_freq, gamma_band=(70, 150))
    out_stim_flattened = np.concatenate((out_stim_stft, out_stim_hjorth, out_stim_features), axis=1)

    mu_clean, sigma_clean = compute_statistics_gpu(torch.tensor(out_clean_flattened, dtype=torch.float32).to(device))
    mu_stim, sigma_stim = compute_statistics_gpu(torch.tensor(out_stim_flattened, dtype=torch.float32).to(device))
    mu_artifact, sigma_artifact = compute_statistics_gpu(torch.tensor(out_artifact_flattened, dtype=torch.float32).to(device))
    fid = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_artifact, sigma_artifact)
    print(f"FD Hand Clean-Artifact = {fid.item():.4f}")
    fid_stim = calculate_fid_gpu_exact(mu_stim, sigma_stim, mu_artifact, sigma_artifact)
    print(f"FD Hand Stimulation-Artifact = {fid_stim.item():.4f}")