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
import torch
from FND.artifact_cancellation.models.EEGNet import EEGNetModel


# ==========================================
# HELPERS
# ==========================================

def standardize_data(data):
    """Z-score standardization."""
    mean = np.mean(data)
    std = np.std(data)
    if std == 0: std = 1.0
    return (data - mean) / std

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

def log(md_path, line):
    print(line)
    with open(md_path, 'a') as f:
        f.write(line + '\n')


# ==========================================
# EXECUTION
# ==========================================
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

configs = [
    {
        "name": "SWEC_BurstyGaussian",
        "path": "MetaEvaluationFramework/Data/iEEG/SWECETHZ/BurstyGaussian/SEWCETHZ_4s_randomized_bursty_500uV_1000trials.npz",
        "subset_size": 30,
        "md_file": current_dir / "cov_sampling_SWEC_ Bursty_Gaussian.md",
    },
    {
        "name": "SWEC_FrequencyMasked",
        "path": "MetaEvaluationFramework/Data/iEEG/SWECETHZ/FrequencyMasked/SEWCETHZ_4s_freq_masked_500uV_1000trials.npz",
        "subset_size": 30,
        "md_file": current_dir / "cov_sampling_SWEC_Frequency_Masked.md",
    },
    {
        "name": "HUP_BurstyGaussian",
        "path": "MetaEvaluationFramework/Data/iEEG/HUPiEEGEpilepsyDataset/BurstyGaussian/HUP_3s_randomized_bursty_500uV_small_536trials.npz",
        "subset_size": 100,
        "md_file": current_dir / "cov_sampling_HUP_ Bursty_Gaussian.md",
    },
    {
        "name": "HUP_FrequencyMasked",
        "path": "MetaEvaluationFramework/Data/iEEG/HUPiEEGEpilepsyDataset/FrequencyMasked/HUP_3s_freq_masked_500uV_small_536trials.npz",
        "subset_size": 100,
        "md_file": current_dir / "cov_sampling_HUP_Frequency_Masked.md",
    },
]

for cfg in configs:
    SUBSET_SIZE = cfg["subset_size"]
    md_path = cfg["md_file"]
    print(f"\n=== {cfg['name']} | SUBSET_SIZE={SUBSET_SIZE} ===")

    data = np.load(cfg["path"], allow_pickle=True)
    clean_non_seizure = data['non_seizure_data']
    artifact_non_seizure = data['non_seizure_artifact']

    wav_clean_full = standardize_data(clean_non_seizure)
    wav_artifact_full = standardize_data(clean_non_seizure + artifact_non_seizure)

    # Fixed artifact set: first SUBSET_SIZE trials
    wav_artifact = wav_artifact_full[:SUBSET_SIZE].reshape(-1, wav_artifact_full.shape[-1])

    # Pre-compute artifact embedding (fixed across iterations)
    with torch.no_grad():
        out_artifact = model(torch.tensor(wav_artifact, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1))

    total_fd = 0

    for N in range(1, 51):
        # Random disjoint clean: sample trials from beyond the fixed artifact set
        idx = np.random.randint(SUBSET_SIZE, wav_clean_full.shape[0] - SUBSET_SIZE + 1)
        wav_clean = wav_clean_full[idx : idx + SUBSET_SIZE].reshape(-1, wav_clean_full.shape[-1])

        with torch.no_grad():
            out_clean = model(torch.tensor(wav_clean, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1))

        mu_clean, sigma_clean = compute_statistics_gpu(out_clean)
        mu_artifact, sigma_artifact = compute_statistics_gpu(out_artifact)
        fid_value = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_artifact, sigma_artifact)
        line = f"FD EEGNet {SUBSET_SIZE} Trials: {fid_value.item()}"
        log(md_path, line)
        total_fd += fid_value.item()

    average_fd = total_fd / 50
    log(md_path, f"Average FD EEGNet {SUBSET_SIZE} Trials over 50 runs: {average_fd}")
