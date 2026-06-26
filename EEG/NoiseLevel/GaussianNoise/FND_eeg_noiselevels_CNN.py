import os
import sys
import random

# Resolve project root from this file's location so imports work no matter CWD.
current_dir = os.path.dirname(os.path.abspath(__file__))
candidate_roots = [
    os.path.abspath(os.path.join(current_dir, "..", "..")),      # MetaEvaluationFramework
    os.path.abspath(os.path.join(current_dir, "..", "..", "..")),  # workspace root
]

for root in candidate_roots:
    simmtm_dir = os.path.join(root, "SimMTM")
    if os.path.isdir(simmtm_dir):
        if root not in sys.path:
            sys.path.insert(0, root)
        break
else:
    raise ModuleNotFoundError(
        f"Could not find 'SimMTM' package. Checked roots: {candidate_roots}"
    )
import numpy as np
import torch
from scipy.signal import resample

from SimMTM.models.EEGNet import EEGNetModel
from scipy.signal import resample_poly

def MMD(x, y, bandwidth=10):
    """Emprical maximum mean discrepancy. The lower the result
       the more evidence that distributions are the same.

    Args:
        x: first sample, distribution P
        y: second sample, distribution Q
        kernel: kernel type such as "multiscale" or "rbf"
    """
    xx, yy, zz = torch.mm(x, x.T), torch.mm(y, y.T), torch.mm(x, y.T)
    rx = (xx.diag().unsqueeze(0).expand_as(xx))
    ry = (yy.diag().unsqueeze(0).expand_as(yy))

    dxx = rx.T + rx - 2. * xx # Used for A in (1)
    dyy = ry.T + ry - 2. * yy # Used for B in (1)
    dxy = rx.T + ry - 2. * zz # Used for C in (1)

    XX, YY, XY = (torch.zeros(xx.shape).to(device),
                  torch.zeros(xx.shape).to(device),
                  torch.zeros(xx.shape).to(device))


    # bandwidth_range = [10, 15, 20, 50]
    # for a in bandwidth_range:
    XX += torch.exp(-0.5*dxx/bandwidth)
    YY += torch.exp(-0.5*dyy/bandwidth)
    XY += torch.exp(-0.5*dxy/bandwidth)

    return torch.mean(XX + YY - 2. * XY)

def calculate_fid_gpu_exact(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """
    Calculates FID on GPU using Eigenvalue decomposition.
    This matches scipy.linalg.sqrtm values more closely than Newton-Schulz.
    """
    # 1. Use Double Precision (Float64)
    # FID is very sensitive to precision errors. Float32 will give wrong results.
    if mu1.dtype != torch.float64:
        mu1 = mu1.double()
        sigma1 = sigma1.double()
        mu2 = mu2.double()
        sigma2 = sigma2.double()

    # 2. Add epsilon for stability (Matches your original CPU code)
    # This prevents eigenvalues from becoming slightly negative due to noise
    sigma1 += torch.eye(sigma1.shape[0], device=sigma1.device, dtype=torch.float64) * eps
    sigma2 += torch.eye(sigma2.shape[0], device=sigma2.device, dtype=torch.float64) * eps

    diff = mu1 - mu2
    
    # 3. Compute the product of covariances
    cov_dot = sigma1 @ sigma2
    
    # 4. Compute the Trace of the Square Root using Eigenvalues
    # Formula: Tr(sqrt(A)) = sum(sqrt(eigenvalues(A)))
    # This avoids calculating the full matrix square root, which is slow and unstable.
    lambdas = torch.linalg.eigvals(cov_dot)
    
    # Take the square root of eigenvalues
    # If there are small imaginary parts due to noise, discard them (.real)
    sqrt_lambdas = lambdas.sqrt().real
    
    # Sum them to get the trace
    tr_covmean = torch.sum(sqrt_lambdas)

    # 5. Final FID calculation
    fid = (diff @ diff) + torch.trace(sigma1) + torch.trace(sigma2) - 2 * tr_covmean
    
    return fid

# --- Helper to compute statistics on GPU ---
def compute_statistics_gpu(images_features):
    """
    Computes mean and covariance of features on GPU efficiently.
    """
    # Expected shape: [Batch_Size, Feature_Dim]
    mu = torch.mean(images_features, dim=0)
    
    # Unbiased covariance calculation
    n = images_features.shape[0]
    diff = images_features - mu
    sigma = torch.mm(diff.t(), diff) / (n - 1)
    
    return mu, sigma


# Set the parameters
sample_freq = 250
SCALE = 1000
N_trials = 100
N_total = 2000
test_scarce = True

## Load the model ########################################################
print('GPU available:', torch.cuda.is_available())
if torch.cuda.is_available():
    device = torch.device("cuda:1")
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


#1. Bursty Gaussian Noise
test_cases = [10.0, 25.0, 50.0, 100.0, 250.0, 500.0]
#2. Frequency Masked
# test_cases = [10.0, 25.0, 50.0, 100.0, 175.0, 250.0, 375.0, 500.0]

if test_scarce:
    selected_indices = random.sample(range(N_total), N_trials)

for test in test_cases:
    #A.BCIC2A
    #2. Bursty Gaussian Noise
    # path = f"MetaEvaluationFramework/Data/EEG/BCIC2A/BurstyGaussian/BCIC2A_randomized_bursty_{int(test)}uV.npz"
    #3. Frequency Masked
    # path = f"MetaEvaluationFramework/Data/EEG/BCIC2A/FrequencyMasked/BCIC2A_freq_masked_{int(test)}uV.npz"

    #B. SleepEDF
    #1. Bursty Gaussian Noise
    # path = f"MetaEvaluationFramework/Data/EEG/SleepEDF/BurstyGaussian/SleepEDF_randomized_bursty_{int(test)}uV.npz"
    #2. Frequency Masked
    path = f"MetaEvaluationFramework/Data/EEG/SleepEDF/FrequencyMasked/SleepEDF_freq_masked_{int(test)}uV.npz"
    data = np.load(path, allow_pickle=True)

    clean_data = data['data']
    artifact = data['artifact']

    if test_scarce:
        clean_data = clean_data[selected_indices]
        artifact = artifact[selected_indices]

    wav_clean = clean_data.reshape(-1, clean_data.shape[-1])
    wav_artifact = (clean_data + artifact).reshape(-1, clean_data.shape[-1])


    out_clean_model = model(torch.tensor(wav_clean, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1))
    out_artifact_model = model(torch.tensor(wav_artifact, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1))
    # print(f"Extracted features shape: {out_clean_model.shape}, {out_artifact_model.shape}")
        
    
    mu_clean, sigma_clean = compute_statistics_gpu(torch.tensor(out_clean_model, dtype=torch.float32).to(device))
    mu_artifact, sigma_artifact = compute_statistics_gpu(torch.tensor(out_artifact_model, dtype=torch.float32).to(device))
    fid_value = calculate_fid_gpu_exact(mu_clean, sigma_clean, mu_artifact, sigma_artifact)
    print(f"FD EEGNet {test}uV: {fid_value.item()}")
