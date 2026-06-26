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
from scipy.linalg import sqrtm
from scipy.signal import resample

from datetime import datetime
import argparse
# from utils.utils import _logger
from SimMTM.model import TFC
from importlib import import_module

# Args selections
start_time = datetime.now()
parser = argparse.ArgumentParser()

home_dir = os.getcwd()
parser.add_argument('--run_description', default='run1', type=str, help='Experiment Description')
parser.add_argument('--seed', default=2023, type=int, help='seed value')

parser.add_argument('--training_mode', default='pre_train', type=str, help='pre_train, fine_tune')
parser.add_argument('--pretrain_dataset', default='SleepEEG', type=str,
                    help='Dataset of choice: SleepEEG, FD_A, HAR, ECG')
parser.add_argument('--target_dataset', default='Epilepsy', type=str,
                    help='Dataset of choice: Epilepsy, FD_B, Gesture, EMG')

parser.add_argument('--logs_save_dir', default='experiments_logs', type=str, help='saving directory')
parser.add_argument('--device', default='cuda', type=str, help='cpu or cuda')
parser.add_argument('--home_path', default=home_dir, type=str, help='Project home directory')
parser.add_argument('--subset', action='store_true', default=False, help='use the subset of datasets')
parser.add_argument('--log_epoch', default=5, type=int, help='print loss and metrix')
parser.add_argument('--draw_similar_matrix', default=10, type=int, help='draw similarity matrix')
parser.add_argument('--pretrain_lr', default=0.0001, type=float, help='pretrain learning rate')
parser.add_argument('--lr', default=0.0001, type=float, help='learning rate')
parser.add_argument('--use_pretrain_epoch_dir', default=None, type=str,
                    help='choose the pretrain checkpoint to finetune')
parser.add_argument('--pretrain_epoch', default=10, type=int, help='pretrain epochs')
parser.add_argument('--finetune_epoch', default=300, type=int, help='finetune epochs')

parser.add_argument('--masking_ratio', default=0.5, type=float, help='masking ratio')
parser.add_argument('--positive_nums', default=3, type=int, help='positive series numbers')
parser.add_argument('--lm', default=3, type=int, help='average masked lenght')

parser.add_argument('--finetune_result_file_name', default="finetune_result.json", type=str,
                    help='finetune result json name')
parser.add_argument('--temperature', type=float, default=0.2, help='temperature')


def build_model(args, configs, device, ckpt_path):
    # Model Backbone
    model = TFC(configs, args).to(device)
    checkpoint = torch.load(ckpt_path)

    pretrained_dict = checkpoint["model_state_dict"]
    model_dict = model.state_dict()
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)

    return model


# Compute Fréchet Distance using PyTorch
def calculate_fid(mu1, sigma1, mu2, sigma2):
    """Calculates the Fréchet distance between two multivariate Gaussians."""
    diff = mu1 - mu2
    eps = 1e-6
    sigma1 += np.eye(sigma1.shape[0]) * eps
    sigma2 += np.eye(sigma2.shape[0]) * eps
    product = sigma1.dot(sigma2)

    covmean, _ = sqrtm(product, disp=False)

    # Numerical stability issues can cause imaginary component in covmean
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fid

from scipy.linalg import eigh

def stable_sqrtm_sym(matrix, eps=1e-10):
    """Efficient and stable square root of a symmetric positive-definite matrix using eigendecomposition."""
    vals, vecs = eigh(matrix)
    vals = np.clip(vals, eps, None)  # Ensure positive values
    sqrt_matrix = vecs @ np.diag(np.sqrt(vals)) @ vecs.T
    return sqrt_matrix

def calculate_fid_optimized(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Efficient FID calculation for large covariance matrices using eigendecomposition-based square root."""
    diff = mu1 - mu2

    # Add small value to the diagonal to ensure numerical stability
    sigma1 += np.eye(sigma1.shape[0]) * eps
    sigma2 += np.eye(sigma2.shape[0]) * eps

    # Compute square root of the covariance product using eigendecomposition
    product = sigma1.dot(sigma2)
    covmean = stable_sqrtm_sym(product, eps)

    # Numerical stability check for imaginary values (which can occur due to computation issues)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    # Calculate FID score
    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fid


def calculate_tempral_MSE(signal1, signal2):
    """Calculates the temporal MSE between two signals."""
    if signal1.shape != signal2.shape:
        raise ValueError("Input signals must have the same shape.")
    mse = np.mean((signal1 - signal2) ** 2)
    return mse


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

# pip install pykeops
# from pykeops.torch import LazyTensor

# def MMD_keops(x, y, bandwidth=10):
#     # Convert to LazyTensors
#     x_i = LazyTensor(x[:, None, :])  # (N, 1, D)
#     y_j = LazyTensor(y[None, :, :])  # (1, M, D)
    
#     # Symbolic computation of squared distance
#     # No large matrix is allocated here!
#     D_xy = ((x_i - y_j) ** 2).sum(-1) 
    
#     # Gaussian Kernel
#     K_xy = (-0.5 * D_xy / bandwidth).exp()
    
#     # Sum reduction
#     # This triggers the actual efficient GPU kernel
#     return K_xy.sum(dim=1).mean()

def MMD_batched(x, y, bandwidth=10, batch_size=1000):
    """
    Memory-efficient MMD calculation using batching (tiling).
    Calculates the exact same result as the original but avoids OOM.
    """
    n = x.size(0)
    m = y.size(0)
    
    # Precompute squared norms to avoid recomputing in the loop
    # Shape: [N, 1]
    x_sq = (x**2).sum(dim=1, keepdim=True)
    y_sq = (y**2).sum(dim=1, keepdim=True)
    
    # Define a helper function to compute the kernel sum between two sets of vectors
    def compute_kernel_sum(data1, data2, sq1, sq2):
        total_sum = 0.0
        N1 = data1.size(0)
        
        # Loop over data1 in blocks
        for i in range(0, N1, batch_size):
            # 1. Grab a chunk of data1
            d1_batch = data1[i:i+batch_size]      # Shape: [Batch, D]
            sq1_batch = sq1[i:i+batch_size]       # Shape: [Batch, 1]
            
            # 2. Compute the distance matrix for this block against ALL data2
            # dist_sq = ||a||^2 + ||b||^2 - 2<a,b>
            # Term 1: sq1_batch (Broadcasts to [Batch, N2])
            # Term 2: sq2.T     (Broadcasts to [Batch, N2])
            # Term 3: -2 * (d1_batch @ data2.T)
            
            # We calculate term 3 first to save memory
            dot_product = torch.mm(d1_batch, data2.t())
            
            # In-place operations to minimize memory allocation
            dist_sq = sq1_batch + sq2.t() - 2 * dot_product
            
            # Optional: Clamp to prevent numerical errors (negative distances)
            dist_sq = torch.clamp(dist_sq, min=0)
            
            # 3. Apply Kernel
            k_mat = torch.exp(-0.5 * dist_sq / bandwidth)
            
            # 4. Sum and discard matrix
            total_sum += k_mat.sum()
            
        return total_sum

    # Calculate the three terms of MMD: E[k(x,x)] + E[k(y,y)] - 2E[k(x,y)]
    sum_xx = compute_kernel_sum(x, x, x_sq, x_sq)
    sum_yy = compute_kernel_sum(y, y, y_sq, y_sq)
    sum_xy = compute_kernel_sum(x, y, x_sq, y_sq)
    
    # Final MMD Score (Biased Estimate, matching your original code)
    mmd_score = (sum_xx / (n * n)) + (sum_yy / (m * m)) - 2 * (sum_xy / (n * m))
    
    return mmd_score

## Load the model ########################################################
N_trials = 100
N_total = 2000
test_scarce = True

# print('GPU available:', torch.cuda.is_available())
if torch.cuda.is_available():
    device = torch.device("cuda:1")
    print('Using GPU')
else:
    device = torch.device("cpu")
    print('Using CPU')

ckpt_path = "data_augmentation/SimMTM/checkpoints/classification/SleepEEG_2_Epilepsy/ckpt_best.pt"

selected_root = None
for root in candidate_roots:
    simmtm_dir = os.path.join(root, "SimMTM")
    if os.path.isdir(simmtm_dir):
        if root not in sys.path:
            sys.path.insert(0, root)
        selected_root = root
        break

args, unknown = parser.parse_known_args()
config_module = import_module(f"SimMTM.config_files.{args.pretrain_dataset}_Configs")
Configs = config_module.Config
configs = Configs()
model = build_model(args, configs, device, ckpt_path)
model.to(device)

# Evaluate FND ##############################################################################
model.eval()  # Set model to evaluation mode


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
    path = f"MetaEvaluationFramework/Data/EEG/SleepEDF/BurstyGaussian/SleepEDF_randomized_bursty_{int(test)}uV.npz"
    #2. Frequency Masked
    # path = f"MetaEvaluationFramework/Data/EEG/SleepEDF/FrequencyMasked/SleepEDF_freq_masked_{int(test)}uV.npz"
    data = np.load(path, allow_pickle=True)

    clean_data = data['data']
    artifact = data['artifact']

    if test_scarce:
        clean_data = clean_data[selected_indices]
        artifact = artifact[selected_indices]

    wav_artifact = (clean_data + artifact).reshape(-1, artifact.shape[-1])

    wav_clean = clean_data.reshape(-1, clean_data.shape[-1])

    # print("clean shape:", clean_data.shape, "artifact shape:", artifact.shape)
    # print("clean finite:", np.isfinite(clean_data).all(), "artifact finite:", np.isfinite(artifact).all())
    # print("clean min/max:", np.nanmin(clean_data), np.nanmax(clean_data))
    # print("artifact min/max:", np.nanmin(artifact), np.nanmax(artifact))

    input_clean_train = torch.FloatTensor(wav_clean).to(device).unsqueeze(1)
    with torch.no_grad():
        _, _, out_clean_train = model.forward(input_clean_train)

    input_artifact = torch.FloatTensor(wav_artifact).to(device).unsqueeze(1)
    with torch.no_grad():
        _, _, out_artifact = model.forward(input_artifact)

    # print("out_clean finite:", torch.isfinite(out_clean_train).all().item())
    # print("out_artifact finite:", torch.isfinite(out_artifact).all().item())
    # print(out_clean_train.shape, out_artifact.shape)

    out_clean_train_flattened = out_clean_train.reshape(out_clean_train.shape[0], -1)
    out_artifact_flattened = out_artifact.reshape(out_artifact.shape[0], -1)

    mu_train, sigma_train = compute_statistics_gpu(out_clean_train_flattened)
    mu_artifact, sigma_artifact = compute_statistics_gpu(out_artifact_flattened)
    
    # print("sigma_train finite:", torch.isfinite(sigma_train).all().item())
    # print("sigma_artifact finite:", torch.isfinite(sigma_artifact).all().item())

    fid_train_artifact = calculate_fid_gpu_exact(mu_train, sigma_train, mu_artifact, sigma_artifact)
    print(f"FD SimMTM {test}uV: {fid_train_artifact}")

