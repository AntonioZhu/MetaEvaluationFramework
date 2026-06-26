import random 
import os
import torch
from torch import nn
import pytorch_lightning as pl
import numpy as np
import random
import os 
import sys


# Resolve project root from this file's location so imports work no matter CWD.
current_dir = os.path.dirname(os.path.abspath(__file__))
candidate_roots = [
    os.path.abspath(os.path.join(current_dir, "..", "..")),      # MetaEvaluationFramework
    os.path.abspath(os.path.join(current_dir, "..", "..", "..")),  # workspace root
]

for root in candidate_roots:
    simmtm_dir = os.path.join(root, "EEGPT")
    if os.path.isdir(simmtm_dir):
        if root not in sys.path:
            sys.path.insert(0, root)
        break
else:
    raise ModuleNotFoundError(
        f"Could not find 'EEGPT' package. Checked roots: {candidate_roots}"
    )

from EEGPT.downstream.Modules.models.dn3_ext import BENDR, ConvEncoderBENDR

import torch.nn.functional as F
def seed_torch(seed=1029):
	random.seed(seed)
	os.environ['PYTHONHASHSEED'] = str(seed) # 为了禁止hash随机化，使得实验可复现
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed(seed)
	torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
	torch.backends.cudnn.benchmark = False
	torch.backends.cudnn.deterministic = True
seed_torch(7)



use_channels_names=[
            'EEG-1', 'EEG-3',
    'EEG-0', 'EEG-1', 'EEG-Fz', 'EEG-3', 'EEG-4',
    'EEG-5', 'EEG-C3', 'EEG-Cz', 'EEG-C4', 'EEG-8',
    'EEG-9', 'EEG-10', 'EEG-Pz', 'EEG-12', 'EEG-13',
            'EEG-14', 'EEG-15'
    ]
ch_names = ['EEG-Fz', 'EEG-0', 'EEG-1', 'EEG-2', 'EEG-3', 'EEG-4', 'EEG-5', 'EEG-C3', 'EEG-6', 'EEG-Cz', 
                'EEG-7', 'EEG-C4', 'EEG-8', 'EEG-9', 'EEG-10', 'EEG-11', 'EEG-12', 'EEG-13', 'EEG-14', 'EEG-Pz', 
                'EEG-15', 'EEG-16', 'EOG-left', 'EOG-central', 'EOG-right']
# -- get channel id by use chan names
choice_channels = []
for ch in use_channels_names:
    choice_channels.append([x.lower().strip('.') for x in ch_names].index(ch.lower()))
use_channels = choice_channels
# use_channels = None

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

class LitBENDR(pl.LightningModule):

    def __init__(self):
        super().__init__()

        encoder = ConvEncoderBENDR(20, encoder_h=512, dropout=0., projection_head=False)
        encoder.load("EEGPT/downstream/Modules/models/encoder.pt")
        
        self.model = encoder
        self.chan_map = nn.Conv1d(in_channels=2, out_channels=19, kernel_size=1, bias=False)
        self.scale_param    = torch.nn.Parameter(torch.tensor(1.))
        self.linear_probe   = torch.nn.Linear(5632, 4)
        
        self.drop           = torch.nn.Dropout(p=0.10)
        
        self.loss_fn        = torch.nn.CrossEntropyLoss()
        
    def mixup_data(self, x, y, alpha=None):
        # 随机选择另一个样本来混合数据
        
        lam = torch.rand(1).to(x) if alpha is None else alpha
        lam = torch.max(lam, 1 - lam)

        batch_size = x.size(0)
        index = torch.randperm(batch_size)
        mixed_x = lam * x + (1 - lam) * x[index, :]
        mixed_y = lam * y + (1 - lam) * y[index]

        return mixed_x, mixed_y
    
    def forward(self, x):

        x = self.chan_map(x)
        x = torch.cat([x, self.scale_param.repeat((x.shape[0], 1, x.shape[-1]))], dim=-2)
        
        h = self.model(x)

        
        # h = h.flatten(1)
        # h = self.drop(h)
        
        # pred = self.linear_probe(h)
        
        return x, h

    def training_step(self, batch, batch_idx):
        # training_step defined the train loop.
        # It is independent of forward
        x, y = batch
        soft_labels = F.one_hot(y.long(), num_classes=4).float()
        x,y = self.mixup_data(x,soft_labels)
        
        label = y
        
        x, logit = self.forward(x)
        loss = self.loss_fn(logit, label)
        accuracy = ((torch.argmax(logit, dim=-1)==torch.argmax(label, dim=-1))*1.0).mean()
        # Logging to TensorBoard by default
        self.log('train_loss', loss, on_epoch=True, on_step=False, sync_dist=True)
        self.log('train_acc', accuracy, on_epoch=True, on_step=False, sync_dist=True)
        self.log('data_avg', x.mean(), on_epoch=True, on_step=False, sync_dist=True)
        self.log('data_max', x.max(), on_epoch=True, on_step=False, sync_dist=True)
        self.log('data_min', x.min(), on_epoch=True, on_step=False, sync_dist=True)
        self.log('data_std', x.std(), on_epoch=True, on_step=False, sync_dist=True)
        
        return loss
        
    def on_validation_epoch_start(self) -> None:
        self.running_scores["valid"]=[]
        return super().on_validation_epoch_start()
    def on_validation_epoch_end(self) -> None:
        if self.is_sanity:
            self.is_sanity=False
            return super().on_validation_epoch_end()
            
        label, y_score = [], []
        for x,y in self.running_scores["valid"]:
            label.append(x)
            y_score.append(y)
        label = torch.cat(label, dim=0)
        y_score = torch.cat(y_score, dim=0)
        print(label.shape, y_score.shape)
        
        metrics = ["accuracy", "balanced_accuracy", "cohen_kappa", "f1_weighted", "f1_macro", "f1_micro"]
        results = get_metrics(y_score.cpu().numpy(), label.cpu().numpy(), metrics, False)
        
        for key, value in results.items():
            self.log('valid_'+key, value, on_epoch=True, on_step=False, sync_dist=True)
        return super().on_validation_epoch_end()
    
    def validation_step(self, batch, batch_idx):
        # training_step defined the train loop.
        # It is independent of forward
        x, y = batch
        label = y.long()
        
        x, logit = self.forward(x)
        loss = self.loss_fn(logit, label)
        accuracy = ((torch.argmax(logit, dim=-1)==label)*1.0).mean()
        # Logging to TensorBoard by default
        self.log('valid_loss', loss, on_epoch=True, on_step=False)
        self.log('valid_acc', accuracy, on_epoch=True, on_step=False)
        
        self.running_scores["valid"].append((label.clone().detach().cpu(), logit.clone().detach().cpu()))
        return loss
    
    def test_step(self, batch, *args, **kwargs):
        
        x, y = batch
        label = y.long()
        
        x, logit = self.forward(x)
        loss = self.loss_fn(logit, label)
        accuracy = ((torch.argmax(logit, dim=-1)==label)*1.0).mean()
        # Logging to TensorBoard by default
        self.log('test_loss', loss, on_epoch=True, on_step=False, sync_dist=True)
        self.log('test_acc', accuracy, on_epoch=True, on_step=False, sync_dist=True)
        
        return loss
    
    def configure_optimizers(self):
        
        optimizer = torch.optim.AdamW(
            list([self.scale_param])+
            list(self.model.parameters())+
            list(self.linear_probe.parameters()),
            weight_decay=0.01)#
        
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=max_lr, steps_per_epoch=steps_per_epoch, epochs=max_epochs, pct_start=0.2)
        lr_dict = {
            'scheduler': lr_scheduler, # The LR scheduler instance (required)
            # The unit of the scheduler's step size, could also be 'step'
            'interval': 'step',
            'frequency': 1, # The frequency of the scheduler
            'monitor': 'val_loss', # Metric for `ReduceLROnPlateau` to monitor
            'strict': True, # Whether to crash the training if `monitor` is not found
            'name': None, # Custom name for `LearningRateMonitor` to use
        }
      
        return (
            {'optimizer': optimizer, 'lr_scheduler': lr_dict},
        )


if torch.cuda.is_available():
    device = torch.device("cuda:1")
    print('Using GPU')
else:
    device = torch.device("cpu")
    print('Using CPU')
    

model = LitBENDR().to(device)

model.eval()

N_trials = 1000
N_total = 2000
test_scarce = True

#1. Bursty Gaussian Noise
# test_cases = [10.0, 25.0, 50.0, 100.0, 250.0, 500.0]
#2. Frequency Masked
# test_cases = [10.0, 25.0, 50.0, 100.0, 175.0, 250.0, 375.0, 500.0]
test_cases = [175.0, 250.0, 375.0, 500.0]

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
             
        
    input_train = torch.tensor(clean_data, dtype=torch.float32).to(device)
    with torch.no_grad():
        _, feat_train = model(input_train)
    feat_train = feat_train.reshape(feat_train.shape[0], -1)
    # print(feat_train.shape)

    input_artifact = torch.tensor((clean_data + artifact), dtype=torch.float32).to(device)
    with torch.no_grad():
        _, feat_artifact = model(input_artifact)
    feat_artifact = feat_artifact.reshape(feat_artifact.shape[0], -1)
    # print(feat_artifact.shape)

    mu_train, sigma_train = compute_statistics_gpu(feat_train)
    mu_artifact, sigma_artifact = compute_statistics_gpu(feat_artifact)
    fid_train_artifact = calculate_fid_gpu_exact(mu_train, sigma_train, mu_artifact, sigma_artifact)
    print(f"FD BENDR {test}uV: {fid_train_artifact}")
