import os
from pathlib import Path
import sys

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parents[1]  # .../MetaEvaluationFramework
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
    
import random 
from typing import Any, Optional
from pytorch_lightning.utilities.types import STEP_OUTPUT
import torch
from torch import nn
# torch.set_float32_matmul_precision('medium' )#| 'high'
import pytorch_lightning as pl
from pytorch_lightning.strategies.ddp import DDPStrategy
import math
from functools import partial
import numpy as np

import tqdm
from scipy.linalg import sqrtm
# os.environ['CUDA_LAUNCH_BLOCKING']='1'
from pytorch_lightning import loggers as pl_loggers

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


# from EEGPT.downstream.utils import *
# from EEGPT.downstream.utils_eval import get_metrics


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

import torch

import torch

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
        
        h_pooled = h.mean(dim=-1)
        
        # h = h.flatten(1)
        # h = self.drop(h)
        
        # pred = self.linear_probe(h)
        
        return x, h_pooled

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



from EEGPT.downstream.utils import *
import math

if torch.cuda.is_available():
    device = torch.device("cuda:1")
    print('Using GPU')
else:
    device = torch.device("cpu")
    print('Using CPU')
  

model = LitBENDR().to(device)
# sd = torch.load(checkpoint_path, map_location="cpu")
# missing, unexpected = model.load_state_dict(sd, strict=False)

# print("Missing keys:", missing)
# print("Unexpected keys:", unexpected)

model.eval()

SUBSET_SIZE = 300
#A.BCIC2A
#2. Bursty Gaussian Noise
# path = f"MetaEvaluationFramework/Data/EEG/BCIC2A/BurstyGaussian/BCIC2A_randomized_bursty_500uV.npz"
#3. Frequency Masked
# path = f"MetaEvaluationFramework/Data/EEG/BCIC2A/FrequencyMasked/BCIC2A_freq_masked_500uV.npz"

#B. SleepEDF
#1. Bursty Gaussian Noise
# path = f"MetaEvaluationFramework/Data/EEG/SleepEDF/BurstyGaussian/SleepEDF_randomized_bursty_500uV.npz"
#2. Frequency Masked
path = f"MetaEvaluationFramework/Data/EEG/SleepEDF/FrequencyMasked/SleepEDF_freq_masked_500uV.npz"
data = np.load(path, allow_pickle=True)

clean_data = data['data']
artifact = data['artifact']

wav_artifact = (clean_data + artifact)[:SUBSET_SIZE, :, :]

total_fd = 0
    
for N in range(1, 51):

    idx = np.random.randint(SUBSET_SIZE, clean_data.shape[0] - SUBSET_SIZE + 1)
    
    wav_clean = clean_data[idx : idx + SUBSET_SIZE, :, :]
    
    input_move = torch.tensor(wav_clean, dtype=torch.float32).to(device)
    with torch.no_grad():
        _, feat_move = model(input_move)

    
    input_rest = torch.tensor(wav_artifact, dtype=torch.float32).to(device)
    with torch.no_grad():
        _, feat_rest = model(input_rest)

    mu_move_model, sigma_move_model = compute_statistics_gpu(feat_move)
    mu_rest_model, sigma_rest_model = compute_statistics_gpu(feat_rest)

    fid_value = calculate_fid_gpu_exact(mu_move_model, sigma_move_model, mu_rest_model, sigma_rest_model)
    print(f"FD BENDR {SUBSET_SIZE} samples: {fid_value.item()}")
    total_fd += fid_value.item()
    
average_fd = total_fd / 50
print(f"Average FD BENDR {SUBSET_SIZE} samples over 50 runs: {average_fd}")