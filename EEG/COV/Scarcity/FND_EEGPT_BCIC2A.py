import random 
import os
import torch
from torch import nn
import pytorch_lightning as pl
from scipy.signal import resample
from scipy.linalg import sqrtm
from pathlib import Path
import sys

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parents[1]  # .../MetaEvaluationFramework
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
    
    
from functools import partial
import numpy as np
import random
import os 
import tqdm
from pytorch_lightning import loggers as pl_loggers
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

from EEGPT.downstream.Modules.models.EEGPT_mcae import EEGTransformer

from EEGPT.downstream.Modules.Network.utils import Conv1dWithConstraint, LinearWithConstraint
# from utils_eval import get_metrics

use_channels_names = [      
               'FP1', 'FP2',
        'F7', 'F3', 'FZ', 'F4', 'F8',
        'T7', 'C3', 'CZ', 'C4', 'T8',
        'P7', 'P3', 'PZ', 'P4', 'P8',
                'O1', 'O2' ]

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

class LitEEGPTCausal(pl.LightningModule):

    def __init__(self, load_path="EEGPT/checkpoint/eegpt_mcae_58chs_4s_large4E.ckpt"):
        super().__init__()    
        self.chans_num = 19
        # init model
        target_encoder = EEGTransformer(
            img_size=[19, 3000],
            patch_size=32*2,
            embed_num=4,
            embed_dim=512,
            depth=8,
            num_heads=8,
            mlp_ratio=4.0,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.0,
            init_std=0.02,
            qkv_bias=True, 
            norm_layer=partial(nn.LayerNorm, eps=1e-6))
            
        self.target_encoder = target_encoder
        self.chans_id       = target_encoder.prepare_chan_ids(use_channels_names)
        
        # -- load checkpoint
        pretrain_ckpt = torch.load(load_path, weights_only=False)
        
        target_encoder_stat = {}
        for k,v in pretrain_ckpt['state_dict'].items():
            if k.startswith("target_encoder."):
                target_encoder_stat[k[15:]]=v
                
        self.target_encoder.load_state_dict(target_encoder_stat)
        self.chan_conv       = Conv1dWithConstraint(2, self.chans_num, 1, max_norm=1)
        self.linear_probe1   =   LinearWithConstraint(2048, 16, max_norm=1)
        self.linear_probe2   =   LinearWithConstraint(16*16, 4, max_norm=0.25)
        
        self.drop           = torch.nn.Dropout(p=0.50)
        
        self.loss_fn        = torch.nn.CrossEntropyLoss()
        self.running_scores = {"train":[], "valid":[], "test":[]}
        self.is_sanity=True
        
    def forward(self, x):
        
        x = self.chan_conv(x)
        
        self.target_encoder.eval()
        
        z = self.target_encoder(x, self.chans_id.to(x))
        
        h = z.mean(dim=-1)
        
        # h = self.linear_probe1(self.drop(h))
        
        # h = h.flatten(1)
        
        # h = self.linear_probe2(h)
        
        return x, h

    def training_step(self, batch, batch_idx):
        # training_step defined the train loop.
        # It is independent of forward
        x, y = batch
        y = F.one_hot(y.long(), num_classes=4).float()
        
        label = y
        
        x, logit = self.forward(x)
        loss = self.loss_fn(logit, label)
        accuracy = ((torch.argmax(logit, dim=-1)==torch.argmax(label, dim=-1))*1.0).mean()
        # Logging to TensorBoard by default
        self.log('train_loss', loss, on_epoch=True, on_step=False)
        self.log('train_acc', accuracy, on_epoch=True, on_step=False)
        self.log('data_avg', x.mean(), on_epoch=True, on_step=False)
        self.log('data_max', x.max(), on_epoch=True, on_step=False)
        self.log('data_min', x.min(), on_epoch=True, on_step=False)
        self.log('data_std', x.std(), on_epoch=True, on_step=False)
        
        return loss
    
    
    # def on_validation_epoch_start(self) -> None:
    #     self.running_scores["valid"]=[]
    #     return super().on_validation_epoch_start()
    # def on_validation_epoch_end(self) -> None:
    #     if self.is_sanity:
    #         self.is_sanity=False
    #         return super().on_validation_epoch_end()
            
    #     label, y_score = [], []
    #     for x,y in self.running_scores["valid"]:
    #         label.append(x)
    #         y_score.append(y)
    #     label = torch.cat(label, dim=0)
    #     y_score = torch.cat(y_score, dim=0)
    #     print(label.shape, y_score.shape)
        
    #     metrics = ["accuracy", "balanced_accuracy", "cohen_kappa", "f1_weighted", "f1_macro", "f1_micro"]
    #     results = get_metrics(y_score.cpu().numpy(), label.cpu().numpy(), metrics, False)
        
    #     for key, value in results.items():
    #         self.log('valid_'+key, value, on_epoch=True, on_step=False, sync_dist=True)
    #     return super().on_validation_epoch_end()
    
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
    
    def configure_optimizers(self):
        
        optimizer = torch.optim.AdamW(
            list(self.chan_conv.parameters())+
            list(self.linear_probe1.parameters())+
            list(self.linear_probe2.parameters()),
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
        
    
        
# load configs
# -- LOSO 

# load configs
# from utils import *
import math

if torch.cuda.is_available():
    device = torch.device("cuda")
    print('Using GPU')
else:
    device = torch.device("cpu")
    print('Using CPU')
    
    
# data_folder = "data_augmentation/SimMTM/MyData/"
# path_clean_train = data_folder + "Train.npy"
# path_clean_val = data_folder + "Val.npy"
# path_clean_test = data_folder + "Test.npy"

# checkpoint_path = "EEGPT/downstream/checkpoints/EEGPT_BCIC2A_allsubjects.ckpt"

model = LitEEGPTCausal(load_path="EEGPT/checkpoint/eegpt_mcae_58chs_4s_large4E.ckpt").to(device)

# sd = torch.load(checkpoint_path, map_location="cpu")
# missing, unexpected = model.load_state_dict(sd, strict=False)

# print("Missing keys:", missing)
# print("Unexpected keys:", unexpected)

model.eval()

test_Ns = [5, 10, 15, 20, 40, 60, 80, 100]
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

for test_N in test_Ns:

    wav_move = clean_data
    wav_rest = clean_data + artifact

    wav_move = wav_move[:test_N]
    wav_rest = wav_rest[:test_N]
    
    input_move = torch.tensor(wav_move, dtype=torch.float32).to(device)
    with torch.no_grad():
        _, feat_move = model(input_move)
    feat_move = feat_move.reshape(feat_move.shape[0], -1)
    
    input_rest = torch.tensor(wav_rest, dtype=torch.float32).to(device)
    with torch.no_grad():
        _, feat_rest = model(input_rest)
    feat_rest = feat_rest.reshape(feat_rest.shape[0], -1)
    
    mu_move_model, sigma_move_model = compute_statistics_gpu(feat_move)
    mu_rest_model, sigma_rest_model = compute_statistics_gpu(feat_rest)

    fid_value = calculate_fid_gpu_exact(mu_move_model, sigma_move_model, mu_rest_model, sigma_rest_model)
    print(f"FD EEGPT COV {test_N} samples: {fid_value.item()}")
    
    
# def load_data_EEGPT(path):
#     # EEGPT expects [batch_size, num_channels, num_time_steps]

#     wav = np.load(path, allow_pickle=True)
#     length = wav.shape[0]
#     sampler_size = length
#     sample_idx = np.random.choice(length, size=sampler_size, replace=False)
#     wav = wav[sample_idx,:, :]
#     # wav = resample(wav, 2000, axis=2)
#     return wav

# cumulative_fid_train_val = 0
# cumulative_fid_val_test = 0
# cumulative_fid_train_test = 0

# cumulative_mmd_train_val = 0
# cumulative_mmd_val_test = 0
# cumulative_mmd_train_test = 0

# SCALE = 1000

# # True: FID, False: MMD
# TestFID = False

# for run in range(0, 2):
    
#     wav_train = load_data_EEGPT(path_clean_train)
#     wav_val   = load_data_EEGPT(path_clean_val)
#     wav_test  = load_data_EEGPT(path_clean_test)

#     input_train = torch.tensor(wav_train, dtype=torch.float32).to(device)
#     with torch.no_grad():
#         _, feat_train = model(input_train)
#     # if TestFID:
#     #     feat_train = feat_train.cpu().numpy()
#     print(feat_train.shape)
#     feat_train = feat_train.reshape(feat_train.shape[0], -1)
#     print(feat_train.shape)

#     input_val = torch.tensor(wav_val, dtype=torch.float32).to(device)
#     with torch.no_grad():
#         _, feat_val = model(input_val)
#     # if TestFID:
#     #     feat_val = feat_val.cpu().numpy()
#     print(feat_val.shape)
#     feat_val = feat_val.reshape(feat_val.shape[0], -1)
#     print(feat_val.shape)

#     input_test = torch.tensor(wav_test, dtype=torch.float32).to(device)
#     with torch.no_grad():
#         _, feat_test = model(input_test)
#     # if TestFID:
#     #     feat_test = feat_test.cpu().numpy()
#     print(feat_test.shape)
#     feat_test = feat_test.reshape(feat_test.shape[0], -1)
#     print(feat_test.shape)

#     if TestFID:
#         # mu_train = np.mean(feat_train, axis=0)
#         # sigma_train = np.cov(feat_train, rowvar=False)

#         # mu_val = np.mean(feat_val, axis=0)
#         # sigma_val = np.cov(feat_val, rowvar=False)

#         # mu_test = np.mean(feat_test, axis=0)
#         # sigma_test = np.cov(feat_test, rowvar=False)

#         # fid_train_val = calculate_fid(mu_train, sigma_train, mu_val, sigma_val)
#         # print(f"Fréchet Neural Distance EEGPT Train-Val: {fid_train_val}")
#         # cumulative_fid_train_val += fid_train_val
        
#         # fid_val_test = calculate_fid(mu_val, sigma_val, mu_test, sigma_test)
#         # print(f"Fréchet Neural Distance EEGPT Val-Test: {fid_val_test}")
#         # cumulative_fid_val_test += fid_val_test
        
#         # fid_train_test = calculate_fid(mu_train, sigma_train, mu_test, sigma_test)
#         # print(f"Fréchet Neural Distance EEGPT Train-Test: {fid_train_test}")
#         # cumulative_fid_train_test += fid_train_test
        
#         mu_train, sigma_train = compute_statistics_gpu(feat_train)
#         mu_val, sigma_val = compute_statistics_gpu(feat_val)
#         mu_test, sigma_test = compute_statistics_gpu(feat_test)
        
#         fid_train_val = calculate_fid_gpu_exact(mu_train, sigma_train, mu_val, sigma_val)
#         print(f"Fréchet Neural Distance EEGPT Train-Val: {fid_train_val}")
#         cumulative_fid_train_val += fid_train_val.item()
        
#         fid_val_test = calculate_fid_gpu_exact(mu_val, sigma_val, mu_test, sigma_test)
#         print(f"Fréchet Neural Distance EEGPT Val-Test: {fid_val_test}")
#         cumulative_fid_val_test += fid_val_test.item()
        
#         fid_train_test = calculate_fid_gpu_exact(mu_train, sigma_train, mu_test, sigma_test)
#         print(f"Fréchet Neural Distance EEGPT Train-Test: {fid_train_test}")
#         cumulative_fid_train_test += fid_train_test.item()
        
#     else:

#         mmd  = SCALE * MMD(feat_train, feat_val)
#         print(f"MMD EEGPT Train-Val: {mmd}")
#         cumulative_mmd_train_val += mmd
        
#         mmd  = SCALE * MMD(feat_val, feat_test)
#         print(f"MMD EEGPT Val-Test: {mmd}")
#         cumulative_mmd_val_test += mmd
        
#         mmd  = SCALE * MMD(feat_train, feat_test)
#         print(f"MMD EEGPT Train-Test: {mmd}")
#         cumulative_mmd_train_test += mmd

# if TestFID:
#     average_fid_train_val = cumulative_fid_train_val / 2
#     print(f"Average Fréchet Neural Distance EEGPT Train-Val: {average_fid_train_val}")

#     average_fid_val_test = cumulative_fid_val_test / 2
#     print(f"Average Fréchet Neural Distance EEGPT Val-Test: {average_fid_val_test}") 

#     average_fid_train_test = cumulative_fid_train_test / 2
#     print(f"Average Fréchet Neural Distance EEGPT Train-Test: {average_fid_train_test}") 
    
# else:
    
#     average_mmd_train_val = cumulative_mmd_train_val / 10
#     print(f"Average MMD EEGPT Train-Val: {average_mmd_train_val}")

#     average_mmd_val_test = cumulative_mmd_val_test / 10
#     print(f"Average MMD EEGPT Val-Test: {average_mmd_val_test}") 

#     average_mmd_train_test = cumulative_mmd_train_test / 10
#     print(f"Average MMD EEGPT Train-Test: {average_mmd_train_test}")