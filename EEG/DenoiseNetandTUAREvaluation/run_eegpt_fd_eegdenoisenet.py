"""Compute EEGPT FD on EEGDenoiseNet data.

Resamples all EEGDenoiseNet signals (512 Hz, 512 samples) to 250 Hz
and pairs consecutive 1-s clips into 2-s (500-sample) windows so they
match the EEGPT model's expected input size (img_size=[19, 500]).
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import importlib.util
spec = importlib.util.spec_from_file_location(
    "FD_all_embeddings", SCRIPT_DIR / "FD_all_embeddings.py")
fd_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fd_mod)

embedding_eegpt = fd_mod.embedding_eegpt
compute_statistics_gpu = fd_mod.compute_statistics_gpu
calculate_fd_gpu_exact = fd_mod.calculate_fd_gpu_exact
standardize_to_baseline = fd_mod.standardize_to_baseline

import torch


def resample_and_pair(data):
    """512 Hz (512 samples) -> 250 Hz (250 samples) -> pair into 500 samples."""
    resampled = resample_poly(data, up=125, down=256, axis=1).astype(np.float32)
    n_pairs = resampled.shape[0] // 2
    paired = np.concatenate(
        [resampled[:2 * n_pairs:2], resampled[1:2 * n_pairs:2]], axis=1
    )
    return paired


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    data_root = PROJECT_ROOT / 'Data' / 'EEGDenoiseNet'
    result_root = PROJECT_ROOT / 'EEG' / 'EEGdenoiseNet' / 'results'

    # Load clean reference
    clean = np.load(data_root / 'DWT' / 'clean_EEG_test.npy')
    raw_noisy = np.load(data_root / 'DWT' / 'clean_test_raw.npy')

    # Load available denoised methods
    methods = {}
    candidates = [
        ('DWT', data_root / 'DWT' / 'denoised_test.npy'),
        ('EMD', data_root / 'EMD' / 'denoised_test.npy'),
        ('ICA', data_root / 'ICA' / 'denoised_test.npy'),
        ('SVD_k3', data_root / 'SVD' / 'denoised_test_k3.npy'),
        ('Complex_CNN', result_root / 'EMG_Complex_CNN' / '1' / 'nn_output' / 'Denoiseoutput_test.npy'),
        ('RNN_lstm', result_root / 'EMG_RNN_lstm' / '1' / 'nn_output' / 'Denoiseoutput_test.npy'),
        ('UNet_1D', result_root / 'UNet_1D' / '1' / 'nn_output' / 'Denoiseoutput_test.npy'),
    ]
    for name, path in candidates:
        if path.exists():
            d = np.load(path)
            if d.ndim == 2 and d.shape[1] == 512:
                methods[name] = d
            else:
                print(f'[SKIP] {name}: unexpected shape {d.shape}')
        else:
            print(f'[MISSING] {name}: {path}')

    # Resample and pair all data
    clean_paired = resample_and_pair(clean)
    raw_paired = resample_and_pair(raw_noisy)
    methods_paired = {k: resample_and_pair(v) for k, v in methods.items()}

    # Align sample counts
    min_n = min(clean_paired.shape[0], raw_paired.shape[0],
                *[v.shape[0] for v in methods_paired.values()])
    clean_paired = clean_paired[:min_n]
    raw_paired = raw_paired[:min_n]
    methods_paired = {k: v[:min_n] for k, v in methods_paired.items()}

    # Standardize
    clean_mean = np.mean(clean_paired)
    clean_std = np.std(clean_paired)
    clean_stdzd = standardize_to_baseline(clean_paired, clean_mean, clean_std)
    raw_stdzd = standardize_to_baseline(raw_paired, clean_mean, clean_std)
    methods_stdzd = {k: standardize_to_baseline(v, clean_mean, clean_std)
                     for k, v in methods_paired.items()}

    # Compute FD
    print('Running extractor: EEGPT')
    emb_clean = embedding_eegpt(clean_stdzd, device)
    mu_c, sig_c = compute_statistics_gpu(
        torch.tensor(emb_clean, dtype=torch.float32, device=device))

    emb_raw = embedding_eegpt(raw_stdzd, device)
    mu_r, sig_r = compute_statistics_gpu(
        torch.tensor(emb_raw, dtype=torch.float32, device=device))
    fd_raw = calculate_fd_gpu_exact(mu_c, sig_c, mu_r, sig_r)
    print(f'FD EEGPT Clean-raw = {fd_raw:.4f}')

    for mname, arr in methods_stdzd.items():
        emb = embedding_eegpt(arr, device)
        mu_m, sig_m = compute_statistics_gpu(
            torch.tensor(emb, dtype=torch.float32, device=device))
        fd = calculate_fd_gpu_exact(mu_c, sig_c, mu_m, sig_m)
        print(f'FD EEGPT Clean-{mname} = {fd:.4f}')

    print('Done.')


if __name__ == '__main__':
    main()
