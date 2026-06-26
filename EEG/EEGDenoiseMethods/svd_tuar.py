import os
import glob
import csv
import sys
from pathlib import Path
import concurrent.futures

import mne
import numpy as np
from scipy import signal as scipy_signal

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ==========================================
# 1. SVD Denoising Functions
# ==========================================
def _svd_remove_top_k(matrix_2d, k):
    """Apply SVD on a 2D matrix and remove top-k singular values."""
    u, s, vt = np.linalg.svd(matrix_2d, full_matrices=False)
    k = int(max(0, min(k, s.shape[0])))
    if k > 0:
        s[:k] = 0
    return (u * s) @ vt


def _denoise_single_trial(args):
    """Worker for parallel per-trial SVD denoising."""
    trial_idx, trial_matrix, k = args
    return trial_idx, _svd_remove_top_k(trial_matrix, k)


def svd_denoise(eeg_matrix, k=1, mode='auto', max_workers=None):
    """
    SVD denoising for EEG matrices.

    Parameters:
    eeg_matrix (np.ndarray):
      - 2D: (n_trials, n_timesteps)
      - 3D: (n_trials, n_channels, n_timesteps)
    k (int): number of top singular values to remove
    mode (str):
      - 'auto': 2D -> global SVD, 3D -> per-trial SVD
      - 'global': only valid for 2D
      - 'per_trial': only valid for 3D
    max_workers (int|None): parallel workers for per-trial mode

    Returns:
    np.ndarray: denoised matrix with same shape as input
    """
    eeg_matrix = np.asarray(eeg_matrix)
    if eeg_matrix.ndim not in (2, 3):
        raise ValueError('eeg_matrix must be 2D or 3D')

    if mode == 'auto':
        mode = 'global' if eeg_matrix.ndim == 2 else 'per_trial'

    if eeg_matrix.ndim == 2:
        if mode != 'global':
            raise ValueError("For 2D input, use mode='global' or mode='auto'")
        return _svd_remove_top_k(eeg_matrix, k)

    if mode != 'per_trial':
        raise ValueError("For 3D input, use mode='per_trial' or mode='auto'")

    n_trials = eeg_matrix.shape[0]
    denoised = np.zeros_like(eeg_matrix)
    tasks = [(i, eeg_matrix[i], k) for i in range(n_trials)]

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for trial_idx, clean_trial in executor.map(_denoise_single_trial, tasks):
            denoised[trial_idx] = clean_trial

    return denoised


# ==========================================
# 2. TUAR Dataset Parsing & Extraction
# ==========================================
_TUAR_EDF_BASE = Path("/net/inltitan3.epfl.ch/scratch/Xiaoyong/tuh_eeg/tuh_eeg_artifact/v3.0.1/edf")
TUAR_DATASET_ROOTS = [
    _TUAR_EDF_BASE / "01_tcp_ar",
    _TUAR_EDF_BASE / "02_tcp_le",
    _TUAR_EDF_BASE / "03_tcp_ar_a",
]
SAVE_FOLDER = PROJECT_ROOT / "MetaEvaluationFramework" / "Data" / "TUAR" / "SVD"
SAVE_FOLDER.mkdir(parents=True, exist_ok=True)

TARGET_FS = 250
EPOCH_DURATION = 2.0
TARGET_CHANNELS = 19
EPOCH_SAMPLES = int(TARGET_FS * EPOCH_DURATION)
MAX_TARGET_EPOCHS = 2000
CLEAN_BUFFER_SEC = 1.0      # seconds trimmed from each side of clean gaps


def filter_clean_epochs(epochs, fs=TARGET_FS, ptp_thresh=200.0, hf_ratio_thresh=0.4,
                         trend_frac_thresh=0.3):
    """
    Removes residual-artifact epochs from the clean reference set using three quality filters:
    1. Peak-to-peak amplitude threshold: rejects epochs where any channel exceeds ptp_thresh µV.
       Absolute threshold avoids the feedback-loop problem of relative z-score filters, which
       can suppress normal EEG variability by selecting only the quietest epochs.
    2. High-frequency power ratio: rejects epochs where EMG-band power (30-100 Hz)
       exceeds hf_ratio_thresh fraction of total power (catches residual muscle artifact).
    3. Linear drift rejection: rejects epochs dominated by a slow DC baseline drift.
       Computes the fraction of variance remaining after linear detrending (median over
       channels); epochs below trend_frac_thresh are mostly a straight-line ramp, not EEG.

    epochs: (N, n_channels, n_samples)
    Returns a filtered subset of epochs.
    """
    n = len(epochs)
    if n == 0:
        return epochs

    # --- Filter 1: absolute peak-to-peak amplitude per channel ---
    ptp = epochs.max(axis=2) - epochs.min(axis=2)  # (N, C)
    mask_ptp = ptp.max(axis=1) < ptp_thresh         # (N,)

    # --- Filter 2: EMG-band power ratio (30-100 Hz) ---
    n_samples = epochs.shape[2]
    freqs, psd = scipy_signal.welch(
        epochs.reshape(-1, n_samples), fs=fs, nperseg=min(n_samples, fs)
    )  # psd: (N*C, F)
    psd = psd.reshape(n, epochs.shape[1], -1)                           # (N, C, F)
    psd_mean = psd.mean(axis=1)                                         # (N, F)
    hf_mask = (freqs >= 30) & (freqs <= 100)
    hf_ratio = psd_mean[:, hf_mask].sum(axis=1) / (psd_mean.sum(axis=1) + 1e-12)
    mask_hf = hf_ratio < hf_ratio_thresh

    # --- Filter 3: linear drift rejection ---
    detrended   = scipy_signal.detrend(epochs, axis=2)                  # (N, C, T)
    orig_var    = np.var(epochs,    axis=2) + 1e-12                     # (N, C)
    det_var     = np.var(detrended, axis=2)                             # (N, C)
    trend_frac  = np.median(det_var / orig_var, axis=1)                 # (N,) median over channels
    mask_trend  = trend_frac >= trend_frac_thresh

    keep = np.where(mask_ptp & mask_hf & mask_trend)[0]
    print(f"  filter_clean_epochs: kept {len(keep)}/{n} epochs "
          f"({100 * len(keep) / n:.1f}%) after quality filtering")
    return epochs[keep]


def parse_tuar_csv_and_get_segments(csv_path, total_duration):
    all_artifacts = []
    target_artifacts = []

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].startswith('#') or row[0].lower() == 'channel' or len(row) < 4:
                continue
            try:
                start = float(row[1])
                end = float(row[2])
                label = row[3].strip().lower()

                all_artifacts.append((start, end))
                if label in ['eyem', 'musc']:
                    target_artifacts.append((start, end, label))
            except ValueError:
                continue

    if not all_artifacts:
        return [], [(0.0, total_duration)]

    all_artifacts.sort(key=lambda x: x[0])
    merged_all = [all_artifacts[0]]
    for current_start, current_end in all_artifacts[1:]:
        last_start, last_end = merged_all[-1]
        if current_start <= last_end:
            merged_all[-1] = (last_start, max(last_end, current_end))
        else:
            merged_all.append((current_start, current_end))

    clean_gaps = []
    last_clean_start = 0.0
    for art_start, art_end in merged_all:
        if art_start > last_clean_start:
            clean_gaps.append((last_clean_start, art_start))
        last_clean_start = max(last_clean_start, art_end)

    if last_clean_start < total_duration:
        clean_gaps.append((last_clean_start, total_duration))

    return target_artifacts, clean_gaps


def extract_tuar_data_subset():
    noisy_epochs_list = []
    noisy_labels_list = []
    clean_epochs_list = []

    edf_files = []
    for _root in TUAR_DATASET_ROOTS:
        edf_files += glob.glob(str(_root / "**" / "*.edf"), recursive=True)
        edf_files += glob.glob(str(_root / "**" / "*.EDF"), recursive=True)

    for edf_path in edf_files:
        if len(noisy_epochs_list) >= MAX_TARGET_EPOCHS:
            break

        csv_path = edf_path.replace('.edf', '.csv').replace('.EDF', '.csv')
        if not os.path.exists(csv_path):
            continue

        try:
            raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)

            if raw.info['sfreq'] != TARGET_FS or len(raw.ch_names) < TARGET_CHANNELS:
                continue

            total_duration = raw.times[-1]
            artifact_segments, clean_segments = parse_tuar_csv_and_get_segments(csv_path, total_duration)
            data = raw.get_data()[:TARGET_CHANNELS, :] * 1e6

            for start_sec, end_sec, label in artifact_segments:
                start_idx = int(start_sec * TARGET_FS)
                end_idx = int(end_sec * TARGET_FS)

                if end_idx - start_idx < EPOCH_SAMPLES:
                    center_idx = (start_idx + end_idx) // 2
                    start_idx = max(0, center_idx - (EPOCH_SAMPLES // 2))
                    end_idx = start_idx + EPOCH_SAMPLES
                    if end_idx > data.shape[1]:
                        end_idx = data.shape[1]
                        start_idx = max(0, end_idx - EPOCH_SAMPLES)

                for i in range(start_idx, end_idx - EPOCH_SAMPLES + 1, EPOCH_SAMPLES):
                    if len(noisy_epochs_list) < MAX_TARGET_EPOCHS:
                        noisy_epochs_list.append(data[:, i:i + EPOCH_SAMPLES])
                        noisy_labels_list.append(label)

            for start_sec, end_sec in clean_segments:
                start_sec_buf = start_sec + CLEAN_BUFFER_SEC
                end_sec_buf = end_sec - CLEAN_BUFFER_SEC
                if end_sec_buf - start_sec_buf < EPOCH_DURATION:
                    continue
                start_idx, end_idx = int(start_sec_buf * TARGET_FS), int(end_sec_buf * TARGET_FS)
                for i in range(start_idx, end_idx - EPOCH_SAMPLES + 1, EPOCH_SAMPLES):
                    clean_epochs_list.append(data[:, i:i + EPOCH_SAMPLES])

        except Exception:
            continue

    return np.array(noisy_epochs_list), noisy_labels_list, np.array(clean_epochs_list)


# ==========================================
# 3. Execution Block (TUAR pipeline)
# ==========================================
if __name__ == '__main__':
    svd_k = 3

    print(f"Scanning for EYEM and MUSC artifacts up to {MAX_TARGET_EPOCHS} epochs...")
    noiseEEG_test, noise_labels, EEG_clean_other_segment = extract_tuar_data_subset()

    eyem_count = noise_labels.count('eyem')
    musc_count = noise_labels.count('musc')
    print(f"Extracted {len(noiseEEG_test)} mixed artifacts ({eyem_count} eyem, {musc_count} musc) and {len(EEG_clean_other_segment)} clean background epochs.")

    if len(noiseEEG_test) > 0:
        print("Applying SVD denoising using parallel per-trial processing...")
        clean_noiseEEG_test = svd_denoise(
            noiseEEG_test,
            k=svd_k,
            mode='per_trial'
        )

        print(f"Saving outputs to {SAVE_FOLDER}...")
        np.save(SAVE_FOLDER / 'noisy_test.npy', noiseEEG_test)  # exact 2000 artifact epochs
        np.save(SAVE_FOLDER / f'denoised_test_k{svd_k}.npy', clean_noiseEEG_test)
        EEG_clean_other_segment = filter_clean_epochs(EEG_clean_other_segment)[:MAX_TARGET_EPOCHS]
        np.save(SAVE_FOLDER / 'clean_EEG_other_segment.npy', EEG_clean_other_segment)
        np.save(SAVE_FOLDER / 'noise_labels.npy', np.array(noise_labels))
        print("SVD Pipeline complete!")
    else:
        print("No valid data extracted. Check paths.")