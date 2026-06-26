import os
import glob
import csv
import mne
import pywt
import numpy as np
from pathlib import Path
from scipy import signal as scipy_signal

# ==========================================
# 1. DWT Denoising Functions
# ==========================================

def dwt_denoise_1d(noisy_signal, wavelet='db4', level=4):
    """Single channel DWT denoise"""
    coeffs = pywt.wavedec(noisy_signal, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    uthresh = sigma * np.sqrt(2 * np.log(len(noisy_signal)))
    denoised_coeffs = [coeffs[0]] + [pywt.threshold(c, value=uthresh, mode='soft') for c in coeffs[1:]]
    clean_signal = pywt.waverec(denoised_coeffs, wavelet)
    return clean_signal[:len(noisy_signal)]

def multichannel_dwt_denoise(eeg_matrix, wavelet='db4', level=4):
    """Multi-channel DWT denoise"""
    eeg_matrix = np.asarray(eeg_matrix)
    if eeg_matrix.ndim < 2:
        raise ValueError('eeg_matrix must be at least 2D: (..., timesteps)')

    original_shape = eeg_matrix.shape
    timesteps = original_shape[-1]
    flattened = eeg_matrix.reshape(-1, timesteps)

    denoised_flattened = np.apply_along_axis(
        lambda x: dwt_denoise_1d(x, wavelet, level),
        axis=1,
        arr=flattened
    )
    return denoised_flattened.reshape(original_shape)

# ==========================================
# 2. TUAR Dataset Parsing & Preparation
# ==========================================

# ABSOLUTE PATHS - Replace these with your actual system paths
_TUAR_EDF_BASE = Path("/net/inltitan3.epfl.ch/scratch/Xiaoyong/tuh_eeg/tuh_eeg_artifact/v3.0.1/edf")
TUAR_DATASET_ROOTS = [
    _TUAR_EDF_BASE / "01_tcp_ar",
    _TUAR_EDF_BASE / "02_tcp_le",
    _TUAR_EDF_BASE / "03_tcp_ar_a",
]
SAVE_FOLDER = Path("MetaEvaluationFramework/Data/TUAR/DWT")
SAVE_FOLDER.mkdir(parents=True, exist_ok=True)

# Hyperparameters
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
    """
    Parses the TUAR CSV, extracts artifact times, and calculates clean background gaps.
    TUAR format: channel, start_time, stop_time, label, confidence
    """
    artifacts = []
    
    # 1. Read the artifact segments
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            # Skip comments, headers, or malformed rows
            if not row or row[0].startswith('#') or row[0].lower() == 'channel' or len(row) < 4:
                continue
            try:
                # In TUAR CSV: row[1] is start, row[2] is stop
                start = float(row[1])
                end = float(row[2])
                artifacts.append((start, end))
            except ValueError:
                continue
                
    # 2. Merge overlapping artifacts across all channels
    if not artifacts:
        # If no artifacts, the whole file is clean background
        return [], [(0.0, total_duration)]
        
    # Sort by start time
    artifacts.sort(key=lambda x: x[0])
    merged_artifacts = [artifacts[0]]
    
    for current_start, current_end in artifacts[1:]:
        last_start, last_end = merged_artifacts[-1]
        if current_start <= last_end: # Overlap found
            merged_artifacts[-1] = (last_start, max(last_end, current_end))
        else:
            merged_artifacts.append((current_start, current_end))
            
    # 3. Calculate clean gaps (background) by inverting the artifact timeline
    clean_gaps = []
    last_clean_start = 0.0
    
    for art_start, art_end in merged_artifacts:
        if art_start > last_clean_start:
            clean_gaps.append((last_clean_start, art_start))
        last_clean_start = max(last_clean_start, art_end)
        
    if last_clean_start < total_duration:
        clean_gaps.append((last_clean_start, total_duration))
        
    return merged_artifacts, clean_gaps

def extract_tuar_data_subset():
    noisy_epochs_list = []
    clean_epochs_list = []
    
    # 1. Check if files are being found at all
    print(f"\n--- DIAGNOSTICS ---")
    print(f"Searching in: {TUAR_DATASET_ROOTS}")
    edf_files = []
    for _root in TUAR_DATASET_ROOTS:
        edf_files += glob.glob(str(_root / "**" / "*.edf"), recursive=True)
        edf_files += glob.glob(str(_root / "**" / "*.EDF"), recursive=True)
    print(f"Found {len(edf_files)} .edf files total.")

    if len(edf_files) == 0:
        print("CRITICAL ERROR: No EDF files found. Please check your TUAR_DATASET_ROOTS paths!")
        return np.array([]), np.array([])

    for edf_path in edf_files:
        if len(noisy_epochs_list) >= MAX_TARGET_EPOCHS:
            break

        # 2. Check for missing CSVs
        csv_path = edf_path.replace('.edf', '.csv')
        if not os.path.exists(csv_path):
            print(f"Skipped: No matching CSV for {os.path.basename(edf_path)}")
            continue
            
        try:
            raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
            
            # 3. Check Sampling Rate
            if raw.info['sfreq'] != TARGET_FS:
                print(f"Skipped: {os.path.basename(edf_path)} has sfreq {raw.info['sfreq']}Hz (Target is {TARGET_FS}Hz)")
                continue

            # 4. Check Channels
            if len(raw.ch_names) < TARGET_CHANNELS:
                print(f"Skipped: {os.path.basename(edf_path)} only has {len(raw.ch_names)} channels (Target is {TARGET_CHANNELS})")
                continue

            total_duration = raw.times[-1]
            artifact_segments, clean_segments = parse_tuar_csv_and_get_segments(csv_path, total_duration)

            # 5. Check segment extraction
            if not artifact_segments and not clean_segments:
                print(f"Skipped: {os.path.basename(csv_path)} yielded 0 valid segments.")
                continue

            # Load data if checks passed
            data = raw.get_data()[:TARGET_CHANNELS, :] * 1e6
            extracted_noisy = 0
            extracted_clean = 0

            # Extract Artifacts
            for start_sec, end_sec in artifact_segments:
                start_idx, end_idx = int(start_sec * TARGET_FS), int(end_sec * TARGET_FS)
                for i in range(start_idx, end_idx - EPOCH_SAMPLES + 1, EPOCH_SAMPLES):
                    if len(noisy_epochs_list) < MAX_TARGET_EPOCHS:
                        noisy_epochs_list.append(data[:, i:i + EPOCH_SAMPLES])
                        extracted_noisy += 1

            # Extract Clean (with buffer zone to discard artifact bleed-over at boundaries)
            for start_sec, end_sec in clean_segments:
                start_sec_buf = start_sec + CLEAN_BUFFER_SEC
                end_sec_buf = end_sec - CLEAN_BUFFER_SEC
                if end_sec_buf - start_sec_buf < EPOCH_DURATION:
                    continue
                start_idx, end_idx = int(start_sec_buf * TARGET_FS), int(end_sec_buf * TARGET_FS)
                for i in range(start_idx, end_idx - EPOCH_SAMPLES + 1, EPOCH_SAMPLES):
                    clean_epochs_list.append(data[:, i:i + EPOCH_SAMPLES])
                    extracted_clean += 1
            
            print(f"Success: {os.path.basename(edf_path)} -> Extracted {extracted_noisy} artifacts, {extracted_clean} clean epochs.")

        except Exception as e:
            print(f"Failed processing {os.path.basename(edf_path)} due to error: {e}")
            continue

    print(f"-------------------\n")
    return np.array(noisy_epochs_list), np.array(clean_epochs_list)

print("--- FILE SYSTEM TEST ---")
for _test_path in TUAR_DATASET_ROOTS:
    print(f"  {_test_path}: exists={_test_path.exists()}")
# Execution Block
print(f"Starting Extraction Pipeline...")
noiseEEG_test, EEG_clean_other_segment = extract_tuar_data_subset()

print(f"Extracted {len(noiseEEG_test)} artifact epochs and {len(EEG_clean_other_segment)} clean background epochs.")

if len(noiseEEG_test) > 0:
    print("Applying DWT Denoising to artifact segments...")
    clean_noiseEEG_test = multichannel_dwt_denoise(noiseEEG_test, wavelet='db4', level=4)

    print(f"Saving outputs to {SAVE_FOLDER}...")
    np.save(SAVE_FOLDER / 'denoised_test.npy', clean_noiseEEG_test)
    EEG_clean_other_segment = filter_clean_epochs(EEG_clean_other_segment)[:MAX_TARGET_EPOCHS]
    np.save(SAVE_FOLDER / 'clean_EEG_other_segment.npy', EEG_clean_other_segment)
    print("Process complete!")

    