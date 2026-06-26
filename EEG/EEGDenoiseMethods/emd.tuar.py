import os
import glob
import csv
import mne
import numpy as np
import concurrent.futures
from PyEMD import EMD
from pathlib import Path
from scipy import signal as scipy_signal

# ==========================================
# 1. EMD Denoising Functions
# ==========================================

def emd_denoise_1d(args):
    """
    Single channel EMD denoise. 
    args: (channel_index, noisy_signal, noise_type)
    """
    ch_idx, noisy_signal, noise_type = args
    emd = EMD()
    
    # CORRECTED: Changed max_imfa to max_imf
    imfs = emd.emd(noisy_signal, max_imf=5) 
    
    if len(imfs) <= 2:
        return ch_idx, noisy_signal 
        
    if noise_type == 'EMG':
        # Drop IMF1 (High frequency)
        denoised_signal = np.sum(imfs[1:], axis=0)
    elif noise_type == 'EOG':
        # Drop last IMF (Low frequency)
        denoised_signal = np.sum(imfs[:-1], axis=0)
    else:
        denoised_signal = noisy_signal
        
    return ch_idx, denoised_signal

def multichannel_emd_denoise_parallel(eeg_matrix, noise_type='EMG', max_workers=None):
    """Multi-channel EMD Denoising using Multiprocessing"""
    eeg_matrix = np.asarray(eeg_matrix)
    if eeg_matrix.ndim < 2:
        raise ValueError('eeg_matrix must be at least 2D: (..., timesteps)')

    original_shape = eeg_matrix.shape
    timesteps = original_shape[-1]
    flattened = eeg_matrix.reshape(-1, timesteps)
    denoised_flattened = np.zeros_like(flattened)

    tasks = [(i, flattened[i, :], noise_type) for i in range(flattened.shape[0])]

    # Use ProcessPoolExecutor for parallel CPU processing
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = executor.map(emd_denoise_1d, tasks)

        for series_idx, clean_signal in results:
            denoised_flattened[series_idx, :] = clean_signal

    return denoised_flattened.reshape(original_shape)

# ==========================================
# 2. TUAR Dataset Parsing & Preparation
# ==========================================

# ABSOLUTE PATHS - Replace these with your actual paths
_TUAR_EDF_BASE = Path("/net/inltitan3.epfl.ch/scratch/Xiaoyong/tuh_eeg/tuh_eeg_artifact/v3.0.1/edf")
TUAR_DATASET_ROOTS = [
    _TUAR_EDF_BASE / "01_tcp_ar",
    _TUAR_EDF_BASE / "02_tcp_le",
    _TUAR_EDF_BASE / "03_tcp_ar_a",
]
SAVE_FOLDER = Path("MetaEvaluationFramework/Data/TUAR/EMD")

# Hyperparameters
TARGET_FS = 250             
EPOCH_DURATION = 2.0        
TARGET_CHANNELS = 19        
EPOCH_SAMPLES = int(TARGET_FS * EPOCH_DURATION)
MAX_TARGET_EPOCHS = 500  # Lowered slightly for EMD as it is highly CPU intensive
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

# Map TUAR labels to your script's noise types
# 'musc' -> EMG, 'eyem' -> EOG
TARGET_ARTIFACT_LABEL = 'musc' 
EMD_NOISE_TYPE = 'EMG'

def parse_tuar_csv_and_get_segments(csv_path, total_duration, target_label='musc'):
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
                
                # Only collect our target artifact for denoising
                if label == target_label:
                    target_artifacts.append((start, end))
                    
            except ValueError:
                continue
                
    # Merge ALL artifacts to accurately find truly clean background gaps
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
        
    # Merge TARGET artifacts for extraction
    if not target_artifacts:
        return [], clean_gaps
        
    target_artifacts.sort(key=lambda x: x[0])
    merged_target = [target_artifacts[0]]
    for current_start, current_end in target_artifacts[1:]:
        last_start, last_end = merged_target[-1]
        if current_start <= last_end:
            merged_target[-1] = (last_start, max(last_end, current_end))
        else:
            merged_target.append((current_start, current_end))
            
    return merged_target, clean_gaps

def extract_tuar_data_subset():
    noisy_epochs_list = []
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
            artifact_segments, clean_segments = parse_tuar_csv_and_get_segments(csv_path, total_duration, TARGET_ARTIFACT_LABEL)

            if artifact_segments or clean_segments:
                data = raw.get_data()[:TARGET_CHANNELS, :] * 1e6

                for start_sec, end_sec in artifact_segments:
                    start_idx, end_idx = int(start_sec * TARGET_FS), int(end_sec * TARGET_FS)
                    for i in range(start_idx, end_idx - EPOCH_SAMPLES + 1, EPOCH_SAMPLES):
                        if len(noisy_epochs_list) < MAX_TARGET_EPOCHS:
                            noisy_epochs_list.append(data[:, i:i + EPOCH_SAMPLES])

                for start_sec, end_sec in clean_segments:
                    start_sec_buf = start_sec + CLEAN_BUFFER_SEC
                    end_sec_buf = end_sec - CLEAN_BUFFER_SEC
                    if end_sec_buf - start_sec_buf < EPOCH_DURATION:
                        continue
                    start_idx, end_idx = int(start_sec_buf * TARGET_FS), int(end_sec_buf * TARGET_FS)
                    for i in range(start_idx, end_idx - EPOCH_SAMPLES + 1, EPOCH_SAMPLES):
                        clean_epochs_list.append(data[:, i:i + EPOCH_SAMPLES])
                            
        except Exception as e:
            continue

    return np.array(noisy_epochs_list), np.array(clean_epochs_list)

# ==========================================
# 3. Execution Block
# ==========================================
# CRITICAL: Windows and cross-platform multiprocessing requires __name__ == '__main__'
if __name__ == '__main__':
    SAVE_FOLDER.mkdir(parents=True, exist_ok=True)

    print(f"Scanning for {TARGET_ARTIFACT_LABEL.upper()} artifacts and clean background...")
    noiseEEG_test, EEG_clean_other_segment = extract_tuar_data_subset()

    print(f"Extracted {len(noiseEEG_test)} {TARGET_ARTIFACT_LABEL} epochs and {len(EEG_clean_other_segment)} clean background epochs.")

    if len(noiseEEG_test) > 0:
        print(f"Applying EMD Denoising (Type: {EMD_NOISE_TYPE}) using parallel processing...")
        # Note: Set max_workers to a sensible number if your server has many cores, to prevent memory crashes
        clean_noiseEEG_test = multichannel_emd_denoise_parallel(noiseEEG_test, noise_type=EMD_NOISE_TYPE)

        print(f"Saving outputs to {SAVE_FOLDER}...")
        np.save(SAVE_FOLDER / 'denoised_test.npy', clean_noiseEEG_test)
        EEG_clean_other_segment = filter_clean_epochs(EEG_clean_other_segment)[:MAX_TARGET_EPOCHS]
        np.save(SAVE_FOLDER / 'clean_EEG_other_segment.npy', EEG_clean_other_segment)
        print("EMD Pipeline complete!")
    else:
        print("No valid data extracted.")