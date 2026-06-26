import os
import sys
import glob
import csv
import mne
import concurrent.futures
import warnings
from pathlib import Path
from scipy import signal as scipy_signal

import numpy as np
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ==========================================
# 1. ICA Denoising Functions
# ==========================================

def _kurtosis(x):
    if x.size == 0:
        return 0.0
    mu4 = np.mean(x ** 4)
    var = np.var(x)
    if var == 0:
        return 0.0
    return (mu4 / (var ** 2)) - 3.0

def _identify_artifact_component_idx(sources, method='variance'):
    if method == 'variance':
        return int(np.argmax(np.var(sources, axis=0)))

    kurtoses = np.array([_kurtosis(sources[:, i]) for i in range(sources.shape[1])])
    if method == 'kurtosis_max':
        return int(np.argmax(np.abs(kurtoses)))
    if method == 'kurtosis_min':
        return int(np.argmin(np.abs(kurtoses)))
    raise ValueError(f'Unknown artifact_identify_method: {method}')

def _valid_n_components(n_components, n_samples, n_features):
    cap = min(n_samples, n_features)
    if n_components is None:
        return cap
    return int(max(1, min(n_components, cap)))

def _ica_denoise_single_trial(args):
    # Unpack the label along with the other arguments
    trial_idx, trial_matrix, label, n_components, random_state, max_iter, tol = args

    # Dynamically select the mathematical target based on the artifact label
    if label == 'eyem':
        artifact_identify_method = 'variance'
    else:
        artifact_identify_method = 'kurtosis_max'

    x = trial_matrix.T  
    n_comp = _valid_n_components(n_components, x.shape[0], x.shape[1])

    ica = FastICA(n_components=n_comp, random_state=random_state, max_iter=max_iter, tol=tol)
    try:
        sources = ica.fit_transform(x)
        artifact_idx = _identify_artifact_component_idx(sources, artifact_identify_method)
        sources[:, artifact_idx] = 0.0
        clean_x = ica.inverse_transform(sources)
    except Exception as e:
        # Failsafe: if ICA crashes on pathological data, return raw data
        clean_x = x

    return trial_idx, clean_x.T

def ica_denoise_multichannel_parallel(eeg_matrix, labels, n_components=None, random_state=0, max_iter=2000, tol=1e-4, max_workers=None):
    eeg_matrix = np.asarray(eeg_matrix)
    if eeg_matrix.ndim != 3:
        raise ValueError('eeg_matrix must be 3D: (n_trials, n_channels, n_timesteps)')

    n_trials = eeg_matrix.shape[0]
    denoised = np.zeros_like(eeg_matrix)
    
    # Bundle the specific label for each trial into the task
    tasks = [
        (i, eeg_matrix[i], labels[i], n_components, random_state, max_iter, tol)
        for i in range(n_trials)
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for trial_idx, clean_trial in executor.map(_ica_denoise_single_trial, tasks):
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
SAVE_FOLDER = Path("MetaEvaluationFramework/Data/EEGDenoiseNet/ICA")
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
                # Capture BOTH eyem and musc, keeping track of their specific label
                if label in ['eyem', 'musc']:
                    target_artifacts.append((start, end, label))
            except ValueError:
                continue
                
    # Merge all artifacts to find the absolute clean background gaps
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
    noisy_labels_list = [] # New list to store the labels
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

            # Extract mixed artifacts
            for start_sec, end_sec, label in artifact_segments:
                start_idx = int(start_sec * TARGET_FS)
                end_idx = int(end_sec * TARGET_FS)
                
                # Expand short artifacts to 2.0s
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
                        noisy_labels_list.append(label) # Save the label!

            # Extract clean background (with buffer zone to discard artifact bleed-over)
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

    return np.array(noisy_epochs_list), noisy_labels_list, np.array(clean_epochs_list)


# ==========================================
# 3. Execution Block
# ==========================================
if __name__ == '__main__':
    print(f"Scanning for EYEM and MUSC artifacts up to {MAX_TARGET_EPOCHS} epochs...")
    noiseEEG_test, noise_labels, EEG_clean_other_segment = extract_tuar_data_subset()

    # Quick diagnostic count
    eyem_count = noise_labels.count('eyem')
    musc_count = noise_labels.count('musc')
    print(f"Extracted {len(noiseEEG_test)} mixed artifacts ({eyem_count} eyem, {musc_count} musc) and {len(EEG_clean_other_segment)} clean background epochs.")

    if len(noiseEEG_test) > 0:
        print(f"Applying dynamic ICA Denoising using parallel processing...")
        
        # We pass the noise_labels array directly to the parallel denoiser
        clean_noiseEEG_test = ica_denoise_multichannel_parallel(
            noiseEEG_test, 
            labels=noise_labels,
            n_components=19,
            random_state=42,
            max_iter=2000 
        )

        print(f"Saving outputs to {SAVE_FOLDER}...")
        np.save(SAVE_FOLDER / 'denoised_test.npy', clean_noiseEEG_test)
        EEG_clean_other_segment = filter_clean_epochs(EEG_clean_other_segment)[:MAX_TARGET_EPOCHS]
        np.save(SAVE_FOLDER / 'clean_EEG_other_segment.npy', EEG_clean_other_segment)
        
        # Optional: Save the labels in case you need them for downstream benchmark analysis
        np.save(SAVE_FOLDER / 'noise_labels.npy', np.array(noise_labels))
        print("ICA Pipeline complete!")
    else:
        print("No valid data extracted. Check paths.")