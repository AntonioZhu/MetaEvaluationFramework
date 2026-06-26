import sys
from pathlib import Path

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import MetaEvaluationFramework.EEG.EEGdenoiseNet.code.benchmark_networks.data_prepare as data_prepare


def _validate_input(eeg_matrix):
    eeg_matrix = np.asarray(eeg_matrix)
    if eeg_matrix.ndim < 2:
        raise ValueError('eeg_matrix must be at least 2D: (..., timesteps)')
    return eeg_matrix


def smooth_fft_comb_filter(eeg_matrix, fs, f0, bandwidth=5.0):
    """
    Smooth Gaussian FFT comb filter.

    Supports:
    - 2D: (n_trials, n_timesteps)
    - 3D: (n_trials, n_channels, n_timesteps)
    """
    eeg_matrix = _validate_input(eeg_matrix)
    n_timepoints = eeg_matrix.shape[-1]

    x_fft = rfft(eeg_matrix, axis=-1)
    freqs = rfftfreq(n_timepoints, 1.0 / fs)

    filter_mask = np.ones_like(freqs)
    max_harmonic = int((fs / 2) // f0)
    sigma = max(bandwidth / 2.0, 1e-12)

    for k in range(1, max_harmonic + 1):
        target_f = k * f0
        notch = 1.0 - np.exp(-((freqs - target_f) ** 2) / (2.0 * sigma ** 2))
        filter_mask *= notch

    x_fft_filtered = x_fft * filter_mask
    x_clean = irfft(x_fft_filtered, n=n_timepoints, axis=-1)
    return x_clean


def hard_fft_comb_filter(eeg_matrix, fs, f0, bandwidth=5.0):
    """
    Hard-zero FFT comb filter.

    Supports:
    - 2D: (n_trials, n_timesteps)
    - 3D: (n_trials, n_channels, n_timesteps)
    """
    eeg_matrix = _validate_input(eeg_matrix)
    n_timepoints = eeg_matrix.shape[-1]

    x_fft = rfft(eeg_matrix, axis=-1)
    freqs = rfftfreq(n_timepoints, 1.0 / fs)

    max_harmonic = int((fs / 2) // f0)
    for k in range(1, max_harmonic + 1):
        target_f = k * f0
        idx_to_zero = np.where(
            (freqs >= target_f - bandwidth) & (freqs <= target_f + bandwidth)
        )[0]
        x_fft[..., idx_to_zero] = 0.0

    x_clean = irfft(x_fft, n=n_timepoints, axis=-1)
    return x_clean


if __name__ == '__main__':
    noise_type = 'EMG'  # or 'EOG'
    random_state = 42
    fs = 512
    stim_f0 = 50.0
    bandwidth = 5.0

    save_folder = PROJECT_ROOT / 'MetaEvaluationFramework' / 'Data' / 'EEGDenoiseNet' / 'FFTComb'
    save_folder.mkdir(parents=True, exist_ok=True)

    file_location = PROJECT_ROOT / 'EEGdenoiseNet' / 'data'
    if noise_type == 'EOG':
        eeg_all = np.load(file_location / 'EEG_all_epochs.npy')
        noise_all = np.load(file_location / 'EOG_all_epochs.npy')
    elif noise_type == 'EMG':
        eeg_all = np.load(file_location / 'EEG_all_epochs.npy')
        noise_all = np.load(file_location / 'EMG_all_epochs.npy')
    else:
        raise ValueError("noise_type must be 'EMG' or 'EOG'")

    (
        _noiseEEG_train,
        _EEG_train,
        _noiseEEG_val,
        _EEG_val,
        noiseEEG_test,
        EEG_test,
        test_std_VALUE,
    ) = data_prepare.prepare_data(
        EEG_all=eeg_all,
        noise_all=noise_all,
        combin_num=10,
        train_per=0.8,
        noise_type=noise_type,
        random_state=random_state,
    )

    smooth_clean = smooth_fft_comb_filter(noiseEEG_test, fs=fs, f0=stim_f0, bandwidth=bandwidth)
    hard_clean = hard_fft_comb_filter(noiseEEG_test, fs=fs, f0=stim_f0, bandwidth=bandwidth)

    np.save(save_folder / 'smooth_denoised_test.npy', smooth_clean)
    np.save(save_folder / 'hard_denoised_test.npy', hard_clean)
    np.save(save_folder / 'test_std_VALUE.npy', test_std_VALUE)
    np.save(save_folder / 'clean_EEG_test.npy', EEG_test)

    print('Saved:', save_folder)
    print('smooth_denoised_test shape:', smooth_clean.shape)
    print('hard_denoised_test shape:', hard_clean.shape)
