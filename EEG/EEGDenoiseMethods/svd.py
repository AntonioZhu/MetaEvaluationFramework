import sys
from pathlib import Path
import concurrent.futures

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import MetaEvaluationFramework.EEG.EEGdenoiseNet.code.benchmark_networks.data_prepare as data_prepare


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
      - 2D: (n_trials, n_timesteps), typical EEGdenoiseNet prepared test matrix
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
        # For EEGdenoiseNet prepared test data (n_trials, n_timesteps),
        # use one global SVD over all trials so each trial remains independent in rows,
        # while artifact subspace is removed across the dataset.
        return _svd_remove_top_k(eeg_matrix, k)

    # 3D case: denoise each trial independently on (n_channels, n_timesteps)
    if mode != 'per_trial':
        raise ValueError("For 3D input, use mode='per_trial' or mode='auto'")

    n_trials = eeg_matrix.shape[0]
    denoised = np.zeros_like(eeg_matrix)
    tasks = [(i, eeg_matrix[i], k) for i in range(n_trials)]

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for trial_idx, clean_trial in executor.map(_denoise_single_trial, tasks):
            denoised[trial_idx] = clean_trial

    return denoised


if __name__ == '__main__':
    noise_type = 'EMG'  # or 'EOG'
    random_state = 42
    svd_k = 3

    save_folder = PROJECT_ROOT / 'MetaEvaluationFramework' / 'Data' / 'EEGDenoiseNet' / 'SVD'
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

    # EEGdenoiseNet prepared test data is 2D, so auto mode selects global SVD.
    clean_noiseEEG_test = svd_denoise(noiseEEG_test, k=svd_k, mode='auto')

    np.save(save_folder / f'denoised_test_k{svd_k}.npy', clean_noiseEEG_test)
    np.save(save_folder / f'test_std_VALUE_k{svd_k}.npy', test_std_VALUE)
    np.save(save_folder / f'clean_EEG_test_k{svd_k}.npy', EEG_test)

    print('Saved:', save_folder)
    print('denoised_test shape:', clean_noiseEEG_test.shape)
