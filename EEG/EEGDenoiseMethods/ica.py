import sys
from pathlib import Path
import concurrent.futures

import numpy as np
from sklearn.decomposition import FastICA

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import MetaEvaluationFramework.EEG.EEGdenoiseNet.code.benchmark_networks.data_prepare as data_prepare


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


def _ica_denoise_2d_global(x_2d, n_components=None, artifact_identify_method='variance', random_state=0, max_iter=1000, tol=1e-4):
    x_2d = np.asarray(x_2d)
    if x_2d.ndim != 2:
        raise ValueError('x_2d must be 2D')

    n_comp = _valid_n_components(n_components, x_2d.shape[0], x_2d.shape[1])
    ica = FastICA(n_components=n_comp, random_state=random_state, max_iter=max_iter, tol=tol)
    sources = ica.fit_transform(x_2d)
    artifact_idx = _identify_artifact_component_idx(sources, artifact_identify_method)
    sources[:, artifact_idx] = 0.0
    return ica.inverse_transform(sources)


def _ica_denoise_single_trial(args):
    trial_idx, trial_matrix, n_components, artifact_identify_method, random_state, max_iter, tol = args

    # trial_matrix: (n_channels, n_timesteps)
    x = trial_matrix.T  # (n_timesteps, n_channels)
    n_comp = _valid_n_components(n_components, x.shape[0], x.shape[1])

    ica = FastICA(n_components=n_comp, random_state=random_state, max_iter=max_iter, tol=tol)
    sources = ica.fit_transform(x)
    artifact_idx = _identify_artifact_component_idx(sources, artifact_identify_method)
    sources[:, artifact_idx] = 0.0
    clean_x = ica.inverse_transform(sources)

    return trial_idx, clean_x.T


def ica_denoise(eeg_matrix, n_components=None, artifact_identify_method='variance', mode='auto', random_state=0, max_iter=1000, tol=1e-4, max_workers=None):
    """
    ICA denoising for EEG matrices.

    Parameters:
    eeg_matrix (np.ndarray):
      - 2D: (n_trials, n_timesteps)
      - 3D: (n_trials, n_channels, n_timesteps)
    mode (str):
      - 'auto': 2D -> global, 3D -> per_trial
      - 'global': only valid for 2D
      - 'per_trial': only valid for 3D
    """
    eeg_matrix = np.asarray(eeg_matrix)
    if eeg_matrix.ndim not in (2, 3):
        raise ValueError('eeg_matrix must be 2D or 3D')

    if mode == 'auto':
        mode = 'global' if eeg_matrix.ndim == 2 else 'per_trial'

    if eeg_matrix.ndim == 2:
        if mode != 'global':
            raise ValueError("For 2D input, use mode='global' or mode='auto'")
        return _ica_denoise_2d_global(
            eeg_matrix,
            n_components=n_components,
            artifact_identify_method=artifact_identify_method,
            random_state=random_state,
            max_iter=max_iter,
            tol=tol,
        )

    if mode != 'per_trial':
        raise ValueError("For 3D input, use mode='per_trial' or mode='auto'")

    n_trials = eeg_matrix.shape[0]
    denoised = np.zeros_like(eeg_matrix)
    tasks = [
        (i, eeg_matrix[i], n_components, artifact_identify_method, random_state, max_iter, tol)
        for i in range(n_trials)
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for trial_idx, clean_trial in executor.map(_ica_denoise_single_trial, tasks):
            denoised[trial_idx] = clean_trial

    return denoised


if __name__ == '__main__':
    noise_type = 'EMG'  # or 'EOG'
    random_state = 42
    n_components = 20
    artifact_identify_method = 'variance'  # variance | kurtosis_max | kurtosis_min

    save_folder = PROJECT_ROOT / 'Data' / 'EEGDenoiseNet' / 'ICA'
    save_folder.mkdir(parents=True, exist_ok=True)

    file_location = PROJECT_ROOT / 'EEG' / 'EEGdenoiseNet' / 'data'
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

    clean_noiseEEG_test = ica_denoise(
        noiseEEG_test,
        n_components=n_components,
        artifact_identify_method=artifact_identify_method,
        mode='auto',
        random_state=random_state,
    )

    np.save(save_folder / 'denoised_test.npy', clean_noiseEEG_test)
    np.save(save_folder / 'test_std_VALUE.npy', test_std_VALUE)
    np.save(save_folder / 'clean_EEG_test.npy', EEG_test)

    print('Saved:', save_folder)
    print('denoised_test shape:', clean_noiseEEG_test.shape)
