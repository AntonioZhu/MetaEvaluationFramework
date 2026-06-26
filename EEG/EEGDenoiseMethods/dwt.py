import pywt
import numpy as np
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import MetaEvaluationFramework.EEG.EEGdenoiseNet.code.benchmark_networks.data_prepare as data_prepare

def dwt_denoise_1d(noisy_signal, wavelet='db4', level=4):
    """单通道 DWT 降噪 (复用之前的逻辑)"""
    coeffs = pywt.wavedec(noisy_signal, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    uthresh = sigma * np.sqrt(2 * np.log(len(noisy_signal)))
    denoised_coeffs = [coeffs[0]] + [pywt.threshold(c, value=uthresh, mode='soft') for c in coeffs[1:]]
    clean_signal = pywt.waverec(denoised_coeffs, wavelet)
    return clean_signal[:len(noisy_signal)]

def multichannel_dwt_denoise(eeg_matrix, wavelet='db4', level=4):
    """
    多通道 DWT 降噪
    
    参数:
    eeg_matrix (np.ndarray): 形状为 (n_trials, n_channels, n_timesteps) 的多通道 EEG 数据
    
    返回:
    np.ndarray: 降噪后的多通道数据，形状相同
    """
    eeg_matrix = np.asarray(eeg_matrix)
    if eeg_matrix.ndim < 2:
        raise ValueError('eeg_matrix must be at least 2D: (..., timesteps)')

    # 将前面的维度展平，只沿最后一维(时间维)做 1D DWT，再恢复原形状。
    original_shape = eeg_matrix.shape
    timesteps = original_shape[-1]
    flattened = eeg_matrix.reshape(-1, timesteps)

    denoised_flattened = np.apply_along_axis(
        lambda x: dwt_denoise_1d(x, wavelet, level),
        axis=1,
        arr=flattened
    )
    return denoised_flattened.reshape(original_shape)

# 示例：模拟 19个通道，每个通道 512 个采样点的数据
# fake_multichannel_eeg = np.random.randn(19, 512)
# clean_multichannel_eeg = multichannel_dwt_denoise(fake_multichannel_eeg)

noise_type = 'EMG'  # 或 'EOG'
random_state = 42
save_folder = PROJECT_ROOT / 'MetaEvaluationFramework' / 'Data' / 'EEGDenoiseNet' / 'DWT'  # 结果保存路径
save_folder.mkdir(parents=True, exist_ok=True)

file_location = PROJECT_ROOT / 'EEGdenoiseNet' / 'data'
if noise_type == 'EOG':
  EEG_all = np.load(file_location / 'EEG_all_epochs.npy')
  noise_all = np.load(file_location / 'EOG_all_epochs.npy')
elif noise_type == 'EMG':
  EEG_all = np.load(file_location / 'EEG_all_epochs.npy')
  noise_all = np.load(file_location / 'EMG_all_epochs.npy')

noiseEEG_train, EEG_train, noiseEEG_val, EEG_val, noiseEEG_test, EEG_test, test_std_VALUE = data_prepare.prepare_data(EEG_all = EEG_all, noise_all = noise_all, combin_num = 10, train_per = 0.8, noise_type = noise_type, random_state=random_state)
clean_noiseEEG_test = multichannel_dwt_denoise(noiseEEG_test)
np.save(save_folder / 'denoised_test.npy', clean_noiseEEG_test)
np.save(save_folder / 'test_std_VALUE.npy', test_std_VALUE)
np.save(save_folder / 'clean_EEG_test.npy', EEG_test)


# (noisy_train, clean_train, 
#  noisy_val, clean_val, 
#  noisy_test, clean_test, 
#  std_val, 
#  clean_train_raw, clean_val_raw, clean_test_raw) = prepare_data(...)

# # Save the unnormalized test data directly!
# np.save("clean_EEG_test_RAW.npy", clean_test_raw)