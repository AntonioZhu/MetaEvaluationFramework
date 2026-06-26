import numpy as np
from PyEMD import EMD
import concurrent.futures
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import MetaEvaluationFramework.EEG.EEGdenoiseNet.code.benchmark_networks.data_prepare as data_prepare

def emd_denoise_1d(args):
    """
    单通道 EMD 降噪 (为了适应 map 函数，我们将参数打包成元组传入)
    args: (channel_index, noisy_signal, noise_type)
    """
    ch_idx, noisy_signal, noise_type = args
    emd = EMD()
    imfs = emd.emd(noisy_signal)
    
    if len(imfs) <= 2:
        return ch_idx, noisy_signal # 返回通道索引以确保拼接时顺序不乱
        
    if noise_type == 'EMG':
        # 丢弃 IMF1 (高频)
        denoised_signal = np.sum(imfs[1:], axis=0)
    elif noise_type == 'EOG':
        # 丢弃最后一个 IMF (低频)
        denoised_signal = np.sum(imfs[:-1], axis=0)
    else:
        denoised_signal = noisy_signal
        
    return ch_idx, denoised_signal

def multichannel_emd_denoise_parallel(eeg_matrix, noise_type='EMG', max_workers=None):
    """
    多通道 EMD 降噪 (多进程并行版)
    
    参数:
    eeg_matrix (np.ndarray): 形状为 (n_trials, n_channels, n_timesteps)
    noise_type (str): 'EMG' 或 'EOG'
    max_workers (int): 启用的 CPU 核心数。默认 None 会使用所有可用核心。
    
    返回:
    np.ndarray: 降噪后的多通道数据
    """
    eeg_matrix = np.asarray(eeg_matrix)
    if eeg_matrix.ndim < 2:
        raise ValueError('eeg_matrix must be at least 2D: (..., timesteps)')

    # 支持 2D (channels, timesteps) 和 3D (trials, channels, timesteps)，
    # 统一展平为 (n_series, timesteps) 后并行处理，再恢复原始形状。
    original_shape = eeg_matrix.shape
    timesteps = original_shape[-1]
    flattened = eeg_matrix.reshape(-1, timesteps)
    denoised_flattened = np.zeros_like(flattened)

    # 1. 准备任务参数列表：每个元素是 (序列索引, 单通道数据, 噪声类型)
    tasks = [(i, flattened[i, :], noise_type) for i in range(flattened.shape[0])]

    # 2. 开启多进程池并行执行
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = executor.map(emd_denoise_1d, tasks)

        # 3. 收集结果并按索引写回
        for series_idx, clean_signal in results:
            denoised_flattened[series_idx, :] = clean_signal

    return denoised_flattened.reshape(original_shape)

# 示例：模拟 19个通道，处理极其耗时的 EMD 运算
if __name__ == '__main__':
    noise_type = 'EMG'  # 或 'EOG'
    random_state = 42
    save_folder = PROJECT_ROOT / 'MetaEvaluationFramework' / 'Data' / 'EEGDenoiseNet' / 'EMD'  # 结果保存路径
    save_folder.mkdir(parents=True, exist_ok=True)

    file_location = PROJECT_ROOT / 'EEGdenoiseNet' / 'data'
    if noise_type == 'EOG':
        EEG_all = np.load(file_location / 'EEG_all_epochs.npy')
        noise_all = np.load(file_location / 'EOG_all_epochs.npy')
    elif noise_type == 'EMG':
        EEG_all = np.load(file_location / 'EEG_all_epochs.npy')
        noise_all = np.load(file_location / 'EMG_all_epochs.npy')

    noiseEEG_train, EEG_train, noiseEEG_val, EEG_val, noiseEEG_test, EEG_test, test_std_VALUE = data_prepare.prepare_data(EEG_all = EEG_all, noise_all = noise_all, combin_num = 10, train_per = 0.8, noise_type = noise_type, random_state=random_state)
    clean_noiseEEG_test = multichannel_emd_denoise_parallel(noiseEEG_test, noise_type=noise_type)
    np.save(save_folder / 'denoised_test.npy', clean_noiseEEG_test)
    np.save(save_folder / 'test_std_VALUE.npy', test_std_VALUE)
    np.save(save_folder / 'clean_EEG_test.npy', EEG_test)
