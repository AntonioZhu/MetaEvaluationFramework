import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy import signal, stats


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in os.sys.path:
    os.sys.path.insert(0, str(PROJECT_ROOT))


def standardize_to_baseline(data, base_mean, base_std):
    if base_std == 0:
        base_std = 1.0
    return (data - base_mean) / base_std


def compute_statistics_gpu(features):
    mu = torch.mean(features, dim=0)
    n = features.shape[0]
    diff = features - mu
    sigma = torch.mm(diff.t(), diff) / (n - 1)
    return mu, sigma


def calculate_fd_gpu_exact(mu1, sigma1, mu2, sigma2, eps=1e-6):
    if mu1.dtype != torch.float64:
        mu1 = mu1.double()
        sigma1 = sigma1.double()
        mu2 = mu2.double()
        sigma2 = sigma2.double()

    sigma1 = sigma1 + torch.eye(sigma1.shape[0], device=sigma1.device, dtype=torch.float64) * eps
    sigma2 = sigma2 + torch.eye(sigma2.shape[0], device=sigma2.device, dtype=torch.float64) * eps

    diff = mu1 - mu2
    cov_dot = sigma1 @ sigma2
    lambdas = torch.linalg.eigvals(cov_dot)
    sqrt_lambdas = lambdas.sqrt().real
    tr_covmean = torch.sum(sqrt_lambdas)

    fid = (diff @ diff) + torch.trace(sigma1) + torch.trace(sigma2) - 2 * tr_covmean
    return float(fid.item())


def get_stft_features(x, fs=512, clip_fs=40, nperseg=200, noverlap=190):
    f, t, zxx = signal.stft(x, fs=fs, nperseg=nperseg, noverlap=noverlap, return_onesided=True)
    zxx = zxx[:, :clip_fs, :]
    zxx = np.abs(zxx)
    clip = 5
    if zxx.shape[-1] > 2 * clip:
        zxx = zxx[:, :, clip:-clip]
    zxx = stats.zscore(zxx, axis=-1)
    zxx = np.nan_to_num(zxx, nan=0.0)
    return zxx.reshape(zxx.shape[0], -1)


def hjorth_features_ndarray(data):
    def compute_hjorth(sig):
        activity = np.var(sig)
        d1 = np.diff(sig, prepend=sig[0])
        m2 = np.sum(d1 ** 2) / len(sig)
        tp = np.sum(sig ** 2)
        d2 = np.diff(d1)
        m4 = np.sum(d2 ** 2) / len(sig)
        mobility = np.sqrt(m2 / (tp + 1e-8))
        complexity = np.sqrt((m4 * tp) / (m2 ** 2 + 1e-8))
        return activity, mobility, complexity

    return np.array([compute_hjorth(sample) for sample in data])


def line_length_feature(x):
    if x.ndim != 2:
        x = x.reshape(-1, x.shape[-1])
    ll = np.sum(np.abs(np.diff(x, axis=1)), axis=1)
    ll = np.nan_to_num(ll, nan=0.0)
    return np.expand_dims(ll, axis=1)


def bandpass_filter_batch(data, low_freq, high_freq, fs, order=4):
    nyq = 0.5 * fs
    low = low_freq / nyq
    high = high_freq / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    return signal.filtfilt(b, a, data, axis=-1)


def gamma_highgamma(x, fs=250):
    if x.ndim != 2:
        x = x.reshape(-1, x.shape[-1])
    x_gamma = bandpass_filter_batch(x, 30, 60, fs)
    x_high_gamma = bandpass_filter_batch(x, 60, 100, fs)
    gamma_energy = np.mean(x_gamma ** 2, axis=1)
    high_gamma_energy = np.mean(x_high_gamma ** 2, axis=1)
    return np.stack([gamma_energy, high_gamma_energy], axis=1)


def count_spikes(x, threshold_factor=3.0):
    if x.ndim != 2:
        x = x.reshape(-1, x.shape[-1])
    n = x.shape[0]
    spike_counts = np.zeros(n, dtype=int)

    for i in range(n):
        sig = x[i]
        mean = np.mean(sig)
        std = np.std(sig)
        threshold = mean + threshold_factor * std
        spike_locs = np.where(np.abs(sig - mean) > threshold)[0]
        if len(spike_locs) > 0:
            cleaned = [spike_locs[0]]
            for j in range(1, len(spike_locs)):
                if spike_locs[j] - cleaned[-1] > 10:
                    cleaned.append(spike_locs[j])
            spike_counts[i] = len(cleaned)
    return np.expand_dims(spike_counts, axis=1)


def embedding_raw(x, device):
    del device
    return x.reshape(x.shape[0], -1).astype(np.float32)


def embedding_hand(x, device):
    del device
    x2d = x.reshape(x.shape[0], -1)
    # Follow COV/Scarcity hand-crafted pipeline:
    # Hjorth + LineLength + Gamma/HighGamma + SpikeCount + STFT.
    stft_feat = get_stft_features(x2d, fs=250, clip_fs=40, nperseg=200, noverlap=190)
    hj = hjorth_features_ndarray(x2d)
    ll = line_length_feature(x2d)
    gh = gamma_highgamma(x2d, fs=250)
    spk = count_spikes(x2d)
    out = np.concatenate([hj, ll, gh, spk, stft_feat], axis=1)
    return out.astype(np.float32)


def _load_eegnet_extractor(device):
    from FND.artifact_cancellation.models.EEGNet import EEGNetModel

    model = EEGNetModel(chans=1, classes=1, time_points=500).to(device)

    ckpt_candidates = [
        Path('/net/inltitan1.epfl.ch/scratch2/yuhxie/BrainBERT/BrainBERT/checkpoints/save_models_True_data/rate_0/EEGNet/T_1/EEGNet_checkpoint_bcimulti.pt')
    ]
    ckpt_path = next((p for p in ckpt_candidates if p.exists()), None)
    if ckpt_path is None:
        raise FileNotFoundError('No EEGNet checkpoint found in predefined candidate paths')

    state_dict = torch.load(str(ckpt_path), map_location=device)
    if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']
    if isinstance(state_dict, dict):
        state_dict.pop('fc.weight', None)
        state_dict.pop('fc.bias', None)

    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def embedding_eegnet(x, device):
    model = _load_eegnet_extractor(device)
    with torch.no_grad():
        t = torch.tensor(x, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1)
        out = model(t)
        out = out if out.ndim == 2 else out.reshape(out.shape[0], -1)
    return out.detach().cpu().numpy().astype(np.float32)


def _load_simmtm_extractor(device):
    from SimMTM.model import TFC
    from SimMTM.config_files.SleepEEG_Configs import Config

    cfg = Config()
    args = SimpleNamespace(training_mode='fine_tune')
    model = TFC(cfg, args).to(device)

    ckpt_candidates = [
        PROJECT_ROOT / 'SimMTM' / 'checkpoints' / 'classification' / 'SleepEEG_2_EMG' / 'ckpt_best.pt',
        PROJECT_ROOT / 'SimMTM' / 'checkpoints' / 'classification' / 'SleepEEG_2_Epilepsy' / 'ckpt_best.pt',
    ]
    ckpt_path = next((p for p in ckpt_candidates if p.exists()), None)
    if ckpt_path is None:
        raise FileNotFoundError('No SimMTM checkpoint found in predefined candidate paths')

    checkpoint = torch.load(str(ckpt_path), map_location=device)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def embedding_simmtm(x, device):
    model = _load_simmtm_extractor(device)
    with torch.no_grad():
        t = torch.tensor(x, dtype=torch.float32, device=device).unsqueeze(1)
        l1, l2, h = model(t)
        out = torch.cat([l1, l2, h], dim=1)
    return out.detach().cpu().numpy().astype(np.float32)


def embedding_biot(x, device):
    from EEGPT.downstream.Modules.BIOT.biot import BIOTClassifier

    pretrain_models = [
        PROJECT_ROOT / 'EEGPT' / 'downstream' / 'Modules' / 'BIOT' / 'EEG-PREST-16-channels.ckpt',
        PROJECT_ROOT / 'EEGPT' / 'downstream' / 'Modules' / 'BIOT' / 'EEG-SHHS+PREST-18-channels.ckpt',
        PROJECT_ROOT / 'EEGPT' / 'downstream' / 'Modules' / 'BIOT' / 'EEG-six-datasets-18-channels.ckpt',
    ]
    ckpt = next((p for p in pretrain_models if p.exists()), None)
    if ckpt is None:
        raise FileNotFoundError('No BIOT pretrain checkpoint found')

    in_channels = 16
    model = BIOTClassifier(n_classes=4, n_channels=in_channels, n_fft=200, hop_length=100).to(device)
    model.biot.load_state_dict(torch.load(str(ckpt), map_location=device))
    model.eval()

    with torch.no_grad():
        t = torch.tensor(x, dtype=torch.float32, device=device)
        t = t.unsqueeze(1)               # Shape: (Batch, 1, Time)
        t = t.repeat(1, 16, 1)           # Shape: (Batch, 16, Time)
        
        feat = model.biot(t)
        if feat.ndim == 3:
            feat = feat.mean(dim=1)
    return feat.detach().cpu().numpy().astype(np.float32)


def embedding_bendr(x, device):
    from EEGPT.downstream.Modules.models.dn3_ext import ConvEncoderBENDR

    encoder = ConvEncoderBENDR(20, encoder_h=512, dropout=0.0, projection_head=False).to(device)
    encoder_ckpt = PROJECT_ROOT / 'EEGPT' / 'downstream' / 'Modules' / 'models' / 'encoder.pt'
    if not encoder_ckpt.exists():
        raise FileNotFoundError('BENDR encoder checkpoint not found')
    encoder.load(str(encoder_ckpt))
    encoder.eval()

    with torch.no_grad():
        t = torch.tensor(x, dtype=torch.float32, device=device)
        t = t.unsqueeze(1)               # Shape: (Batch, 1, Time)
        mapped = t.repeat(1, 19, 1)      # Shape: (Batch, 19, Time)
        
        scale = torch.ones((mapped.shape[0], 1, mapped.shape[-1]), device=device)
        inp = torch.cat([mapped, scale], dim=1)  # Shape: (Batch, 20, Time)
        
        feat = encoder(inp)
        feat = feat.mean(dim=-1)
    return feat.detach().cpu().numpy().astype(np.float32)


def embedding_labram(x, device):
    import timm.models
    from timm.models import create_model

    import EEGPT.downstream.Modules.LaBraM.modeling_finetune  # noqa: F401

    ckpt = PROJECT_ROOT / 'EEGPT' / 'downstream' / 'Modules' / 'LaBraM' / 'labram-base.pth'
    if not ckpt.exists():
        raise FileNotFoundError('LaBraM checkpoint not found')

    checkpoint = torch.load(str(ckpt), map_location=device, weights_only=False)
    new_checkpoint = {}
    for k, v in checkpoint['model'].items():
        if k.startswith('student.'):
            new_checkpoint[k[len('student.'):]] = v

    model = create_model(
        'labram_base_patch200_200',
        qkv_bias=False,
        rel_pos_bias=True,
        num_classes=4,
        drop_rate=0.0,
        drop_path_rate=0.1,
        attn_drop_rate=0.0,
        drop_block_rate=None,
        use_mean_pooling=True,
        init_scale=0.001,
        use_rel_pos_bias=True,
        use_abs_pos_emb=True,
        init_values=0.1,
    ).to(device)
    model.load_state_dict(new_checkpoint, strict=False)
    model.eval()

    with torch.no_grad():
        t = torch.tensor(x, dtype=torch.float32, device=device)
        t = torch.stack([t, t], dim=1)
        if t.shape[-1] % 200 != 0:
            t = t[:, :, : t.shape[-1] - (t.shape[-1] % 200)]
        t = t.reshape(t.shape[0], t.shape[1], t.shape[-1] // 200, 200)
        pred = model.forward_features(t, input_chans=[i for i in range(t.shape[1] + 1)], return_all_tokens=True)
        feat = pred.mean(dim=1) if pred.ndim == 3 else pred
    return feat.detach().cpu().numpy().astype(np.float32)


def embedding_eegpt(x, device):
    from functools import partial
    import torch.nn as nn
    from EEGPT.downstream.Modules.models.EEGPT_mcae import EEGTransformer

    ckpt = PROJECT_ROOT / 'EEGPT' / 'checkpoint' / 'eegpt_mcae_58chs_4s_large4E.ckpt'
    if not ckpt.exists():
        raise FileNotFoundError('EEGPT checkpoint not found')

    target_encoder = EEGTransformer(
        img_size=[19, 500],
        patch_size=64,
        embed_num=4,
        embed_dim=512,
        depth=8,
        num_heads=8,
        mlp_ratio=4.0,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        init_std=0.02,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
    ).to(device)

    pretrain_ckpt = torch.load(str(ckpt), map_location=device, weights_only=False)
    target_state = {}
    for k, v in pretrain_ckpt['state_dict'].items():
        if k.startswith('target_encoder.'):
            target_state[k[15:]] = v
    target_encoder.load_state_dict(target_state, strict=False)
    target_encoder.eval()

    use_channel_names = [
        'FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'T7', 'C3', 'CZ', 
        'C4', 'T8', 'P7', 'P3', 'PZ', 'P4', 'P8', 'O1', 'O2',
    ]
    chans_id = target_encoder.prepare_chan_ids(use_channel_names)

    with torch.no_grad():
        t = torch.tensor(x, dtype=torch.float32, device=device)
        t = t.unsqueeze(1)               # Shape: (Batch, 1, Time)
        t = t.repeat(1, 19, 1)           # Shape: (Batch, 19, Time)
        
        z = target_encoder(t, chans_id.to(device))  # (B, N_patches, embed_num, embed_dim)
        feat = z.mean(dim=1)                          # (B, embed_num, embed_dim) — pool over patches
        feat = feat.reshape(feat.shape[0], -1)        # (B, embed_num * embed_dim) = (B, 2048)
    return feat.detach().cpu().numpy().astype(np.float32)


EXTRACTOR_FUNCS = {
    'raw': embedding_raw,
    'hand': embedding_hand,
    'EEGNet': embedding_eegnet,
    'SimMTM': embedding_simmtm,
    'BIOT': embedding_biot,
    'BENDR': embedding_bendr,
    'LaBraM': embedding_labram,
    'EEGPT': embedding_eegpt,
}


def load_eegdenoisenet_clean(eed_root, subfolder='DWT'):
    """Load, denormalize, and resample EEGDenoiseNet clean test data.

    EEGDenoiseNet is recorded at 512 Hz (512 samples = 1 s per clip).
    TUAR epochs are at 250 Hz (500 samples = 2 s).  To match:

      1. Denormalize: clip × per_clip_std  →  physical units (µV)
      2. Resample 512 Hz → 250 Hz with anti-aliasing via resample_poly
         (512 → 250 samples, still representing 1 s)
      3. Pair consecutive 1-s clips: [clip_2i | clip_{2i+1}]
         →  (N//2, 500) windows of 2 s at 250 Hz, matching TUAR format

    STFT settings (fs=250, nperseg=200, noverlap=190) then apply identically
    to both datasets without any further length adjustment.

    Returns array of shape (N//2, 500).
    """
    from scipy.signal import resample_poly

    clean_path = eed_root / 'DWT' / 'clean_EEG_test.npy'



    clean  = np.load(clean_path)         # (N, 512) normalized @ 512 Hz

    # 512 Hz → 250 Hz  (rational ratio: 125/256 × 512 = 250)
    resampled = resample_poly(clean, up=125, down=256, axis=1).astype(np.float32)
    # resampled: (N, 250)  — each clip is now 1 s at 250 Hz

    # Pair consecutive 1-s clips into 2-s windows to match TUAR epoch length
    n_pairs = resampled.shape[0] // 2
    paired = np.concatenate(
        [resampled[:2 * n_pairs:2], resampled[1:2 * n_pairs:2]], axis=1
    )  # (N//2, 500)
    return paired


def load_method_signals(clean_ref_path=None, eed_subfolder='DWT'):
    data_root = PROJECT_ROOT / 'Data' / 'TUAR'
    result_root = PROJECT_ROOT / "Data" / "TUAR" / "SVD"
    eed_root = PROJECT_ROOT / 'Data' / 'EEGDenoiseNet'

    # Default: EEGDenoiseNet single-channel clean test data.
    # Resampled 512 Hz → 250 Hz and paired into 2-s (500-sample) windows so
    # STFT settings are identical to TUAR.  TUAR methods (N, 19, 500) are
    # flattened to (N*19, 500) via to_2d; each channel-epoch is an independent
    # sample.  Override with --clean-ref to supply a custom .npy file.
    if clean_ref_path is not None:
        clean_ref = np.load(clean_ref_path)
    else:
        clean_ref = load_eegdenoisenet_clean(eed_root, subfolder=eed_subfolder)

    methods = {
        'DWT': np.load(data_root / 'DWT' / 'denoised_test.npy'),
        'EMD': np.load(data_root / 'EMD' / 'denoised_test.npy'),
        'ICA': np.load(data_root / 'ICA' / 'denoised_test.npy'),
        # 'SVD_k1': np.load(data_root / 'SVD' / 'denoised_test_k1.npy'),
        # 'SVD_k2': np.load(data_root / 'SVD' / 'denoised_test_k2.npy'),
        # 'SVD_k3': np.load(data_root / 'SVD' / 'denoised_test_k3.npy'),
        'SVD_k5': np.load(data_root / 'SVD' / 'denoised_test_k3.npy'),
        'Complex_CNN_without_FD_loss': np.load(data_root / 'Complex_CNN_without_FD_loss_denoised.npy'),
        'RNN_lstm_without_FD_loss': np.load(data_root / 'RNN_lstm_without_FD_loss_denoised.npy'),
        'UNet_1D_without_FD_loss': np.load(data_root / 'UNet_1D_without_FD_loss_denoised.npy')



    }

    result_candidates = {
        # 'Complex_CNN': result_root / 'EMG_Complex_CNN' / '1' / 'nn_output' / 'Denoiseoutput_test.npy',
        # 'RNN_lstm': result_root / 'EMG_RNN_lstm' / '1' / 'nn_output' / 'Denoiseoutput_test.npy',
        # 'UNet_1D': result_root / 'UNet_1D' / '1' / 'nn_output' / 'Denoiseoutput_test.npy',
        # 'Complex_CNN_without_FD_loss': 'Complex_CNN_without_FD_loss_denoised.npy',
        # 'RNN_lstm_without_FD_loss': 'RNN_lstm_without_FD_loss_denoised.npy',
        # 'UNet_1D_without_FD_loss': 'UNet_1D_without_FD_loss_denoised.npy',
        # 'RNN_lstm_with_FD_loss': result_root / 'RNN_lstm_with_FD_loss' / '1' / 'nn_output' / 'Denoiseoutput_test.npy',
    }

    for name, path in result_candidates.items():
        if path.exists():
            methods[name] = np.load(path)

    raw_candidates = [
        # result_root / 'Complex_CNN_without_FD_loss' / '1' / 'nn_output' / 'noiseinput_test.npy',
        # result_root / 'RNN_lstm_without_FD_loss' / '1' / 'nn_output' / 'noiseinput_test.npy',
        result_root / "noisy_test.npy",
    ]
    raw_path = next((p for p in raw_candidates if p.exists()), None)
    if raw_path is None:
        raise FileNotFoundError('No raw noisy test file found in EEGdenoiseNet/results')
    raw_noisy = np.load(raw_path)

    return clean_ref, raw_noisy, methods, result_candidates


def to_2d(x):
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    return x


def align_samples(clean, raw, methods):
    clean2d = to_2d(clean)
    raw2d = to_2d(raw)
    min_n = min(clean2d.shape[0], raw2d.shape[0], *[to_2d(v).shape[0] for v in methods.values()])
    clean2d = clean2d[:min_n]
    raw2d = raw2d[:min_n]

    aligned = {}
    for k, v in methods.items():
        aligned[k] = to_2d(v)[:min_n]
    return clean2d, raw2d, aligned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--extractors', nargs='+', default=['raw', 'hand', 'EEGNet', 'SimMTM', 'BIOT', 'BENDR', 'LaBraM', 'EEGPT'])
    parser.add_argument(
        '--clean-ref', default=None,
        help='Path to a .npy file to use as clean reference, overriding the default '
             'EEGDenoiseNet clean test data.'
    )
    parser.add_argument(
        '--eed-subfolder', default='DWT',
        choices=['DWT', 'EMD', 'ICA', 'SVD_k3'],
        help='EEGDenoiseNet subfolder whose clean_EEG_test.npy is used as the clean '
             'reference distribution (default: DWT; all subfolders share the same '
             'clean data, only the normalization std differs).'
    )
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    clean_ref, raw_noisy, methods, result_candidates = load_method_signals(
        clean_ref_path=args.clean_ref,
        eed_subfolder=args.eed_subfolder,
    )
    clean2d, raw2d, methods2d = align_samples(clean_ref, raw_noisy, methods)

    clean_mean = np.mean(clean2d)
    clean_std = np.std(clean2d)

    clean_stdzd = standardize_to_baseline(clean2d, clean_mean, clean_std)
    raw_stdzd = standardize_to_baseline(raw2d, clean_mean, clean_std)
    methods_stdzd = {k: standardize_to_baseline(v, clean_mean, clean_std) for k, v in methods2d.items()}

    missing_result_methods = [name for name, p in result_candidates.items() if not p.exists()]
    if missing_result_methods:
        print('Missing result methods:', ', '.join(missing_result_methods))

    for ext_name in args.extractors:
        if ext_name not in EXTRACTOR_FUNCS:
            print(f'[WARN] Unknown extractor: {ext_name}, skip')
            continue

        extractor = EXTRACTOR_FUNCS[ext_name]
        print(f'Running extractor: {ext_name}')

        try:
            emb_clean = extractor(clean_stdzd, device)
            emb_raw = extractor(raw_stdzd, device)

            emb_methods = {}
            fd_methods = {}

            mu_c, sig_c = compute_statistics_gpu(torch.tensor(emb_clean, dtype=torch.float32, device=device))
            mu_r, sig_r = compute_statistics_gpu(torch.tensor(emb_raw, dtype=torch.float32, device=device))
            fd_methods['raw'] = calculate_fd_gpu_exact(mu_c, sig_c, mu_r, sig_r)

            for mname, arr in methods_stdzd.items():
                emb = extractor(arr, device)
                emb_methods[mname] = emb
                mu_m, sig_m = compute_statistics_gpu(torch.tensor(emb, dtype=torch.float32, device=device))
                fd_methods[mname] = calculate_fd_gpu_exact(mu_c, sig_c, mu_m, sig_m)

            print(f'FD {ext_name} Clean-raw = {fd_methods["raw"]:.4f}')
            for mname in methods_stdzd.keys():
                print(f'FD {ext_name} Clean-{mname} = {fd_methods[mname]:.4f}')

        except Exception as exc:
            print(f'[SKIP] {ext_name}: {exc}')

    print('Done.')


if __name__ == '__main__':
    main()
