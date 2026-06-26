import argparse
import os
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in os.sys.path:
    os.sys.path.insert(0, str(PROJECT_ROOT))


def to_2d(x):
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    return x


def load_eegdenoisenet_clean(eed_root, subfolder='DWT'):
    from scipy.signal import resample_poly

    clean_path = eed_root / subfolder / 'clean_EEG_test.npy'

    clean = np.load(clean_path)

    # 512 Hz -> 250 Hz with anti-aliasing.
    resampled = resample_poly(clean, up=125, down=256, axis=1).astype(np.float32)

    # Pair consecutive 1-s clips into 2-s windows (500 samples at 250 Hz).
    n_pairs = resampled.shape[0] // 2
    paired = np.concatenate(
        [resampled[:2 * n_pairs:2], resampled[1:2 * n_pairs:2]], axis=1
    )
    return paired


def load_method_signals():
    data_root = PROJECT_ROOT / "Data" / "TUAR"
    result_root = PROJECT_ROOT / "Data" / "TUAR" / "SVD"
    eed_root = PROJECT_ROOT / "Data" / "EEGDenoiseNet"

    clean_ref = load_eegdenoisenet_clean(eed_root, subfolder='DWT')

    methods = {
        'DWT': np.load(data_root / 'DWT' / 'denoised_test.npy'),
        'EMD': np.load(data_root / 'EMD' / 'denoised_test.npy'),
        'ICA': np.load(data_root / 'ICA' / 'denoised_test.npy'),
        # 'SVD_k1': np.load(data_root / 'SVD' / 'denoised_test_k1.npy'),
        # 'SVD_k2': np.load(data_root / 'SVD' / 'denoised_test_k2.npy'),
        # 'SVD_k3': np.load(data_root / 'SVD' / 'denoised_test_k3.npy'),
        'SVD_k5': np.load(data_root / 'SVD' / 'denoised_test_k5.npy'),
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
        result_root / "noisy_test.npy",
    ]
    raw_path = next((p for p in raw_candidates if p.exists()), None)
    if raw_path is None:
        raise FileNotFoundError("No raw noisy test file found in EEGdenoiseNet/results")

    raw_noisy = np.load(raw_path)
    return clean_ref, raw_noisy, methods, result_candidates


def align_samples(clean, raw, methods):
    clean2d = to_2d(clean)
    raw2d = to_2d(raw)
    min_n = min(clean2d.shape[0], raw2d.shape[0], *[to_2d(v).shape[0] for v in methods.values()])

    clean2d = clean2d[:min_n]
    raw2d = raw2d[:min_n]
    aligned_methods = {k: to_2d(v)[:min_n] for k, v in methods.items()}
    return clean2d, raw2d, aligned_methods


def _safe_pearson(x, y, eps=1e-12):
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt((x * x).sum() * (y * y).sum())
    if denom < eps:
        return 0.0
    return float((x * y).sum() / denom)


def compute_metrics_per_sample(clean, pred, raw, eps=1e-12):
    # clean, pred, raw: [N, T]
    err_pred = pred - clean
    err_raw = raw - clean

    clean_energy = np.sum(clean ** 2, axis=1) + eps
    pred_mse_num = np.sum(err_pred ** 2, axis=1)
    raw_mse_num = np.sum(err_raw ** 2, axis=1)

    # Relative RMSE
    rrmse = np.sqrt(pred_mse_num / clean_energy)

    # Pearson correlation
    cc = np.array([_safe_pearson(clean[i], pred[i]) for i in range(clean.shape[0])], dtype=np.float64)

    # SNR and SNR improvement (w.r.t. raw noisy baseline)
    snr_pred = 10.0 * np.log10(clean_energy / (pred_mse_num + eps))
    snr_raw = 10.0 * np.log10(clean_energy / (raw_mse_num + eps))
    delta_snr = snr_pred - snr_raw

    return rrmse, cc, delta_snr


def summarize(x):
    return float(np.mean(x)), float(np.std(x))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_csv", type=str, default="", help="Optional output CSV path")
    args = parser.parse_args()

    clean_ref, raw_noisy, methods, result_candidates = load_method_signals()
    clean2d, raw2d, methods2d = align_samples(clean_ref, raw_noisy, methods)

    missing = [name for name, p in result_candidates.items() if not p.exists()]
    if missing:
        print("Missing result methods:", ", ".join(missing))

    # Include raw noisy explicitly as a method
    all_preds = {"raw": raw2d, **methods2d}

    rows = []
    for name, pred in all_preds.items():
        rrmse, cc, dsnr = compute_metrics_per_sample(clean2d, pred, raw2d)
        rrmse_m, rrmse_s = summarize(rrmse)
        cc_m, cc_s = summarize(cc)
        dsnr_m, dsnr_s = summarize(dsnr)
        rows.append((name, rrmse_m, rrmse_s, cc_m, cc_s, dsnr_m, dsnr_s))

    # Sort by best ΔSNR desc
    rows.sort(key=lambda x: x[5], reverse=True)

    print("\n=== EEGDenoiseNet Metrics (vs Ground Truth) ===")
    print("Method\tRRMSE(mean±std)\tCC(mean±std)\tΔSNR(mean±std) dB")
    for r in rows:
        print(
            f"{r[0]}\t"
            f"{r[1]:.6f}±{r[2]:.6f}\t"
            f"{r[3]:.6f}±{r[4]:.6f}\t"
            f"{r[5]:.6f}±{r[6]:.6f}"
        )

    if args.save_csv:
        out_path = Path(args.save_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            f.write("method,rrmse_mean,rrmse_std,cc_mean,cc_std,delta_snr_mean,delta_snr_std\n")
            for r in rows:
                f.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]},{r[6]}\n")
        print(f"\nSaved CSV: {out_path}")


if __name__ == "__main__":
    main()