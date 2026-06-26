import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from MetaEvaluationFramework.EEG.EEGDenoiseNet.compute_metrics import load_method_signals, align_samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_idx", type=int, default=0, help="Index of waveform sample to plot")
    parser.add_argument("--start", type=int, default=0, help="Start time index")
    parser.add_argument("--end", type=int, default=-1, help="End time index (-1 means full length)")
    parser.add_argument(
        "--save_dir",
        type=str,
        default="plots/TUAR/clean",
        help="Directory to save plot images",
    )
    parser.add_argument("--show", action="store_true", help="Show figures interactively")
    args = parser.parse_args()

    clean_ref, raw_noisy, methods, result_candidates = load_method_signals()
    clean2d, raw2d, methods2d = align_samples(clean_ref, raw_noisy, methods)

    missing = [name for name, p in result_candidates.items() if not p.exists()]
    if missing:
        print("Missing result methods:", ", ".join(missing))

    n_samples, t_len = clean2d.shape
    if args.sample_idx < 0 or args.sample_idx >= n_samples:
        raise IndexError(f"sample_idx must be in [0, {n_samples - 1}], got {args.sample_idx}")

    start = max(0, args.start)
    end = t_len if args.end < 0 else min(args.end, t_len)
    if start >= end:
        raise ValueError(f"Invalid range: start={start}, end={end}, signal_length={t_len}")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    x = np.arange(start, end)
    clean_sig = clean2d[args.sample_idx, start:end]
    raw_sig = raw2d[args.sample_idx, start:end]

    for method_name, pred in methods2d.items():
        den_sig = pred[args.sample_idx, start:end]

        fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

        # Top: denoised on noisy
        axes[0].plot(x, den_sig, label=f"Denoised ({method_name})", alpha=0.9, linewidth=1.2)
        axes[0].plot(x, raw_sig, label="Noisy", alpha=0.8, linewidth=1.0)
        axes[0].set_title(f"{method_name}: Denoised vs Noisy (sample {args.sample_idx})")
        axes[0].set_ylabel("Amplitude")
        axes[0].legend(loc="upper right")
        axes[0].grid(True, alpha=0.3)

        # Bottom: clean on denoised
        axes[1].plot(x, den_sig, label=f"Denoised ({method_name})", alpha=0.9, linewidth=1.2)
        axes[1].plot(x, clean_sig, label="Clean (Ground Truth)", alpha=0.8, linewidth=1.0)
        axes[1].set_title(f"{method_name}: Denoised vs Clean (sample {args.sample_idx})")
        axes[1].set_xlabel("Time index")
        axes[1].set_ylabel("Amplitude")
        axes[1].legend(loc="upper right")
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        out_file = save_dir / f"{method_name}_sample{args.sample_idx}_{start}_{end}.png"
        fig.savefig(out_file, dpi=200)
        print(f"Saved: {out_file}")

        if args.show:
            plt.show()
        else:
            plt.close(fig)

    print("Done.")


if __name__ == "__main__":
    main()