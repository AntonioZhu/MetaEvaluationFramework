"""
Pearson correlation between Fréchet Distance (FD) per embedding
and a composite denoising quality score derived from RRMSE, CC, and ΔSNR.

Composite degradation score D (higher = worse quality, same direction as FD):
    D = (1/3)*norm_RRMSE + (1/3)*(1 - norm_CC) + (1/3)*(1 - norm_ΔSNR)

where norm(x) = (x - min_x) / (max_x - min_x) across all methods.
"""

import re
from pathlib import Path
from scipy.stats import pearsonr
import numpy as np

HERE = Path(__file__).parent
METRICS_FILE = HERE / "metrics.md"
FD_FILE = HERE / "FD_EEGDenoiseNet.md"


def parse_metrics(path):
    """Return dict: method -> (rrmse_mean, cc_mean, dsnr_mean)."""
    data = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("Method"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        method = parts[0]
        rrmse = float(parts[1].split("±")[0])
        cc = float(parts[2].split("±")[0])
        dsnr = float(parts[3].split("±")[0])
        data[method] = (rrmse, cc, dsnr)
    return data


def parse_fd(path):
    """Return dict: embedding -> {method -> fd_value}."""
    pattern = re.compile(r"FD (\S+) Clean-(\S+) = ([\d.]+(?:e[+-]?\d+)?)")
    fd = {}
    for line in path.read_text().splitlines():
        m = pattern.match(line.strip())
        if m:
            embedding, method, value = m.group(1), m.group(2), float(m.group(3))
            fd.setdefault(embedding, {})[method] = value
    return fd


def minmax_normalize(values):
    arr = np.array(values, dtype=float)
    lo, hi = arr.min(), arr.max()
    if hi == lo:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def compute_degradation_score(metrics_dict):
    """
    Returns dict: method -> D score.
    D = (1/3)*norm_RRMSE + (1/3)*(1 - norm_CC) + (1/3)*(1 - norm_ΔSNR)
    """
    methods = list(metrics_dict.keys())
    rrmse = np.array([metrics_dict[m][0] for m in methods])
    cc = np.array([metrics_dict[m][1] for m in methods])
    dsnr = np.array([metrics_dict[m][2] for m in methods])

    norm_rrmse = minmax_normalize(rrmse)
    norm_cc = minmax_normalize(cc)
    norm_dsnr = minmax_normalize(dsnr)

    D = (norm_rrmse + (1 - norm_cc) + (1 - norm_dsnr)) / 3.0
    return dict(zip(methods, D))


def main():
    metrics = parse_metrics(METRICS_FILE)
    fd_data = parse_fd(FD_FILE)
    degradation = compute_degradation_score(metrics)

    print("=== Degradation scores (D) per method ===")
    print(f"{'Method':<15} {'D':>6}  (0=best, 1=worst)")
    for method, d in sorted(degradation.items(), key=lambda x: x[1]):
        print(f"  {method:<13} {d:>6.4f}")
    print()

    print("=== Pearson correlation: FD vs D ===")
    print(f"{'Embedding':<12} {'r':>8} {'p-value':>10}  {'sig':>5}")
    print("-" * 42)

    for embedding in sorted(fd_data.keys()):
        fd_methods = fd_data[embedding]
        # Keep only methods present in both
        common = [m for m in metrics if m in fd_methods]
        if len(common) < 3:
            print(f"  {embedding:<10}  too few shared methods ({len(common)})")
            continue

        fd_vals = np.array([fd_methods[m] for m in common])
        d_vals = np.array([degradation[m] for m in common])

        r, p = pearsonr(fd_vals, d_vals)
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        print(f"  {embedding:<10}  {r:>7.4f}  {p:>10.4f}  {sig:>5}  (n={len(common)})")

    print()
    print("=== Per-metric correlations with FD (for reference) ===")
    metric_names = ["RRMSE", "CC (flipped)", "ΔSNR (flipped)"]
    for embedding in sorted(fd_data.keys()):
        fd_methods = fd_data[embedding]
        common = [m for m in metrics if m in fd_methods]
        if len(common) < 3:
            continue
        fd_vals = np.array([fd_methods[m] for m in common])
        rrmse_vals = np.array([metrics[m][0] for m in common])
        cc_inv = np.array([-metrics[m][1] for m in common])   # flip sign
        dsnr_inv = np.array([-metrics[m][2] for m in common]) # flip sign

        parts = []
        for name, vals in zip(metric_names, [rrmse_vals, cc_inv, dsnr_inv]):
            r, _ = pearsonr(fd_vals, vals)
            parts.append(f"{name}: r={r:.3f}")
        print(f"  {embedding:<10}  " + "  |  ".join(parts))


if __name__ == "__main__":
    main()
