"""
Parse FD values from FD_artifact_cancellation.md, compute min-max normalised
FD (Clean-Artifact only) per embedding, and rank denoising methods
(rank 1 = smallest FD).
"""

import re
import pandas as pd
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Shorter display names for denoising methods
# ---------------------------------------------------------------------------

METHOD_ALIASES = {
    "adaptive_filtering_32_0.05_1.0_cleaned": "adaptive_filtering",
    "eraasr_ch4_pu2_tr2_omit2_pu1_tr0_pca_omitted_cleaned": "eraasr",
    "hard_fft_comb_bw5.0_cleaned": "hard_fft",
    "ica_cleaned": "ica",
    "linear_interpolation_1.5_0.5_cleaned": "linear_interpolation",
    "smooth_fft_comb_bw5.0_cleaned": "smooth_fft",
    "svd_cleaned_k3": "svd",
}

# ---------------------------------------------------------------------------
# Parse
# ---------------------------------------------------------------------------

def parse_fd_file(path: str) -> pd.DataFrame:
    """Parse FD_artifact_cancellation.md and return a long-format DataFrame:
       method, embedding, fd_value
    Only Clean-Artifact values are retained.
    """
    records = []
    current_method = None

    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue

            m = re.match(r"^Processing (.+)$", line)
            if m:
                current_method = METHOD_ALIASES.get(m.group(1), m.group(1))
                continue

            m = re.match(r"^FD (\S+) Clean-Artifact = ([-\d.]+)$", line)
            if m and current_method:
                records.append({
                    "method": current_method,
                    "embedding": m.group(1),
                    "fd_value": float(m.group(2)),
                })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Normalise (min-max within each embedding) and rank
# ---------------------------------------------------------------------------

def minmax_normalise(series: pd.Series) -> pd.Series:
    lo, hi = series.min(), series.max()
    if hi == lo:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - lo) / (hi - lo)


def add_normalised_and_rank(df: pd.DataFrame) -> pd.DataFrame:
    groups = []
    for emb, grp in df.groupby("embedding"):
        grp = grp.copy()
        grp["fd_normalised"] = minmax_normalise(grp["fd_value"])
        grp["rank"] = grp["fd_value"].rank(method="min").astype(int)
        groups.append(grp)
    return (
        pd.concat(groups)
        .sort_values(["embedding", "rank"])
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    md_path = Path(__file__).parent / "FD_artifact_cancellation.md"
    df = parse_fd_file(md_path)
    df = add_normalised_and_rank(df)

    pd.set_option("display.float_format", "{:.6f}".format)
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.width", 120)

    print("=" * 90)
    print("Normalised FD (Clean-Artifact) and rankings per embedding")
    print("(min-max normalisation within each embedding; rank 1 = smallest FD = best)")
    print("=" * 90)

    for emb, grp in df.groupby("embedding"):
        print(f"\n--- Embedding: {emb} ---")
        display = grp[["rank", "method", "fd_value", "fd_normalised"]].copy()
        display.columns = ["Rank", "Method", "FD (raw)", "FD (normalised)"]
        print(display.to_string(index=False))

    # Wide pivot: normalised FD, rows = method, columns = embedding
    print("\n\n" + "=" * 90)
    print("Pivot – normalised FD  (rows = method, columns = embedding)")
    print("=" * 90)
    pivot_norm = df.pivot_table(index="method", columns="embedding", values="fd_normalised")
    print(pivot_norm.round(4).to_string())

    print("\n\n" + "=" * 90)
    print("Pivot – rank  (rows = method, columns = embedding)")
    print("=" * 90)
    pivot_rank = df.pivot_table(index="method", columns="embedding", values="rank", aggfunc="first")
    print(pivot_rank.to_string())

    # Save CSV
    out_path = Path(__file__).parent / "FD_normalized_ranking.csv"
    df.to_csv(out_path, index=False)
    print(f"\nFull results saved to {out_path}")


if __name__ == "__main__":
    main()
