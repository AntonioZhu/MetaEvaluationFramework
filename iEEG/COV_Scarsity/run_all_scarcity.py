"""
Runner: executes all five 3000_*.py scarcity scripts, collates output into
six markdown files (one per dataset+noise combination).
"""
import subprocess, sys, re
from pathlib import Path
from collections import defaultdict

scripts = ["3000_raw.py", "3000_hand.py", "3000_EEGNet.py", "3000_BrainBERT.py", "3000_Brant.py"]
script_dir = Path(__file__).resolve().parent
root_dir = script_dir.parents[1]

# dataset label → model → [(N, fid), ...]
results = defaultdict(lambda: defaultdict(list))

for script in scripts:
    print(f"\n{'='*60}")
    print(f"Running {script} ...")
    print(f"{'='*60}")
    proc = subprocess.run(
        [sys.executable, str(script_dir / script)],
        capture_output=True, text=True, cwd=str(root_dir)
    )
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)

    current_label = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        # Dataset header lines (no "FD" prefix)
        if not line.startswith("FD") and not line.startswith("GPU"):
            current_label = line
            continue
        # Parse: "FD <Model> <N> samples: <value>"
        m = re.match(r"FD\s+(\S+)\s+(\d+)\s+samples?:\s+(.+)", line)
        if m and current_label:
            model_name = m.group(1)
            N = int(m.group(2))
            fid_val = m.group(3)
            results[current_label][model_name].append((N, fid_val))

# ─── Write six markdown files ─────────────────────────────────────────────────
label_to_filename = {
    "SWECETHZ Bursty Gaussian":            "cov_scarcity_3000_SWEC_bursty.md",
    "SWECETHZ Frequency Masked":           "cov_scarcity_3000_SWEC_freqmasked.md",
    "SWECETHZ Stimulation 73mA":           "cov_scarcity_3000_SWEC_stim.md",
    "HUP Bursty Gaussian (singlechannel)": "cov_scarcity_3000_HUP_bursty.md",
    "HUP Frequency Masked (singlechannel)":"cov_scarcity_3000_HUP_freqmasked.md",
    "HUP Stimulation 73mA (singlechannel)":"cov_scarcity_3000_HUP_stim.md",
}

model_order = ["Raw", "Hand", "EEGNet", "BrainBERT", "Brant"]

for label, filename in label_to_filename.items():
    out_path = script_dir / filename
    with open(out_path, "w") as f:
        f.write(f"{label}\n")
        for model_name in model_order:
            if model_name in results[label]:
                entries = sorted(results[label][model_name], key=lambda x: x[0])
                for N, fid_val in entries:
                    f.write(f"FD {model_name} {N} samples: {fid_val}\n")
                f.write("\n")
    print(f"Wrote {out_path}")

print("\nDone!")
