import matplotlib.pyplot as plt
import re
from collections import defaultdict
import os

# Consistent model styles (marker + color) shared across iEEG and EEG plots
MODEL_STYLE = {
    'Raw':        {'marker': 'o',  'color': '#1f77b4'},  # circle
    'Hand':       {'marker': 's',  'color': '#ff7f0e'},  # square
    'EEGNet':     {'marker': '^',  'color': '#2ca02c'},  # triangle up
    'BrainBERT':  {'marker': 'D',  'color': '#d62728'},  # diamond
    'Brant':      {'marker': 'v',  'color': '#9467bd'},  # triangle down
    'EEGwavenet': {'marker': 'P',  'color': '#8c564b'},  # plus (filled)
    'BENDR':      {'marker': 'X',  'color': '#e377c2'},  # x (filled)
    'BIOT':       {'marker': '*',  'color': '#7f7f7f'},  # star
    'EEGPT':      {'marker': 'p',  'color': '#bcbd22'},  # pentagon
    'LaBraM':     {'marker': 'h',  'color': '#17becf'},  # hexagon
    'SimMTM':     {'marker': 'H',  'color': '#393b79'},  # hexagon2
}

# Sized for NeurIPS 2026: figure will be scaled to ~5.5" text width.
# Target ~9 pt in print → scale up proportionally for a 20" wide source figure.
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 16,
    'axes.labelsize': 16,
    'axes.titlesize': 16,
    'legend.fontsize': 16,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'axes.linewidth': 1.2,
    'grid.linewidth': 0.8,
    'lines.linewidth': 2.0,
})

# Update the paths to exactly where the .md files are located
base_path = "/net/inltitan2.epfl.ch/scratch2/tzhu/MetaEvaluationFramework/NoiseLevel/GaussianNoise/"

file_mapping = {
    f"{base_path}BCIC2A_frequencyMasked.md": "BCIC2A - Frequency Masked Noise",
    f"{base_path}BCIC2A_burstyGaussian.md": "BCIC2A - Bursty Gaussian Noise",
    f"{base_path}sleepEDF_frequencyMasked.md": "SleepEDF - Frequency Masked Noise",
    f"{base_path}SleepEDF_burstyGaussian.md": "SleepEDF - Bursty Gaussian Noise"
}

def parse_eeg_data(filepath):
    """Parses the text file and returns a nested dictionary of the data."""
    parsed_data = {'Non-Scarce': defaultdict(dict), 'Scarce': defaultdict(dict)}
    current_trial_type = None
    
    with open(filepath, 'r') as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            
            # Identify the trial block
            if 'non-scarce' in line:
                current_trial_type = 'Non-Scarce'
            elif 'scarce' in line:
                current_trial_type = 'Scarce'
            # Extract FD values
            elif line.startswith('FD '):
                # Regex to capture: Model Name, Amplitude, and FD Value
                match = re.match(r'FD\s+(.+)\s+([\d\.]+)uV:\s+([\d\.eE+-]+)', line)
                if match and current_trial_type:
                    model = match.group(1).strip()
                    amp = float(match.group(2))
                    val = float(match.group(3))
                    parsed_data[current_trial_type][model][amp] = val
                    
    return parsed_data

# Row labels: scarcity (rows) and trial counts
scarcity_labels = {
    'Non-Scarce': 'Non-Scarce\n(100 Trials)',
    'Scarce':     'Scarce\n(10 Trials)',
}
files = list(file_mapping.items())

# 2. Set up the 2x4 plotting grid (rows = scarcity, cols = dataset/noise type)
fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(20, 8), sharey='row')

# 3. Parse and Plot
for i, (filename, col_title) in enumerate(files):
    if not os.path.exists(filename):
        print(f"Warning: {filename} not found. Skipping.")
        continue

    data = parse_eeg_data(filename)

    for j, scarcity in enumerate(['Non-Scarce', 'Scarce']):
        ax = axes[j, i]

        for model, amps_vals in data[scarcity].items():
            sorted_items = sorted(amps_vals.items())
            amps = [item[0] for item in sorted_items]
            vals = [item[1] for item in sorted_items]

            min_v, max_v = min(vals), max(vals)
            norm_vals = [(v - min_v) / (max_v - min_v) for v in vals] if max_v > min_v else [0] * len(vals)

            style = MODEL_STYLE.get(model, {'marker': 'x', 'color': '#333333'})
            ax.plot(amps, norm_vals,
                    marker=style['marker'],
                    color=style['color'],
                    linewidth=2.0,
                    markersize=8,
                    markeredgewidth=0.6,
                    markeredgecolor='white',
                    label=model)

        # Column title only on top row
        if j == 0:
            ax.set_title(col_title)

        # Row label only on leftmost column
        if i == 0:
            ax.set_ylabel(f"{scarcity_labels[scarcity]}\nNormalised FD (0–1)")
        else:
            ax.set_ylabel("")

        # x-axis label only on bottom row
        ax.set_xlabel("Amplitude (μV)" if j == 1 else "")

        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.6)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

# Single shared legend below the subplots
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels,
           loc='lower center',
           ncol=6,
           fontsize=16,
           markerscale=1.4,
           handlelength=2.0,
           frameon=True,
           framealpha=0.9,
           edgecolor='0.8',
           bbox_to_anchor=(0.5, -0.05))

plt.tight_layout(rect=[0, 0.08, 1, 1])
plt.savefig("eeg_analysis_plots.png", dpi=300, bbox_inches='tight')
plt.show()