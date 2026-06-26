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

base_path = os.path.dirname(os.path.abspath(__file__)) + "/"

file_mapping = {
    f"{base_path}BCIC2A_EMG.md": "BCIC2A - EMG Noise",
    f"{base_path}SleepEDF_EMG.md": "SleepEDF - EMG Noise",
}

def parse_eeg_data(filepath):
    """Parses the text file and returns a nested dictionary of the data.
    Supports both uV and dB units in the format: FD ModelName <value><unit>: <fd_value>
    """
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
            # Extract FD values (supports both uV and dB)
            elif line.startswith('FD '):
                match = re.match(r'FD\s+(.+)\s+(-?[\d\.]+)dB:\s+([\d\.eE+-]+)', line)
                if match and current_trial_type:
                    model = match.group(1).strip()
                    amp = float(match.group(2))
                    val = float(match.group(3))
                    parsed_data[current_trial_type][model][amp] = val

    return parsed_data

files = list(file_mapping.items())
n_cols = len(files)

# Determine number of rows based on available scarcity levels
# For EMG we currently only have scarce results
fig, axes = plt.subplots(nrows=1, ncols=max(n_cols, 1), figsize=(8 * n_cols, 5),
                         squeeze=False)

for i, (filename, col_title) in enumerate(files):
    if not os.path.exists(filename):
        print(f"Warning: {filename} not found. Skipping.")
        continue

    data = parse_eeg_data(filename)

    # Plot whichever scarcity levels are available
    for scarcity in ['Non-Scarce', 'Scarce']:
        if not data[scarcity]:
            continue

        ax = axes[0, i]

        for model, amps_vals in data[scarcity].items():
            sorted_items = sorted(amps_vals.items(), reverse=True)
            amps = [-item[0] for item in sorted_items]  # negate SNR so higher = more noise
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

        ax.set_title(col_title)
        if i == 0:
            ax.set_ylabel("Normalised FD (0\u20131)")
        ax.set_xlabel("Noise Level (\u2212SNR dB)")
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.6)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

# Single shared legend below the subplots
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels,
           loc='lower center',
           ncol=min(6, len(labels)),
           fontsize=16,
           markerscale=1.4,
           handlelength=2.0,
           frameon=True,
           framealpha=0.9,
           edgecolor='0.8',
           bbox_to_anchor=(0.5, -0.10))

plt.tight_layout(rect=[0, 0.12, 1, 1])
save_path = os.path.join(base_path, "eeg_emg_analysis_plots.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Saved plot to {save_path}")
plt.show()
