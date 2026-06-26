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
    'BENDR':      {'marker': 'X',  'color': '#e377c2'},  # x (filled)
    'BIOT':       {'marker': '*',  'color': '#7f7f7f'},  # star
    'EEGPT':      {'marker': 'p',  'color': '#bcbd22'},  # pentagon
    'LaBraM':     {'marker': 'h',  'color': '#17becf'},  # hexagon
    'SimMTM':     {'marker': 'H',  'color': '#393b79'},  # hexagon2
}

# Sized for NeurIPS 2026: figure will be scaled to ~5.5" text width.
# Target ~9 pt in print → scale up proportionally for a 10" wide source figure.
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 16,
    'axes.labelsize': 16,
    'axes.titlesize': 16,
    'legend.fontsize': 13,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'axes.linewidth': 1.2,
    'grid.linewidth': 0.8,
    'lines.linewidth': 2.0,
})

base_path = "/net/inltitan2.epfl.ch/scratch2/tzhu/MetaEvaluationFramework/iEEG/NoiseLevel/"

# 1. Define files: (filepath, col_title, parser_type, x_label, yscale)
# parser_type: 'uv' for μV noise files, 'ma' for stimulation files
# yscale: 'linear' plots normalised FD [0–1]; 'log' plots raw FD on log scale
_swec_stim = {'Non-Scarce': f"{base_path}SWEC_stimulation_nonscarce.md",
              'Scarce':     f"{base_path}SWEC_stimulation.md"}
_hup_stim  = f"{base_path}HUP_stimulation.md"

file_configs = [
    (f"{base_path}SWEC_frequencyMasked.md",  "SWEC - Freq. Masked",        'uv', "Amplitude (μV)", 'linear'),
    (f"{base_path}SWEC_burstyGaussian.md",   "SWEC - Bursty Gaussian",     'uv', "Amplitude (μV)", 'linear'),
    (_swec_stim,                             "SWEC - Stimulation (lin)",   'ma', "Amplitude (mA)", 'linear'),
    (_swec_stim,                             "SWEC - Stimulation (log)",   'ma', "Amplitude (mA)", 'log'),
    (f"{base_path}HUP_FrequencyMasked.md",   "HUP - Freq. Masked",         'uv', "Amplitude (μV)", 'linear'),
    (f"{base_path}HUP_BurstyGaussian.md",    "HUP - Bursty Gaussian",      'uv', "Amplitude (μV)", 'linear'),
    (_hup_stim,                              "HUP - Stimulation (lin)",    'ma', "Amplitude (mA)", 'linear'),
    (_hup_stim,                              "HUP - Stimulation (log)",    'ma', "Amplitude (mA)", 'log'),
]

EXCLUDED_MODELS = {'EEGwavenet', 'EEGWaveNet'}

def parse_eeg_data(filepath):
    """Parse μV noise files (Non-Scarce / Scarce sections, amplitude in μV)."""
    parsed_data = {'Non-Scarce': defaultdict(dict), 'Scarce': defaultdict(dict)}
    current_trial_type = None

    with open(filepath, 'r') as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            if 'Non-Scarce' in line:
                current_trial_type = 'Non-Scarce'
            elif 'Scarce' in line:
                current_trial_type = 'Scarce'
            elif line.startswith('FD '):
                match = re.match(r'FD\s+(.+)\s+([\d\.]+)uV:\s+([\d\.eE+-]+)', line)
                if match and current_trial_type:
                    model = match.group(1).strip()
                    if model in EXCLUDED_MODELS:
                        continue
                    amp = float(match.group(2))
                    val = float(match.group(3))
                    parsed_data[current_trial_type][model][amp] = val

    return parsed_data

def parse_stimulation_data(filepath, force_section=None):
    """Parse stimulation files (optional Non-Scarce/Scarce sections, amplitude in mA).
    If force_section is given, all data is placed in that section regardless of headers."""
    parsed_data = {'Non-Scarce': defaultdict(dict), 'Scarce': defaultdict(dict)}
    current_trial_type = force_section or 'Non-Scarce'

    with open(filepath, 'r') as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            if force_section is None:
                if 'Non-Scarce' in line:
                    current_trial_type = 'Non-Scarce'
                elif 'Scarce' in line:
                    current_trial_type = 'Scarce'
            if line.startswith('FD '):
                # Format: FD {Model} Stimulation {X}mA: {value}
                match = re.match(r'FD\s+(.+?)\s+Stimulation\s+([\d\.]+)mA:\s+([\d\.eE+-]+)', line)
                if match:
                    model = match.group(1).strip()
                    if model in EXCLUDED_MODELS:
                        continue
                    amp = float(match.group(2))
                    val = float(match.group(3))
                    parsed_data[current_trial_type][model][amp] = val

    return parsed_data

# Row labels
scarcity_labels = {
    'Non-Scarce': 'Non-Scarce\n(100 Trials)',
    'Scarce':     'Scarce\n(10 Trials)',
}

datasets = {
    'SWEC': file_configs[:4],
    'HUP':  file_configs[4:],
}

def load_data(filename, parser_type):
    if isinstance(filename, dict):
        data = {'Non-Scarce': defaultdict(dict), 'Scarce': defaultdict(dict)}
        for section, path in filename.items():
            if not os.path.exists(path):
                print(f"Warning: {path} not found. Skipping.")
                continue
            section_data = parse_stimulation_data(path, force_section=section)
            data[section] = section_data[section]
        return data
    if not os.path.exists(filename):
        print(f"Warning: {filename} not found. Skipping.")
        return None
    return parse_stimulation_data(filename) if parser_type == 'ma' else parse_eeg_data(filename)

def plot_dataset(cols, out_filename):
    fig, axes = plt.subplots(nrows=2, ncols=len(cols), figsize=(20, 8))

    for i, (filename, col_title, parser_type, x_label, yscale) in enumerate(cols):
        data = load_data(filename, parser_type)
        if data is None:
            continue

        use_log = (yscale == 'log')

        for j, scarcity in enumerate(['Non-Scarce', 'Scarce']):
            ax = axes[j, i]

            if not data[scarcity]:
                ax.set_visible(False)
                continue

            for model, amps_vals in data[scarcity].items():
                sorted_items = sorted(amps_vals.items())
                amps = [item[0] for item in sorted_items]
                vals = [item[1] for item in sorted_items]

                if use_log:
                    plot_vals = vals
                else:
                    min_v, max_v = min(vals), max(vals)
                    plot_vals = [(v - min_v) / (max_v - min_v) for v in vals] if max_v > min_v else [0] * len(vals)

                style = MODEL_STYLE.get(model, {'marker': 'x', 'color': '#333333'})
                ax.plot(amps, plot_vals,
                        marker=style['marker'],
                        color=style['color'],
                        linewidth=2.0,
                        markersize=8,
                        markeredgewidth=0.6,
                        markeredgecolor='white',
                        label=model)

            if use_log:
                ax.set_yscale('log')

            if j == 0:
                ax.set_title(col_title)
            if i == 0:
                y_label = f"{scarcity_labels[scarcity]}\n{'FD (log scale)' if use_log else 'Normalised FD (0–1)'}"
                ax.set_ylabel(y_label)
            else:
                ax.set_ylabel("")
            ax.set_xlabel(x_label if j == 1 else "")
            ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.6)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

    all_handles, all_labels = {}, {}
    for ax in axes.flat:
        if ax.get_visible():
            for h, l in zip(*ax.get_legend_handles_labels()):
                all_handles.setdefault(l, h)
                all_labels[l] = l
    handles = list(all_handles.values())
    labels  = list(all_labels.keys())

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

    plt.tight_layout()
    plt.savefig(out_filename, dpi=300, bbox_inches='tight')
    plt.show()

plot_dataset(datasets['SWEC'], "ieeg_swec_monotonicity.png")
plot_dataset(datasets['HUP'],  "ieeg_hup_monotonicity.png")