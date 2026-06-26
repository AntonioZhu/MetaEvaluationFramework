import matplotlib.pyplot as plt
import numpy as np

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
_DEFAULT_STYLE = {'marker': 'x', 'color': '#333333'}

file_path = 'iEEG/NoiseLevel/noiselevels.md'

parsed_data = {}

with open(file_path, 'r') as file:
    for line in file:
        line = line.strip()
        if not line or ':' not in line or 'Stimulation' not in line:
            continue
        try:
            parts = line.split(':')
            model_stim = parts[0].strip()
            model_stim = model_stim.replace('*', '').replace('#', '').strip()
            val = float(parts[1].strip())
            model = model_stim.replace('FD ', '').split(' Stimulation')[0]
            stim = int(model_stim.split('Stimulation ')[1].replace('mA', ''))
            if model not in parsed_data:
                parsed_data[model] = {'stim': [], 'fd': []}
            parsed_data[model]['stim'].append(stim)
            parsed_data[model]['fd'].append(val)
        except ValueError:
            continue

# Professional academic style settings
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.5,
})

fig, ax = plt.subplots(figsize=(7, 5))

for model, vals in parsed_data.items():
    sorted_indices = np.argsort(vals['stim'])
    stims = np.array(vals['stim'])[sorted_indices]
    fds = np.array(vals['fd'])[sorted_indices]
    fds_norm = fds / np.max(fds)

    style = MODEL_STYLE.get(model, _DEFAULT_STYLE)
    ax.plot(stims, fds_norm,
            marker=style['marker'],
            color=style['color'],
            linewidth=1.5,
            markersize=6,
            markeredgewidth=0.5,
            markeredgecolor='white',
            label=model)

ax.set_yscale('log')
ax.set_xlabel('Stimulation Current (mA)')
ax.set_ylabel('Normalised Fréchet Distance (log scale)')
ax.set_title('Stimulation Current vs. Normalised Fréchet Distance')
ax.legend(frameon=True, framealpha=0.9, edgecolor='0.8', loc='best')
ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.6)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('stimulation_current_vs_normalised_fd.png', dpi=300, bbox_inches='tight')
print("Plot saved successfully as 'stimulation_current_vs_normalised_fd.png'")