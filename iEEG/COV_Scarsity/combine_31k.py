"""
Combine per-model output files into per-dataset markdown files for the plot script.
Reads: cov_scarcity_31k_{raw,hand,EEGNet,BrainBERT,Brant}.md (each has all 3 datasets)
Writes: cov_scarcity_31k_HUP_bursty.md, cov_scarcity_31k_HUP_freqmasked.md, cov_scarcity_31k_HUP_stim.md
"""
import re
from collections import defaultdict

model_files = [
    'MetaEvaluationFramework/iEEG/COV_Scarsity/cov_scarcity_31k_raw.md',
    'MetaEvaluationFramework/iEEG/COV_Scarsity/cov_scarcity_31k_hand.md',
    'MetaEvaluationFramework/iEEG/COV_Scarsity/cov_scarcity_31k_EEGNet.md',
    'MetaEvaluationFramework/iEEG/COV_Scarsity/cov_scarcity_31k_BrainBERT.md',
    'MetaEvaluationFramework/iEEG/COV_Scarsity/cov_scarcity_31k_Brant.md',
]

dataset_map = {
    'HUP Bursty Gaussian (singlechannel)': 'HUP_bursty',
    'HUP Frequency Masked (singlechannel)': 'HUP_freqmasked',
    'HUP Stimulation 73mA (singlechannel)': 'HUP_stim',
}

# Collect FD lines per dataset
data = defaultdict(list)

for fpath in model_files:
    current_dataset = None
    try:
        with open(fpath) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if not line.startswith('FD'):
                    current_dataset = line
                else:
                    if current_dataset:
                        data[current_dataset].append(line)
    except FileNotFoundError:
        print(f"WARNING: {fpath} not found, skipping")

# Write per-dataset files
for ds_name, suffix in dataset_map.items():
    out_path = f'MetaEvaluationFramework/iEEG/COV_Scarsity/cov_scarcity_31k_{suffix}.md'
    with open(out_path, 'w') as f:
        f.write(ds_name + '\n')
        for line in data.get(ds_name, []):
            f.write(line + '\n')
        f.write('\n')
    print(f"Wrote {out_path} ({len(data.get(ds_name, []))} FD lines)")
