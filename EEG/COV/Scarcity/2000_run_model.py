"""
EEG COV Scarcity – Run any model script on all 4 datasets with extended trial sizes.
Usage: python 2000_run_model.py <original_script.py>

This script:
1. Imports the original script (which loads the model)
2. Overrides its test loop to iterate over all 4 datasets with Ns up to 2000
"""
import sys
import os
import re
import subprocess
from pathlib import Path

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parents[1]

# Each model script has the same pattern: load model, loop over test_Ns
# We'll modify them by replacing the bottom loop section

def create_modified_script(original_path, output_path):
    """Read original script, replace the test loop to iterate all datasets."""
    with open(original_path) as f:
        content = f.read()

    # Find the model name from print statements
    model_name_match = re.search(r'print\(f"FD (\w+) COV', content)
    if not model_name_match:
        print(f"Could not find model name in {original_path}")
        return None
    model_name = model_name_match.group(1)

    # Find where test_Ns is defined (the active one, not commented)
    # Replace from the first active test_Ns line to end of file
    lines = content.split('\n')

    # Find the LAST occurrence of "test_Ns = " that's not commented
    cut_line = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('test_Ns = ') and not stripped.startswith('#'):
            cut_line = i

    if cut_line is None:
        print(f"Could not find test_Ns in {original_path}")
        return None

    # Keep everything before test_Ns line
    header = '\n'.join(lines[:cut_line])

    # Determine if model needs reshape (single-channel) or keeps multichannel
    # Check if there's a reshape call before model inference
    needs_reshape = 'reshape(-1, wav_move.shape[-1])' in content or 'reshape(-1, wav_move.shape[2])' in content
    uses_unsqueeze1_unsqueeze1 = '.unsqueeze(1).unsqueeze(1)' in content  # EEGNet pattern
    uses_unsqueeze1 = '.unsqueeze(1)' in content and not uses_unsqueeze1_unsqueeze1  # EEGWaveNet/SimMTM

    # Check model forward pattern
    has_3_outputs = 'out_clean1' in content or 'out_clean2' in content  # SimMTM returns 3
    has_2_outputs = '_, feat_' in content  # BENDR, BIOT, LaBraM, EEGPT
    needs_feat_reshape = 'feat_move.reshape(feat_move.shape[0], -1)' in content  # EEGPT

    # Determine if EEGWaveNet (only BCIC2A)
    is_eegwavenet = model_name == 'EEGWaveNet'

    # Build the new loop section
    new_loop = f'''
test_Ns = [5, 10, 15, 30, 60, 120, 250, 500, 1000, 2000]

datasets = [
    ("BCIC2A Bursty Gaussian", str(root_dir / "Data/EEG/BCIC2A/BurstyGaussian/BCIC2A_randomized_bursty_500uV.npz")),
    ("BCIC2A Frequency Masked", str(root_dir / "Data/EEG/BCIC2A/FrequencyMasked/BCIC2A_freq_masked_500uV.npz")),
'''
    if not is_eegwavenet:
        new_loop += f'''    ("SleepEDF Bursty Gaussian", str(root_dir / "Data/EEG/SleepEDF/BurstyGaussian/SleepEDF_randomized_bursty_500uV.npz")),
    ("SleepEDF Frequency Masked", str(root_dir / "Data/EEG/SleepEDF/FrequencyMasked/SleepEDF_freq_masked_500uV.npz")),
'''
    new_loop += f''']

root_dir = Path("{root_dir}")

for label, path in datasets:
    print(f"\\n{{label}}", flush=True)
    data = np.load(path, allow_pickle=True)
    clean_data = data['data']
    artifact = data['artifact']

    for test_N in test_Ns:
        wav_move = clean_data[:test_N]
        wav_rest = (clean_data + artifact)[:test_N]
'''

    if needs_reshape and (uses_unsqueeze1_unsqueeze1 or (not has_2_outputs and not has_3_outputs)):
        # EEGNet or raw-like reshape
        new_loop += '''        wav_move = wav_move.reshape(-1, wav_move.shape[-1])
        wav_rest = wav_rest.reshape(-1, wav_rest.shape[-1])
'''

    if uses_unsqueeze1_unsqueeze1:
        # EEGNet
        new_loop += f'''        with torch.no_grad():
            out_move = model(torch.tensor(wav_move, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1))
            out_rest = model(torch.tensor(wav_rest, dtype=torch.float32, device=device).unsqueeze(1).unsqueeze(1))
        mu_c, sig_c = compute_statistics_gpu(out_move)
        mu_n, sig_n = compute_statistics_gpu(out_rest)
'''
    elif has_3_outputs:
        # SimMTM - reshape then unsqueeze
        new_loop += f'''        wav_move_flat = wav_move.reshape(-1, wav_move.shape[-1])
        wav_rest_flat = wav_rest.reshape(-1, wav_rest.shape[-1])
        with torch.no_grad():
            _, _, out_move = model.forward(torch.FloatTensor(wav_move_flat).to(device).unsqueeze(1))
            _, _, out_rest = model.forward(torch.FloatTensor(wav_rest_flat).to(device).unsqueeze(1))
        mu_c, sig_c = compute_statistics_gpu(out_move)
        mu_n, sig_n = compute_statistics_gpu(out_rest)
'''
    elif has_2_outputs and needs_feat_reshape:
        # EEGPT
        new_loop += f'''        with torch.no_grad():
            _, feat_move = model(torch.tensor(wav_move, dtype=torch.float32, device=device))
            _, feat_rest = model(torch.tensor(wav_rest, dtype=torch.float32, device=device))
        feat_move = feat_move.reshape(feat_move.shape[0], -1)
        feat_rest = feat_rest.reshape(feat_rest.shape[0], -1)
        mu_c, sig_c = compute_statistics_gpu(feat_move)
        mu_n, sig_n = compute_statistics_gpu(feat_rest)
'''
    elif has_2_outputs:
        # BENDR, BIOT, LaBraM
        new_loop += f'''        with torch.no_grad():
            _, feat_move = model(torch.tensor(wav_move, dtype=torch.float32, device=device))
            _, feat_rest = model(torch.tensor(wav_rest, dtype=torch.float32, device=device))
        mu_c, sig_c = compute_statistics_gpu(feat_move)
        mu_n, sig_n = compute_statistics_gpu(feat_rest)
'''
    elif uses_unsqueeze1:
        # EEGWaveNet
        new_loop += f'''        with torch.no_grad():
            out_move = model(torch.tensor(wav_move, dtype=torch.float32, device=device).unsqueeze(1))
            out_rest = model(torch.tensor(wav_rest, dtype=torch.float32, device=device).unsqueeze(1))
        mu_c, sig_c = compute_statistics_gpu(out_move)
        mu_n, sig_n = compute_statistics_gpu(out_rest)
'''

    new_loop += f'''        fid = calculate_fid_gpu_exact(mu_c, sig_c, mu_n, sig_n)
        print(f"FD {model_name} COV {{test_N}} samples: {{fid.item()}}", flush=True)
'''

    modified = header + '\n' + new_loop

    with open(output_path, 'w') as f:
        f.write(modified)

    return model_name


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python 2000_run_model.py <original_script.py>")
        sys.exit(1)

    original = sys.argv[1]
    original_path = current_dir / original

    if not original_path.exists():
        print(f"File not found: {original_path}")
        sys.exit(1)

    stem = original_path.stem
    output_path = current_dir / f"2000_{stem}.py"

    model_name = create_modified_script(original_path, output_path)
    if model_name:
        print(f"Created {output_path} for model {model_name}")
        print(f"Run with: python {output_path}")
