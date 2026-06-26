# SWEC-ETHZ Stimulation — Noise Level Results

**Dataset:** `Data/iEEG/SWECETHZ/Stimulation/SEWCETHZ_4s_stimulation_{X}mA_10trials.npz`
**Shape:** (10 trials, 88 channels, 2048 samples @ 512 Hz)
**FD computed between:** `non_seizure_data` (clean) vs `non_seizure_data + non_seizure_artifact` (artifact)

## Notes
- EEGNet: each 4 s waveform chunked into 4 × 512-sample (1 s) windows before encoding
- BrainBERT / Hand: STFT with nperseg=512, noverlap=448, clip_fs=40, boundary_clip=3
- Brant: 2048-sample signals zero-padded to 22 500 (15 × 1500) before rewindowing
- EEGWaveNet: 160-dim pre-classifier concat embedding (replaces log-softmax output)

## Raw

FD Raw Stimulation 40mA: 7079123.498760015
FD Raw Stimulation 44mA: 46342371.04081407
FD Raw Stimulation 48mA: 303370262.89569324
FD Raw Stimulation 52mA: 1986031521.3372364
FD Raw Stimulation 56mA: 13001626967.764784
FD Raw Stimulation 61mA: 136136887213.07098
FD Raw Stimulation 67mA: 2280278263430.435
FD Raw Stimulation 73mA: 38193387663616.86

## Hand

FD Hand Stimulation 40mA: 22691501987.08185
FD Hand Stimulation 44mA: 154388827647.3546
FD Hand Stimulation 48mA: 1048881539118.1655
FD Hand Stimulation 52mA: 7965445713611.112
FD Hand Stimulation 56mA: 97867221202428.77
FD Hand Stimulation 61mA: 6365769286490017.0
FD Hand Stimulation 67mA: 1.6642778669818522e+18
FD Hand Stimulation 73mA: 4.648626929740043e+20

## EEGNet

FD EEGNet Stimulation 40mA: 0.16839577192860355
FD EEGNet Stimulation 44mA: 1.7416661014214243
FD EEGNet Stimulation 48mA: 3.4826835934354152
FD EEGNet Stimulation 52mA: 3.745061263896863
FD EEGNet Stimulation 56mA: 3.763229951844029
FD EEGNet Stimulation 61mA: 3.7636840172885053
FD EEGNet Stimulation 67mA: 3.7636840172885053
FD EEGNet Stimulation 73mA: 3.7636840172885053

## BrainBERT

FD BrainBERT Stimulation 40mA: 0.7194645874720749
FD BrainBERT Stimulation 44mA: 1.7720929547984312
FD BrainBERT Stimulation 48mA: 4.4669596381172845
FD BrainBERT Stimulation 52mA: 11.98410944733022
FD BrainBERT Stimulation 56mA: 22.90459235151024
FD BrainBERT Stimulation 61mA: 34.57885695577536
FD BrainBERT Stimulation 67mA: 44.44466982304156
FD BrainBERT Stimulation 73mA: 49.49292471424826

## Brant

FD Brant Stimulation 40mA: 99.90340683058696
FD Brant Stimulation 44mA: 239.39216834671691
FD Brant Stimulation 48mA: 425.2098177395154
FD Brant Stimulation 52mA: 510.8454411257037
FD Brant Stimulation 56mA: 504.39275048754735
FD Brant Stimulation 61mA: 508.61239689429425
FD Brant Stimulation 67mA: 510.3463576758636
FD Brant Stimulation 73mA: 513.0979793769948

## EEGWaveNet

FD EEGWaveNet Stimulation 40mA: 2.610600320760783
FD EEGWaveNet Stimulation 44mA: 48.96209831307717
FD EEGWaveNet Stimulation 48mA: 590.3866017176503
FD EEGWaveNet Stimulation 52mA: 5070.249531013398
FD EEGWaveNet Stimulation 56mA: 37098.967241101105
FD EEGWaveNet Stimulation 61mA: 408575.1775185783
FD EEGWaveNet Stimulation 67mA: 6962218.164294766
FD EEGWaveNet Stimulation 73mA: 117102782.41574103
