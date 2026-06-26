# HUP iEEG Stimulation — Noise Level Results

**Dataset:** `Data/iEEG/HUPiEEGEpilepsyDataset/Stimulation/HUP_3s_stimulation_{X}mA_536trials.npz`  
**Shape:** (536 trials, 59 channels, 1500 samples @ 500 Hz)  
**FD computed between:** `non_seizure_data` (clean) vs `non_seizure_data + non_seizure_artifact` (artifact)

## Notes
- EEGNet: full 1500-sample window fed as (N, 1, 1, 1500); output (N, 176) since 1500//128=11, 11×16=176
- BrainBERT / Hand: STFT with nperseg=512, noverlap=448, clip_fs=40, boundary_clip=3 → 10 usable frames
- Brant: 1500-sample signals zero-padded to 22 500 (15 × 1500) before rewindowing
- Scarce: 10 trials randomly selected with seed=42, indices = [25, 32, 89, 104, 114, 142, 228, 250, 281, 432]

## Non-Scarce: 536 Trials

### Raw
FD Raw Stimulation 40mA: 5201340.166421071
FD Raw Stimulation 44mA: 34059749.21347107
FD Raw Stimulation 48mA: 223032338.44876897
FD Raw Stimulation 52mA: 1460474675.5291526
FD Raw Stimulation 56mA: 9563573342.463827
FD Raw Stimulation 61mA: 100179294805.172
FD Raw Stimulation 67mA: 1678677173208.5413
FD Raw Stimulation 73mA: 28129138300739.375

### Hand
FD Hand Stimulation 40mA: 15635716063.86583
FD Hand Stimulation 44mA: 104284426336.86046
FD Hand Stimulation 48mA: 765451478622.1134
FD Hand Stimulation 52mA: 8502652277598.64
FD Hand Stimulation 56mA: 206319186028761.62
FD Hand Stimulation 61mA: 1.9619538807454124e+16
FD Hand Stimulation 67mA: 5.431354822127562e+18
FD Hand Stimulation 73mA: 1.5564444014957628e+21

### EEGNet
FD EEGNet Stimulation 40mA: 1.415159571411523
FD EEGNet Stimulation 44mA: 9.882288908381083
FD EEGNet Stimulation 48mA: 30.977562008418573
FD EEGNet Stimulation 52mA: 69.75389188678648
FD EEGNet Stimulation 56mA: 36.96497215319434
FD EEGNet Stimulation 61mA: 13.937900377469003
FD EEGNet Stimulation 67mA: 13.787647631051541
FD EEGNet Stimulation 73mA: 13.787647631051541

### BrainBERT
FD BrainBERT Stimulation 40mA: 58.045787797040035
FD BrainBERT Stimulation 44mA: 60.57280375256158
FD BrainBERT Stimulation 48mA: 62.21996548921071
FD BrainBERT Stimulation 52mA: 62.65410988397982
FD BrainBERT Stimulation 56mA: 62.77392875711282
FD BrainBERT Stimulation 61mA: 62.81787323961602
FD BrainBERT Stimulation 67mA: 62.82928004509814
FD BrainBERT Stimulation 73mA: 62.831420857217296

### Brant
FD Brant Stimulation 40mA: 1084.8431167668368
FD Brant Stimulation 44mA: 920.6330111010163
FD Brant Stimulation 48mA: 1044.0819034254864
FD Brant Stimulation 52mA: 1047.8992234778054
FD Brant Stimulation 56mA: 1059.5127681788679
FD Brant Stimulation 61mA: 1064.7151828849433
FD Brant Stimulation 67mA: 1065.9105275495285
FD Brant Stimulation 73mA: 1066.2114414222524

## Scarce: 10 Trials

### Raw
FD Raw Stimulation 40mA: 5203340.439394382
FD Raw Stimulation 44mA: 34072183.49190616
FD Raw Stimulation 48mA: 223119476.66309324
FD Raw Stimulation 52mA: 1460971443.5009558
FD Raw Stimulation 56mA: 9567018327.667587
FD Raw Stimulation 61mA: 100217052322.68864
FD Raw Stimulation 67mA: 1679289112822.056
FD Raw Stimulation 73mA: 28139336657546.316

### Hand
FD Hand Stimulation 40mA: 15642836282.006582
FD Hand Stimulation 44mA: 104335516835.38739
FD Hand Stimulation 48mA: 770334420737.6328
FD Hand Stimulation 52mA: 8240316273552.065
FD Hand Stimulation 56mA: 199526195098832.4
FD Hand Stimulation 61mA: 2.0413987904390148e+16
FD Hand Stimulation 67mA: 5.425263722534735e+18
FD Hand Stimulation 73mA: 1.532204916958852e+21

### EEGNet
FD EEGNet Stimulation 40mA: 1.4443594119722503
FD EEGNet Stimulation 44mA: 9.880560475420666
FD EEGNet Stimulation 48mA: 30.54829169410631
FD EEGNet Stimulation 52mA: 70.11302519871582
FD EEGNet Stimulation 56mA: 36.802187152268374
FD EEGNet Stimulation 61mA: 13.928099801707019
FD EEGNet Stimulation 67mA: 13.787634019161654
FD EEGNet Stimulation 73mA: 13.787634019161654

### BrainBERT
FD BrainBERT Stimulation 40mA: 53.52898831138885
FD BrainBERT Stimulation 44mA: 56.261777270839
FD BrainBERT Stimulation 48mA: 57.936087571404464
FD BrainBERT Stimulation 52mA: 58.39985648616218
FD BrainBERT Stimulation 56mA: 58.5214321940631
FD BrainBERT Stimulation 61mA: 58.5654584678423
FD BrainBERT Stimulation 67mA: 58.57743440453844
FD BrainBERT Stimulation 73mA: 58.579807532224095

### Brant
FD Brant Stimulation 40mA: 1077.8955563135253
FD Brant Stimulation 44mA: 917.8287103922654
FD Brant Stimulation 48mA: 1042.6369548129119
FD Brant Stimulation 52mA: 1048.0705436834664
FD Brant Stimulation 56mA: 1059.770315547771
FD Brant Stimulation 61mA: 1064.7059042448086
FD Brant Stimulation 67mA: 1065.9103841097165
FD Brant Stimulation 73mA: 1066.2121174823112
