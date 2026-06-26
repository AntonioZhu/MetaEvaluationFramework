import pandas as pd
import matplotlib.pyplot as plt
import re
import glob

# 1. Find all matching markdown files
file_paths = sorted(glob.glob('MetaEvaluationFramework/iEEG/COV_Scarsity/cov_scarcity_31k_*.md'))

# 2. Parse the text data from each file into a pandas DataFrame
records = []

for file_path in file_paths:
    current_dataset = None
    with open(file_path, 'r') as file:
        for line in file:
            line = line.strip()
            if not line:
                continue

            if not line.startswith("FD"):
                current_dataset = line
            else:
                # Match pattern: FD <Model> <X> samples: <Value> (handles scientific notation)
                match = re.match(r"FD\s+(.*?)\s+(\d+)\s+samples:\s+([-\d\.eE\+]+)", line)
                if match:
                    model = match.group(1)
                    samples = int(match.group(2))
                    value = float(match.group(3))
                    records.append({
                        "Dataset": current_dataset,
                        "Model": model,
                        "Samples": samples,
                        "FD_Value": value
                    })

df = pd.DataFrame(records)

# 3. Apply Min-Max Normalization per Dataset & Model
df['Normalized_FD'] = df.groupby(['Dataset', 'Model'])['FD_Value'].transform(
    lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() != x.min() else 0
)

# 4. Set up the plotting grid
datasets = df['Dataset'].unique()
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
axes = axes.flatten()

# 5. Plot the data
models = df['Model'].unique()
markers = ['o', 's', '^', 'D', 'v']

for i, dataset in enumerate(datasets):
    ax = axes[i]
    subset = df[df['Dataset'] == dataset]

    for j, model in enumerate(models):
        model_data = subset[subset['Model'] == model].sort_values(by="Samples")
        ax.plot(model_data['Samples'], model_data['Normalized_FD'],
                marker=markers[j % len(markers)], label=model, linewidth=2, alpha=0.8)

    ax.set_title(dataset, fontsize=14, fontweight='bold')
    ax.set_xlabel("Sample Size", fontsize=12)
    ax.set_ylabel("Normalized FD Value", fontsize=12)
    ax.set_xticks([5, 10, 15, 30, 60, 120, 250, 500, 1000, 2000, 3000,
                   5000, 8000, 12000, 16000, 20000, 25000, 31000])
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, linestyle='--', alpha=0.6)

    if i == 0:
        ax.legend(title="Models", loc="best")

plt.tight_layout()
plt.suptitle("Normalized Fréchet Distance (FD) vs Sample Size (31k HUP)", fontsize=18, y=1.02, fontweight='bold')
plt.savefig('MetaEvaluationFramework/iEEG/COV_Scarsity/ieeg_scarcity_31k.jpg', bbox_inches='tight', dpi=150)
