import pandas as pd
import matplotlib.pyplot as plt
import re

# 1. Path to your uploaded markdown file
file_path = 'MetaEvaluationFramework/iEEG/COV_Scarsity/cov_scarcity.md'

# 2. Parse the text data from the file into a pandas DataFrame
records = []
current_dataset = None

with open(file_path, 'r') as file:
    for line in file:
        line = line.strip()
        if not line:
            continue
            
        # If the line doesn't start with 'FD', treat it as a dataset title
        if not line.startswith("FD"):
            current_dataset = line
        else:
            # Match pattern: FD <Model> <X> samples: <Value>
            match = re.match(r"FD\s+(.*?)\s+(\d+)\s+samples:\s+([-\d\.]+)", line)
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
# Formula: (x - min) / (max - min)
df['Normalized_FD'] = df.groupby(['Dataset', 'Model'])['FD_Value'].transform(
    lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() != x.min() else 0
)

# 4. Set up the plotting grid
datasets = df['Dataset'].unique()
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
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
    ax.set_xticks([5, 10, 15, 20, 40, 60, 80, 100])
    ax.grid(True, linestyle='--', alpha=0.6)
    
    # Only add legend to the first plot to keep things clean
    if i == 0:
        ax.legend(title="Models", loc="best")

plt.tight_layout()
plt.suptitle("Normalized Fréchet Distance (FD) vs Sample Size", fontsize=18, y=1.02, fontweight='bold')
plt.savefig('ieeg_scaicity.jpg')
