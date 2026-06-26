import numpy as np
from collections import defaultdict

# Replace 'results.md' with the path to your actual markdown file
file_path = 'iEEG/COV_Sampling/cov_sampling_1200.md'

# Dictionary to store the list of values for each model
model_data = defaultdict(list)

# Read and parse the .md file
with open(file_path, 'r') as file:
    for line in file:
        line = line.strip()
        
        # Skip empty lines, lines without a colon, or the "Average" summary lines
        if not line or ':' not in line or 'Average' in line:
            continue
            
        try:
            # Clean up potential markdown formatting like bolding (**)
            parts = line.replace('*', '').replace('#', '').split(':')
            name_part = parts[0].strip()
            val = float(parts[1].strip())
            
            # Extract the model name (e.g., extracting "Raw" from "FD Raw 1500 Samples")
            words = name_part.split()
            if 'FD' in words:
                fd_index = words.index('FD')
                if fd_index + 1 < len(words):
                    model_name = words[fd_index + 1]
                    model_data[model_name].append(val)
                    
        except ValueError:
            # Silently skip lines that cannot be parsed into a float
            continue

# Output the results in a formatted table
print(f"{'Model':<12} | {'Samples':<7} | {'Mean':<12} | {'Std Dev':<12} | {'CV (%)':<10}")
print("-" * 62)

for model, values in model_data.items():
    if len(values) > 0:
        mean_val = np.mean(values)
        # Using ddof=1 to calculate the sample standard deviation
        std_dev = np.std(values, ddof=1) 
        
        # Calculate Coefficient of Variation: (Standard Deviation / Mean) * 100
        cv = (std_dev / mean_val) * 100
        
        # Print using scientific notation for very large/small numbers to keep the table clean
        print(f"{model:<12} | {len(values):<7} | {mean_val:<12.3e} | {std_dev:<12.3e} | {cv:.4f}%")