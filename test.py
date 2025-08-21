import os
import numpy as np

# Directory containing the .asc files
data_dir = "ersst_ascii"

# Expected number of floats per file (monthly 2°×2° grid: 12 × 1602 = 19224/month)
expected_length = 192240

# Get sorted list of .asc files by year
asc_files = sorted([
    f for f in os.listdir(data_dir)
    if f.endswith(".asc") and f.startswith("ersst.v5.")
], key=lambda x: int(x.split(".")[2]))

# Define parser function
def read_ersst_asc(file_path):
    data = []
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or not (line[0].isdigit() or line[0] == '-' or line[0] == '.'):
                continue
            row = [float(x) for x in line.split()]
            data.extend(row)
    return np.array(data)

# Read and filter valid files
valid_data = []
valid_years = []

for fname in asc_files:
    fpath = os.path.join(data_dir, fname)
    year_data = read_ersst_asc(fpath)
    if year_data.shape[0] == expected_length:
        valid_data.append(year_data)
        valid_years.append(int(fname.split(".")[2]))
    else:
        print(f"Skipping {fname}: length {year_data.shape[0]}")

# Combine into (n_times, n_dim) NumPy array
combined = np.vstack(valid_data)
np.save("ersst_combined.npy", combined)
np.save("ersst_years.npy", np.array(valid_years))

print(f"\nSaved array of shape {combined.shape} to ersst_combined.npy")
print(f"Saved years list with {len(valid_years)} entries to ersst_years.npy")

# current shape: (171, 192240)
# reshape each row (year) into (12, 16020), then stack into (171 * 12, 16020)
monthly_array = combined.reshape(-1, 12, 16020).reshape(-1, 16020)

np.save("ersst_combined_monthly.npy", monthly_array)
print("Saved reshaped monthly array with shape:", monthly_array.shape)

import numpy as np

# Step 1: Load original reshaped monthly SST data
monthly_array = np.load("ersst_combined_monthly.npy")  # shape: (2052, 16020)

# Step 2: Reshape each month to 2D grid (89 lat × 180 lon)
monthly_grid = monthly_array.reshape(-1, 89, 180)  # (2052, 89, 180)

# Step 3: Trim to a size divisible by block size → (80, 180)
monthly_grid_trimmed = monthly_grid[:, :80, :180]

# Step 4: Downscale using average pooling blocks of (16, 18) → output shape: (5, 10) = 50 spatial dims
# Why? 80 // 16 = 5, 180 // 18 = 10
n_months, H, W = monthly_grid_trimmed.shape
h_blocks, w_blocks = H // 16, W // 18

# Step 5: Reshape and average over (16×18) blocks
pooled = monthly_grid_trimmed.reshape(n_months, h_blocks, 16, w_blocks, 18)
downscaled = pooled.mean(axis=(2, 4))  # shape: (2052, 5, 10)

# Step 6: Flatten each (5×10) map to a vector of 50 dimensions
downscaled_flat = downscaled.reshape(n_months, -1)  # shape: (2052, 50)

# Step 7: Save final downscaled data
np.save("ersst_monthly_downscaled_50d.npy", downscaled_flat)
print("Saved downscaled SST array with shape:", downscaled_flat.shape)