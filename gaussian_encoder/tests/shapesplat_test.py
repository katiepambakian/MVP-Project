

import numpy as np
import torch
from plyfile import PlyData

from gsdecomp.superflex_io import load_model
from gaussian_encoder.superflex import GaussianSuperFlex

device = "cuda"

# Load ShapeSplat sample
sample_path = "/content/drive/MyDrive/ShapeSplat/sample.ply"
vertices = PlyData.read(sample_path)["vertex"].data

xyz = np.column_stack([
    vertices["x"], vertices["y"], vertices["z"]
]).astype(np.float32)

opacity = torch.sigmoid(
    torch.from_numpy(
        np.asarray(vertices["opacity"], dtype=np.float32)
    )
)

# Sample 4096 Gaussians
rng = np.random.default_rng(42)
indices = rng.choice(len(xyz), size=4096, replace=False)

coords = torch.from_numpy(xyz[indices]).unsqueeze(0).to(device)
alpha = opacity[indices].unsqueeze(0).unsqueeze(-1).to(device)

# Load models
base_model = load_model("superflex", device=device)
gaussian_model = GaussianSuperFlex(base_model).to(device)

base_model.eval()
gaussian_model.eval()

# Compare predictions
with torch.no_grad():
    baseline_output = base_model(coords)
    gaussian_output = gaussian_model(coords, alpha)

for key in baseline_output:
    difference = (
        baseline_output[key] - gaussian_output[key]
    ).abs().max().item()

    print(f"{key}: {difference:.8f}")
    assert difference < 1e-4, f"{key} differs too much!"

print("ShapeSplat equivalence test passed!")

