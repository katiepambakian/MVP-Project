
# test backpropogation

import torch

from gsdecomp.superflex_io import load_model
from gaussian_encoder.model import GaussianEncoder

model = load_model("superflex", device="cuda")

gaussian_encoder = GaussianEncoder(model.point_encoder).cuda()

gaussian_encoder.train()
gaussian_encoder.zero_grad()

# Create synthetic Gaussian data
B, N = 1, 4096

coords = torch.randn(B, N, 3, device="cuda")
opacity = torch.rand(B, N, 1, device="cuda")

# Forward pass
output = gaussian_encoder(coords, opacity)

# Temporary test loss
loss = output.square().mean()

# Backward pass
loss.backward()

# Check gradients of the new opacity channels
first_pvconv = gaussian_encoder.encoder.stacked_pvconv[0]

voxel_grad = first_pvconv.voxel_layers[0].weight.grad[:, 3]
point_grad = first_pvconv.point_features.layers[0].weight.grad[:, 3]

print("Voxel opacity gradient:", voxel_grad.abs().sum().item())
print("Point opacity gradient:", point_grad.abs().sum().item())

assert torch.isfinite(voxel_grad).all()
assert torch.isfinite(point_grad).all()

assert voxel_grad.abs().sum() > 0
assert point_grad.abs().sum() > 0

print("PASS: Opacity weights receive gradients!")
