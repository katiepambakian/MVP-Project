

# encoder test

import torch

from gsdecomp.superflex_io import load_model
from gaussian_encoder.model import GaussianEncoder

# Load pretrained SuperFlex
model = load_model("superflex", device="cuda")
model.eval()

# Construct our Gaussian-aware encoder
gaussian_encoder = GaussianEncoder(
    model.point_encoder
).cuda()

gaussian_encoder.eval()

# Synthetic inputs for the first test
B, N = 1, 4096

coords = torch.randn(B, N, 3, device="cuda")
opacity = torch.rand(B, N, 1, device="cuda")

with torch.no_grad():
    original_output = model.point_encoder(coords)

    gaussian_output = gaussian_encoder(
        coords, opacity
    )

print("Original output:", original_output.shape)
print("Gaussian output:", gaussian_output.shape)

difference = (
    original_output - gaussian_output
).abs().max().item()

print("Maximum difference:", difference)

assert torch.allclose(
    original_output,
    gaussian_output,
    atol=1e-5,
    rtol=1e-5,
), "Modified encoder does not match pretrained encoder!"

print("PASS: Gaussian encoder preserves pretrained behaviour")
