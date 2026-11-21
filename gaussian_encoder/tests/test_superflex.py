
import torch

from gsdecomp.superflex_io import load_model
from gaussian_encoder.superflex import GaussianSuperFlex

# Load original model
model = load_model("superflex", device="cuda")
model.eval()

# Construct our modified model
gaussian_model = GaussianSuperFlex(model).cuda()
gaussian_model.eval()

# Synthetic inputs
B, N = 1, 4096

coords = torch.randn(B, N, 3, device="cuda")
opacity = torch.rand(B, N, 1, device="cuda")

with torch.no_grad():
    original_output = model(coords)
    gaussian_output = gaussian_model(coords, opacity)

print("Original output keys:", original_output.keys())
print("Gaussian output keys:", gaussian_output.keys())

# Compare each output tensor
for key in original_output:
    original = original_output[key]
    modified = gaussian_output[key]

    if torch.is_tensor(original) and torch.is_tensor(modified):
        difference = (original - modified).abs().max().item()

        print(f"{key}: maximum difference = {difference:.8f}")

        assert torch.allclose(
            original,
            modified,
            atol=1e-5,
            rtol=1e-5,
        ), f"Output mismatch for {key}"

print("PASS: Gaussian SuperFlex preserves pretrained predictions!")
