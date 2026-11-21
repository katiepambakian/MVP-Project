
# test loader
from gaussian_encoder.data import load_gaussians
import torch

sample_path = "/content/drive/MyDrive/ShapeSplat/sample.ply"

for attributes, n_features in [
    ((), 0),
    (("opacity",), 1),
    (("opacity", "scale"), 4),
    (("opacity", "scale", "rotation"), 8),
]:
    coords, features = load_gaussians(
        sample_path, attributes=attributes
    )

    assert coords.shape == (4096, 3)
    assert features.shape == (4096, n_features)
    assert torch.isfinite(coords).all()
    assert torch.isfinite(features).all()

    print(f"{attributes}: {features.shape} ✓")

print("All loader tests passed!")
