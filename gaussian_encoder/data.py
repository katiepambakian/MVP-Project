
import numpy as np
import torch
from plyfile import PlyData


def load_gaussians(path, n_points=4096, seed=42,
                   attributes=("opacity",)):

    vertices = PlyData.read(str(path))["vertex"].data

    xyz = np.column_stack([
        vertices["x"], vertices["y"], vertices["z"]
    ]).astype(np.float32)

    rng = np.random.default_rng(seed)
    indices = rng.choice(
        len(xyz),
        size=n_points,
        replace=len(xyz) < n_points,
    )

    coords = torch.from_numpy(xyz[indices])
    features = []

    if "opacity" in attributes:
        opacity = torch.from_numpy(
            np.asarray(vertices["opacity"][indices], dtype=np.float32)
        )
        features.append(torch.sigmoid(opacity).unsqueeze(-1))

    if "scale" in attributes:
        scales = np.column_stack([
            vertices[f"scale_{i}"][indices] for i in range(3)
        ]).astype(np.float32)
        features.append(torch.from_numpy(np.exp(scales)))

    if "rotation" in attributes:
        rotations = np.column_stack([
            vertices[f"rot_{i}"][indices] for i in range(4)
        ]).astype(np.float32)
        features.append(
            torch.nn.functional.normalize(
                torch.from_numpy(rotations), dim=-1
            )
        )

    if features:
        features = torch.cat(features, dim=-1)
    else:
        features = torch.empty(n_points, 0)

    return coords, features
