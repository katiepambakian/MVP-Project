
import numpy as np
import torch
import trimesh
from torch.utils.data import DataLoader

from gaussian_encoder.data import load_gaussians
import gaussian_encoder.alignment as alignment
from gaussian_encoder.superflex import GaussianSuperFlex

import importlib

# 

def prepare_data(gaussian_paths, mesh_paths, n_points=4096):
  samples = []
  for gaussian_path, mesh_path in zip(gaussian_paths, mesh_paths, strict=True):
    # 1. Load Gaussian centres and attributes
    coords, features = load_gaussians(
        gaussian_path,
        n_points=n_points,
        attributes=("opacity", "scale", "rotation")
    )

    coords = np.asarray(coords, dtype=np.float32)
    features = np.asarray(features, dtype=np.float32)

    # 2. Load and align the corresponding mesh
    mesh = trimesh.load(mesh_path, force="mesh", process=False)

    aligned_mesh, transform, score = alignment.align_mesh_to_gaussians(mesh, coords)

    # 3. Sample points around the mesh
    surface, _ = trimesh.sample.sample_surface(
        aligned_mesh, 4096
    )

    near_surface = surface + np.random.normal(
        0, 0.02, surface.shape
    )

    bounds = aligned_mesh.bounds
    padding = 0.1 * (bounds[1] - bounds[0])

    uniform = np.random.uniform(
        bounds[0] - padding,
        bounds[1] + padding,
        size=(4096, 3)
    )

    query_points = np.concatenate(
        [near_surface, uniform]
    )

    # 4. Ground-truth occupancy
    occupancies = aligned_mesh.contains(query_points)

    samples.append({
        "points": torch.tensor(coords),
        "features": torch.tensor(features),
        "normals": torch.zeros_like(torch.tensor(coords)),
        "points_iou": torch.tensor(query_points, dtype=torch.float32),
        "occupancies": torch.tensor(occupancies, dtype=torch.bool),
        "alignment_transform": torch.as_tensor(transform, dtype=torch.float64),
    })

    print(f"Prepared {gaussian_path} | alignment score: {score:.4f}")

  return samples
