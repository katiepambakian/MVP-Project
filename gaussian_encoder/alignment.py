
alignment.py
100%
import numpy as np
from itertools import permutations, product
import trimesh
import numpy as np
from scipy.spatial import cKDTree


def align_mesh_to_gaussians(mesh, gaussian_xyz, n_samples=4096, seed=42):

  xyz = np.asarray(gaussian_xyz, dtype=np.float64)
  if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0:
      raise ValueError("gaussian_xyz must be a nonempty (N, 3) array")
  if not isinstance(mesh, trimesh.Trimesh):
      raise TypeError("mesh must be a trimesh.Trimesh")
  if n_samples < 1:
      raise ValueError("n_samples must be positive")

  mesh_points, _ = trimesh.sample.sample_surface(mesh, count=n_samples)
  mesh_centre = np.asarray(mesh.bounds, dtype=np.float64).mean(axis=0)
  gaussian_centre = (xyz.min(axis=0) + xyz.max(axis=0)) / 2

  best_score = np.inf
  best_transform = None

  for perm in permutations(range(3)):
      for signs in product((1, -1), repeat=3):
          signs = np.asarray(signs, dtype=np.float64)
          translation = gaussian_centre - mesh_centre[list(perm)] * signs
          points = mesh_points[:, perm] * signs + translation
          score = float(cKDTree(points).query(xyz)[0].mean())

          if score < best_score:
              best_score = score
              linear = np.zeros((3, 3), dtype=np.float64)
              for output_axis, input_axis in enumerate(perm):
                  linear[output_axis, input_axis] = signs[output_axis]
              best_transform = np.eye(4, dtype=np.float64)
              best_transform[:3, :3] = linear
              best_transform[:3, 3] = translation

  aligned_mesh = mesh.copy()
  aligned_mesh.apply_transform(best_transform)
  return aligned_mesh, best_transform, best_score
Displaying alignment.py.
