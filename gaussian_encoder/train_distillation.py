from pathlib import Path
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torch
import trimesh
from scipy.spatial import cKDTree

from gaussian_encoder.alignment import align_mesh_to_gaussians
from gaussian_encoder.superflex import GaussianSuperFlex
from gsdecomp.superflex_io import load_model

# Training function for the gaussian aware encoder using the knowledge distillation method
def train_distillation(samples, mesh_paths, checkpoint_path, epochs=50, batch_size=16, lr=1e-4, device="cuda"):
  pairs = list(zip(samples, mesh_paths, strict=True))

  # Part 1: the teacher 
  # load in the checkpoint (the pre trained superflex)
  teacher = load_model("superflex", device=device).eval()
  teacher.requires_grad_(False)
  distillation_samples = []

  with torch.no_grad():
      for sample, mesh_path in pairs:
          points = sample["points"]
          attributes = sample["features"]

          mesh = trimesh.load(mesh_path,force="mesh",process=False,)
          transform = sample.get('alignment_transform')
          
          # if there is a transform already saved, load it in other wise find out which transform to use
          if transform is None:
            aligned_mesh, _, _ = align_mesh_to_gaussians(mesh, points.numpy())
          else:
            mesh.apply_transform(transform.detach().cpu().numpy())
            aligned_mesh = mesh
          
          surface_xyz, _ = trimesh.sample.sample_surface(aligned_mesh, count=len(points), seed=42)

          mesh_points = torch.as_tensor(
              surface_xyz, dtype=torch.float32, device=device
          ).unsqueeze(0)
          teacher_features = teacher.point_encoder(mesh_points)[0].cpu()

          _, nearest = cKDTree(surface_xyz).query(points.numpy())
          targets = teacher_features[torch.as_tensor(nearest, dtype=torch.long)]
          distillation_samples.append((points, attributes, targets))

  distilled_model = GaussianSuperFlex(teacher).to(device).eval()
  del teacher
  print(f"Prepared targets for {len(distillation_samples)}")

  # Part 2: student
  distilled_model.requires_grad_(False)
  student = distilled_model.model.point_encoder
  student.requires_grad_(True)
  student.train()  # PVCNN needs training mode for backward.

  # Keep the pretrained batch-normalisation statistics fixed, as in the pilot.
  for layer in student.modules():
      if isinstance(layer, (torch.nn.BatchNorm1d, torch.nn.BatchNorm3d)):
          layer.eval()

  loader = DataLoader(distillation_samples, batch_size=batch_size, shuffle=True)
  optimizer = torch.optim.Adam(student.parameters(), lr=lr)
  distillation_history = []

  for epoch in range(1, epochs+1):
      total_loss = 0.0

      for points, attributes, targets in loader:
          optimizer.zero_grad(set_to_none=True)

          predictions = student(points.to(device), attributes.to(device))
          loss = F.mse_loss(predictions, targets.to(device))
          loss.backward()
          optimizer.step()

          total_loss += loss.item() * len(points)

      train_mse = total_loss / len(distillation_samples)
      distillation_history.append({"epoch": epoch, "train_mse": train_mse})
      print(f"Epoch {epoch:02d}/{epochs} | train MSE {train_mse:.6f}", flush=True)

  checkpoint_path = Path(checkpoint_path)
  checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
  distilled_model.eval()
  torch.save(distilled_model.state_dict(), checkpoint_path)
  print(f"Saved to {checkpoint_path}")
  return distilled_model, distillation_history
