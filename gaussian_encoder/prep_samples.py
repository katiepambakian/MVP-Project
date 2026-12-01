
from pathlib import Path
import zipfile
import shutil
import torch
from gaussian_encoder.utils import prepare_data

# build the .pt dataset from the ZIP downloads
# load in the data + align the pairs

def prepare_samples(OBJECT_ID, SPLAT_DIR, SPLAT_ZIP, DATA_DIR, MESH_DIR, MESH_ZIP):

  gaussian_paths = []
  mesh_paths = []

  with zipfile.ZipFile(SPLAT_ZIP) as splats, \
      zipfile.ZipFile(MESH_ZIP) as meshes:

      mesh_names = set(meshes.namelist())

      seen_ids = set()

      for splat_name in sorted(splats.namelist()):

          filename = Path(splat_name).name

          if not filename.endswith(".ply"):
              continue

          # Extract ShapeNet object ID from Gaussian filename
          object_id = filename.removeprefix(f"{OBJECT_ID}-").removesuffix(".ply")

          mesh_name = f"{OBJECT_ID}/{object_id}/models/model_normalized.obj"

          # check for not existance
          if mesh_name not in mesh_names:
              continue

          # check for duplicae
          if object_id in seen_ids:
              print(f"Skipping duplicate object ID: {object_id}")
              continue

          seen_ids.add(object_id)

          # Extract Gaussian
          splat_path = SPLAT_DIR / filename

          if not splat_path.exists():
              with splats.open(splat_name) as src, open(splat_path, "wb") as dst:
                  shutil.copyfileobj(src, dst)

          # Extract matching mesh
          mesh_path = MESH_DIR / mesh_name

          if not mesh_path.exists():
              meshes.extract(mesh_name, MESH_DIR)

          gaussian_paths.append(splat_path)
          mesh_paths.append(mesh_path)

          print(f"Matched: {object_id}")

  print(f"\nTotal matched: {len(gaussian_paths)}")

  samples = prepare_data(gaussian_paths, mesh_paths)

  for sample, mesh_path in zip(samples, mesh_paths, strict=True):
    mesh_path = Path(mesh_path)
    sample["object_id"] = mesh_path.parent.parent.name
    sample["mesh_path"] = str(mesh_path)

  torch.save(
      samples,
      f"{DATA_DIR}/{OBJECT_ID}_samples.pt"
  )
