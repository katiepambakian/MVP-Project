from __future__ import annotations

import json
import os

import numpy as np

from . import paths
from .gaussians import GaussianCloud

REPLICA_GT_URL = "https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip"


def load_subset(name: str = "scene_subset") -> list:
    with open(os.path.join(paths.SPLITS, f"{name}.json")) as f:
        return json.load(f)["scenes"]


def uid(rec: dict) -> str:
    return f"{rec['source']}-{rec['scene']}"


def npz_path(rec: dict) -> str:
    return os.path.join(paths.SCENESPLAT, "scenes", rec["source"], rec["scene"] + ".npz")


def fetch(rec: dict, keep_ply: bool = False) -> str:
    dst = npz_path(rec)
    if os.path.exists(dst):
        return dst

    from huggingface_hub import hf_hub_download

    tmp = os.path.join(paths.SCENESPLAT, "_ply", rec["source"])
    ply = hf_hub_download(rec["repo"], rec["ply"], repo_type="dataset", local_dir=tmp)
    g = GaussianCloud.from_ply(ply)

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez_compressed(
        dst[:-4] + ".tmp.npz",
        means=g.means,
        scales=g.scales,
        quats=g.quats,
        opacity=g.opacity,
        rgb=(g.rgb * 255).round().astype(np.uint8),
    )
    os.replace(dst[:-4] + ".tmp.npz", dst)

    if not keep_ply:
        os.remove(ply)
    return dst


def load(rec: dict) -> GaussianCloud:
    d = np.load(fetch(rec))
    return GaussianCloud(
        d["means"],
        d["scales"],
        d["quats"],
        d["opacity"],
        d["rgb"].astype(np.float32) / 255.0,
    )


def camera_positions(rec: dict) -> np.ndarray:
    sub = {
        "matterport3d": "matterport3d/scene",
        "scannetpp_v2": "scannetpp_v2_opencv",
    }.get(rec["source"], rec["source"])
    f = os.path.join(
        paths.SCENESPLAT_META, "3dgs_training_views", sub, rec["scene"], "transforms_train.json"
    )

    with open(f) as fh:
        t = json.load(fh)
    return np.array([fr["transform_matrix"] for fr in t["frames"]], dtype=np.float32)[:, :3, 3]


def replica_gt_mesh(rec: dict) -> str:
    dst = os.path.join(paths.SCENESPLAT, "replica_gt")
    out = os.path.join(dst, rec["gt_mesh"])

    if not os.path.exists(out):
        from remotezip import RemoteZip

        with RemoteZip(REPLICA_GT_URL) as z:
            z.extract(rec["gt_mesh"], dst)

    return out
