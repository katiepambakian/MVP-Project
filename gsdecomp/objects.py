from __future__ import annotations

import json
import os

import numpy as np

from . import align, data_occnet, data_part, data_shapesplat, paths
from .gaussians import GaussianCloud

R_GS2CAN = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)

DELTA_REF = 0.0045


def subset_path(name: str) -> str:
    return os.path.join(paths.SPLITS, f"{name}.json")


def load_subset(name: str, categories=None, limit_per_category: int | None = None) -> list:
    with open(subset_path(name)) as f:
        recs = json.load(f)["objects"]

    if categories is not None:
        recs = [r for r in recs if r["cat"] in categories or r["name"] in categories]

    if limit_per_category is not None:
        seen, out = {}, []
        for r in recs:
            seen[r["cat"]] = seen.get(r["cat"], 0) + 1
            if seen[r["cat"]] <= limit_per_category:
                out.append(r)
        recs = out

    return recs


def uid(rec: dict) -> str:
    return f"{rec['cat']}-{rec['obj']}"


def gaussians(rec: dict) -> GaussianCloud:
    g = data_shapesplat.load(rec["cat"], rec["obj"])
    T = rec["T_gs2can"]
    return g.transformed(R=np.asarray(T["R"]), t=np.asarray(T["t"]), s=T["s"])


def reference(rec: dict, dedilate: bool = True):
    if not rec.get("has_occnet"):
        return None

    gt = data_occnet.load_gt(rec["cat"], rec["obj"])
    pts, occ = gt["points"], gt["occ"]
    if dedilate:
        pts, occ = align.dedilate_reference(
            gt["points"], gt["normals"], gt["points_iou"], gt["occ"], DELTA_REF
        )

    return {"points": pts, "normals": gt["normals"], "query": gt["points_iou"], "occ": occ}


def parts(rec: dict):
    if not rec.get("has_part"):
        return None

    p = data_part.load(rec["cat"], rec["obj"])
    T = rec["T_part2can"]
    R = np.asarray(T["R"], dtype=np.float32)

    return {
        "points": align.apply(T, p["points"]),
        "normals": p["normals"] @ R.T,
        "labels": p["labels"],
    }
