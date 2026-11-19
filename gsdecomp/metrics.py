from __future__ import annotations

import numpy as np
import torch

from . import superflex_io as sf

from superflex.utils.evaluation import eval_mesh, sdfs_from_pred_handler


@torch.no_grad()
def primitive_sdfs(handler, indices, points, device: str = "cuda") -> torch.Tensor:
    ex = handler.exist
    handler.exist = np.asarray(ex).reshape(handler.scale.shape[0], -1, 1)

    try:
        return sdfs_from_pred_handler(handler, list(indices), points, device=device)
    finally:
        handler.exist = ex


@torch.no_grad()
def volume_iou(handler, indices, query, occ, device: str = "cuda", weights=None) -> np.ndarray:
    q = torch.as_tensor(np.asarray(query), dtype=torch.float32, device=device)
    o = torch.as_tensor(np.asarray(occ), dtype=torch.bool, device=device)
    pred = primitive_sdfs(handler, indices, q, device).min(dim=1).values <= 0

    if weights is None:
        inter, union = (pred & o).sum(1).float(), (pred | o).sum(1).float()
    else:
        w = torch.as_tensor(np.asarray(weights), dtype=torch.float32, device=device)
        inter, union = (w * (pred & o)).sum(1), (w * (pred | o)).sum(1)

    return (inter / union.clamp(min=1e-6)).cpu().numpy()


def sample_assembly(handler, index: int, n: int, resolution: int = 100, seed: int = 0):
    rng = np.random.default_rng(seed)
    tris = []
    exist = np.asarray(handler.exist[index]).reshape(-1) > 0.5

    for p in np.flatnonzero(exist):
        v, f = handler._superquadric_mesh(
            handler.scale[index, p],
            handler.exponents[index, p],
            handler.rotation[index, p],
            handler.translation[index, p],
            handler.tapering[index, p],
            handler.bending[index, p],
            resolution,
        )
        tris.append(v[f])

    if not tris:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)

    tri = np.concatenate(tris)
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.nan_to_num(np.linalg.norm(cr, axis=1) / 2)

    face = rng.choice(len(area), size=n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random((n, 1))), rng.random((n, 1))
    pts = (1 - r1) * tri[face, 0] + r1 * (1 - r2) * tri[face, 1] + r1 * r2 * tri[face, 2]
    nrm = cr[face] / (np.linalg.norm(cr[face], axis=1, keepdims=True) + 1e-12)

    return pts.astype(np.float32), nrm.astype(np.float32)


def surface_scores(
    pred_pts: np.ndarray,
    pred_nrm: np.ndarray,
    ref_points: np.ndarray,
    ref_normals: np.ndarray | None = None,
) -> dict:
    from superflex.utils.evaluation import get_outdict

    has_normals = ref_normals is not None
    if not has_normals:
        ref_normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(ref_points), 1))

    out = get_outdict(ref_points, ref_normals, pred_pts, pred_nrm)
    if not has_normals:
        for k in ("normals", "normals completeness", "normals accuracy"):
            out[k] = float("nan")

    return {k: float(v) for k, v in out.items()}


def surface_metrics(
    handler,
    index: int,
    ref_points: np.ndarray,
    ref_normals: np.ndarray | None = None,
    resolution: int = 100,
    seed: int = 0,
) -> dict:
    pts, nrm = sample_assembly(handler, index, len(ref_points), resolution, seed)
    return surface_scores(pts, nrm, ref_points, ref_normals)


def evaluate_objects(
    handler, ref_points, ref_normals=None, query=None, occ=None, device: str = "cuda"
) -> list:
    B = handler.scale.shape[0]

    ious = None
    if query is not None and occ is not None:
        ious = np.concatenate([
            volume_iou(
                handler,
                range(s, min(s + 32, B)),
                np.stack(query[s:s + 32]),
                np.stack(occ[s:s + 32]),
                device,
            )
            for s in range(0, B, 32)
        ])

    nprim = sf.n_primitives(handler)
    rows = []
    for b in range(B):
        m = surface_metrics(
            handler, b, ref_points[b], None if ref_normals is None else ref_normals[b]
        )
        m["iou"] = float(ious[b]) if ious is not None else float("nan")
        m["num_primitives"] = int(nprim[b])
        m["name"] = str(handler.names[b])
        rows.append(m)

    return rows


def summarize(rows, keys=("iou", "chamfer-L1", "chamfer-L2", "f-score", "num_primitives")) -> dict:
    return {
        k: float(np.nanmean([r[k] for r in rows]))
        for k in keys
        if k in rows[0]
    }
