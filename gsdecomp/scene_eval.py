from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree

from . import carving, metrics, sampling
from . import superflex_io as sf


@torch.no_grad()
def voxel_downsample(x: torch.Tensor, voxel: float) -> torch.Tensor:
    key = torch.floor(x / voxel).long()
    key = key - key.min(0).values
    dims = key.max(0).values + 1
    flat = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]

    uniq, inv = torch.unique(flat, return_inverse=True)
    out = torch.zeros(len(uniq), 3, device=x.device).index_add_(0, inv, x)
    cnt = torch.zeros(len(uniq), device=x.device).index_add_(
        0, inv, torch.ones(len(x), device=x.device)
    )
    return out / cnt[:, None]


@torch.no_grad()
def build_reference(
    g,
    cam_positions: np.ndarray,
    n_cams: int = 64,
    res: int = 384,
    voxel: float = 0.02,
    max_depth: float = 15.0,
    min_consistent: int = 3,
    n_cams_all: int = 160,
    device="cuda",
) -> dict:
    from .scene import enclosed

    gt = carving.to_torch(g, device)
    pos = torch.from_numpy(np.ascontiguousarray(cam_positions)).float().to(device)
    if len(pos) > 8 * n_cams:
        pos = pos[torch.linspace(0, len(pos) - 1, 8 * n_cams, device=device).long()]

    ok = enclosed(gt, pos, min_alpha=0.6, min_median_depth=0.3, min_near_depth=0.05)
    n_valid = int(ok.sum())
    pos = pos[ok] if n_valid >= 8 else pos
    if len(pos) > n_cams_all:
        pos = pos[sampling.fps(pos, n_cams_all, start=0)]

    f, c = res / 2.0, res / 2
    v, u = torch.meshgrid(
        torch.arange(res, device=device) + 0.5,
        torch.arange(res, device=device) + 0.5,
        indexing="ij",
    )
    rays = torch.stack([(u - c) / f, (v - c) / f, torch.ones_like(u)], -1).reshape(-1, 3)

    pool = torch.nn.functional.max_pool2d
    lib, rel, kept = [], [], []
    step = 8
    for s0 in range(0, len(pos), step):
        vs = carving.cubemap_views(pos[s0:s0 + step], res=res, near=0.05, far=60.0, device=device)
        carving.render(gt, vs, chunk=12)
        reliable = s0 < n_cams

        pa, pr = [], []
        for i in range(vs.viewmats.shape[0]):
            D = vs.depth[i][None, None]
            spread = (pool(D, 3, 1, 1) + pool(-D, 3, 1, 1)).reshape(-1)
            d, a = vs.depth[i].reshape(-1), vs.alpha[i].reshape(-1)
            R, t = vs.viewmats[i, :3, :3], vs.viewmats[i, :3, 3]

            ok_all = (a > 0.5) & (d > 0.05) & (d < max_depth)
            world = (rays[ok_all] * d[ok_all, None] - t) @ R
            pa.append(world)
            if reliable:
                pr.append(world[((a > 0.9) & (spread < 0.08 * d))[ok_all]])

        lib.append(voxel_downsample(torch.cat(pa), voxel))
        if reliable:
            rel.append(voxel_downsample(torch.cat(pr), voxel))
            kept.append(vs)

    pts_all = voxel_downsample(torch.cat(lib), voxel)
    pts = voxel_downsample(torch.cat(rel), voxel)
    views = carving.ViewSet(
        torch.cat([k.viewmats for k in kept]),
        torch.cat([k.Ks for k in kept]),
        res,
        res,
        0.05,
        60.0,
        torch.cat([k.depth for k in kept]),
        torch.cat([k.alpha for k in kept]),
    )
    del lib, rel, kept

    if min_consistent > 1:
        pts = pts[carving.count_consistent(pts, views) >= min_consistent]

    return {
        "points": pts.cpu().numpy().astype(np.float32),
        "points_all": pts_all.cpu().numpy().astype(np.float32),
        "views": views,
        "n_cams": views.viewmats.shape[0] // 6,
        "n_cams_all": int(len(pos)),
        "n_raw": int(len(pts_all)),
        "n_valid_cams": n_valid,
    }


def mesh_reference(mesh_path: str, voxel: float = 0.02, seed: int = 0) -> np.ndarray:
    import trimesh

    mesh = trimesh.load(mesh_path, process=False, force="mesh")
    rng = np.random.default_rng(seed)

    tri = np.asarray(mesh.triangles)
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    n = int(min(area.sum() / voxel ** 2 * 2, 6e6))

    face = rng.choice(len(area), n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random((n, 1))), rng.random((n, 1))
    p = (1 - r1) * tri[face, 0] + r1 * (1 - r2) * tri[face, 1] + r1 * r2 * tri[face, 2]

    return (
        voxel_downsample(torch.from_numpy(p).float().cuda(), voxel)
        .cpu()
        .numpy()
        .astype(np.float32)
    )


def sample_primitives(handler, n_total: int = 300_000, resolution: int = 36, seed: int = 0):
    rng = np.random.default_rng(seed)

    tris, seg = [], []
    for b in range(handler.scale.shape[0]):
        if not (np.asarray(handler.exist[b]).reshape(-1) > 0.5).any():
            continue

        m = handler.get_mesh(b, resolution=resolution, colors=False)
        tris.append(np.asarray(m.vertices)[np.asarray(m.faces)])
        seg.append(np.full(len(m.faces), b))

    tri, seg = np.concatenate(tris), np.concatenate(seg)
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    area = np.nan_to_num(area)

    face = rng.choice(len(area), n_total, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random((n_total, 1))), rng.random((n_total, 1))
    p = (1 - r1) * tri[face, 0] + r1 * (1 - r2) * tri[face, 1] + r1 * r2 * tri[face, 2]
    return p.astype(np.float32), seg[face]


def surface_scores(
    pred: np.ndarray,
    ref: np.ndarray,
    taus=(0.05, 0.1),
    pred_mask=None,
    ref_mask=None,
    ref_acc: np.ndarray | None = None,
) -> dict:
    acc = cKDTree(ref if ref_acc is None else ref_acc).query(
        pred if pred_mask is None else pred[pred_mask]
    )[0]
    comp = cKDTree(pred).query(ref if ref_mask is None else ref[ref_mask])[0]

    out = {
        "accuracy": float(acc.mean()),
        "completeness": float(comp.mean()),
        "cd_l1": float(0.5 * (acc.mean() + comp.mean())),
        "cd_l2": float(0.5 * ((acc ** 2).mean() + (comp ** 2).mean())),
    }
    for t in taus:
        p, r = float((acc <= t).mean()), float((comp <= t).mean())
        out[f"precision@{t:g}"], out[f"recall@{t:g}"] = p, r
        out[f"fscore@{t:g}"] = 0.0 if p + r == 0 else 2 * p * r / (p + r)

    return out


@torch.no_grad()
def band_iou(
    handler,
    ref: dict,
    n_query: int = 300_000,
    band: float = 0.15,
    shell: float = 0.05,
    min_free_views: int = 2,
    seed: int = 0,
    device="cuda",
) -> dict:
    rng = np.random.default_rng(seed)
    P = ref["points"]
    base = P[rng.choice(len(P), n_query)]
    q = (base + (rng.random((n_query, 3), dtype=np.float32) * 2 - 1) * band).astype(np.float32)
    qt = torch.from_numpy(q).to(device)

    n_free, _ = carving.count_free(
        qt, ref["views"], margin_px=1.0, margin_abs=0.02, carve_misses=False
    )
    free = (n_free >= min_free_views).cpu().numpy()
    dist = cKDTree(P).query(q)[0]
    solid = ~free & (dist <= shell)
    known = free | solid

    pred = torch.zeros(n_query, dtype=torch.bool, device=device)
    B = handler.scale.shape[0]
    for s in range(0, B, 8):
        idx = list(range(s, min(s + 8, B)))
        sd = metrics.primitive_sdfs(handler, idx, qt[None].expand(len(idx), -1, -1), device)
        pred |= (sd.amin(dim=(0, 1)) <= 0)
    pred = pred.cpu().numpy()

    inter = (pred & solid).sum()
    union = ((pred & known) | solid).sum()
    return {
        "band_iou": float(inter / max(union, 1)),
        "free_space_violation": float((pred & free).sum() / max(free.sum(), 1)),
        "shell_coverage": float(inter / max(solid.sum(), 1)),
        "known_fraction": float(known.mean()),
    }


def evaluate_scene(
    handler,
    segments,
    info: dict,
    ref: dict,
    gt_points: np.ndarray | None = None,
    n_pred: int = 300_000,
) -> dict:
    pred, pseg = sample_primitives(handler, n_pred)
    kinds = np.array([s.kind for s in segments], dtype=object)
    pred_obj = kinds[pseg] == "object"

    P = ref["points"]
    ok = info["surfel_seg"] >= 0
    d, i = cKDTree(info["surfel_pos"][ok]).query(P)
    ref_kind = kinds[info["surfel_seg"][ok][i]].copy()
    ref_kind[d > 0.1] = "unassigned"

    out = {
        "num_primitives": int(sf.n_primitives(handler).sum()),
        "num_segments": len(segments),
        "num_object_segments": int((kinds == "object").sum()),
        "num_primitives_objects": int(sf.n_primitives(handler)[kinds == "object"].sum()),
        "ref_points": int(len(P)),
        "ref_unassigned": float((ref_kind == "unassigned").mean()),
    }

    A = ref.get("points_all")
    out.update(surface_scores(pred, P, ref_acc=A))
    if pred_obj.any() and (ref_kind == "object").any():
        out.update({
            "obj_" + k: v
            for k, v in surface_scores(
                pred, P, pred_mask=pred_obj, ref_mask=ref_kind == "object", ref_acc=A
            ).items()
        })
    if (~pred_obj).any() and (ref_kind == "plane").any():
        out.update({
            "plane_" + k: v
            for k, v in surface_scores(
                pred, P, pred_mask=~pred_obj, ref_mask=ref_kind == "plane", ref_acc=A
            ).items()
        })

    out.update(band_iou(handler, ref))
    if gt_points is not None:
        out.update({"gt_" + k: v for k, v in surface_scores(pred, gt_points).items()})

    return out
