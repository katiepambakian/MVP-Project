from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .gaussians import GaussianCloud


def look_at(cam_pos: torch.Tensor, target: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    fwd = torch.nn.functional.normalize(target[None] - cam_pos, dim=-1)
    upv = up[None].expand_as(fwd)
    right = torch.linalg.cross(fwd, upv)

    bad = right.norm(dim=-1) < 1e-4
    if bad.any():
        alt = torch.tensor([1.0, 0.0, 0.0], device=cam_pos.device).expand_as(fwd)
        right = torch.where(bad[:, None], torch.linalg.cross(fwd, alt), right)
        bad2 = right.norm(dim=-1) < 1e-4
        if bad2.any():
            alt2 = torch.tensor([0.0, 0.0, 1.0], device=cam_pos.device).expand_as(fwd)
            right = torch.where(bad2[:, None], torch.linalg.cross(fwd, alt2), right)

    right = torch.nn.functional.normalize(right, dim=-1)
    down = torch.linalg.cross(fwd, right)
    R = torch.stack([right, down, fwd], dim=1)

    V = cam_pos.shape[0]
    M = torch.eye(4, device=cam_pos.device).repeat(V, 1, 1)
    M[:, :3, :3] = R
    M[:, :3, 3] = -(R @ cam_pos[:, :, None]).squeeze(-1)
    return M


def sphere_directions(
    n: int,
    elev_deg=(0.0, 90.0),
    up_axis: str = "y",
    device="cuda",
) -> torch.Tensor:
    lo, hi = math.sin(math.radians(elev_deg[0])), math.sin(math.radians(elev_deg[1]))
    i = torch.arange(n, device=device, dtype=torch.float32)
    h = lo + (hi - lo) * (i + 0.5) / n
    az = i * math.pi * (3.0 - math.sqrt(5.0))

    r = torch.sqrt(torch.clamp(1 - h * h, min=0))
    a, b = r * torch.cos(az), r * torch.sin(az)
    if up_axis == "y":
        return torch.stack([a, h, b], -1)
    if up_axis == "z":
        return torch.stack([a, b, h], -1)
    raise ValueError(up_axis)


@dataclass
class ViewSet:
    viewmats: torch.Tensor
    Ks: torch.Tensor
    width: int
    height: int
    near: float
    far: float
    depth: torch.Tensor = None
    alpha: torch.Tensor = None


def object_views(
    center,
    radius: float,
    n_views: int = 96,
    elev_deg=(0.0, 90.0),
    up_axis: str = "y",
    res: int = 192,
    dist_factor: float = 3.0,
    device="cuda",
) -> ViewSet:
    c = torch.as_tensor(center, dtype=torch.float32, device=device)
    dirs = sphere_directions(n_views, elev_deg, up_axis, device)
    D = dist_factor * radius
    pos = c[None] + D * dirs
    up = torch.tensor([0.0, 1.0, 0.0] if up_axis == "y" else [0.0, 0.0, 1.0], device=device)
    viewmats = look_at(pos, c, up)

    half = math.asin(min(1.0, 1.08 / dist_factor))
    f = (res / 2) / math.tan(half)
    K = torch.tensor([[f, 0, res / 2], [0, f, res / 2], [0, 0, 1]], device=device)
    return ViewSet(
        viewmats,
        K[None].repeat(n_views, 1, 1),
        res,
        res,
        near=0.05 * radius,
        far=D + 2.5 * radius,
    )


CUBE_DIRS = [
    ((1, 0, 0), (0, 0, 1)),
    ((-1, 0, 0), (0, 0, 1)),
    ((0, 1, 0), (0, 0, 1)),
    ((0, -1, 0), (0, 0, 1)),
    ((0, 0, 1), (0, 1, 0)),
    ((0, 0, -1), (0, 1, 0)),
]


def cubemap_views(
    positions,
    res: int = 256,
    near: float = 0.05,
    far: float = 50.0,
    device="cuda",
) -> ViewSet:
    pos = torch.as_tensor(positions, dtype=torch.float32, device=device).reshape(-1, 3)

    mats = []
    for fwd, up in CUBE_DIRS:
        f = torch.tensor(fwd, dtype=torch.float32, device=device)
        u = torch.tensor(up, dtype=torch.float32, device=device)
        mats.append(_look_dir(pos, f, u))
    viewmats = torch.stack(mats, 1).reshape(-1, 4, 4)

    f = res / 2.0
    K = torch.tensor([[f, 0, res / 2], [0, f, res / 2], [0, 0, 1]], device=device)
    return ViewSet(viewmats, K[None].repeat(viewmats.shape[0], 1, 1), res, res, near, far)


def _look_dir(pos: torch.Tensor, fwd: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    right = torch.nn.functional.normalize(torch.linalg.cross(fwd, up), dim=-1)
    down = torch.linalg.cross(fwd, right)
    R = torch.stack([right, down, fwd], 0)

    V = pos.shape[0]
    M = torch.eye(4, device=pos.device).repeat(V, 1, 1)
    M[:, :3, :3] = R
    M[:, :3, 3] = -(pos @ R.T)
    return M


def to_torch(g: GaussianCloud, device="cuda") -> dict:
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float().to(device)
    return {
        "means": t(g.means),
        "quats": t(g.quats),
        "scales": t(g.scales),
        "opacity": t(g.opacity),
    }


def as_point_cloud(gt: dict, radius: float) -> dict:
    n = gt["means"].shape[0]
    q = torch.zeros(n, 4, device=gt["means"].device)
    q[:, 0] = 1

    return {
        "means": gt["means"],
        "quats": q,
        "scales": torch.full((n, 3), float(radius), device=gt["means"].device),
        "opacity": torch.ones(n, device=gt["means"].device),
    }


@torch.no_grad()
def render(gt: dict, views: ViewSet, chunk: int = 16) -> ViewSet:
    from gsplat import rasterization

    depths, alphas = [], []
    colors = torch.ones(gt["means"].shape[0], 1, device=gt["means"].device)
    for i in range(0, views.viewmats.shape[0], chunk):
        out, a, _ = rasterization(
            gt["means"], gt["quats"], gt["scales"], gt["opacity"], colors,
            views.viewmats[i:i + chunk], views.Ks[i:i + chunk], views.width, views.height,
            near_plane=views.near, far_plane=views.far, render_mode="ED", packed=True,
            rasterize_mode="classic",
        )
        depths.append(out[..., -1])
        alphas.append(a[..., 0])

    views.depth = torch.cat(depths, 0)
    views.alpha = torch.cat(alphas, 0)
    return views


@torch.no_grad()
def count_free(
    query: torch.Tensor,
    views: ViewSet,
    margin_px: float = 1.5,
    margin_abs: float = 0.0,
    a_hit: float = 0.5,
    a_miss: float = 0.1,
    carve_misses: bool = True,
    chunk: int = 8,
):
    Q = query.shape[0]
    n_free = torch.zeros(Q, dtype=torch.int32, device=query.device)
    n_vis = torch.zeros(Q, dtype=torch.int32, device=query.device)
    W, H = views.width, views.height

    for i in range(0, views.viewmats.shape[0], chunk):
        M = views.viewmats[i:i + chunk]
        K = views.Ks[i:i + chunk]

        pc = torch.einsum("vij,qj->vqi", M[:, :3, :3], query) + M[:, None, :3, 3]
        z = pc[..., 2]
        zs = z.clamp(min=1e-6)
        u = K[:, None, 0, 0] * pc[..., 0] / zs + K[:, None, 0, 2]
        v = K[:, None, 1, 1] * pc[..., 1] / zs + K[:, None, 1, 2]
        ui, vi = torch.floor(u).long(), torch.floor(v).long()
        inside = (z > views.near) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)

        flat = (vi.clamp(0, H - 1) * W + ui.clamp(0, W - 1))
        d = torch.gather(views.depth[i:i + chunk].reshape(M.shape[0], -1), 1, flat)
        a = torch.gather(views.alpha[i:i + chunk].reshape(M.shape[0], -1), 1, flat)

        margin = margin_px * z / K[:, None, 0, 0] + margin_abs
        free = (a >= a_hit) & (z < d - margin)
        if carve_misses:
            free = free | (a <= a_miss)
        free = free & inside

        n_free += free.sum(0).to(torch.int32)
        n_vis += inside.sum(0).to(torch.int32)

    return n_free, n_vis


@torch.no_grad()
def count_consistent(
    points: torch.Tensor,
    views,
    tol_abs: float = 0.03,
    tol_rel: float = 0.02,
    chunk: int = 8,
) -> torch.Tensor:
    n = torch.zeros(len(points), dtype=torch.int32, device=points.device)
    W, H = views.width, views.height

    for i in range(0, views.viewmats.shape[0], chunk):
        M, K = views.viewmats[i:i + chunk], views.Ks[i:i + chunk]
        for s in range(0, len(points), 400_000):
            p = points[s:s + 400_000]
            pc = torch.einsum("vij,qj->vqi", M[:, :3, :3], p) + M[:, None, :3, 3]
            z = pc[..., 2]
            zs = z.clamp(min=1e-6)
            u = torch.floor(K[:, None, 0, 0] * pc[..., 0] / zs + K[:, None, 0, 2]).long()
            v = torch.floor(K[:, None, 1, 1] * pc[..., 1] / zs + K[:, None, 1, 2]).long()
            inside = (z > views.near) & (u >= 0) & (u < W) & (v >= 0) & (v < H)

            flat = v.clamp(0, H - 1) * W + u.clamp(0, W - 1)
            d = torch.gather(views.depth[i:i + chunk].reshape(M.shape[0], -1), 1, flat)
            a = torch.gather(views.alpha[i:i + chunk].reshape(M.shape[0], -1), 1, flat)
            ok = (
                inside
                & (a > 0.9)
                & ((d - z).abs() < torch.maximum(torch.full_like(z, tol_abs), tol_rel * z))
            )
            n[s:s + 400_000] += ok.sum(0).to(torch.int32)

    return n


@torch.no_grad()
def count_visible(
    gt: dict,
    views: ViewSet,
    query: torch.Tensor,
    n_slices: int = 256,
    tau: float = 0.5,
    margin: float = 0.0,
    chunk: int = 4,
    z_range=None,
):
    from gsplat import rasterization

    means, K = gt["means"], n_slices
    V, W, H = views.viewmats.shape[0], views.width, views.height
    if z_range is None:
        z_all = (
            torch.einsum("vj,nj->vn", views.viewmats[:, 2, :3], means)
            + views.viewmats[:, 2, 3:4]
        )
        z_range = (float(z_all.min()) - 1e-3, float(z_all.max()) + 1e-3)

    z0, z1 = z_range
    dz = (z1 - z0) / K
    edges = z0 + dz * torch.arange(1, K + 1, device=means.device, dtype=torch.float32)

    Q = query.shape[0]
    n_free = torch.zeros(Q, dtype=torch.int32, device=query.device)
    n_in = torch.zeros(Q, dtype=torch.int32, device=query.device)
    for i in range(0, V, chunk):
        M, Kc = views.viewmats[i:i + chunk], views.Ks[i:i + chunk]
        c = M.shape[0]

        zc = torch.einsum("vj,nj->vn", M[:, 2, :3], means) + M[:, 2, 3:4]
        colors = (zc[..., None] < edges).to(torch.float32)
        out, _, _ = rasterization(
            means, gt["quats"], gt["scales"], gt["opacity"], colors,
            M, Kc, W, H,
            near_plane=views.near, far_plane=views.far, render_mode="RGB",
            packed=True, rasterize_mode="classic",
        )
        prof = out.reshape(c, H * W * K)

        pc = torch.einsum("vij,qj->vqi", M[:, :3, :3], query) + M[:, None, :3, 3]
        z = pc[..., 2]
        zs = z.clamp(min=1e-6)
        u = torch.floor(Kc[:, None, 0, 0] * pc[..., 0] / zs + Kc[:, None, 0, 2]).long()
        v = torch.floor(Kc[:, None, 1, 1] * pc[..., 1] / zs + Kc[:, None, 1, 2]).long()
        inside = (z > views.near) & (u >= 0) & (u < W) & (v >= 0) & (v < H)

        k = torch.ceil((z + margin - z0) / dz).long() - 1
        acc = torch.gather(
            prof,
            1,
            (v.clamp(0, H - 1) * W + u.clamp(0, W - 1)) * K + k.clamp(0, K - 1),
        )
        acc = torch.where(k < 0, torch.zeros_like(acc), acc)

        n_free += ((acc < tau) & inside).sum(0).to(torch.int32)
        n_in += inside.sum(0).to(torch.int32)
        del out, prof, colors

    return n_free, n_in


@torch.no_grad()
def object_pseudo_occupancy(
    g: GaussianCloud,
    query: np.ndarray,
    n_views: int = 96,
    elev_deg=(-15.0, 90.0),
    up_axis: str = "y",
    res: int = 256,
    min_free_views: int = 2,
    margin: float = 0.006,
    tau: float = 0.5,
    n_slices: int = 256,
    method: str = "transmittance",
    margin_px: float = 3.0,
    device="cuda",
) -> np.ndarray:
    gt = to_torch(g, device)
    lo, hi = gt["means"].amin(0), gt["means"].amax(0)
    center = (lo + hi) / 2
    radius = float(((gt["means"] - center).norm(dim=-1)).quantile(0.999).clamp(min=1e-3)) * 1.05

    views = object_views(center, radius, n_views, elev_deg, up_axis, res, device=device)
    q = torch.from_numpy(np.ascontiguousarray(query)).float().to(device)

    if method == "transmittance":
        D = float((views.viewmats[0, :3, 3]).norm())
        n_free, _ = count_visible(
            gt, views, q, n_slices, tau, margin,
            z_range=(D - 1.15 * radius, D + 1.15 * radius),
        )
    elif method == "expected_depth":
        render(gt, views)
        n_free, _ = count_free(q, views, margin_px=margin_px)
    else:
        raise ValueError(method)

    return (n_free < min_free_views).cpu().numpy()


@torch.no_grad()
def median_nn_distance(x: torch.Tensor, max_points: int = 20000) -> float:
    if x.shape[0] > max_points:
        x = x[torch.randperm(x.shape[0], device=x.device)[:max_points]]

    d = torch.cdist(x, x)
    d.fill_diagonal_(float("inf"))
    return float(d.min(dim=1).values.median())


def box_queries(
    lo,
    hi,
    n: int = 100_000,
    padding: float = 0.1,
    cubic: bool = True,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lo, dtype=np.float32), np.asarray(hi, dtype=np.float32)

    c, e = (lo + hi) / 2, (hi - lo)
    if cubic:
        e = np.full(3, e.max(), dtype=np.float32)
    e = e * (1 + padding)

    return (c + (rng.random((n, 3), dtype=np.float32) - 0.5) * e).astype(np.float32)
