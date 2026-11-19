from __future__ import annotations

import numpy as np
import torch

from .gaussians import GaussianCloud


@torch.no_grad()
def fps(points: torch.Tensor, n: int, start: int = 0) -> torch.Tensor:
    N = points.shape[0]
    if N <= n:
        extra = torch.randint(0, N, (n - N,), device=points.device)
        return torch.cat([torch.arange(N, device=points.device), extra])

    idx = torch.empty(n, dtype=torch.long, device=points.device)
    dist = torch.full((N,), float("inf"), device=points.device)
    far = torch.as_tensor(start, device=points.device)

    for i in range(n):
        idx[i] = far
        dist = torch.minimum(dist, ((points - points[far]) ** 2).sum(-1))
        far = torch.argmax(dist)

    return idx


@torch.no_grad()
def fps_batched(points: torch.Tensor, n: int) -> torch.Tensor:
    B, N, _ = points.shape
    idx = torch.empty(B, n, dtype=torch.long, device=points.device)
    dist = torch.full((B, N), float("inf"), device=points.device)
    far = torch.zeros(B, dtype=torch.long, device=points.device)
    ar = torch.arange(B, device=points.device)

    for i in range(n):
        idx[:, i] = far
        dist = torch.minimum(dist, ((points - points[ar, far][:, None]) ** 2).sum(-1))
        far = dist.argmax(1)

    return idx


def fps_many(
    point_sets, n: int, pool: int = 16384, seed: int = 0, device: str = "cuda"
) -> list:
    rng = np.random.default_rng(seed)
    sel = [rng.choice(len(p), pool, replace=len(p) < pool) for p in point_sets]

    out = []
    for s in range(0, len(point_sets), 64):
        batch = (
            torch.from_numpy(
                np.stack([
                    np.asarray(p)[i]
                    for p, i in zip(point_sets[s:s + 64], sel[s:s + 64])
                ])
            )
            .float()
            .to(device)
        )
        loc = fps_batched(batch, n).cpu().numpy()
        out += [i[l] for i, l in zip(sel[s:s + 64], loc)]

    return out


def fps_numpy(points: np.ndarray, n: int, device: str = "cuda", seed: int = 0) -> np.ndarray:
    pts = torch.from_numpy(np.ascontiguousarray(points)).float().to(device)
    start = int(np.random.default_rng(seed).integers(len(points)))
    return fps(pts, n, start).cpu().numpy()


def sample_centres(
    g: GaussianCloud,
    n: int = 4096,
    mode: str = "fps",
    opacity_min: float = 0.0,
    seed: int = 0,
    device: str = "cuda",
):
    keep = np.flatnonzero(g.opacity >= opacity_min) if opacity_min > 0 else np.arange(len(g))
    if len(keep) == 0:
        keep = np.arange(len(g))
    pts = g.means[keep]

    if mode == "fps":
        sel = fps_numpy(pts, n, device=device, seed=seed)
    elif mode == "random":
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(pts), n, replace=len(pts) < n)
    else:
        raise ValueError(mode)

    return pts[sel].astype(np.float32), keep[sel]


def draw_footprint_samples(
    g: GaussianCloud,
    n_raw: int,
    alpha_th: float = 0.3,
    seed: int = 0,
    weight: str = "area",
    max_scale: float | None = None,
):
    rng = np.random.default_rng(seed)
    s, A = g.principal_frame()
    if max_scale is not None:
        s = np.minimum(s, max_scale)

    r = g.footprint_radius(alpha_th)
    area = np.pi * s[:, 0] * s[:, 1] * r * r

    if weight == "area":
        w = area
    elif weight == "opacity_area":
        w = area * g.opacity
    elif weight == "uniform":
        w = (r > 0).astype(np.float64)
    else:
        raise ValueError(weight)
    w = np.asarray(w, dtype=np.float64)

    if w.sum() <= 0:
        idx = rng.choice(len(g), n_raw)
        return g.means[idx].astype(np.float32), A[idx, :, 2].astype(np.float32), idx

    idx = rng.choice(len(g), n_raw, p=w / w.sum())
    rho = r[idx] * np.sqrt(rng.random(n_raw))
    th = 2 * np.pi * rng.random(n_raw)

    u = (rho * np.cos(th) * s[idx, 0])[:, None] * A[idx, :, 0]
    v = (rho * np.sin(th) * s[idx, 1])[:, None] * A[idx, :, 1]
    pts = g.means[idx] + u + v

    return pts.astype(np.float32), A[idx, :, 2].astype(np.float32), idx


def sample_footprint(
    g: GaussianCloud,
    n: int = 4096,
    n_raw: int = 65536,
    alpha_th: float = 0.3,
    seed: int = 0,
    weight: str = "area",
    device: str = "cuda",
    max_scale: float | None = None,
):
    pts, nrm, idx = draw_footprint_samples(g, n_raw, alpha_th, seed, weight, max_scale)
    sel = fps_numpy(pts, n, device=device, seed=seed)
    return pts[sel], nrm[sel], idx[sel]
