from __future__ import annotations

import math

import numpy as np
import torch

from . import carving
from .gaussians import GaussianCloud

PALETTE = np.array(
    [
        [0.90, 0.30, 0.24],
        [0.20, 0.60, 0.86],
        [0.18, 0.80, 0.44],
        [0.95, 0.77, 0.06],
        [0.61, 0.35, 0.71],
        [0.10, 0.74, 0.61],
        [0.90, 0.49, 0.13],
        [0.20, 0.29, 0.37],
        [0.93, 0.44, 0.39],
        [0.36, 0.68, 0.89],
        [0.35, 0.84, 0.55],
        [0.96, 0.82, 0.25],
        [0.69, 0.48, 0.77],
        [0.28, 0.79, 0.69],
        [0.92, 0.60, 0.31],
        [0.52, 0.57, 0.62],
    ],
    dtype=np.float32,
)


def camera(
    center,
    radius: float,
    azim: float = 35.0,
    elev: float = 25.0,
    up_axis: str = "y",
    res: int = 512,
    dist: float = 3.2,
    device="cuda",
):
    c = torch.as_tensor(center, dtype=torch.float32, device=device)
    a, e = math.radians(azim), math.radians(elev)
    h, r = math.sin(e), math.cos(e)

    d = (
        [r * math.cos(a), h, r * math.sin(a)]
        if up_axis == "y"
        else [r * math.cos(a), r * math.sin(a), h]
    )
    pos = c + dist * radius * torch.tensor(d, device=device)
    up = torch.tensor([0.0, 1.0, 0.0] if up_axis == "y" else [0.0, 0.0, 1.0], device=device)
    vm = carving.look_at(pos[None], c, up)

    f = (res / 2) / math.tan(math.asin(min(1.0, 1.1 / dist)))
    K = torch.tensor([[f, 0, res / 2], [0, f, res / 2], [0, 0, 1]], device=device)[None]

    return carving.ViewSet(vm, K, res, res, near=0.01 * radius, far=(dist + 3) * radius)


@torch.no_grad()
def _raster(means, quats, scales, opac, colors, view, bg=1.0) -> np.ndarray:
    from gsplat import rasterization

    img, alpha, _ = rasterization(
        means, quats, scales, opac, colors,
        view.viewmats, view.Ks, view.width, view.height,
        near_plane=view.near,
        far_plane=view.far,
        render_mode="RGB",
        packed=True,
    )
    img = img[0] + (1 - alpha[0]) * bg
    return img.clamp(0, 1).cpu().numpy()


def render_gaussians(g: GaussianCloud, view, mask=None) -> np.ndarray:
    t = lambda a: (
        torch.from_numpy(np.ascontiguousarray(a if mask is None else a[mask]))
        .float()
        .cuda()
    )
    return _raster(t(g.means), t(g.quats), t(g.scales), t(g.opacity), t(g.rgb), view)


def render_points(
    points: np.ndarray,
    colors: np.ndarray,
    view,
    radius: float,
    normals: np.ndarray | None = None,
    light=(0.4, 0.8, 0.45),
) -> np.ndarray:
    p = torch.from_numpy(np.ascontiguousarray(points)).float().cuda()
    c = torch.from_numpy(np.ascontiguousarray(colors)).float().cuda()

    if normals is not None:
        n = torch.nn.functional.normalize(
            torch.from_numpy(np.ascontiguousarray(normals)).float().cuda(),
            dim=-1,
        )
        cam = torch.linalg.inv(view.viewmats[0])[:3, 3]
        n = torch.where(((cam - p) * n).sum(-1, keepdim=True) < 0, -n, n)

        l = torch.nn.functional.normalize(torch.tensor(light, device=p.device), dim=0)
        c = c * (0.45 + 0.55 * (n @ l).clamp(min=0))[:, None]

    q = torch.zeros(len(p), 4, device=p.device)
    q[:, 0] = 1
    s = torch.full((len(p), 3), float(radius), device=p.device)

    return _raster(p, q, s, torch.ones(len(p), device=p.device), c, view)


def primitive_samples(
    handler, index: int, n: int = 150_000, resolution: int = 60, seed: int = 0
):
    rng = np.random.default_rng(seed)
    P = handler.scale.shape[1]
    pts, nrm, col, pid = [], [], [], []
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

        tri = v[f]
        cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.nan_to_num(np.linalg.norm(cr, axis=1) / 2)
        if area.sum() <= 0:
            continue

        k = max(int(n / max(exist.sum(), 1)), 2000)
        face = rng.choice(len(area), k, p=area / area.sum())
        r1, r2 = np.sqrt(rng.random((k, 1))), rng.random((k, 1))

        pts.append((1 - r1) * tri[face, 0] + r1 * (1 - r2) * tri[face, 1] + r1 * r2 * tri[face, 2])
        nrm.append(cr[face] / (np.linalg.norm(cr[face], axis=1, keepdims=True) + 1e-12))
        col.append(np.tile(PALETTE[p % len(PALETTE)], (k, 1)))
        pid.append(np.full(k, p))

    if not pts:
        return (np.zeros((0, 3), np.float32),) * 3 + (np.zeros(0, int),)

    return (
        np.concatenate(pts).astype(np.float32),
        np.concatenate(nrm).astype(np.float32),
        np.concatenate(col).astype(np.float32),
        np.concatenate(pid),
    )


def render_primitives(handler, index: int, view, radius: float = 0.004) -> np.ndarray:
    p, n, c, _ = primitive_samples(handler, index)
    if len(p) == 0:
        return np.ones((view.height, view.width, 3), np.float32)
    return render_points(p, c, view, radius, n)


def save_grid(rows, col_titles, path: str, row_titles=None, cell: float = 2.6) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nr, nc = len(rows), len(rows[0])
    fig, ax = plt.subplots(nr, nc, figsize=(cell * nc, cell * nr), squeeze=False)

    for i in range(nr):
        for j in range(nc):
            ax[i, j].imshow(rows[i][j])
            ax[i, j].set_xticks([]), ax[i, j].set_yticks([])
            for sp in ax[i, j].spines.values():
                sp.set_visible(False)

            if i == 0:
                ax[i, j].set_title(col_titles[j], fontsize=9)
            if j == 0 and row_titles is not None:
                ax[i, j].set_ylabel(row_titles[i], fontsize=8)

    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=160)
    plt.close(fig)
