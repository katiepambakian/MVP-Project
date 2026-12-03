import numpy as np
import torch
from gsplat import rasterization

from gsdecomp import carving

MARGINS = (-0.016, -0.008, -0.004, 0.0, 0.004, 0.008, 0.012, 0.016, 0.024)
M43 = MARGINS.index(0.012)
N_HEAD = 2 * len(MARGINS) + 1


@torch.no_grad()
def visibility_features(
    g,
    query,
    n_views=96,
    elev_deg=(-15.0, 90.0),
    up_axis="y",
    res=256,
    tau=0.5,
    n_slices=256,
    margins=MARGINS,
    chunk=4,
    device="cuda",
):
    gt = carving.to_torch(g, device)
    means = gt["means"]

    lo = means.amin(0)
    hi = means.amax(0)
    center = (lo + hi) / 2

    dist = (means - center).norm(dim=-1)
    radius = float(dist.quantile(0.999)) * 1.05

    views = carving.object_views(center, radius, n_views, elev_deg, up_axis, res, device=device)
    q = torch.from_numpy(np.ascontiguousarray(query)).float().to(device)

    D = float(views.viewmats[0, :3, 3].norm())
    z0 = D - 1.15 * radius
    z1 = D + 1.15 * radius

    K = n_slices
    V = views.viewmats.shape[0]
    W = views.width
    H = views.height

    dz = (z1 - z0) / K
    edges = z0 + dz * torch.arange(1, K + 1, device=device, dtype=torch.float32)

    Q = q.shape[0]
    M = len(margins)

    n_free = torch.zeros(M, Q, dtype=torch.int32, device=device)
    min_acc = torch.ones(M, Q, dtype=torch.float32, device=device)

    for i in range(0, V, chunk):
        Mv = views.viewmats[i:i + chunk]
        Kc = views.Ks[i:i + chunk]
        c = Mv.shape[0]

        zc = Mv[:, 2, :3] @ means.T + Mv[:, 2, 3:4]
        colors = (zc[..., None] < edges).to(torch.float32)

        out, _, _ = rasterization(
            means, gt["quats"], gt["scales"], gt["opacity"], colors,
            Mv, Kc, W, H,
            near_plane=views.near, far_plane=views.far, render_mode="RGB",
            packed=True, rasterize_mode="classic",
        )
        prof = out.reshape(c, H * W * K)

        pc = q @ Mv[:, :3, :3].transpose(1, 2) + Mv[:, None, :3, 3]
        x = pc[..., 0]
        y = pc[..., 1]
        z = pc[..., 2]

        fx = Kc[:, None, 0, 0]
        fy = Kc[:, None, 1, 1]
        cx = Kc[:, None, 0, 2]
        cy = Kc[:, None, 1, 2]

        u = torch.floor(fx * x / z + cx).long()
        v = torch.floor(fy * y / z + cy).long()

        inside = (z > views.near) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        pix = (v.clamp(0, H - 1) * W + u.clamp(0, W - 1)) * K

        for m in range(M):
            k = torch.ceil((z + margins[m] - z0) / dz).long() - 1

            acc = torch.gather(prof, 1, pix + k.clamp(0, K - 1))
            acc[k < 0] = 0.0

            free = (acc < tau) & inside
            n_free[m] += free.sum(0).to(torch.int32)

            acc[~inside] = 1.0
            min_acc[m] = torch.minimum(min_acc[m], acc.amin(0))

        del out, prof, colors

    return {
        "n_free": n_free.cpu().numpy().astype(np.int16),
        "min_acc": min_acc.clamp(0, 1).cpu().numpy().astype(np.float16),
        "n_views": int(V),
    }


def carve_bit(n_free, min_free_views=2):
    return n_free[M43] < min_free_views


def head_features(n_free, min_acc, n_views=96, min_free_views=2):
    frac = np.sqrt(n_free.astype(np.float32) / float(n_views))
    acc = min_acc.astype(np.float32)
    bit = carve_bit(n_free, min_free_views).astype(np.float32)[None]

    feats = np.concatenate([frac, acc, bit], axis=0)
    return feats.T.copy()
