from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree

from . import carving, sampling
from . import superflex_io as sf
from .gaussians import GaussianCloud
from .refine import RefineConfig, refine as run_refine, N_QUERY

N_POINTS = 4096


@dataclass
class PartitionConfig:
    source: str = "footprint"
    n_samples: int = 3_000_000
    alpha_th: float = 0.1
    verify_views: int = 1
    max_scale: float = 0.5
    opacity_min: float = 0.1
    use_normals: bool = False
    voxel: float = 0.03

    plane_dist: float = 0.04
    plane_angle: float = 25.0
    plane_min_area: float = 1.5
    max_planes: int = 14
    plane_cc_cell: float = 0.08
    plane_cc_min_area: float = 0.3

    cc_cell: float = 0.06
    cc_min_cells: int = 40
    max_extent: float = 1.5
    min_points: int = 300
    seed: int = 0


@dataclass
class SceneMethod:
    name: str
    ckpt: str = "unsup_robust"
    input: str = "centres"
    refine: RefineConfig | None = None
    surf: str = "footprint"
    use_free_space: bool = True
    partition: str = "footprint"
    objective: str = "free"
    covariance: bool = True
    opacity: bool = True

    shell: float = 0.15
    shell_min: float = 0.05
    w_unknown: float = 0.2

    n_cameras: int = 48
    cube_res: int = 256
    min_free_views: int = 2
    seed: int = 0


@dataclass
class Segment:
    idx: np.ndarray
    kind: str
    lo: np.ndarray = None
    hi: np.ndarray = None
    samples: np.ndarray = None
    sample_gauss: np.ndarray = None


def surfels(g: GaussianCloud, cfg: PartitionConfig, views=None):
    n_drawn = n_kept = 0
    if cfg.source == "footprint":
        x, n, gidx = sampling.draw_footprint_samples(
            g, cfg.n_samples, cfg.alpha_th, cfg.seed, max_scale=cfg.max_scale
        )
        n_drawn = n_kept = len(x)

        if views is not None and cfg.verify_views > 0:
            cnt = (
                carving.count_consistent(torch.from_numpy(x).to(views.viewmats.device), views)
                .cpu()
                .numpy()
            )
            keep = cnt >= cfg.verify_views
            if keep.sum() > 10000:
                x, n, gidx = x[keep], n[keep], gidx[keep]
            n_kept = len(x)
    else:
        gidx = np.flatnonzero(g.opacity >= cfg.opacity_min)
        x, n = g.means[gidx], g.normals()[gidx]

    origin = x.min(0)
    ijk = np.floor((x - origin) / cfg.voxel).astype(np.int64)
    dims = ijk.max(0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    uniq, inv = np.unique(key, return_inverse=True)
    M = len(uniq)

    cnt = np.bincount(inv, minlength=M).astype(np.float64)
    pos = np.stack([np.bincount(inv, x[:, d], M) for d in range(3)], 1) / cnt[:, None]

    nrm = None
    if cfg.use_normals:
        C = np.zeros((M, 3, 3))
        np.add.at(C, inv, np.einsum("ni,nj->nij", n.astype(np.float64), n.astype(np.float64)))
        nrm = np.linalg.eigh(C)[1][:, :, 2].astype(np.float32)

    return {
        "pos": pos.astype(np.float32),
        "normal": nrm,
        "weight": cnt,
        "n": M,
        "voxel": cfg.voxel,
        "points": x.astype(np.float32),
        "point_gauss": gidx,
        "vox_of_point": inv,
        "n_drawn": n_drawn,
        "n_kept": n_kept,
    }


def _pca_surfel_normals(pos: np.ndarray, k: int = 12) -> np.ndarray:
    _, nn = cKDTree(pos).query(pos, k=k + 1)
    nb = pos[nn] - pos[nn].mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    return np.linalg.eigh(cov)[1][:, :, 0].astype(np.float32)


@torch.no_grad()
def detect_planes(sv: dict, cfg: PartitionConfig, device="cuda"):
    pos = torch.from_numpy(sv["pos"]).to(device)
    nrm = torch.from_numpy(
        sv["normal"] if sv["normal"] is not None else _pca_surfel_normals(sv["pos"])
    ).to(device)
    free = torch.ones(sv["n"], dtype=torch.bool, device=device)

    cos_th = float(np.cos(np.radians(cfg.plane_angle)))
    min_count = cfg.plane_min_area / (cfg.voxel ** 2)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)

    planes = []
    for _ in range(cfg.max_planes):
        cand = torch.nonzero(free).squeeze(1)
        if cand.numel() < min_count:
            break

        pick = cand[torch.randint(0, cand.numel(), (384,), generator=gen, device=device)]
        p0, n0 = pos[pick], nrm[pick]
        best_cnt, best = 0, None
        for s in range(0, len(pick), 64):
            d = (
                torch.einsum("hj,nj->hn", n0[s:s + 64], pos)
                - (n0[s:s + 64] * p0[s:s + 64]).sum(1, keepdim=True)
            )
            inl = (
                (d.abs() < cfg.plane_dist)
                & ((n0[s:s + 64] @ nrm.T).abs() > cos_th)
                & free[None]
            )
            cnt = inl.sum(1)
            j = int(cnt.argmax())
            if int(cnt[j]) > best_cnt:
                best_cnt, best = int(cnt[j]), inl[j].clone()

        if best is None or best_cnt < min_count:
            break

        q = pos[best]
        c = q.mean(0)
        n = torch.linalg.eigh((q - c).T @ (q - c))[1][:, 0]
        d = (pos - c) @ n
        inl = (d.abs() < cfg.plane_dist) & ((nrm @ n).abs() > cos_th) & free
        if int(inl.sum()) < min_count:
            free &= ~best
            continue

        planes.append({
            "normal": n.cpu().numpy(),
            "point": c.cpu().numpy(),
            "inliers": inl.cpu().numpy(),
        })
        free &= ~inl

    return planes


def _components(cells: np.ndarray, min_cells: int):
    lo = cells.min(0)
    c = cells - lo
    grid = np.zeros(c.max(0) + 1, dtype=bool)
    grid[tuple(c.T)] = True

    lab, n = ndimage.label(grid, structure=np.ones((3,) * cells.shape[1], dtype=bool))
    out = lab[tuple(c.T)] - 1
    sizes = np.bincount(lab.ravel())[1:]
    out[sizes[out] < min_cells] = -1
    return out


def _chunk(pos: np.ndarray, max_extent: float):
    lo, hi = pos.min(0), pos.max(0)
    n = np.maximum(np.ceil((hi - lo) / max_extent).astype(int), 1)
    if n.max() == 1:
        return np.zeros(len(pos), dtype=np.int64)

    ijk = np.minimum(np.floor((pos - lo) / np.maximum((hi - lo) / n, 1e-9)).astype(int), n - 1)
    return (ijk[:, 0] * n[1] + ijk[:, 1]) * n[2] + ijk[:, 2]


def partition(g: GaussianCloud, cfg: PartitionConfig | None = None, views=None):
    cfg = cfg or PartitionConfig()
    t0 = time.perf_counter()

    sv = surfels(g, cfg, views)
    seg = np.full(sv["n"], -1, dtype=np.int64)
    kinds, nxt = [], 0

    planes = detect_planes(sv, cfg)
    for pl in planes:
        ids = np.flatnonzero(pl["inliers"])
        n = pl["normal"] / np.linalg.norm(pl["normal"])
        a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(n, a)
        uv = np.stack([sv["pos"][ids] @ a, sv["pos"][ids] @ b], 1)

        comp = _components(
            np.floor(uv / cfg.plane_cc_cell).astype(np.int64),
            int(cfg.plane_cc_min_area / cfg.plane_cc_cell ** 2 * 0.5),
        )
        for c in np.unique(comp[comp >= 0]):
            m = ids[comp == c]
            ch_all = _chunk(sv["pos"][m], cfg.max_extent)
            for ch in np.unique(ch_all):
                seg[m[ch_all == ch]] = nxt
                kinds.append("plane")
                nxt += 1

    rest = np.flatnonzero(seg < 0)
    if len(rest):
        comp = _components(
            np.floor(sv["pos"][rest] / cfg.cc_cell).astype(np.int64), cfg.cc_min_cells
        )
        for c in np.unique(comp[comp >= 0]):
            m = rest[comp == c]
            ch_all = _chunk(sv["pos"][m], cfg.max_extent)
            for ch in np.unique(ch_all):
                seg[m[ch_all == ch]] = nxt
                kinds.append("object")
                nxt += 1

    seg_of_point = seg[sv["vox_of_point"]]
    if cfg.source == "footprint":
        ok = np.flatnonzero(seg >= 0)
        keep = np.flatnonzero(g.opacity >= cfg.opacity_min)
        d, j = cKDTree(sv["pos"][ok]).query(g.means[keep])
        seg_of_gauss = np.full(len(g), -1, dtype=np.int64)
        seg_of_gauss[keep] = np.where(d < 3 * cfg.voxel, seg[ok][j], -1)
    else:
        seg_of_gauss = np.full(len(g), -1, dtype=np.int64)
        seg_of_gauss[sv["point_gauss"]] = seg_of_point

    order_p, order_g = (
        np.argsort(seg_of_point, kind="stable"),
        np.argsort(seg_of_gauss, kind="stable"),
    )
    bp = np.searchsorted(seg_of_point[order_p], np.arange(nxt + 1))
    bg = np.searchsorted(seg_of_gauss[order_g], np.arange(nxt + 1))

    segments, kept = [], []
    for sidx in range(nxt):
        pi, gi = order_p[bp[sidx]:bp[sidx + 1]], order_g[bg[sidx]:bg[sidx + 1]]
        if len(pi) < cfg.min_points or len(gi) < 16:
            seg[seg == sidx] = -1
            continue

        x = sv["points"][pi]
        segments.append(
            Segment(
                idx=gi, kind=kinds[sidx], lo=x.min(0), hi=x.max(0), samples=x,
                sample_gauss=sv["point_gauss"][pi],
            )
        )
        kept.append(sidx)

    remap = np.full(nxt + 1, -1, dtype=np.int64)
    remap[kept] = np.arange(len(kept))
    seg_c = remap[seg]

    info = {
        "n_planes": len(planes),
        "n_segments": len(segments),
        "n_plane_segments": sum(sg.kind == "plane" for sg in segments),
        "coverage": float((seg_c[sv["vox_of_point"]] >= 0).mean()),
        "seconds": time.perf_counter() - t0,
        "surfel_pos": sv["pos"],
        "surfel_seg": seg_c,
        "surfel_weight": sv["weight"],
        "source": cfg.source,
        "samples_verified": (
            float(sv["n_kept"] / sv["n_drawn"]) if sv["n_drawn"] else float("nan")
        ),
    }
    return segments, info


@torch.no_grad()
def enclosed(
    gt: dict, positions: torch.Tensor, min_alpha: float = 0.6,
    min_median_depth: float = 0.6, min_near_depth: float = 0.2,
) -> torch.Tensor:
    good = []
    for s in range(0, len(positions), 32):
        v = carving.cubemap_views(
            positions[s:s + 32], res=24, near=0.05, far=60.0, device=positions.device
        )
        carving.render(gt, v, chunk=48)

        a = v.alpha.reshape(-1, 6 * 24 * 24)
        d = torch.where(
            v.alpha > 0.5, v.depth, torch.full_like(v.depth, float("nan"))
        ).reshape(-1, 6 * 24 * 24)
        med, near = torch.nanquantile(d, 0.5, dim=1), torch.nanquantile(d, 0.03, dim=1)

        good.append(
            ((a > 0.5).float().mean(1) >= min_alpha)
            & (med >= min_median_depth)
            & (near >= min_near_depth)
        )
    return torch.cat(good)


@torch.no_grad()
def interior_cameras(
    gt: dict, n: int = 48, spacing: float = 0.5, min_alpha: float = 0.6,
    min_median_depth: float = 0.6, min_near_depth: float = 0.2, seed: int = 0,
):
    dev = gt["means"].device
    m = gt["means"][gt["opacity"] > 0.5]
    lo, hi = (
        torch.quantile(m[::max(1, len(m) // 200000)], 0.01, dim=0),
        torch.quantile(m[::max(1, len(m) // 200000)], 0.99, dim=0),
    )

    axes = [
        torch.arange(float(lo[d]) + 0.25, float(hi[d]) - 0.2, spacing, device=dev)
        for d in range(3)
    ]
    if min(len(a) for a in axes) == 0:
        axes = [
            torch.linspace(float(lo[d]), float(hi[d]), 4, device=dev)[1:-1]
            for d in range(3)
        ]
    cand = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    if len(cand) > 4000:
        cand = cand[
            torch.randperm(
                len(cand), device=dev, generator=torch.Generator(dev).manual_seed(seed)
            )[:4000]
        ]

    good = enclosed(gt, cand, min_alpha, min_median_depth, min_near_depth)
    pos = cand[good]
    if len(pos) == 0:
        pos = cand[:max(n, 1)]
    if len(pos) > n:
        pos = pos[sampling.fps(pos, n, start=0)]

    return pos, {"n_candidates": int(len(cand)), "n_valid": int(good.sum())}


@torch.no_grad()
def render_free_space(
    gt: dict, positions: torch.Tensor, res: int = 256, far: float = 60.0
) -> carving.ViewSet:
    views = carving.cubemap_views(positions, res=res, near=0.05, far=far, device=positions.device)
    return carving.render(gt, views, chunk=12)


def virtual_views(
    g: GaussianCloud, n_cameras: int = 48, cube_res: int = 256, covariance: bool = True,
    opacity: bool = True, seed: int = 0,
):
    t0 = time.perf_counter()
    gt = scene_gaussians_for_rendering(g, covariance, opacity)
    cams, info = interior_cameras(gt, n_cameras, seed=seed)
    torch.cuda.synchronize()
    info["cameras_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    views = render_free_space(gt, cams, cube_res)
    torch.cuda.synchronize()
    info.update(render_s=time.perf_counter() - t0, n_cameras=int(len(cams)))

    return views, info


def scene_gaussians_for_rendering(
    g: GaussianCloud, covariance: bool, opacity: bool, device="cuda"
) -> dict:
    gt = carving.to_torch(g, device)
    if not covariance:
        x = gt["means"][torch.randperm(len(g), device=device)[:20000]]
        r = 2.0 * carving.median_nn_distance(x) * (20000 / len(g)) ** (1 / 2)
        gt = (
            carving.as_point_cloud(gt, max(r, 0.005))
            if not opacity
            else {
                **carving.as_point_cloud(gt, max(r, 0.005)),
                "opacity": gt["opacity"],
            }
        )
    elif not opacity:
        gt = {**gt, "opacity": torch.full_like(gt["opacity"], 0.999)}
    return gt


def _raw_samples(g: GaussianCloud, seg: Segment, mode: str, m: SceneMethod):
    if mode == "footprint" and m.covariance and seg.samples is not None:
        gi = seg.sample_gauss
        return seg.samples, g.normals_of(gi), gi

    gi = seg.idx
    if mode == "opaque_centres" and m.opacity:
        keep = gi[g.opacity[gi] >= 0.3]
        gi = keep if len(keep) >= 64 else gi
    return g.means[gi], None, gi


def _thinned(raws, seed: int):
    sel = sampling.fps_many([r[0] for r in raws], N_POINTS, seed=seed)
    return [
        (r[0][i].astype(np.float32), None if r[1] is None else r[1][i], r[2][i])
        for r, i in zip(raws, sel)
    ]


def _segment_supervision(
    g: GaussianCloud, surf_s, seg_id: int, views, surfel_tree, surfel_seg, m: SceneMethod
):
    surf, nrm, gidx = surf_s
    conf = g.planarity_of(gidx) if nrm is not None else None

    lo, hi = surf.min(0), surf.max(0)
    query = carving.box_queries(lo, hi, N_QUERY, 0.1, cubic=True, seed=m.seed)
    extent = float((hi - lo).max())
    if views is None:
        return (
            surf, nrm, conf, query,
            np.zeros(N_QUERY, bool), np.zeros(N_QUERY, np.float32), g.rgb[gidx],
        )

    q = torch.from_numpy(query).cuda()
    n_free, n_vis = carving.count_free(
        q, views, margin_px=1.0, margin_abs=0.02, carve_misses=False
    )
    free = (n_free >= m.min_free_views).cpu().numpy()
    if m.objective == "free":
        return (
            surf, nrm, conf, query,
            np.zeros(N_QUERY, bool), free.astype(np.float32), g.rgb[gidx],
        )

    dist, nearest = surfel_tree.query(query)
    own = surfel_seg[nearest] == seg_id
    shell = max(m.shell_min, m.shell * extent)
    solid = ~free & own & (dist <= shell)
    weight = np.where(free | solid, 1.0, m.w_unknown).astype(np.float32)
    return surf, nrm, conf, query, solid, weight, g.rgb[gidx]


def decompose_scene(
    g: GaussianCloud, segments, info: dict, m: SceneMethod, model=None,
    verbose: bool = False, views=None, views_info=None,
):
    timing = {
        "cameras_s": 0.0,
        "render_s": 0.0,
        "input_s": 0.0,
        "forward_s": 0.0,
        "supervision_s": 0.0,
        "refine_s": 0.0,
        "n_cameras": 0,
    }
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    model = model or sf.load_model(m.ckpt)

    t0 = time.perf_counter()
    pts = [t[0] for t in _thinned([_raw_samples(g, s, m.input, m) for s in segments], m.seed)]
    torch.cuda.synchronize()
    timing["input_s"] = time.perf_counter() - t0

    out, per_obj = sf.predict(model, np.stack(pts), normalize=True, z_up=True)
    timing["forward_s"] = per_obj * len(segments)
    handler = sf.to_handler(
        out, np.stack(pts), [f"seg{i:04d}_{s.kind}" for i, s in enumerate(segments)]
    )

    if m.refine is not None:
        if not m.use_free_space:
            views = None
        else:
            if views is None or not (m.covariance and m.opacity):
                views, views_info = virtual_views(
                    g, m.n_cameras, m.cube_res, m.covariance, m.opacity, m.seed
                )
            if views_info:
                timing["cameras_s"], timing["render_s"] = (
                    views_info["cameras_s"],
                    views_info["render_s"],
                )
                timing["n_cameras"] = views_info["n_cameras"]

        t0 = time.perf_counter()
        tree = cKDTree(info["surfel_pos"][info["surfel_seg"] >= 0])
        seg_ids = info["surfel_seg"][info["surfel_seg"] >= 0]
        mode = m.surf if m.surf == "footprint" else "opaque_centres"
        surfs = _thinned([_raw_samples(g, sg, mode, m) for sg in segments], m.seed)
        sup = [
            _segment_supervision(g, ss, i, views, tree, seg_ids, m)
            for i, ss in enumerate(surfs)
        ]
        torch.cuda.synchronize()
        timing["supervision_s"] = time.perf_counter() - t0

        cfg = RefineConfig(**{**m.refine.__dict__, "recenter": True})
        if not m.use_free_space:
            cfg = RefineConfig(**{**cfg.__dict__, "w_iou": 0.0, "w_free": 0.0})
        elif m.objective == "free":
            cfg = RefineConfig(**{**cfg.__dict__, "w_iou": 0.0})
        need_n = cfg.w_normal > 0 and sup[0][1] is not None
        cfg = (
            cfg
            if need_n or cfg.w_normal == 0
            else RefineConfig(**{**cfg.__dict__, "w_normal": 0.0})
        )

        handler, st = run_refine(
            handler,
            [s[0] for s in sup],
            [s[3] for s in sup],
            [s[4] for s in sup],
            cfg,
            surf_normals=[s[1] for s in sup] if need_n else None,
            normal_conf=[s[2] for s in sup] if need_n else None,
            surf_colors=[s[6] for s in sup] if cfg.w_app > 0 else None,
            query_weights=[s[5] for s in sup] if m.use_free_space else None,
            verbose=verbose,
        )
        timing["refine_s"] = st["sec_per_object"] * len(segments)

    torch.cuda.synchronize()
    timing["total_s"] = sum(
        timing[k]
        for k in (
            "cameras_s", "render_s", "input_s",
            "forward_s", "supervision_s", "refine_s",
        )
    )
    timing["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    torch.cuda.empty_cache()
    return handler, timing
