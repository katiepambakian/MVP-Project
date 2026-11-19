#!/usr/bin/env python
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsdecomp import carving, metrics, partmetrics, sampling, superflex_io as sf
from gsdecomp.gaussians import GaussianCloud, rotmat_to_quat
from gsdecomp.refine import RefineConfig, refine

OK = True


def check(name, cond, detail=""):
    global OK
    OK &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


def sphere_splats(n=20000, r=0.4, seed=0):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)

    a = np.cross(d, [1.0, 0, 0])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    R = np.stack([a, np.cross(d, a), d], -1)
    s = np.tile(np.array([[0.012, 0.012, 0.001]], np.float32), (n, 1))

    return GaussianCloud(
        (r * d).astype(np.float32),
        s,
        rotmat_to_quat(R),
        np.full(n, 0.95, np.float32),
        np.full((n, 3), 0.5, np.float32),
    )


def main():
    g = sphere_splats()
    q = carving.box_queries([-0.4] * 3, [0.4] * 3, 100_000, 0.1)
    gt = np.linalg.norm(q, axis=1) < 0.4
    for method in ("transmittance", "expected_depth"):
        occ = carving.object_pseudo_occupancy(
            g, q, elev_deg=(-90, 90), margin=0.004, method=method
        )
        iou = (occ & gt).sum() / (occ | gt).sum()
        check(f"carving a sphere of splats ({method})", iou > 0.9, f"IoU {iou:.3f}")

    pts, nrm, _ = sampling.sample_footprint(g, 4096)
    err = np.abs(np.linalg.norm(pts, axis=1) - 0.4).mean()
    ang = np.degrees(np.arccos(np.clip(np.abs((nrm * pts / 0.4).sum(1)), 0, 1))).mean()
    check("footprint samples lie on the surface", err < 0.002, f"mean |r - R| = {err:.4f}")
    check("splat normals are surface normals", ang < 3.0, f"mean angle {ang:.2f} deg")

    model = sf.load_model("superflex")
    rng = np.random.default_rng(0)
    box = (
        (rng.random((2, 60000, 3)).astype(np.float32) - 0.5)
        * np.array([0.9, 0.5, 0.6], np.float32)
    )
    box[1] = box[1] * np.array([0.5, 1.6, 0.8], np.float32)
    pts4096 = np.stack([b[:4096] for b in box])
    out, _ = sf.predict(model, pts4096, normalize=True)
    h = sf.to_handler(out, pts4096, ["a", "b"])

    worst = 0.0
    for b in range(2):
        mesh = h.get_mesh(b, resolution=60, colors=False)
        s = mesh.sample(4000).astype(np.float32)
        sd = metrics.primitive_sdfs(h, [b], s[None])[0].min(0).values.abs().cpu().numpy()
        worst = max(worst, float(np.median(sd)))
    check("analytic SDF vanishes on the primitive mesh", worst < 0.01, f"median |sdf| {worst:.4f}")

    surf = [p for p in pts4096]
    query = [
        carving.box_queries(p.min(0), p.max(0), 100_000, 0.1, seed=i)
        for i, p in enumerate(surf)
    ]
    occ = [(np.abs(q / (np.abs(p).max(0))) < 1).all(1) for q, p in zip(query, surf)]
    cfg = RefineConfig(iters=150)
    torch.manual_seed(0)
    h1, _ = refine(h, surf, query, occ, cfg)
    iou1 = metrics.volume_iou(h1, [0, 1], np.stack(query), np.stack(occ))

    ang = np.radians(37.0)
    R = np.array(
        [
            [np.cos(ang), 0, np.sin(ang)],
            [0, 1, 0],
            [-np.sin(ang), 0, np.cos(ang)],
        ],
        np.float32,
    )
    s, t = 3.7, np.array([1.5, -2.0, 0.7], np.float32)
    tf = lambda x: (s * x @ R.T + t).astype(np.float32)
    h2, _ = refine(
        sf.transform_handler(h, R, t, s),
        [tf(p) for p in surf],
        [tf(q) for q in query],
        occ,
        cfg,
    )
    iou2 = metrics.volume_iou(h2, [0, 1], np.stack([tf(q) for q in query]), np.stack(occ))
    kb1, kb2 = np.abs(h1.bending[..., 0::2]).max(), np.abs(h2.bending[..., 0::2]).max() * s
    check(
        "refinement is equivariant to a similarity transform",
        np.abs(iou1 - iou2).max() < 0.03,
        f"IoU {np.round(iou1, 3)} vs {np.round(iou2, 3)}",
    )
    check(
        "bending curvature carries 1/length units",
        abs(kb1 - kb2) / max(kb1, 1e-6) < 0.35,
        f"{kb1:.3f} vs {kb2:.3f} (rescaled)",
    )

    t_far = np.array([9.0, -7.0, 4.0], np.float32)
    far = lambda x: (x + t_far).astype(np.float32)
    h3, _ = refine(
        sf.transform_handler(h, t=t_far),
        [far(p) for p in surf],
        [far(q) for q in query],
        occ,
        RefineConfig(iters=150, recenter=True),
    )
    iou3 = metrics.volume_iou(h3, [0, 1], np.stack([far(q) for q in query]), np.stack(occ))
    h1c, _ = refine(h, surf, query, occ, RefineConfig(iters=150, recenter=True))
    iou1c = metrics.volume_iou(h1c, [0, 1], np.stack(query), np.stack(occ))
    check(
        "recentred refinement does not depend on where the object is",
        np.abs(iou1c - iou3).max() < 0.02,
        f"IoU {np.round(iou1c, 3)} at the origin vs {np.round(iou3, 3)} at {t_far.tolist()}",
    )
    check(
        "refinement improves the volumetric fit",
        iou1.mean() > metrics.volume_iou(h, [0, 1], np.stack(query), np.stack(occ)).mean(),
        f"{metrics.volume_iou(h, [0, 1], np.stack(query), np.stack(occ)).mean():.3f} -> {iou1.mean():.3f}",
    )

    p = rng.random((3000, 3)).astype(np.float32)
    lab = (p[:, 0] > 0.5).astype(np.int64) + 12
    seg = (p[:, 0] > 0.5).astype(np.int64)
    ids = [12, 13, 14, 15]
    check(
        "mIoU of a perfect segmentation is 1",
        partmetrics.miou_majority(seg, lab, ids) == 1.0
        and partmetrics.miou_hungarian(seg, lab, ids) == 1.0,
    )
    check(
        "boundary F1 of a perfect segmentation is 1",
        partmetrics.boundary_f1(p, seg, lab)["f1"] == 1.0,
    )

    over = seg + 2 * (p[:, 1] > 0.5)
    check(
        "over-segmentation keeps majority mIoU but lowers Hungarian mIoU and boundary precision",
        partmetrics.miou_majority(over, lab, ids) == 1.0
        and partmetrics.miou_hungarian(over, lab, ids) < 0.9
        and partmetrics.boundary_f1(p, over, lab)["precision"] < 0.7,
    )

    shuf = rng.permutation(seg)
    check(
        "a random segmentation scores low",
        partmetrics.miou_hungarian(shuf, lab, ids) < 0.8
        and partmetrics.boundary_f1(p, shuf, lab, tau=0.01)["precision"] < 0.5,
    )

    print("ALL CHECKS PASSED" if OK else "SOME CHECKS FAILED")
    sys.exit(0 if OK else 1)


if __name__ == "__main__":
    main()
