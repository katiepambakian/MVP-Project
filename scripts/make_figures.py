#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsdecomp import (
    data_part,
    data_scene as ds,
    experiment as E,
    objects,
    partmetrics,
    paths,
    pipeline as P,
    viz,
)
from gsdecomp import superflex_io as sf
from superflex.utils.predictions_handler import PredictionHandler

OUT = paths.ensure(os.path.join(paths.OUTPUTS, "report"))


def handler_of(subset, variant):
    return PredictionHandler.from_npz(
        os.path.join(paths.OUTPUTS, "objects", subset, variant, "pred.npz")
    )


def pick_objects(subset, variant_a, variant_b, per_cat=1, cats=None, key="iou"):
    ra, rb = (
        E.load_rows(os.path.join(paths.OUTPUTS, "objects", subset, variant_a, "metrics.csv")),
        E.load_rows(os.path.join(paths.OUTPUTS, "objects", subset, variant_b, "metrics.csv")),
    )

    out = []
    for name in sorted({r["name"] for r in ra}):
        if cats and name not in cats:
            continue

        idx = [
            i
            for i, r in enumerate(ra)
            if r["name"] == name and isinstance(r.get(key), float) and not np.isnan(r.get(key))
        ]
        if not idx:
            idx = [i for i, r in enumerate(ra) if r["name"] == name]
            out += idx[:per_cat]
            continue

        d = np.array([rb[i][key] - ra[i][key] for i in idx])
        order = np.argsort(np.abs(d - np.median(d)))
        out += [idx[j] for j in order[:per_cat]]

    return out


def objects_figure(subset="core_test", base="ff_centres_fps", sel="gs_refine", cats=None, res=420):
    recs = objects.load_subset(subset)
    ids = pick_objects(subset, base, sel, 1, cats)
    hb, hs = handler_of(subset, base), handler_of(subset, sel)
    rb = E.load_rows(os.path.join(paths.OUTPUTS, "objects", subset, base, "metrics.csv"))
    rs = E.load_rows(os.path.join(paths.OUTPUTS, "objects", subset, sel, "metrics.csv"))

    rows, titles = [], []
    for i in ids:
        d = P.load_object(recs[i])
        lo, hi = d.g.bbox()
        view = viz.camera(
            (lo + hi) / 2, float(np.linalg.norm(hi - lo) / 2),
            azim=40, elev=22, res=res,
        )
        grey = np.full((len(d.g), 3), 0.25, np.float32)
        ref = d.ref["points"][::4]

        rows.append([
            viz.render_gaussians(d.g, view),
            viz.render_points(d.g.means, grey, view, 0.003),
            viz.render_primitives(hb, i, view),
            viz.render_primitives(hs, i, view),
            viz.render_points(
                ref, np.full((len(ref), 3), 0.55, np.float32), view, 0.004,
                d.ref["normals"][::4],
            ),
        ])
        titles.append(f"{recs[i]['name']}\nIoU {rb[i]['iou']:.2f} -> {rs[i]['iou']:.2f}")

    viz.save_grid(
        rows,
        [
            "pretrained 3DGS",
            "Gaussian centres",
            "baseline (SuperFlex on centres)",
            "selected (Gaussian-aware refinement)",
            "source geometry",
        ],
        os.path.join(OUT, f"objects_qualitative_{subset}.png"),
        titles,
    )


def parts_figure(
    subset="part_test", base="ff_centres_fps", sel="gs_refine", res=420,
    cats=("airplane", "chair", "lamp", "table", "guitar", "mug", "motorbike", "skateboard"),
):
    recs = objects.load_subset(subset)
    ids = pick_objects(subset, base, sel, 1, cats, key="miou_majority")
    hb, hs = handler_of(subset, base), handler_of(subset, sel)
    rb = E.load_rows(os.path.join(paths.OUTPUTS, "objects", subset, base, "metrics.csv"))
    rs = E.load_rows(os.path.join(paths.OUTPUTS, "objects", subset, sel, "metrics.csv"))

    rows, titles = [], []
    for i in ids:
        d = P.load_object(recs[i])
        pts, lab = d.parts["points"], d.parts["labels"]
        lo, hi = pts.min(0), pts.max(0)
        view = viz.camera(
            (lo + hi) / 2, float(np.linalg.norm(hi - lo) / 2),
            azim=40, elev=22, res=res,
        )

        part_ids = data_part.SEG_CLASSES[data_part.CATEGORIES[recs[i]["cat"]]]
        gt_col = viz.PALETTE[(lab - part_ids[0]) % len(viz.PALETTE)]
        sb, ss = partmetrics.assign_points(hb, i, pts), partmetrics.assign_points(hs, i, pts)

        rows.append([
            viz.render_gaussians(d.g, view),
            viz.render_points(pts, gt_col, view, 0.011),
            viz.render_points(pts, viz.PALETTE[sb % len(viz.PALETTE)], view, 0.011),
            viz.render_primitives(hb, i, view),
            viz.render_points(pts, viz.PALETTE[ss % len(viz.PALETTE)], view, 0.011),
            viz.render_primitives(hs, i, view),
        ])
        titles.append(
            f"{recs[i]['name']}\nmIoU {rb[i]['miou_majority']:.2f} -> {rs[i]['miou_majority']:.2f}"
        )

    viz.save_grid(
        rows,
        [
            "pretrained 3DGS",
            "ShapeNet-Part labels",
            "baseline: point -> primitive",
            "baseline primitives",
            "selected: point -> primitive",
            "selected primitives",
        ],
        os.path.join(OUT, "parts_qualitative.png"),
        titles,
    )


def scene_figure(rec, subset, base="ff_superflex", sel="gs_refine", res=900):
    g = ds.load(rec)
    op = g.opacity > 0.3
    lo, hi = np.percentile(g.means[op], [1, 99], axis=0)
    c = (lo + hi) / 2
    radius = float(np.linalg.norm((hi - lo)[:2]) / 2)
    cut = g.means[:, 2] < lo[2] + 0.75 * (hi[2] - lo[2])

    view = viz.camera(c, radius, azim=35, elev=55, up_axis="z", res=res, dist=2.6)
    imgs = [viz.render_gaussians(g, view, mask=cut & (g.opacity > 0.05))]
    for name in (base, sel):
        f = os.path.join(paths.OUTPUTS, "scenes", subset, name, ds.uid(rec) + ".npz")
        h = PredictionHandler.from_npz(f)

        pts, nrm, col = [], [], []
        rng = np.random.default_rng(0)
        for b in range(h.scale.shape[0]):
            p, n, cc, pid = viz.primitive_samples(h, b, n=6000, resolution=24, seed=b)
            if len(p):
                shade = viz.PALETTE[(pid + 3 * b) % len(viz.PALETTE)]
                pts.append(p), nrm.append(n), col.append(shade)
        pts, nrm, col = np.concatenate(pts), np.concatenate(nrm), np.concatenate(col)

        keep = pts[:, 2] < lo[2] + 0.75 * (hi[2] - lo[2])
        imgs.append(
            viz.render_points(
                pts[keep], col[keep], view, 0.012, nrm[keep],
                light=(0.3, 0.4, 0.85),
            )
        )

    viz.save_grid(
        [imgs],
        [
            "pretrained 3DGS scene",
            "baseline (SuperFlex on centres)",
            "selected (Gaussian-aware refinement)",
        ],
        os.path.join(OUT, f"scene_{ds.uid(rec)}.png"),
        cell=5.0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", nargs="+", default=["objects", "parts", "scenes"])
    args = ap.parse_args()

    if "objects" in args.what:
        objects_figure()
    if "parts" in args.what:
        parts_figure()
    if "scenes" in args.what:
        for subset in ("scene_replica_gt", "scene_subset"):
            recs = ds.load_subset(subset)
            done = [
                r
                for r in recs
                if os.path.exists(
                    os.path.join(paths.OUTPUTS, "scenes", subset, "gs_refine", ds.uid(r) + ".npz")
                )
            ]
            for r in done[:3] if subset == "scene_replica_gt" else done[::4][:5]:
                scene_figure(r, subset)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
