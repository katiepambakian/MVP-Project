#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsdecomp import analysis as A, carving, objects, paths, pipeline as P
from gsdecomp.experiment import save_rows


def agg(rows, key):
    v = np.array([r[key] for r in rows if key in r and r[key] is not None], dtype=float)
    v = v[~np.isnan(v)]
    return float(v.mean()) if len(v) else float("nan")


def free_space_rows(data, n_max):
    settings = {
        "full (position+covariance+opacity)": dict(attrs=P.Attrs(True, True)),
        "no opacity (all opaque)": dict(attrs=P.Attrs(True, False)),
        "no covariance (balls r=4x spacing)": dict(attrs=P.Attrs(False, True), k=4.0),
        "positions only (balls r=2x spacing)": dict(attrs=P.Attrs(False, False), k=2.0),
        "positions only (balls r=4x spacing)": dict(attrs=P.Attrs(False, False), k=4.0),
        "positions only (balls r=8x spacing)": dict(attrs=P.Attrs(False, False), k=8.0),
        "full, expected-depth test": dict(attrs=P.Attrs(True, True), method="expected_depth"),
        "full, views from all directions": dict(attrs=P.Attrs(True, True), elev=(-90.0, 90.0)),
        "full, upper hemisphere only": dict(attrs=P.Attrs(True, True), elev=(0.0, 90.0)),
    }

    rows = []
    oc = P.OccConfig()
    for d in data[:n_max]:
        if d.ref is None:
            continue

        for name, s in settings.items():
            attrs = s["attrs"]
            radius = None if attrs.covariance else s.get("k", 4.0) * P.nn_radius(d.g.means)
            occ = carving.object_pseudo_occupancy(
                attrs.view(d.g, radius), d.ref["query"],
                n_views=oc.n_views, elev_deg=s.get("elev", oc.elev),
                res=oc.res, min_free_views=oc.min_free_views, margin=oc.margin, tau=oc.tau,
                method=s.get("method", "transmittance"),
            )

            for tag, ref in (("", d.ref), ("raw_", d.ref_raw)):
                gt = ref["occ"]
                inter = (occ & gt).sum()
                rows.append({
                    "uid": objects.uid(d.rec),
                    "name": d.rec["name"],
                    "setting": name,
                    "reference": tag or "dedilated",
                    "iou": inter / max((occ | gt).sum(), 1),
                    "precision": inter / max(occ.sum(), 1),
                    "recall": inter / max(gt.sum(), 1),
                })

    return rows


def figures(prof, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cat = {k: np.concatenate([p[k] for p in prof]) for k in prof[0]}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(cat["opacity"], bins) - 1, 0, 9)
    med = [np.median(cat["dist"][idx == b]) for b in range(10)]
    q75 = [np.percentile(cat["dist"][idx == b], 75) for b in range(10)]
    frac = [np.mean(idx == b) for b in range(10)]
    c = 0.5 * (bins[1:] + bins[:-1])

    ax[0].bar(c, frac, width=0.09, color="#c9d6e8", label="share of Gaussians")
    ax[0].set_ylabel("share of Gaussians")
    a2 = ax[0].twinx()
    a2.plot(c, med, "o-", color="#b2182b", label="median distance")
    a2.plot(c, q75, "s--", color="#ef8a62", label="75th percentile")
    a2.set_ylabel("distance of the centre to the surface")
    a2.legend(loc="upper right", fontsize=8)
    ax[0].set_xlabel("opacity")
    ax[0].set_title("(a) opacity vs. distance to the source surface")

    near = (cat["dist"] < 0.02) & (cat["opacity"] > 0.5)
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(cat["planarity"][near], bins) - 1, 0, 9)
    cov = [np.median(cat["ang_cov"][near][idx == b]) for b in range(10)]
    pca = [np.median(cat["ang_pca"][near][idx == b]) for b in range(10)]

    ax[1].plot(c, cov, "o-", color="#2166ac", label="Gaussian shortest axis")
    ax[1].plot(c, pca, "s--", color="#666666", label="PCA of 16 neighbouring centres")
    ax[1].set_xlabel("planarity of the Gaussian  (1 - s3/s2)")
    ax[1].set_ylabel("median angle to the true normal (deg)")
    ax[1].set_title("(b) covariance as a normal estimate")
    ax[1].legend(fontsize=8)

    s = cat["signed"][(cat["opacity"] > 0.5) & (cat["dist"] < 0.03)]
    ax[2].hist(s, bins=80, range=(-0.03, 0.03), color="#4d9221")
    ax[2].axvline(0, color="k", lw=0.8)
    ax[2].axvline(np.median(s), color="#b2182b", lw=1.2, label=f"median {np.median(s):+.4f}")
    ax[2].set_xlabel("signed distance to the surface (negative = inside)")
    ax[2].set_title("(c) centres sit slightly inside the surface")
    ax[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "attributes_geometry.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="core_test")
    ap.add_argument("--part-subset", default="part_test")
    ap.add_argument("--per-category", type=int, default=10)
    ap.add_argument("--free-space-objects", type=int, default=120)
    args = ap.parse_args()
    out_dir = paths.ensure(os.path.join(paths.OUTPUTS, "analysis"))

    recs = objects.load_subset(args.subset, limit_per_category=args.per_category)
    data = P.load_objects(recs, verbose=False)
    print(f"[analysis] {len(data)} objects from {args.subset}", flush=True)
    with ThreadPoolExecutor(8) as ex:
        stats = list(ex.map(
            lambda d: {
                "uid": objects.uid(d.rec),
                "name": d.rec["name"],
                **A.geometry_stats(d.g, d.ref),
            },
            data,
        ))
        prof = list(ex.map(lambda d: A.binned_profiles(d.g, d.ref), data[::3]))
    save_rows(os.path.join(out_dir, "geometry_stats.csv"), stats)
    figures(prof, out_dir)

    fs = free_space_rows(data, args.free_space_objects)
    save_rows(os.path.join(out_dir, "free_space.csv"), fs)

    precs = objects.load_subset(args.part_subset, limit_per_category=args.per_category)
    pdata = P.load_objects(precs, verbose=False)
    with ThreadPoolExecutor(8) as ex:
        cues = [
            dict(uid=objects.uid(d.rec), name=d.rec["name"], **c)
            for d, c in zip(pdata, ex.map(lambda d: A.boundary_cues(d.g, d.parts), pdata))
            if c
        ]
    save_rows(os.path.join(out_dir, "boundary_cues.csv"), cues)

    summary = {"n_objects": len(stats), "n_part_objects": len(cues)}
    for k in stats[0]:
        if k not in ("uid", "name"):
            summary[k] = agg(stats, k)
    summary["boundary"] = {k: agg(cues, k) for k in cues[0] if k not in ("uid", "name")}

    summary["free_space"] = {}
    for ref in ("dedilated", "raw_"):
        for s in sorted({r["setting"] for r in fs}):
            sel = [r for r in fs if r["setting"] == s and r["reference"] == ref]
            summary["free_space"][f"{s} | {ref}"] = {
                m: float(np.mean([r[m] for r in sel]))
                for m in ("iou", "precision", "recall")
            }

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
