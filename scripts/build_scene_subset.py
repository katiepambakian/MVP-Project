#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import ks_2samp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsdecomp import paths

META = paths.SCENESPLAT_META
SOURCES = {
    "scannet": (
        "scannet_3dgs_runs.csv",
        "scannet",
        "GaussianWorld/scannet_mcmc_3dgs",
        lambda s: "_".join(s.split("_")[:2]),
    ),
    "arkitscenes": (
        "arkitscenes_3dgs_runs.csv",
        "arkitscenes",
        "GaussianWorld/arkitscenes_mcmc_3dgs",
        lambda s: s,
    ),
    "scannetpp_v2": (
        "scannetpp_v2_3dgs_runs.csv",
        "scannetpp_v2",
        "GaussianWorld/scannetpp_v2_mcmc_3dgs",
        lambda s: s,
    ),
    "3rscan": (
        "3rscan_mcmc_3dgs_runs.csv",
        "3rscan",
        "GaussianWorld/3rscan_mcmc_3dgs",
        None,
    ),
    "hypersim": (
        "hypersim_mcmc_3dgs_runs.csv",
        "hypersim",
        "GaussianWorld/hypersim_mcmc_3dgs",
        lambda s: s.replace("hypersim_", ""),
    ),
    "replica": (
        "replica_mcmc_3dgs_runs.csv",
        "replica",
        "GaussianWorld/replica_mcmc_3dgs",
        lambda s: s[:-1] + "_" + s[-1] if s[-1].isdigit() and "_" not in s[-2:] else s,
    ),
}

REPLICA_GT = {"room_0": "room0", "room_2": "room2", "office_0": "office0", "office_3": "office3"}
DESCRIPTORS = ("area", "volume", "n_frames", "init_points", "cam_area")


def _float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def describe(source: str) -> list:
    csv_name, sub, repo, id_map = SOURCES[source]

    quality = {}
    if id_map is not None:
        with open(os.path.join(META, "statistics", csv_name)) as f:
            for r in csv.DictReader(f):
                quality[id_map(r["scene_id"])] = (
                    _float(r["psnr"]),
                    _float(r["depth_l1"]),
                    _float(r["num_GS"]),
                )

    out = []
    root = os.path.join(META, "3dgs_training_views", sub)
    for scene in sorted(os.listdir(root)):
        f = os.path.join(root, scene, "transforms_train.json")
        if not os.path.exists(f):
            continue
        if quality and scene not in quality:
            continue

        with open(f) as fh:
            t = json.load(fh)
        if "bbox_max" not in t or not t.get("frames"):
            continue

        ext = np.array(t["bbox_max"], dtype=float) - np.array(t["bbox_min"], dtype=float)
        cams = np.array(
            [fr["transform_matrix"] for fr in t["frames"]],
            dtype=float,
        )[:, :3, 3]
        cext = cams.max(0) - cams.min(0)
        psnr, dl1, ngs = quality.get(scene, (float("nan"),) * 3)

        out.append({
            "source": source,
            "scene": scene,
            "repo": repo,
            "area": float(ext[0] * ext[1]),
            "volume": float(np.prod(ext)),
            "n_frames": len(t["frames"]),
            "init_points": int(t.get("init_point_num", 0)),
            "cam_area": float(cext[0] * cext[1]),
            "psnr": psnr,
            "depth_l1": dl1,
            "num_gs": ngs,
        })

    return out


def ply_paths(repo: str) -> dict:
    from huggingface_hub import HfApi

    out = {}
    for s in HfApi().dataset_info(repo).siblings:
        if s.rfilename.endswith(".ply"):
            out[s.rfilename.split("/")[0]] = s.rfilename

    return out


def stratified_pick(rows: list, n: int) -> list:
    N = len(rows)
    u = np.argsort(np.argsort([r["area"] for r in rows])) / max(N - 1, 1)
    v = np.argsort(np.argsort([r["init_points"] for r in rows])) / max(N - 1, 1)
    golden = (np.sqrt(5) - 1) / 2

    taken, picks = set(), []
    for j in range(n):
        tu, tv = (j + 0.5) / n, ((j + 1) * golden) % 1.0
        order = np.argsort((u - tu) ** 2 + (v - tv) ** 2)
        k = next(int(i) for i in order if int(i) not in taken)
        taken.add(k)
        picks.append(rows[k])

    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    pop = {s: describe(s) for s in SOURCES}
    files = {s: ply_paths(SOURCES[s][2]) for s in SOURCES}
    for s in pop:
        rows = [r for r in pop[s] if r["scene"] in files[s]]
        if any(not np.isnan(r["psnr"]) for r in rows):
            thr = np.nanpercentile([r["psnr"] for r in rows], 5)
            for r in rows:
                r["eligible"] = bool(np.isnan(r["psnr"]) or r["psnr"] >= thr)
        else:
            for r in rows:
                r["eligible"] = True
        pop[s] = rows

    sizes = {s: len(pop[s]) for s in pop}
    total = sum(sizes.values())
    quota = {s: max(1, int(np.floor(args.n * sizes[s] / total))) for s in pop}
    rem = sorted(
        pop,
        key=lambda s: -(args.n * sizes[s] / total - np.floor(args.n * sizes[s] / total)),
    )

    i = 0
    while sum(quota.values()) < args.n:
        quota[rem[i % len(rem)]] += 1
        i += 1
    while sum(quota.values()) > args.n:
        big = max(quota, key=lambda s: quota[s] - args.n * sizes[s] / total)
        quota[big] -= 1
    print("population:", sizes, "| quota:", quota)

    subset = []
    for s in pop:
        for r in stratified_pick([r for r in pop[s] if r["eligible"]], quota[s]):
            subset.append({**r, "ply": files[s][r["scene"]]})

    comp = {}
    allrows = [r for s in pop for r in pop[s]]
    for d in DESCRIPTORS:
        a, b = np.array([r[d] for r in allrows], float), np.array([r[d] for r in subset], float)
        ks = ks_2samp(a, b)
        comp[d] = {
            "population_quartiles": np.percentile(a, [10, 25, 50, 75, 90]).round(2).tolist(),
            "subset_quartiles": np.percentile(b, [10, 25, 50, 75, 90]).round(2).tolist(),
            "ks_statistic": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
        }
        print(f"{d:12s} population q10/25/50/75/90 {comp[d]['population_quartiles']} | subset {comp[d]['subset_quartiles']} "
              f"| KS {ks.statistic:.3f} (p={ks.pvalue:.2f})")
    comp["source_share"] = {
        s: {"population": sizes[s] / total, "subset": quota[s] / args.n}
        for s in pop
    }

    paths.ensure(paths.SPLITS)
    with open(os.path.join(paths.SPLITS, "scene_subset.json"), "w") as f:
        json.dump(
            {
                "meta": {
                    "n": args.n,
                    "quota": quota,
                    "population": sizes,
                    "comparison": comp,
                    "excluded": [
                        "matterport3d (12.7M Gaussians / 2.8 GB per scene)",
                        "scannetpp_v1 (same scenes as v2)",
                    ],
                },
                "scenes": subset,
            },
            f,
            indent=1,
        )

    gt = []
    for r in pop["replica"]:
        if r["scene"] in REPLICA_GT:
            gt.append({
                **r,
                "ply": files["replica"][r["scene"]],
                "gt_mesh": f"Replica/{REPLICA_GT[r['scene']]}_mesh.ply",
            })
    with open(os.path.join(paths.SPLITS, "scene_replica_gt.json"), "w") as f:
        json.dump(
            {
                "meta": {"gt_source": "https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip"},
                "scenes": gt,
            },
            f,
            indent=1,
        )

    for r in subset:
        print(f"  {r['source']:13s} {r['scene']:40s} area {r['area']:7.1f} m2  init pts {r['init_points']:8d}  frames {r['n_frames']:5d}  psnr {r['psnr']:.1f}")
    print("replica GT scenes:", [r["scene"] for r in gt])


if __name__ == "__main__":
    main()
