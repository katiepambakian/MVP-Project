#!/usr/bin/env python
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsdecomp import (
    align,
    data_occnet as oc,
    data_part as dp,
    data_shapesplat as ss,
    paths,
    sampling,
)
from gsdecomp.objects import R_GS2CAN

PART_SEEN = ["02691156", "02958343", "03001627", "03636649", "04379243"]

MAX_MAD = 0.008
MAX_PART_DIST = 0.02


def shuffled(items, seed):
    items = sorted(items)
    np.random.default_rng(seed).shuffle(items)
    return items


def opaque_centres(g):
    for th in (0.5, 0.2, 0.0):
        m = g.opacity > th
        if m.sum() >= 2000:
            return g.means[m]

    return g.means


def process(job):
    cat, obj, want_occ, want_part = job
    cache = os.path.join(
        paths.OUTPUTS, "cache", "align",
        f"{cat}-{obj}-{int(want_occ)}{int(want_part)}.json",
    )
    if os.path.exists(cache):
        with open(cache) as f:
            return json.load(f)

    rec = _process(job)
    if not rec["reason"].startswith(("FileNotFoundError", "OSError", "IOError")):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, "w") as f:
            json.dump(rec, f)

    return rec


def _process(job):
    cat, obj, want_occ, want_part = job
    rec = {
        "cat": cat,
        "obj": obj,
        "name": oc.CATEGORIES.get(cat, dp.CATEGORIES.get(cat, cat)).lower(),
        "has_occnet": bool(want_occ),
        "has_part": bool(want_part),
        "ok": True,
        "reason": "",
    }

    try:
        g = ss.load(cat, obj)
        rec["n_gauss"] = len(g)
        fp, _, _ = sampling.draw_footprint_samples(g, 60000, alpha_th=0.3, seed=0)

        if want_occ:
            gt = oc.load_gt(cat, obj)
            T = align.register_with_offset(
                opaque_centres(g), gt["points"], gt["normals"],
                s_prior=1.0 / gt["scale"], prefer=R_GS2CAN,
            )
            rec["T_gs2can"] = align.to_json({k: T[k] for k in ("R", "s", "t")})
            rec.update(
                delta=T["delta"],
                align_mad=T["resid_mad"],
                scale_ratio=T["s"] * gt["scale"],
            )

            if T["resid_mad"] > MAX_MAD:
                rec.update(ok=False, reason=f"reference residual {T['resid_mad']:.4f}")
            if T["delta"] < 0 or T["delta"] > 0.03:
                rec.update(ok=False, reason=f"implausible dilation {T['delta']:.4f}")

        if want_part:
            part = dp.load(cat, obj)
            if want_occ:
                dst = align.apply(rec["T_gs2can"], fp)
                Tp = align.register(part["points"], dst, prefer=np.eye(3))
                rec["T_part2can"] = align.to_json({k: Tp[k] for k in ("R", "s", "t")})
            else:
                Tg = align.register(fp, part["points"], prefer=R_GS2CAN)
                lo, hi = part["points"].min(0), part["points"].max(0)
                m = float((hi - lo).max())
                Tn = {
                    "R": np.eye(3, dtype=np.float32),
                    "s": 1.0 / m,
                    "t": (-(lo + hi) / 2 / m).astype(np.float32),
                }

                rec["T_gs2can"] = align.to_json(align.compose(Tn, Tg))
                rec["T_part2can"] = align.to_json(Tn)
                dst = align.apply(rec["T_gs2can"], fp)
            from scipy.spatial import cKDTree

            d = cKDTree(dst).query(align.apply(rec["T_part2can"], part["points"]))[0]
            rec["part_dist"] = float(np.median(d))
            rec["n_part_points"] = int(len(part["points"]))
            rec["n_parts"] = int(len(np.unique(part["labels"])))

            if rec["part_dist"] > MAX_PART_DIST:
                rec.update(ok=False, reason=f"part annotation residual {rec['part_dist']:.4f}")
    except Exception as e:
        rec.update(ok=False, reason=f"{type(e).__name__}: {e}")

    return rec


def run(jobs, workers):
    pairs = [(c, o) for c, o, _, _ in jobs]
    print(f"  downloading {len(pairs)} ShapeSplat objects ...", flush=True)
    ss.fetch_objects(pairs, workers=8, verbose=False)

    occ_pairs = [(c, o) for c, o, w, _ in jobs if w]
    if occ_pairs:
        print(f"  downloading reference geometry for {len(occ_pairs)} objects ...", flush=True)
        oc.fetch_objects(occ_pairs, workers=16, verbose=False)

    print(f"  registering ...", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(process, jobs, chunksize=2))


def pick(cands, need, want_occ, want_part, workers, margin=1.3):
    good, rejected, pos = [], [], 0
    while len(good) < need and pos < len(cands):
        take = cands[pos:pos + max(int((need - len(good)) * margin) + 1, 4)]
        pos += len(take)
        for r in run([(c, o, want_occ, want_part) for c, o in take], workers):
            (good if r["ok"] else rejected).append(r)

    return good[:need], rejected


def save(name, recs, meta):
    paths.ensure(paths.SPLITS)
    for r in recs:
        r.pop("ok", None), r.pop("reason", None)
    with open(os.path.join(paths.SPLITS, f"{name}.json"), "w") as f:
        json.dump({"meta": meta, "objects": recs}, f, indent=1)

    by = {}
    for r in recs:
        by[r["name"]] = by.get(r["name"], 0) + 1
    print(f"[{name}] {len(recs)} objects: {by}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-val", type=int, default=4)
    ap.add_argument("--n-test", type=int, default=25)
    ap.add_argument("--n-part-seen", type=int, default=40)
    ap.add_argument("--n-part-unseen", type=int, default=20)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    occ_cats = [c for c in oc.CATEGORIES if c != "04256520"]
    part_all = {c: set(dp.list_objects(c)) for c in dp.CATEGORIES}
    part_test = {c: set() for c in dp.CATEGORIES}
    for c, o in dp.split_pairs("test"):
        part_test[c].add(o)

    core_val, core_test, part_objs, rejected = [], [], [], []
    for cat in occ_cats:
        name = oc.CATEGORIES[cat]
        idx = ss.category_index(cat)
        seen_part = cat in PART_SEEN
        ok = lambda o: o in idx and (not seen_part or o in part_all[cat])
        print(f"== {name}")

        val = shuffled([o for o in oc.read_split(cat, "val") if ok(o)], args.seed)
        test = shuffled([o for o in oc.read_split(cat, "test") if ok(o)], args.seed)

        g, r = pick([(cat, o) for o in val], args.n_val, True, seen_part, args.workers)
        core_val += g
        rejected += r

        need = args.n_part_seen if seen_part else args.n_test
        g, r = pick([(cat, o) for o in test], need, True, seen_part, args.workers)
        rejected += r
        core_test += g[:args.n_test]
        if seen_part:
            part_objs += g

    for cat, name in dp.CATEGORIES.items():
        if cat in PART_SEEN:
            continue

        print(f"== {name} (not seen by SuperFlex)")
        idx = ss.category_index(cat)
        first = shuffled([o for o in part_test[cat] if o in idx], args.seed)
        rest = shuffled([o for o in part_all[cat] - part_test[cat] if o in idx], args.seed)

        g, r = pick(
            [(cat, o) for o in first + rest],
            args.n_part_unseen, False, True, args.workers,
        )
        part_objs += g
        rejected += r

    meta = {
        "seed": args.seed,
        "max_align_mad": MAX_MAD,
        "max_part_dist": MAX_PART_DIST,
        "source": {
            "gaussians": ss.REPO,
            "reference": "Occupancy Networks dataset_small_v1.1",
            "parts": "shapenetcore_partanno_segmentation_benchmark_v0_normal",
        },
    }
    with open(os.path.join(paths.ensure(paths.SPLITS), "rejected.json"), "w") as f:
        json.dump(
            [{k: r[k] for k in ("cat", "obj", "name", "reason")} for r in rejected],
            f,
            indent=1,
        )

    print(f"rejected by quality control: {len(rejected)}")
    for r in rejected[:20]:
        print("   ", r["name"], r["obj"][:10], r["reason"])

    save("core_val", core_val, meta)
    save("core_test", core_test, meta)
    save("part_test", part_objs, meta)


if __name__ == "__main__":
    main()
