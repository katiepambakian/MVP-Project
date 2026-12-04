import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsext import EVAL
from gsext.parts import SEEN

PART_ROWS = (
    ("SuperFlex on Gaussian centres", "pretrained", "ff"),
    ("Gaussian-aware refinement (Method 1)", "pretrained", "carve"),
    ("Combined, before refinement", "full_s1_tokboth", "ff"),
    ("Combined approach", "full_s1_tokboth", "head+w"),
)
PART_METRICS = (
    ("miou_majority", "mIoU", 1.0),
    ("miou_slot", "mIoU-c", 1.0),
    ("boundary_f1@0.03", "bF1", 1.0),
    ("num_primitives", "#prim", 1.0),
    ("part_cd_l1", "CD x100", 100.0),
    ("iou", "IoU", 1.0),
)
CLASS_METRICS = ("miou_majority", "miou_slot", "boundary_f1@0.03")

SCENE_ROWS = (
    ("SuperFlex on Gaussian centres", "baseline"),
    ("Gaussian-aware refinement (Method 1)", "refine"),
    ("Combined, before refinement", "combined_ff"),
    ("Combined approach", "combined"),
)
SCENE_METRICS = (
    ("cd_l1", "CD cm", 100.0),
    ("accuracy", "acc cm", 100.0),
    ("completeness", "comp cm", 100.0),
    ("fscore@0.05", "F@5cm", 1.0),
    ("band_iou", "bandIoU", 1.0),
    ("free_space_violation", "viol", 1.0),
    ("num_primitives", "#prim", 1.0),
)
GT_METRICS = (
    ("gt_cd_l1", "GT CD cm", 100.0),
    ("gt_accuracy", "GT acc cm", 100.0),
    ("gt_completeness", "GT comp cm", 100.0),
    ("gt_fscore@0.05", "GT F@5cm", 1.0),
)


def read(path):
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[r["uid"]] = r

    return rows


def read_json(path):
    with open(path) as f:
        return json.load(f)


def column(rows, uids, key):
    out = []

    for u in uids:
        v = rows[u][key]

        if v == "":
            out.append(np.nan)
        else:
            out.append(float(v))

    return np.array(out)


def scene_column(data, method, key):
    out = []
    for d in data:
        out.append(d[method][key])

    return np.array(out, dtype=float)


def test(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    a = a[ok]
    b = b[ok]
    d = a - b

    up = int((d > 0).sum())
    down = int((d < 0).sum())

    if up + down == 0:
        return 1.0, 0, 0

    p = wilcoxon(a, b).pvalue

    return p, up, down


def header(metrics, width):
    line = f"{'':40s}"
    for _, label, _ in metrics:
        line += f"{label:>{width}s}"

    return line


def part_group(cells, uids, cat, gname, mask):
    n_objects = int(mask.sum())
    n_classes = len(set(cat[mask]))

    print(f"\n== part consistency, {gname} classes: {n_objects} objects, {n_classes} classes")
    print(header(PART_METRICS, 10))

    for name, _, _ in PART_ROWS:
        line = f"{name:40s}"

        for k, _, s in PART_METRICS:
            values = column(cells[name], uids, k)
            v = np.nanmean(values[mask]) * s
            line += f"{v:10.3f}"

        print(line)

    combined = PART_ROWS[3][0]

    for ref in (PART_ROWS[0][0], PART_ROWS[1][0]):
        msg = []

        for k, label, _ in PART_METRICS:
            a = column(cells[combined], uids, k)[mask]
            b = column(cells[ref], uids, k)[mask]

            p, up, down = test(a, b)
            diff = np.nanmean(a - b)

            msg.append(f"{label} {diff:+.4f} ({up}/{down}, p={p:.2g})")

        print(f"  combined vs {ref}: " + "; ".join(msg))


def part_classes(cells, uids, cat):
    first_row = cells[PART_ROWS[0][0]]

    print("\n== per class (mIoU / mIoU-c / bF1)")

    for c in sorted(set(cat)):
        mask = cat == c

        first = int(np.flatnonzero(mask)[0])
        name = first_row[uids[first]]["name"]

        msg = []
        for row, _, _ in PART_ROWS:
            v = []
            for k in CLASS_METRICS:
                values = column(cells[row], uids, k)
                mean = np.nanmean(values[mask])
                v.append(f"{mean:.3f}")

            msg.append("/".join(v))

        group = "unseen"
        if c in SEEN:
            group = "seen"

        n = int(mask.sum())
        print(f"{name:12s} {group:7s} n={n:3d}  " + "  ".join(msg))


def parts(split):
    root = os.path.join(EVAL, split)

    cells = {}
    for name, run, stage in PART_ROWS:
        cells[name] = read(os.path.join(root, run, stage + ".csv"))

    first_row = cells[PART_ROWS[0][0]]
    uids = sorted(first_row)

    cat = []
    for u in uids:
        cat.append(first_row[u]["cat"])
    cat = np.array(cat)

    everything = np.ones(len(uids), dtype=bool)
    seen = np.isin(cat, SEEN)
    unseen = ~seen

    part_group(cells, uids, cat, "all", everything)
    part_group(cells, uids, cat, "seen", seen)
    part_group(cells, uids, cat, "unseen", unseen)

    part_classes(cells, uids, cat)

    files = sorted(glob.glob(os.path.join(root, "*", "timing.json")))
    files.append(os.path.join(root, "inputs_timing.json"))

    for f in files:
        print(os.path.relpath(f, root), read_json(f))


def scene_test(data, metrics, method, ref):
    msg = []

    for k, label, s in metrics:
        a = scene_column(data, method, k) * s
        b = scene_column(data, ref, k) * s

        p, up, down = test(a, b)
        diff = np.mean(a - b)

        msg.append(f"{label} {diff:+.3f} ({up}/{down}, p={p:.2g})")

    print(f"  {method} vs {ref}: " + "; ".join(msg))


def scenes(subset):
    files = sorted(glob.glob(os.path.join(EVAL, "scenes", subset, "*.json")))

    data = []
    for f in files:
        data.append(read_json(f))

    metrics = SCENE_METRICS
    if "gt_cd_l1" in data[0]["baseline"]:
        metrics = SCENE_METRICS + GT_METRICS

    sources = []
    segs = []
    for d in data:
        sources.append(d["baseline"]["source"])
        segs.append(d["baseline"]["num_segments"])

    count = {}
    for s in sorted(sources):
        if s not in count:
            count[s] = 0
        count[s] += 1

    mean_segs = np.mean(segs)

    print(f"\n== scenes, {subset}: {len(data)} scenes {count}, "
          f"segments per scene {mean_segs:.0f} ({min(segs)}-{max(segs)})")
    print(header(metrics, 11) + f"{'s/scene':>11s}{'GB':>7s}")

    for name, key in SCENE_ROWS:
        line = f"{name:40s}"

        for k, _, s in metrics:
            values = []
            for d in data:
                values.append(d[key][k])

            v = np.mean(values) * s
            line += f"{v:11.3f}"

        sec = np.mean(scene_column(data, key, "pipeline_s"))
        mem = np.max(scene_column(data, key, "mem_gb"))
        line += f"{sec:11.0f}{mem:7.1f}"

        print(line)

    scene_test(data, metrics, "combined", "baseline")
    scene_test(data, metrics, "combined", "refine")
    scene_test(data, metrics, "refine", "baseline")

    for d in data:
        b = d["baseline"]

        msg = []
        for _, key in SCENE_ROWS:
            r = d[key]
            cd = 100 * r["cd_l1"]
            msg.append(f"{key} CD {cd:.2f} F {r['fscore@0.05']:.3f} #p {r['num_primitives']}")

        msg = " | ".join(msg)
        print(f"  {b['scene']:48s} segs {b['num_segments']:4d}  {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="part_test")
    ap.add_argument("--subsets", nargs="*", default=["scene_subset", "scene_replica_gt"])
    args = ap.parse_args()

    parts(args.split)

    for s in args.subsets:
        scenes(s)


if __name__ == "__main__":
    main()
