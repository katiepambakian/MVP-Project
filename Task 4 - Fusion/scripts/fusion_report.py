#!/usr/bin/env python
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsfusion import EVAL

METRICS = (("iou", "IoU", 1.0, 3), ("cd_l1", "CD-L1 x100", 100.0, 3), ("fscore", "F-score", 1.0, 3),
           ("num_primitives", "#prim", 1.0, 2))
STAGES = {"ff": "feed-forward", "carve": "refine -> carved occupancy", "head": "refine -> learned occupancy",
          "head+w": "refine -> learned, weighted"}
TESTED = (("iou", "IoU", 1.0, True), ("cd_l1", "CD-L1 x100", 100.0, False), ("fscore", "F-score", 1.0, True))


def read(path):
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[r["uid"]] = r

    return rows


def split_run_name(run):
    parts = run.split("_")

    for i in range(1, len(parts)):
        p = parts[i]
        if p.startswith("s") and p[1:].isdigit():
            config = "_".join(parts[:i] + parts[i + 1:])
            seed = int(p[1:])
            return config, seed

    return run, 0


def load(split):
    cells = {}

    for f in sorted(glob.glob(os.path.join(EVAL, split, "*", "*.csv"))):
        run = os.path.basename(os.path.dirname(f))
        stage = os.path.basename(f)[:-4]

        config, seed = split_run_name(run)

        if (config, stage) not in cells:
            cells[(config, stage)] = {}
        cells[(config, stage)][seed] = read(f)

    return cells


def per_object(cell, key, uids):
    out = []

    for seed in sorted(cell):
        rows = cell[seed]

        values = []
        for u in uids:
            if key in rows[u] and rows[u][key] != "":
                values.append(float(rows[u][key]))
            else:
                values.append(np.nan)

        out.append(values)

    return np.array(out)


def paired(a, b, n_boot=10000, seed=0):
    d = a - b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    boot = d[idx].mean(1)

    p = 1.0
    if np.any(d != 0):
        p = float(wilcoxon(d).pvalue)

    return {
        "diff": float(d.mean()),
        "lo": float(np.percentile(boot, 2.5)),
        "hi": float(np.percentile(boot, 97.5)),
        "p": p,
        "wins": float((d > 0).mean()),
    }


def table_order(key):
    config, stage = key

    rank = len(STAGES)
    if stage in STAGES:
        rank = list(STAGES).index(stage)

    return rank, stage, config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--compare", nargs="*", default=[],
                    help="pairs 'configA:stageA>configB:stageB' to test (A minus B)")
    ap.add_argument("--categories", nargs="*", default=[],
                    help="cells 'config:stage' to break down by category (IoU, seed-averaged)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    cells = load(args.split)
    if len(cells) == 0:
        sys.exit(f"no results under {os.path.join(EVAL, args.split)}")

    uids = None
    for cell in cells.values():
        for rows in cell.values():
            if uids is None:
                uids = set(rows)
            else:
                uids = uids & set(rows)
    uids = sorted(uids)

    print(f"split {args.split}: {len(uids)} objects\n")

    out = {"n_objects": len(uids), "table": [], "tests": []}
    print(f"{'config':22s} {'stage':30s} seeds " + " ".join(f"{name:>16s}" for _, name, _, _ in METRICS))

    for key in sorted(cells, key=table_order):
        config, stage = key
        cell = cells[key]

        row = {"config": config, "stage": stage, "seeds": len(cell)}
        txt = []

        for metric, _, mul, nd in METRICS:
            v = np.nanmean(per_object(cell, metric, uids), axis=1) * mul

            sd = 0.0
            if len(v) > 1:
                sd = float(v.std(ddof=1))

            row[metric] = float(v.mean())
            row[metric + "_sd"] = sd

            if len(v) > 1:
                txt.append(f"{v.mean():.{nd}f} ±{sd:.{nd}f}")
            else:
                txt.append(f"{v.mean():.{nd}f}       ")

        out["table"].append(row)

        label = stage
        if stage in STAGES:
            label = STAGES[stage]

        print(f"{config:22s} {label:30s} {len(cell):5d} " + " ".join(f"{t:>16s}" for t in txt))

    if args.compare:
        print("\npaired differences over objects (seed-averaged per object): mean [95% bootstrap CI], "
              "Wilcoxon p, share of objects that improve; then the difference seed by seed")

    for spec in args.compare:
        a, b = spec.split(">")
        ka = tuple(a.split(":"))
        kb = tuple(b.split(":"))

        if ka not in cells or kb not in cells:
            print(f"  {spec}: missing")
            continue

        print(f"  {a}  -  {b}")

        for metric, name, mul, higher in TESTED:
            xa = per_object(cells[ka], metric, uids) * mul
            xb = per_object(cells[kb], metric, uids) * mul

            mean_a = np.nanmean(xa, axis=0)
            mean_b = np.nanmean(xb, axis=0)
            t = paired(mean_a, mean_b)

            wins = t["wins"]
            if not higher:
                wins = float((mean_a < mean_b).mean())
            t["wins"] = wins

            by_seed = []
            for seed in sorted(set(cells[ka]) & set(cells[kb])):
                seed_a = np.nanmean(per_object({seed: cells[ka][seed]}, metric, uids)) * mul
                seed_b = np.nanmean(per_object({seed: cells[kb][seed]}, metric, uids)) * mul
                by_seed.append(float(seed_a - seed_b))

            test = {"a": a, "b": b, "metric": metric}
            test.update(t)
            test["by_seed"] = by_seed
            out["tests"].append(test)

            print(f"      {name:11s} {t['diff']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}]  p={t['p']:.2g}  "
                  f"better on {100 * wins:.0f}%   per seed: " + " ".join(f"{d:+.4f}" for d in by_seed))

    if args.categories:
        keys = []
        for c in args.categories:
            k = tuple(c.split(":"))
            if k in cells:
                keys.append(k)

        first_seed = sorted(cells[keys[0]])[0]
        first = cells[keys[0]][first_seed]

        cat = []
        for u in uids:
            if first[u].get("name"):
                cat.append(first[u]["name"])
            else:
                cat.append(first[u]["cat"])
        cat = np.array(cat)

        print("\nIoU by category\n" + f"{'category':14s} {'n':>4s} " + " ".join(f"{':'.join(k):>24s}" for k in keys))

        vals = []
        for k in keys:
            vals.append(np.nanmean(per_object(cells[k], "iou", uids), axis=0))

        out["categories"] = {}
        for c in sorted(set(cat)) + ["all"]:
            if c == "all":
                m = np.ones(len(uids), bool)
            else:
                m = cat == c

            out["categories"][c] = [float(v[m].mean()) for v in vals]
            print(f"{c:14s} {int(m.sum()):4d} " + " ".join(f"{v[m].mean():24.3f}" for v in vals))

    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
