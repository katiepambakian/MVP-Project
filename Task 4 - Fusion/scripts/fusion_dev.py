#!/usr/bin/env python
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from scipy.stats import wilcoxon

from gsfusion import EVAL, RUNS, experiment as X, pipeline as FP, train as TR
from gsdecomp import metrics

KEYS = ("ff_iou", "carve_iou", "head_iou", "head_wiou", "bce")


def measure(net, cfg, samples, tta=(1, 1), tokens="on"):
    pred = TR.predict(net, samples, cfg, gt_points=True, box_points=False, tta=tuple(tta), tokens=tokens)
    handler = FP.to_handler(pred, samples)

    rows = []
    for i, s in enumerate(samples):
        gt = s.gt_occ.cpu().numpy()
        gt_q = s.gt_q.cpu().numpy()

        ff_iou = metrics.volume_iou(handler, [i], gt_q[None], gt[None])[0]
        carve_iou = FP.carve_iou([s])[0]

        row = {"uid": s.uid, "cat": s.cat, "ff_iou": float(ff_iou), "carve_iou": float(carve_iou)}

        if pred["p_gt"] is not None:
            p = np.clip(pred["p_gt"][i], 1e-6, 1 - 1e-6)
            bce = -(gt * np.log(p) + (1 - gt) * np.log(1 - p))

            row["head_iou"] = float(FP.occupancy_iou(p[None], [s])[0])
            row["bce"] = float(bce.mean())

            w = np.abs(2 * p - 1)
            occ = p > 0.5
            inter = (w * (occ & gt)).sum()
            union = (w * (occ | gt)).sum()
            row["head_wiou"] = float(inter / union)

        rows.append(row)

    return rows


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
        "lo": float(np.quantile(boot, 0.025)),
        "hi": float(np.quantile(boot, 0.975)),
        "p": p,
        "wins": float((d > 0).mean()),
    }


def series(table, name, key):
    names = []
    for n in table:
        if n == name or n.rsplit("_s", 1)[0] == name:
            names.append(n)

    uids = sorted(table[names[0]])

    values = []
    for n in names:
        values.append([table[n][u][key] for u in uids])

    return np.mean(values, axis=0), len(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="fusion_dev")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tta", type=int, nargs=2, default=[1, 1])
    ap.add_argument("--tokens", default="on", choices=("on", "off", "both"),
                    help="Gaussian-MAE pathway at prediction time (models trained with token dropout)")
    ap.add_argument("--compare", nargs="*", default=[], help="pairs 'A>B' of run names (or of 'config' "
                    "prefixes: runs called <config>_s<seed> are averaged over seeds first)")
    args = ap.parse_args()

    out_dir = os.path.join(EVAL, args.split)
    table = {}
    samples = None

    for name in args.runs:
        tag = name
        if tuple(args.tta) != (1, 1):
            tag += f"_tta{args.tta[0]}x{args.tta[1]}"
        if args.tokens != "on":
            tag += f"_tok{args.tokens}"

        f = os.path.join(out_dir, tag, "head.csv")

        if not os.path.exists(f):
            if samples is None:
                samples, _ = X.get_split(args.split, device="cpu")

            net, cfg = TR.load(os.path.join(RUNS, name, "model.pt"))
            rows = measure(net, cfg, samples, args.tta, args.tokens)

            os.makedirs(os.path.dirname(f), exist_ok=True)
            with open(f, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

            del net
            torch.cuda.empty_cache()

        table[tag] = {}
        with open(f) as fh:
            for r in csv.DictReader(fh):
                values = {}
                for k, v in r.items():
                    if k not in ("uid", "cat"):
                        values[k] = float(v)
                table[tag][r["uid"]] = values

    print(f"{'run':24s} " + " ".join(f"{k:>10s}" for k in KEYS))

    for name, rows in table.items():
        vals = []
        for k in KEYS:
            col = [r[k] for r in rows.values() if k in r]
            if len(col) > 0:
                vals.append(np.mean(col))
            else:
                vals.append(np.nan)

        print(f"{name:24s} " + " ".join(f"{v:10.4f}" for v in vals))

    for pair in args.compare:
        a, b = pair.split(">")

        for key in ("head_iou", "head_wiou", "bce"):
            xa, na = series(table, a, key)
            xb, nb = series(table, b, key)
            r = paired(xa, xb)

            wins = r["wins"]
            if key == "bce":
                wins = 1 - wins

            print(f"{a} ({na}) - {b} ({nb}) {key:9s}: {r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] "
                  f"p={r['p']:.2g} better on {100 * wins:.0f}%")


if __name__ == "__main__":
    main()
