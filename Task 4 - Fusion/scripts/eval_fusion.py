#!/usr/bin/env python
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from gsfusion import EVAL, RUNS, experiment as X, train as TR
from gsdecomp.refine import RefineConfig


def write_rows(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    names = set()
    for r in rows:
        for k in r:
            names.add(k)

    first = []
    rest = []
    for k in sorted(names):
        if k in ("uid", "cat", "name"):
            first.append(k)
        else:
            rest.append(k)

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=first + rest)
        w.writeheader()
        w.writerows(rows)


def run(name, net, cfg, samples, data, out_dir, modes, thr, rcfg=None, tta=(1, 1), tokens="on"):
    if tuple(tta) != (1, 1):
        name = f"{name}_tta{tta[0]}x{tta[1]}"
    if tokens != "on":
        name = f"{name}_tok{tokens}"

    done = os.path.join(out_dir, name, "summary.json")

    summary = {}
    if os.path.exists(done):
        with open(done) as f:
            summary = json.load(f)

    todo = []
    for m in modes:
        if m not in summary:
            todo.append(m)

    if len(summary) > 0 and len(todo) == 0:
        print(f"[{name}] already evaluated", flush=True)
        return

    res = X.evaluate(net, cfg, samples, data, modes=todo, thr=thr, rcfg=rcfg, tta=tuple(tta), tokens=tokens)

    for stage, rows in res["rows"].items():
        write_rows(os.path.join(out_dir, name, f"{stage}.csv"), rows)

    summary.update(res["summary"])
    with open(done, "w") as f:
        json.dump(summary, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=("val", "test"))
    ap.add_argument("--limit-per-category", type=int, default=None)
    ap.add_argument("--baseline", action="store_true", help="pretrained SuperFlex + carving + refinement (4.3)")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--modes", nargs="*", default=["carve", "head"],
                    help="refinement targets: carve, head, head@0.4 (threshold), head+w (confidence-weighted)")
    ap.add_argument("--tta", type=int, nargs=2, default=[1, 1], metavar=("VARIANTS", "TURNS"),
                    help="average the head over FPS subsets of the splat and turns about the up axis")
    ap.add_argument("--tokens", default="on", choices=("on", "off", "both"),
                    help="Gaussian-MAE pathway at prediction time (models trained with token dropout)")
    ap.add_argument("--data-device", default="cuda", help="cpu keeps the split off the GPU (saves ~3 GB on test)")
    ap.add_argument("--refine-batch", type=int, default=None,
                    help="objects refined together (memory only; 32 as in the 4.3 runs by default)")
    args = ap.parse_args()

    rcfg = None
    if args.refine_batch:
        rcfg = RefineConfig(batch_size=args.refine_batch)

    samples, data = X.get_split(args.split, args.limit_per_category, device=args.data_device, need_data=True)
    out_dir = os.path.join(EVAL, X.split_name(args.split, args.limit_per_category))
    print(f"{len(samples)} objects", flush=True)

    if args.baseline:
        cfg = TR.TrainConfig(name="pretrained", attrs="none", tokens="none", head=False)
        net = TR.build_model(cfg).eval()
        run("pretrained", net, cfg, samples, data, out_dir, ("carve",), args.thr, rcfg)

    for name in args.runs:
        net, cfg = TR.load(os.path.join(RUNS, name, "model.pt"))
        run(name, net, cfg, samples, data, out_dir, tuple(args.modes), args.thr, rcfg, args.tta, args.tokens)

        del net
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
