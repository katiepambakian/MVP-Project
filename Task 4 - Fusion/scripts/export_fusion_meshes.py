#!/usr/bin/env python
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import trimesh

from gsfusion import MESHES, RUNS, experiment as X, train as TR

METRICS = (("iou", "iou"), ("cd_l1", "cd_l1"), ("fscore", "fscore"), ("num_primitives", "nprim"))


def save_meshes(handler, data, folder, resolution):
    for b, d in enumerate(data):
        f = os.path.join(folder, d.rec["name"], d.rec["obj"] + ".ply")
        os.makedirs(os.path.dirname(f), exist_ok=True)

        mesh = handler.get_mesh(b, resolution, colors=True)
        mesh.export(f)

    handler.save_npz(os.path.join(folder, "pred.npz"))


def save_points(points, path, n=None):
    points = np.asarray(points, dtype=np.float32)

    if n is not None and len(points) > n:
        rng = np.random.default_rng(0)
        points = points[rng.choice(len(points), n, replace=False)]

    os.makedirs(os.path.dirname(path), exist_ok=True)
    trimesh.PointCloud(points).export(path)


def keep(table, out, method, handler, rows, data, resolution):
    folder = os.path.join(out, method)
    save_meshes(handler, data, folder, resolution)

    for r in rows:
        cat, obj = r["uid"].split("-")

        if r["uid"] not in table:
            table[r["uid"]] = {"category": r["name"], "object": obj, "synset": cat}

        for key, short in METRICS:
            table[r["uid"]][f"{method}_{short}"] = r[key]

    iou = np.mean([r["iou"] for r in rows])
    print(f"[{method}] IoU {iou:.4f}  -> {folder}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=("val", "test"))
    ap.add_argument("--runs", nargs="*", default=["full_s1=merged"], metavar="RUN=FOLDER[,FF_FOLDER]")
    ap.add_argument("--no-baseline", action="store_true", help="skip baseline / method_4_3_refinement / inputs")
    ap.add_argument("--resolution", type=int, default=48, help="mesh resolution of one primitive")
    ap.add_argument("--first", type=int, default=None, help="only the first objects (for a quick test)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    samples, data = X.get_split(args.split, device="cpu", need_data=True)
    if args.first:
        samples = samples[:args.first]
        data = data[:args.first]

    out = args.out
    if out is None:
        out = os.path.join(MESHES, args.split)

    table = {}
    old = os.path.join(out, "metrics.csv")

    if os.path.exists(old) and not args.first:
        with open(old) as f:
            for r in csv.DictReader(f):
                table[r["synset"] + "-" + r["object"]] = r

    if not args.no_baseline:
        cfg = TR.TrainConfig(name="pretrained", attrs="none", tokens="none", head=False)
        net = TR.build_model(cfg).eval()
        res = X.evaluate(net, cfg, samples, data, modes=("carve",))

        keep(table, out, "baseline", res["handlers"]["ff"], res["rows"]["ff"], data, args.resolution)
        keep(table, out, "method_4_3_refinement", res["handlers"]["carve"], res["rows"]["carve"], data, args.resolution)

        for d, pts in zip(data, res["pred"]["points"]):
            base = os.path.join(out, "inputs", d.rec["name"], d.rec["obj"])
            save_points(pts, base + "_centres.ply")
            save_points(d.ref["points"], base + "_reference.ply", 30000)

    for spec in args.runs:
        if "=" in spec:
            name, folders = spec.split("=", 1)
        else:
            name = spec
            folders = "fusion_" + name

        ff_folder = ""
        folder = folders
        if "," in folders:
            folder, ff_folder = folders.split(",", 1)

        net, cfg = TR.load(os.path.join(RUNS, name, "model.pt"))

        if cfg.tokens != "none":
            res = X.evaluate(net, cfg, samples, data, modes=("head+w",), tokens="both")
        else:
            res = X.evaluate(net, cfg, samples, data, modes=("head+w",), tta=(2, 1))

        keep(table, out, folder, res["handlers"]["head+w"], res["rows"]["head+w"], data, args.resolution)
        if ff_folder != "":
            keep(table, out, ff_folder, res["handlers"]["ff"], res["rows"]["ff"], data, args.resolution)

        del net
        torch.cuda.empty_cache()

    rows = list(table.values())

    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)

    with open(os.path.join(out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    print("wrote", os.path.join(out, "metrics.csv"), flush=True)


if __name__ == "__main__":
    main()
