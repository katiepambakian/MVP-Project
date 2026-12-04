import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from gsext import EVAL, scenes as SC
from gsfusion import RUNS, experiment as X, gmae, pipeline as FP, train as TR
from gsdecomp import data_scene as ds, paths, scene as S, scene_eval as SE
from gsdecomp.refine import RefineConfig


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def peak_gb():
    return torch.cuda.max_memory_allocated() / 1e9


def gt_mesh(rec):
    name = os.path.basename(rec["gt_mesh"])
    name = name.replace("_mesh.ply", ".ply")

    return os.path.join(paths.SCENESPLAT, "replica_gt", "cull_replica_mesh", name)


def result(handler, forward_s, refine_s, mem_gb):
    r = {}
    r["handler"] = handler
    r["forward_s"] = forward_s
    r["refine_s"] = refine_s
    r["mem_gb"] = mem_gb

    return r


def decompose(base, base_cfg, full, full_cfg, samples, rcfg, tokens):
    n = len(samples)
    out = {}

    torch.cuda.reset_peak_memory_stats()
    pred = TR.predict(base, samples, base_cfg, gt_points=False)
    handler = FP.to_handler(pred, samples)

    forward_s = pred["forward_s"] * n
    out["baseline"] = result(handler, forward_s, 0.0, peak_gb())

    target = FP.targets(pred, samples, "carve")
    refined, st = FP.refine(handler, pred, samples, target, rcfg)

    refine_s = st["sec_per_object"] * n
    out["refine"] = result(refined, forward_s, refine_s, st["peak_mem_gb"])

    torch.cuda.reset_peak_memory_stats()
    pred = TR.predict(full, samples, full_cfg, gt_points=False, tokens=tokens)
    handler = FP.to_handler(pred, samples)

    forward_s = pred["forward_s"] * n
    out["combined_ff"] = result(handler, forward_s, 0.0, peak_gb())

    weights = FP.confidence(pred, power=1.0)
    target = FP.targets(pred, samples, "head", 0.5)
    refined, st = FP.refine(handler, pred, samples, target, rcfg, query_weights=weights)

    refine_s = st["sec_per_object"] * n
    out["combined"] = result(refined, forward_s, refine_s, st["peak_mem_gb"])

    return out


def pick_scenes(recs, names):
    by_name = {}
    for r in recs:
        by_name[r["scene"]] = r

    picked = []
    for name in names:
        picked.append(by_name[name])

    return picked


def save_segments(path, segs):
    kind = []
    lo = []
    hi = []

    for s in segs:
        kind.append(s.kind)
        lo.append(s.lo)
        hi.append(s.hi)

    kind = np.array(kind)
    lo = np.array(lo)
    hi = np.array(hi)

    np.savez_compressed(path, kind=kind, lo=lo, hi=hi)


def show(name, m, seconds, mem_gb, has_gt):
    cd = 100 * m["cd_l1"]
    acc = 100 * m["accuracy"]
    comp = 100 * m["completeness"]

    msg = f"   {name:12s} CD {cd:.2f}cm (acc {acc:.2f} comp {comp:.2f}) "
    msg += f"F@5 {m['fscore@0.05']:.3f} "
    msg += f"bandIoU {m['band_iou']:.3f} "
    msg += f"viol {m['free_space_violation']:.3f} "
    msg += f"#prim {m['num_primitives']}"

    if has_gt:
        gt_cd = 100 * m["gt_cd_l1"]
        msg += f" | GT CD {gt_cd:.2f} F@5 {m['gt_fscore@0.05']:.3f}"

    msg += f" | {seconds:.0f}s {mem_gb:.1f}GB"

    print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="scene_replica_gt")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--run", default="full_s1")
    ap.add_argument("--tokens", default="both", choices=("on", "off", "both"))
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--refine-batch", type=int, default=32)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    recs = ds.load_subset(args.subset)
    if args.scenes:
        recs = pick_scenes(recs, args.scenes)

    shard, n_shards = args.shard.split("/")
    shard = int(shard)
    n_shards = int(n_shards)
    recs = recs[shard::n_shards]

    occ = X.occ_config()
    rcfg = RefineConfig(iters=args.iters, batch_size=args.refine_batch)
    mae = gmae.load("cuda")

    base_cfg = TR.TrainConfig(name="pretrained", attrs="none", tokens="none", head=False)
    base = TR.build_model(base_cfg).eval()
    full, full_cfg = TR.load(os.path.join(RUNS, args.run, "model.pt"))

    out_dir = os.path.join(EVAL, "scenes", args.subset + args.tag)
    os.makedirs(out_dir, exist_ok=True)

    for rec in recs:
        uid = ds.uid(rec)
        f_out = os.path.join(out_dir, uid + ".json")

        if os.path.exists(f_out):
            continue

        t0 = tick()
        g = ds.load(rec)

        views, vinfo = S.virtual_views(g)
        segs, info = S.partition(g, S.PartitionConfig(), views)
        del views

        cameras = ds.camera_positions(rec)
        ref = SE.build_reference(g, cameras)

        gt_pts = None
        if "gt_mesh" in rec:
            gt_pts = SE.mesh_reference(gt_mesh(rec))

        has_gt = gt_pts is not None

        setup_s = tick() - t0

        n_planes = info["n_plane_segments"]
        n_ref = len(ref["points"])

        msg = f"== {uid}: {len(g)} Gaussians, {len(segs)} segments ({n_planes} planes), "
        msg += f"reference {n_ref} points, setup {setup_s:.0f}s"
        print(msg, flush=True)

        samples, frames, sec = SC.segment_samples(g, segs, occ, uid)

        t0 = tick()
        SC.attach_tokens(samples, mae)
        tokens_s = tick() - t0

        res = decompose(base, base_cfg, full, full_cfg, samples, rcfg, args.tokens)
        views_s = vinfo["cameras_s"] + vinfo["render_s"]

        rows = {}

        for name in res:
            r = res[name]

            world = SC.to_world(r["handler"], frames)
            m = SE.evaluate_scene(world, segs, info, ref, gt_pts)

            seconds = info["seconds"] + views_s + sec["points_s"] + r["forward_s"] + r["refine_s"]
            if name != "baseline":
                seconds += sec["features_s"]
            if name.startswith("combined"):
                seconds += tokens_s

            m["scene"] = uid
            m["source"] = rec["source"]
            m["method"] = name
            m["n_gaussians"] = len(g)

            m["partition_s"] = info["seconds"]
            m["views_s"] = views_s
            m["points_s"] = sec["points_s"]
            m["features_s"] = sec["features_s"]
            m["tokens_s"] = tokens_s
            m["forward_s"] = r["forward_s"]
            m["refine_s"] = r["refine_s"]
            m["pipeline_s"] = seconds
            m["mem_gb"] = r["mem_gb"]

            m["n_planes"] = info["n_planes"]
            m["n_plane_segments"] = info["n_plane_segments"]
            m["coverage"] = info["coverage"]

            rows[name] = m

            world.save_npz(os.path.join(out_dir, uid + "_" + name + ".npz"))
            show(name, m, seconds, r["mem_gb"], has_gt)

        save_segments(os.path.join(out_dir, uid + "_segments.npz"), segs)

        with open(f_out, "w") as f:
            json.dump(rows, f, indent=1)

        del g, ref, samples, res
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
