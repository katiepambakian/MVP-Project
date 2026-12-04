import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from gsext import EVAL, parts as PT
from gsfusion import RUNS, carvefeat, data as D, experiment as X, gmae, pipeline as FP, train as TR
from gsdecomp import carving, experiment as GX, pipeline as P, sampling
from gsdecomp.refine import N_QUERY

SHOWN = ("miou_majority", "miou_slot", "boundary_f1@0.03", "part_cd_l1", "num_primitives")


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def peak_gb():
    return torch.cuda.max_memory_allocated() / 1e9


def write_rows(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    names = []
    for r in rows:
        for k in r:
            if k not in names:
                names.append(k)

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=names)
        w.writeheader()
        w.writerows(rows)


def score(data, handler):
    rows = P.evaluate(data, handler)
    GX.add_part_metrics(data, handler, rows)

    return rows


def save_stage(name, stage, handler, data, out_dir):
    rows = score(data, handler)

    write_rows(os.path.join(out_dir, name, stage + ".csv"), rows)
    handler.save_npz(os.path.join(out_dir, name, stage + ".npz"))

    msg = []
    for k in SHOWN:
        values = []
        for r in rows:
            values.append(r[k])

        mean = np.mean(values)
        msg.append(f"{k} {mean:.4f}")

    msg = " ".join(msg)
    print(f"[{name}] {stage}: {msg}", flush=True)


def run(name, net, cfg, samples, data, out_dir, mode, tokens):
    done = os.path.join(out_dir, name, "timing.json")

    if os.path.exists(done):
        print(f"[{name}] already evaluated", flush=True)
        return

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    pred = TR.predict(net, samples, cfg, gt_points=False, tokens=tokens)
    handler = FP.to_handler(pred, samples)

    torch.cuda.synchronize()

    info = {}
    info["forward_s"] = pred["forward_s"]
    info["mem_forward_gb"] = peak_gb()

    mode_name, thr, power = FP.parse_mode(mode)

    weights = None
    if power:
        weights = FP.confidence(pred, power=power)

    target = FP.targets(pred, samples, mode_name, 0.5)
    refined, st = FP.refine(handler, pred, samples, target, None, query_weights=weights)

    info["refine_s"] = st["sec_per_object"]
    info["mem_refine_gb"] = st["peak_mem_gb"]

    save_stage(name, "ff", handler, data, out_dir)
    save_stage(name, mode, refined, data, out_dir)

    with open(done, "w") as f:
        json.dump(info, f, indent=1)


def time_inputs(data, occ, n, out_dir):
    net = gmae.load("cuda")
    views = D._views(occ)

    fps_s = []
    label_s = []
    features_s = []
    tokens_s = []

    mem_label = 0.0
    mem_features = 0.0
    mem_tokens = 0.0

    for d in data[:n]:
        g = d.g
        lo, hi = g.bbox()
        box_q = carving.box_queries(lo, hi, N_QUERY, occ.padding, seed=0)

        t0 = tick()
        _, first = sampling.sample_centres(g, D.N_POINTS, "fps", 0.0, 0)
        t1 = tick()

        torch.cuda.reset_peak_memory_stats()
        carving.object_pseudo_occupancy(
            g,
            box_q,
            n_views=occ.n_views,
            elev_deg=tuple(occ.elev),
            up_axis="y",
            res=occ.res,
            min_free_views=occ.min_free_views,
            margin=occ.margin,
            tau=occ.tau,
            n_slices=occ.n_slices,
            method=occ.method,
            margin_px=occ.margin_px,
        )
        t2 = tick()
        mem_label = max(mem_label, peak_gb())

        torch.cuda.reset_peak_memory_stats()
        carvefeat.visibility_features(g, box_q, **views)
        t3 = tick()
        mem_features = max(mem_features, peak_gb())

        idx = torch.as_tensor(first[None], dtype=torch.long, device="cuda")

        means = torch.as_tensor(g.means, device="cuda")
        scales = torch.as_tensor(g.scales, device="cuda")
        quats = torch.as_tensor(g.quats, device="cuda")
        rotmats = D.quat_to_rotmat(quats)
        opacity = torch.as_tensor(g.opacity.reshape(-1), device="cuda")
        rgb = torch.as_tensor(g.rgb, device="cuda")

        R = np.asarray(d.rec["T_gs2can"]["R"])
        R = torch.as_tensor(R, dtype=torch.float32, device="cuda")

        torch.cuda.reset_peak_memory_stats()
        t4 = tick()
        x = gmae.pack_input(means[idx], scales[idx], rotmats[idx], opacity[idx], rgb[idx], R)
        net(x)
        t5 = tick()
        mem_tokens = max(mem_tokens, peak_gb())

        fps_s.append(t1 - t0)
        label_s.append(t2 - t1)
        features_s.append(t3 - t2)
        tokens_s.append(t5 - t4)

    out = {}
    out["n"] = min(n, len(data))

    out["fps_s"] = float(np.mean(fps_s[1:]))
    out["label_s"] = float(np.mean(label_s[1:]))
    out["features_s"] = float(np.mean(features_s[1:]))
    out["tokens_s"] = float(np.mean(tokens_s[1:]))

    out["mem_label_gb"] = mem_label
    out["mem_features_gb"] = mem_features
    out["mem_tokens_gb"] = mem_tokens

    with open(os.path.join(out_dir, "inputs_timing.json"), "w") as f:
        json.dump(out, f, indent=1)

    print(f"[inputs] {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="part_test")
    ap.add_argument("--limit-per-category", type=int, default=None)
    ap.add_argument("--run", default="full_s1")
    ap.add_argument("--mode", default="head+w")
    ap.add_argument("--tokens", default="both", choices=("on", "off", "both"))
    ap.add_argument("--timing", type=int, default=33, help="objects used to time the input stages (0 to skip)")
    args = ap.parse_args()

    occ = X.occ_config()
    recs = PT.load_recs(args.split, args.limit_per_category)
    data = P.load_objects(recs, verbose=True, workers=16)
    print(f"{len(data)} objects", flush=True)

    out_dir = os.path.join(EVAL, X.split_name(args.split, args.limit_per_category))
    os.makedirs(out_dir, exist_ok=True)

    timing_file = os.path.join(out_dir, "inputs_timing.json")
    if args.timing > 0 and not os.path.exists(timing_file):
        time_inputs(data, occ, args.timing, out_dir)

    samples = PT.load_samples(data, occ, device="cpu")
    D.attach_tokens(samples, verbose=True)

    cfg = TR.TrainConfig(name="pretrained", attrs="none", tokens="none", head=False)
    net = TR.build_model(cfg).eval()
    run("pretrained", net, cfg, samples, data, out_dir, "carve", "on")

    del net
    torch.cuda.empty_cache()

    net, cfg = TR.load(os.path.join(RUNS, args.run, "model.pt"))

    name = args.run
    if args.tokens != "on":
        name = f"{name}_tok{args.tokens}"

    run(name, net, cfg, samples, data, out_dir, args.mode, args.tokens)


if __name__ == "__main__":
    main()
