import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import torch

from gsdecomp import metrics, objects, pipeline as P, variants
from . import data as D, pipeline as FP, train as TR

KEYS = ("iou", "cd_l1", "fscore", "num_primitives")
N_SURF = 16384


def occ_config():
    return variants.get(["gs_refine"])[0].occ


def split_name(split, limit=None):
    if limit is None:
        return split

    return f"{split}_n{limit}"


def _lean(rec):
    cached = D.is_cached(rec, False)
    return D.lean_object(rec, with_ref=not cached)


def build_split(split, limit=None, verbose=True):
    name = split_name(split, limit)
    f = os.path.join(D.PACK, name + ".pt")

    if os.path.exists(f):
        return f

    recs = D.load_recs(split, limit)
    is_train = split not in ("val", "test")

    if is_train:
        with ThreadPoolExecutor(16) as ex:
            data = list(ex.map(_lean, recs))
    else:
        data = P.load_objects(recs, verbose=verbose, workers=16)

    big = is_train and len(data) > 1500

    samples = []
    for a in range(0, len(data), 200):
        part = D.load_samples(data[a:a + 200], occ_config(), with_box=not is_train, device="cpu", verbose=False)
        D.attach_tokens(part, verbose=False)

        if big:
            for s in part:
                samples.append(D.compact(s, n_gt=24000, n_var=3, n_tok=2))
        else:
            samples += part

        if verbose:
            print(f"[fusion data] {len(samples)}/{len(data)} objects ready", flush=True)

    return D.pack(samples, name)


def surface_sample(points):
    rng = np.random.default_rng(0)
    sel = rng.choice(len(points), N_SURF, replace=len(points) < N_SURF)

    return points[sel].astype(np.float32)


def _surf(rec):
    f = D.cache_path(rec)

    if os.path.exists(f):
        with np.load(f) as z:
            if "surf" in z.files:
                return z["surf"]

    points = objects.reference(rec)["points"]
    return surface_sample(points)


def build_surf(split="train", limit=None, workers=16):
    f = os.path.join(D.PACK, split_name(split, limit) + "_surf.pt")

    if os.path.exists(f):
        return f

    recs = D.load_recs(split, limit)

    known = {}
    first = os.path.join(D.PACK, "train_surf.pt")

    if split != "train" and os.path.exists(first):
        train_recs = D.load_recs("train")
        train_surf = torch.load(first).numpy()

        for r, pts in zip(train_recs, train_surf):
            known[objects.uid(r)] = pts

    todo = []
    for r in recs:
        if objects.uid(r) not in known:
            todo.append(r)

    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        for r, pts in zip(todo, ex.map(_surf, todo, chunksize=8)):
            known[objects.uid(r)] = pts

    surf = []
    for r in recs:
        surf.append(known[objects.uid(r)])

    torch.save(torch.from_numpy(np.stack(surf)), f)
    return f


def get_split(split, limit=None, device="cuda", need_data=False, tokens=True, surf=False):
    build_split(split, limit)
    samples = D.unpack(split_name(split, limit), device, tokens)

    if surf:
        pts = torch.load(build_surf(split, limit)).to(device)
        for s, p in zip(samples, pts):
            s.extra["surf"] = p

    data = None
    if need_data:
        recs = D.load_recs(split, limit)
        data = P.load_objects(recs, verbose=False, workers=16)

    return samples, data


def make_probe(cfg, samples):
    gt_q = []
    gt = []
    for s in samples:
        gt_q.append(s.gt_q.cpu().numpy())
        gt.append(s.gt_occ.cpu().numpy())

    gt_q = np.stack(gt_q)
    gt = np.stack(gt)

    def probe(net):
        pred = TR.predict(net, samples, cfg, gt_points=True, box_points=False)
        handler = FP.to_handler(pred, samples)

        ious = []
        for a in range(0, len(samples), 16):
            b = min(a + 16, len(samples))
            idx = list(range(a, b))
            ious.append(metrics.volume_iou(handler, idx, gt_q[a:b], gt[a:b]))

        out = {"ff_iou": float(np.mean(ious))}

        if pred["p_gt"] is not None:
            p = pred["p_gt"].clip(1e-6, 1 - 1e-6)
            bce = -(gt * np.log(p) + (1 - gt) * np.log(1 - p))

            out["head_iou"] = float(FP.occupancy_iou(p, samples).mean())
            out["bce"] = float(bce.mean())

        return out

    return probe


def summarise(rows):
    out = {}
    for k in KEYS:
        out[k] = FP.mean(rows, k)

    return out


def evaluate(net, cfg, samples, data, modes=("carve", "head"), rcfg=None, thr=0.5, log=print, tta=(1, 1),
             tokens="on"):
    res = {}
    rows = {}
    handlers = {}

    pred = TR.predict(net, samples, cfg, gt_points=True, tta=tta, tokens=tokens)
    handler = FP.to_handler(pred, samples)

    handlers["ff"] = handler
    rows["ff"] = FP.evaluate(data, handler)

    res["ff"] = summarise(rows["ff"])
    res["forward_s"] = pred["forward_s"]
    res["carve_occ_iou"] = float(FP.carve_iou(samples).mean())

    head_iou = float("nan")
    if pred["p_gt"] is not None:
        head_iou = float(FP.occupancy_iou(pred["p_gt"], samples, thr).mean())
        res["head_occ_iou"] = head_iou

    log(f"[{cfg.name}] ff {res['ff']} | occupancy IoU: carve {res['carve_occ_iou']:.3f} head {head_iou:.3f}")

    for mode in modes:
        name, mode_thr, power = FP.parse_mode(mode)

        if name != "carve" and pred["p_box"] is None:
            continue

        if mode_thr is None:
            mode_thr = thr

        weights = None
        if power:
            weights = FP.confidence(pred, power=power)

        t0 = time.time()
        target = FP.targets(pred, samples, name, mode_thr)
        refined, _ = FP.refine(handler, pred, samples, target, rcfg, query_weights=weights)

        handlers[mode] = refined
        rows[mode] = FP.evaluate(data, refined)

        res[mode] = summarise(rows[mode])
        res[mode]["refine_s"] = (time.time() - t0) / len(samples)

        log(f"[{cfg.name}] refine -> {mode}: {res[mode]}")

    return {"summary": res, "rows": rows, "pred": pred, "handlers": handlers}
