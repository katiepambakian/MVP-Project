import json
import os

import numpy as np

from gsdecomp import carving, objects, sampling
from gsdecomp.refine import N_QUERY
from gsfusion import carvefeat, data as D
from . import CACHE as CACHE_ROOT

CACHE = os.path.join(CACHE_ROOT, "parts_m9")
N_FAKE = 16

SEEN = ("02691156", "02958343", "03001627", "03636649", "04379243")


def load_recs(split="part_test", limit_per_category=None):
    with open(objects.subset_path(split)) as f:
        recs = json.load(f)["objects"]

    if limit_per_category is None:
        return recs

    seen = {}
    kept = []

    for r in recs:
        if r["cat"] not in seen:
            seen[r["cat"]] = 0
        seen[r["cat"]] += 1

        if seen[r["cat"]] <= limit_per_category:
            kept.append(r)

    return kept


def pick(g, seed=0):
    _, first = sampling.sample_centres(g, D.N_POINTS, "fps", 0.0, seed)

    return first


def build(g, occ_cfg, first, seed=0):
    lo, hi = g.bbox()
    box_q = carving.box_queries(lo, hi, N_QUERY, occ_cfg.padding, seed=seed)
    vis = carvefeat.visibility_features(g, box_q, **D._views(occ_cfg))

    box_nfree = vis["n_free"].astype(np.uint8)
    box_minacc = vis["min_acc"]

    z = {}
    z["in_idx"] = first[None].astype(np.int32)
    z["n_views"] = np.int32(vis["n_views"])

    z["box_q"] = box_q
    z["box_nfree"] = box_nfree
    z["box_minacc"] = box_minacc

    z["gt_q"] = box_q[:N_FAKE]
    z["gt_occ"] = np.zeros(N_FAKE, dtype=bool)
    z["gt_nfree"] = box_nfree[:, :N_FAKE]
    z["gt_minacc"] = box_minacc[:, :N_FAKE]

    return z


def cache_object(d, occ_cfg):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, objects.uid(d.rec) + ".npz")

    if os.path.exists(f):
        return dict(np.load(f))

    z = build(d.g, occ_cfg, pick(d.g))
    np.savez(f, **z)

    return z


def load_samples(data, occ_cfg, device="cpu", verbose=True):
    out = []

    for i, d in enumerate(data):
        if d.ref is not None:
            z = D.cache_object(d, occ_cfg, True)
        else:
            z = cache_object(d, occ_cfg)

        sample = D.to_sample(d, z, occ_cfg, True, device)
        out.append(sample)

        if verbose and (i + 1) % 50 == 0:
            print(f"[parts] {i + 1}/{len(data)} objects ready", flush=True)

    return out
