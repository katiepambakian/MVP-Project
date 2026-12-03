#!/usr/bin/env python
import argparse
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsfusion import carvefeat, data as D, experiment as X
from gsdecomp import pipeline as P, sampling


def load_chunk(recs):
    objs = []
    for r in recs:
        objs.append(D.lean_object(r))

    return objs


def build_train(recs, occ, chunk=16, workers=14):
    os.makedirs(D.CACHE, exist_ok=True)

    todo = []
    for r in recs:
        if not D.is_cached(r, False):
            todo.append(r)

    print(f"[train] {len(recs) - len(todo)} cached, {len(todo)} to do", flush=True)

    t0 = time.time()
    views = D._views(occ)

    chunks = []
    for c in range(0, len(todo), chunk):
        chunks.append(todo[c:c + chunk])

    done = 0
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for objs in pool.map(load_chunk, chunks):
            n = len(objs)
            means = [d.g.means for d in objs]

            first = sampling.fps_many(means, D.N_POINTS, pool=32768, seed=0)
            rest = sampling.fps_many(means * (D.N_VARIANTS - 1), D.N_POINTS, pool=16384, seed=1000)

            for i, d in enumerate(objs):
                variants = [first[i]]
                for k in range(D.N_VARIANTS - 1):
                    variants.append(rest[k * n + i])

                vis = carvefeat.visibility_features(d.g, d.ref["query"], **views)

                np.savez(
                    D.cache_path(d.rec),
                    in_idx=np.stack(variants).astype(np.int32),
                    gt_nfree=vis["n_free"].astype(np.uint8),
                    gt_minacc=vis["min_acc"],
                    n_views=np.int32(vis["n_views"]),
                    gt_q=d.ref["query"].astype(np.float32),
                    gt_occ=np.asarray(d.ref["occ"], dtype=bool),
                    surf=X.surface_sample(d.ref["points"]),
                )

            done += n
            print(f"[train] {done}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="train, val, test, or the name of a training split file")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit-per-category", type=int, default=None)
    args = ap.parse_args()

    i, n = args.shard.split("/")
    recs = D.load_recs(args.split, args.limit_per_category)[int(i)::int(n)]
    occ = X.occ_config()

    if args.split not in ("val", "test"):
        build_train(recs, occ)
        return

    t0 = time.time()
    for k, rec in enumerate(recs):
        if not D.is_cached(rec, True):
            D.cache_object(P.load_object(rec), occ, True)

        if (k + 1) % 25 == 0 or k + 1 == len(recs):
            print(f"[{args.split} {args.shard}] {k + 1}/{len(recs)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
