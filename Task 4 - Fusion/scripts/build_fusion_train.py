#!/usr/bin/env python
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gsfusion

sys.path.insert(0, os.path.join(gsfusion.REPO, "scripts"))
import build_object_subsets as B
from gsdecomp import data_occnet as oc, data_shapesplat as ss, objects


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=100, help="objects per category")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--name", default="fusion_train", help="name of the split file to write")
    args = ap.parse_args()

    for name in ("core_val", "core_test"):
        pairs = []
        for r in objects.load_subset(name):
            pairs.append((r["cat"], r["obj"]))

        n = ss.fetch_objects(pairs, workers=8, verbose=False)
        m = oc.fetch_objects(pairs, workers=16, verbose=False)
        print(f"[{name}] fetched {n} splats, {m} reference files", flush=True)

    held_out = set()
    for name in ("core_val", "core_test", "part_test"):
        for r in objects.load_subset(name):
            held_out.add((r["cat"], r["obj"]))

    train = []
    rejected = []

    for cat in oc.CATEGORIES:
        if cat == "04256520":
            continue

        idx = ss.category_index(cat)

        cands = []
        for o in oc.read_split(cat, "train"):
            if o in idx and (cat, o) not in held_out:
                cands.append(o)
        cands = B.shuffled(cands, args.seed)

        print(f"== {oc.CATEGORIES[cat]}: {len(cands)} candidates", flush=True)

        pairs = [(cat, o) for o in cands]
        good, bad = B.pick(pairs, args.n_train, True, False, args.workers)

        train += good
        rejected += bad

    print(f"rejected by quality control: {len(rejected)}")

    for r in train:
        del r["ok"]
        del r["reason"]

    meta = {
        "seed": args.seed,
        "split": "Occupancy Networks train",
        "max_align_mad": B.MAX_MAD,
        "n_rejected": len(rejected),
    }

    os.makedirs(gsfusion.SPLITS, exist_ok=True)
    with open(os.path.join(gsfusion.SPLITS, f"{args.name}.json"), "w") as f:
        json.dump({"meta": meta, "objects": train}, f, indent=1)

    print(f"[{args.name}] {len(train)} objects")


if __name__ == "__main__":
    main()
