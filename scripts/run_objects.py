#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsdecomp import experiment as E, objects, pipeline as P, variants


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="core_test")
    ap.add_argument("--groups", nargs="*", default=[])
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--root", default=None)
    ap.add_argument("--limit-per-category", type=int, default=None)
    ap.add_argument("--no-parts", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    named = {"CORE_ABLATION": variants.CORE_ABLATION, "PART_SET": variants.PART_SET}
    names = [n for a in args.names for n in named.get(a, [a])]
    cfgs = (
        [c for g in args.groups for c in variants.GROUPS[g]()]
        + (variants.get(names) if names else [])
    )
    recs = objects.load_subset(args.subset, limit_per_category=args.limit_per_category)
    out_name = (
        args.subset
        if args.limit_per_category is None
        else f"{args.subset}_n{args.limit_per_category}"
    )

    t0 = time.time()
    data = P.load_objects(recs, verbose=True)
    print(
        f"[{out_name}] {len(data)} objects loaded in {time.time() - t0:.0f}s; {len(cfgs)} variants",
        flush=True,
    )

    for cfg in cfgs:
        if any(d.ref is None for d in data) and (
            cfg.input.kind.startswith("reference") or cfg.occ.kind.startswith("reference")
        ):
            print(
                f"{cfg.name:38s} | skipped (needs reference geometry for every object)",
                flush=True,
            )
            continue

        t0 = time.time()
        rows = E.run_variant(
            out_name, data, cfg,
            root=args.root, force=args.force, with_parts=not args.no_parts,
        )
        print(E.summary_line(cfg.name, rows) + f" | wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
