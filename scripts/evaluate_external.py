#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsdecomp import experiment as E, objects, pipeline as P, superflex_io as sf
from superflex.utils.predictions_handler import PredictionHandler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="core_test")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    h = PredictionHandler.from_npz(args.pred)
    names = [str(n) for n in h.names]
    recs = [r for r in objects.load_subset(args.subset) if objects.uid(r) in names]
    if not recs:
        raise SystemExit(
            "no row of the prediction file matches an object of the subset (names must be '<cat>-<obj>')"
        )

    h = sf.select_handler(h, [names.index(objects.uid(r)) for r in recs])
    data = P.load_objects(recs, verbose=False)
    rows = P.evaluate(data, h)
    E.add_part_metrics(data, h, rows)

    out = E.variant_dir(args.subset, args.name)
    os.makedirs(out, exist_ok=True)
    E.save_rows(os.path.join(out, "metrics.csv"), rows)
    h.save_npz(os.path.join(out, "pred.npz"))

    print(
        f"{len(rows)} / {len(objects.load_subset(args.subset))} objects of {args.subset} evaluated"
    )
    print(E.summary_line(args.name, rows))


if __name__ == "__main__":
    main()
