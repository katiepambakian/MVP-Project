#!/usr/bin/env python
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsdecomp import (
    align, data_occnet as oc, data_part as dp, data_shapesplat as ss, objects, paths,
)


def one(rec):
    cat, obj = rec["cat"], rec["obj"]
    gt, part, g = oc.load_gt(cat, obj), dp.load(cat, obj), ss.load(cat, obj)

    Tp = align.register_with_offset(
        part["points"], gt["points"], gt["normals"],
        s_prior=1 / gt["scale"], prefer=np.eye(3),
    )
    s3 = np.sort(g.scales[g.opacity > 0.5], axis=1)[:, 0] * rec["T_gs2can"]["s"]

    return {
        "name": rec["name"],
        "uid": objects.uid(rec),
        "delta_cad": Tp["delta"],
        "mad_cad": Tp["resid_mad"],
        "delta_centres": rec["delta"],
        "mad_centres": rec["align_mad"],
        "s3_median": float(np.median(s3)),
    }


def main():
    recs = [r for r in objects.load_subset("part_test") if r.get("has_occnet")]
    with ProcessPoolExecutor(32) as ex:
        rows = list(ex.map(one, recs, chunksize=2))

    clean = [r for r in rows if r["mad_cad"] < 0.003]
    d_cad = np.array([r["delta_cad"] for r in clean])
    bias = np.array([r["delta_centres"] - r["delta_cad"] for r in clean])

    out = {
        "n_objects": len(rows),
        "n_clean_fits": len(clean),
        "dilation_median": float(np.median(d_cad)),
        "dilation_mean": float(d_cad.mean()),
        "dilation_iqr": np.percentile(d_cad, [25, 75]).round(4).tolist(),
        "centre_inward_bias_median": float(np.median(bias)),
        "centre_inward_bias_iqr": np.percentile(bias, [25, 75]).round(4).tolist(),
        "s3_median": float(np.median([r["s3_median"] for r in clean])),
        "per_category_dilation": {
            n: float(np.median([r["delta_cad"] for r in clean if r["name"] == n]))
            for n in sorted({r["name"] for r in clean})
        },
        "DELTA_REF_in_use": objects.DELTA_REF,
    }

    f = os.path.join(
        paths.ensure(os.path.join(paths.OUTPUTS, "analysis")),
        "reference_dilation.json",
    )
    with open(f, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
