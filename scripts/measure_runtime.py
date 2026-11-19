#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsdecomp import objects, paths, pipeline as P, variants


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument(
        "--names", nargs="+",
        default=[
            "ff_centres_fps", "gs_refine", "gs_refine_normal", "gs_refine_app",
            "abl_iters_300", "abl_iters_100",
        ],
    )
    ap.add_argument("--scenes", type=int, default=0)
    args = ap.parse_args()

    recs = objects.load_subset("core_test")
    step = max(1, len(recs) // args.n)
    data = P.load_objects(recs[::step][:args.n], verbose=False)
    out = {"gpu": torch.cuda.get_device_name(0), "n_objects": len(data), "objects": {}}

    for cfg in variants.get(args.names):
        P.run_method(data[:32], cfg)
        _, t = P.run_method(data, cfg)
        out["objects"][cfg.name] = {k: round(float(v), 4) for k, v in t.items()}
        print(
            f"{cfg.name:22s} total {t['total_s']:.2f} s/object (input {t['input_s']:.2f}, forward {t['forward_s']:.3f}, "
            f"free space {t['occupancy_s']:.2f}, refinement {t['refine_s']:.2f}) | peak {t['peak_mem_gb']:.1f} GB",
            flush=True,
        )

    if args.scenes:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import run_scenes as R
        from gsdecomp import data_scene as ds, scene as S, superflex_io as sf

        table = R.methods()
        out["scenes"] = {}
        for rec in ds.load_subset("scene_subset")[::max(1, 20 // args.scenes)][:args.scenes]:
            g = ds.load(rec)
            for name in ("pc_baseline", "gs_refine"):
                m = table[name]
                model = sf.load_model(m.ckpt)
                for warm in (True, False):
                    views, vinfo = (
                        S.virtual_views(g) if m.partition == "footprint" else (None, None)
                    )
                    segs, info = S.partition(g, S.PartitionConfig(source=m.partition), views)
                    _, t = S.decompose_scene(
                        g, segs[:32] if warm else segs, info, m,
                        model=model, views=views, views_info=vinfo,
                    )

                views_s = (vinfo["cameras_s"] + vinfo["render_s"]) if vinfo else 0.0
                t = {
                    **t,
                    "partition_s": info["seconds"],
                    "views_s": views_s,
                    "n_segments": len(segs),
                    "n_gaussians": len(g),
                    "pipeline_s": (
                        info["seconds"]
                        + views_s
                        + t["input_s"]
                        + t["forward_s"]
                        + t["supervision_s"]
                        + t["refine_s"]
                    ),
                }
                out["scenes"].setdefault(name, {})[ds.uid(rec)] = {
                    k: round(float(v), 3) for k, v in t.items()
                }
                print(
                    f"{ds.uid(rec):40s} {name:12s} views {views_s:.1f}s + partition {info['seconds']:.1f}s + decomposition "
                    f"{t['input_s'] + t['forward_s'] + t['supervision_s'] + t['refine_s']:.1f}s = {t['pipeline_s']:.1f}s "
                    f"({len(segs)} segments) | peak {t['peak_mem_gb']:.1f} GB",
                    flush=True,
                )

    with open(
        os.path.join(paths.ensure(os.path.join(paths.OUTPUTS, "report")), "runtime.json"), "w"
    ) as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
