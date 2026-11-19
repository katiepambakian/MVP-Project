#!/usr/bin/env python
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsdecomp import paths, scene as S, scene_eval as SE, superflex_io as sf
from gsdecomp.gaussians import GaussianCloud
from gsdecomp.refine import RefineConfig as RC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="scene0011_00")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--max-extent", type=float, default=1.5)
    ap.add_argument(
        "--grid", default="sdf", choices=["sdf", "chamfer"],
        help="sdf: SuperFlex-style surface term (radial pseudo-SDF); chamfer: true-distance Chamfer term",
    )
    args = ap.parse_args()

    root = os.path.join(paths.SCENESPLAT, "scannet_mcmc_3dgs", args.scene)
    g = GaussianCloud.from_ply(os.path.join(root, "ckpts", "point_cloud_30000.ply"))
    with open(
        os.path.join(
            paths.SCENESPLAT_META, "3dgs_training_views", "scannet", args.scene,
            "transforms_train.json",
        )
    ) as f:
        cams = np.array(
            [fr["transform_matrix"] for fr in json.load(f)["frames"]],
            dtype=np.float32,
        )[:, :3, 3]

    views, vinfo = S.virtual_views(g)
    parts = {
        "footprint": S.partition(g, S.PartitionConfig(max_extent=args.max_extent), views),
        "centres": S.partition(
            g, S.PartitionConfig(max_extent=args.max_extent, source="centres")
        ),
    }
    ref = SE.build_reference(g, cams)

    out = os.path.join(paths.ensure(os.path.join(paths.OUTPUTS, "tuning")), "scene_tuning.jsonl")
    models = {}
    pred_dir = paths.ensure(os.path.join(paths.OUTPUTS, "tuning", "scene_preds"))

    def run(name, m):
        models.setdefault(m.ckpt, sf.load_model(m.ckpt))
        segs, info = parts[m.partition]
        h, tm = S.decompose_scene(
            g, segs, info, m,
            model=models[m.ckpt], views=views, views_info=vinfo,
        )
        h.save_npz(os.path.join(pred_dir, name.replace(" ", "_").replace("/", "-") + ".npz"))

        r = SE.evaluate_scene(h, segs, info, ref)
        print(
            f"{name:44s} CD {100 * r['cd_l1']:.2f} acc {100 * r['accuracy']:.2f} comp {100 * r['completeness']:.2f} "
            f"F@5 {r['fscore@0.05']:.3f} | obj CD {100 * r.get('obj_cd_l1', np.nan):.2f} | plane CD {100 * r.get('plane_cd_l1', np.nan):.2f} "
            f"| bandIoU {r['band_iou']:.3f} viol {r['free_space_violation']:.3f} | #p {r['num_primitives']} | {tm['total_s']:.0f}s",
            flush=True,
        )
        with open(out, "a") as f:
            f.write(
                json.dumps({
                    "name": name,
                    "scene": args.scene,
                    **r,
                    **{"t_" + k: v for k, v in tm.items()},
                })
                + "\n"
            )

    if args.grid == "chamfer":
        run(
            "GS partition + superflex on footprint samples",
            S.SceneMethod("ff", ckpt="superflex", input="footprint"),
        )
        for wc, wf, ws in (
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (1.0, 5.0, 0.0),
            (1.0, 1.0, 1.0),
            (0.3, 1.0, 0.0),
            (3.0, 1.0, 0.0),
        ):
            run(
                f"superflex footprint + refine[chamfer] w_cd={wc} w_free={wf} w_sdf={ws}",
                S.SceneMethod(
                    "r", ckpt="superflex", input="footprint",
                    refine=RC(iters=args.iters, w_cd=wc, w_free=wf, w_sdf=ws),
                    use_free_space=wf > 0,
                ),
            )
        run(
            "superflex centres + refine[chamfer] w_cd=1.0 w_free=1.0",
            S.SceneMethod(
                "r", ckpt="superflex", input="centres",
                refine=RC(iters=args.iters, w_cd=1.0, w_free=1.0, w_sdf=0.0),
            ),
        )
        return

    run(
        "point-cloud pipeline: centres partition + superflex",
        S.SceneMethod("ff", ckpt="superflex", partition="centres"),
    )
    run("GS partition + superflex on centres", S.SceneMethod("ff", ckpt="superflex"))
    run(
        "GS partition + superflex on footprint samples",
        S.SceneMethod("ff", ckpt="superflex", input="footprint"),
    )

    for wf, sl, tr in (
        (1.0, 1.0, 0.05),
        (5.0, 1.0, 0.05),
        (1.0, 0.3, 0.05),
        (1.0, 1.0, 0.3),
        (5.0, 0.01, 0.05),
    ):
        run(
            f"superflex footprint + refine[free] w_free={wf} inside_slope={sl} trunc={tr}",
            S.SceneMethod(
                "r", ckpt="superflex", input="footprint",
                refine=RC(iters=args.iters, inside_slope=sl, w_free=wf, surf_truncation=tr),
            ),
        )

    for sf_, sm, wu, sl in (
        (0.0, 0.05, 1.0, 1.0),
        (0.0, 0.05, 0.2, 1.0),
        (0.15, 0.05, 0.2, 0.01),
        (0.15, 0.05, 1.0, 0.01),
    ):
        run(
            f"superflex footprint + refine[iou] shell=({sf_},{sm}) w_unknown={wu} inside_slope={sl}",
            S.SceneMethod(
                "r", ckpt="superflex", input="footprint", objective="iou",
                refine=RC(iters=args.iters, inside_slope=sl),
                w_unknown=wu, shell=sf_, shell_min=sm,
            ),
        )

    run(
        "superflex footprint + surface-only inside_slope=1.0",
        S.SceneMethod(
            "s", ckpt="superflex", input="footprint",
            refine=RC(iters=args.iters, inside_slope=1.0),
            use_free_space=False,
        ),
    )
    run(
        "superflex centres + refine[free] w_free=1.0 inside_slope=1.0",
        S.SceneMethod(
            "r", ckpt="superflex", input="centres",
            refine=RC(iters=args.iters, inside_slope=1.0, w_free=1.0),
        ),
    )


if __name__ == "__main__":
    main()
