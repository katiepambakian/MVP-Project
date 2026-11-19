#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsdecomp import data_scene as ds, paths, scene as S, scene_eval as SE, superflex_io as sf
from gsdecomp.refine import RefineConfig as RC

ITERS, SLOPE, W_FREE, INPUT = 300, 1.0, 5.0, "footprint"


def scene_refine(**kw):
    return RC(
        iters=kw.pop("iters", ITERS),
        inside_slope=kw.pop("inside_slope", SLOPE),
        w_free=kw.pop("w_free", W_FREE),
        **kw,
    )


def methods() -> dict:
    M = S.SceneMethod
    r = scene_refine

    return {
        "pc_baseline": M("pc_baseline", ckpt="superflex", partition="centres"),
        "pc_baseline_robust": M("pc_baseline_robust", ckpt="unsup_robust", partition="centres"),
        "gs_partition_ff": M("gs_partition_ff", ckpt="superflex"),
        "gs_input_ff": M("gs_input_ff", ckpt="superflex", input="footprint"),
        "gs_refine": M("gs_refine", ckpt="superflex", input=INPUT, refine=r()),
        "abl_surface_only": M(
            "abl_surface_only", ckpt="superflex", input=INPUT, refine=r(), use_free_space=False
        ),
        "abl_centres_input": M("abl_centres_input", ckpt="superflex", input="centres", refine=r()),
        "abl_iou_objective": M(
            "abl_iou_objective", ckpt="superflex", input=INPUT, objective="iou",
            refine=RC(iters=ITERS, inside_slope=SLOPE),
            w_unknown=1.0, shell=0.0, shell_min=0.05,
        ),
        "abl_one_sided": M(
            "abl_one_sided", ckpt="superflex", input=INPUT, refine=r(inside_slope=0.01)
        ),
        "abl_app": M("abl_app", ckpt="superflex", input=INPUT, refine=r(w_app=1.0)),
        "abl_iters_100": M("abl_iters_100", ckpt="superflex", input=INPUT, refine=r(iters=100)),
        "abl_attr_position": M(
            "abl_attr_position", ckpt="superflex", partition="centres", surf="centres",
            refine=r(), covariance=False, opacity=False,
        ),
        "pc_refine_surface": M(
            "pc_refine_surface", ckpt="superflex", partition="centres", surf="centres",
            refine=r(), use_free_space=False,
        ),
        "enc_unsup_robust_refine": M(
            "enc_unsup_robust_refine", ckpt="unsup_robust", input=INPUT, refine=r()
        ),
        "enc_base_ff": M("enc_base_ff", ckpt="base", input=INPUT),
        "enc_base_refine": M("enc_base_refine", ckpt="base", input=INPUT, refine=r()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="scene_subset")
    ap.add_argument(
        "--methods", nargs="+",
        default=["pc_baseline", "gs_partition_ff", "gs_input_ff", "gs_refine"],
    )
    ap.add_argument("--scenes", nargs="*", default=None, help="restrict to these scene ids")
    ap.add_argument("--max-extent", type=float, default=1.5)
    ap.add_argument(
        "--no-verify", action="store_true",
        help="keep footprint samples that no virtual view confirms",
    )
    ap.add_argument(
        "--partition-normals", action="store_true",
        help="use Gaussian normals in the plane test",
    )
    ap.add_argument(
        "--tag", default="",
        help="suffix of the output folder (for partition variants)",
    )
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    table = methods()
    recs = ds.load_subset(args.subset)
    if args.scenes:
        recs = [r for r in recs if r["scene"] in args.scenes]

    models = {}
    for rec in recs:
        todo = []
        for name in args.methods:
            out = os.path.join(
                paths.OUTPUTS, "scenes", args.subset + args.tag, name, ds.uid(rec) + ".json"
            )
            if args.force or not os.path.exists(out):
                todo.append((name, out))
        if not todo:
            continue

        t0 = time.time()
        g = ds.load(rec)
        views, vinfo = S.virtual_views(g)
        parts = {}

        def get_partition(kind):
            if kind not in parts:
                cfg = S.PartitionConfig(
                    max_extent=args.max_extent,
                    use_normals=args.partition_normals,
                    source=kind,
                    verify_views=0 if args.no_verify else 1,
                )
                parts[kind] = S.partition(g, cfg, views if kind == "footprint" else None)

            return parts[kind]

        ref = SE.build_reference(g, ds.camera_positions(rec))
        gt_pts = SE.mesh_reference(ds.replica_gt_mesh(rec)) if "gt_mesh" in rec else None
        print(
            f"== {ds.uid(rec)}: {len(g)} Gaussians, {vinfo['n_cameras']} virtual cameras ({vinfo['n_valid']} valid candidates), "
            f"reference {len(ref['points'])} / {len(ref['points_all'])} pts from {ref['n_cams']} / {ref['n_cams_all']} real "
            f"viewpoints, setup {time.time() - t0:.0f}s",
            flush=True,
        )

        for name, out in todo:
            m = table[name]
            segs, info = get_partition(m.partition)
            models.setdefault(m.ckpt, sf.load_model(m.ckpt))
            handler, tm = S.decompose_scene(
                g, segs, info, m,
                model=models[m.ckpt], views=views, views_info=vinfo,
            )
            res = SE.evaluate_scene(handler, segs, info, ref, gt_pts)

            views_s = vinfo["cameras_s"] + vinfo["render_s"]
            pipeline_s = (
                info["seconds"]
                + tm["total_s"]
                + (views_s if (m.partition == "footprint" and tm["render_s"] == 0) else 0.0)
            )
            res.update({
                "scene": ds.uid(rec),
                "source": rec["source"],
                "method": name,
                "n_gaussians": len(g),
                "partition": m.partition,
                "partition_s": info["seconds"],
                "views_s": views_s,
                "pipeline_s": pipeline_s,
                "n_planes": info["n_planes"],
                "coverage": info["coverage"],
                "samples_verified": info["samples_verified"],
                "n_plane_segments": info["n_plane_segments"],
                "ref_cams": ref["n_cams"],
                "ref_valid_cams": ref["n_valid_cams"],
                **{"t_" + k: v for k, v in tm.items()},
            })

            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "w") as f:
                json.dump(res, f, indent=1)
            handler.save_npz(out[:-5] + ".npz")
            np.savez_compressed(
                out[:-5] + "_segments.npz",
                kind=np.array([s.kind for s in segs]),
                lo=np.array([s.lo for s in segs]),
                hi=np.array([s.hi for s in segs]),
            )

            gt = (
                f" | GT-mesh CD {100 * res['gt_cd_l1']:.2f} F@5 {res['gt_fscore@0.05']:.3f}"
                if gt_pts is not None
                else ""
            )
            print(
                f"   {name:24s} {len(segs):4d} seg | CD {100 * res['cd_l1']:.2f}cm (acc {100 * res['accuracy']:.2f} comp {100 * res['completeness']:.2f}) "
                f"F@5 {res['fscore@0.05']:.3f} bandIoU {res['band_iou']:.3f} viol {res['free_space_violation']:.3f} "
                f"#prim {res['num_primitives']}{gt} | {pipeline_s:.0f}s {tm['peak_mem_gb']:.1f}GB",
                flush=True,
            )

        del g, ref, views, parts
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
