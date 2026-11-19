#!/usr/bin/env python
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsdecomp import data_part, experiment as E, paths

OBJ = os.path.join(paths.OUTPUTS, "objects")
SCN = os.path.join(paths.OUTPUTS, "scenes")
OUT = paths.ensure(os.path.join(paths.OUTPUTS, "report"))
SEEN = {"02691156", "02958343", "03001627", "03636649", "04379243"}

BUDGET_SECONDS, BUDGET_GB = 5.0, 12.0


def rows_of(subset, name):
    f = os.path.join(OBJ, subset, name, "metrics.csv")
    return E.load_rows(f) if os.path.exists(f) else None


def timing_of(subset, name):
    f = os.path.join(OBJ, subset, name, "timing.json")
    return json.load(open(f)) if os.path.exists(f) else {}


def mean(rows, key, where=None):
    return E.mean_of(rows, key, where)


def fmt(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def md_table(header, lines):
    out = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|",
    ]
    out += ["| " + " | ".join(l) + " |" for l in lines]
    return "\n".join(out)


def object_table(subset, names, labels=None, where=None):
    lines = []
    for n in names:
        r = rows_of(subset, n)
        if r is None:
            continue

        t = timing_of(subset, n)
        lines.append([
            (labels or {}).get(n, f"`{n}`"),
            fmt(mean(r, "iou", where)),
            fmt(100 * mean(r, "cd_l1", where)),
            fmt(mean(r, "fscore", where)),
            fmt(mean(r, "raw_iou", where)),
            fmt(100 * mean(r, "raw_cd_l1", where)),
            fmt(mean(r, "num_primitives", where), 2),
            fmt(t.get("total_s", float("nan")), 2),
            fmt(t.get("peak_mem_gb", float("nan")), 1),
        ])

    return md_table(
        [
            "method", "IoU ↑", "CD-L1 ×100 ↓", "F-score ↑",
            "IoU (raw ref) ↑", "CD (raw ref) ↓",
            "#prim", "s / object", "peak GB",
        ],
        lines,
    )


def paired(subset, a, b, key, scale=1.0):
    ra, rb = rows_of(subset, a), rows_of(subset, b)
    if ra is None or rb is None:
        return None

    da = {r["uid"]: r.get(key) for r in ra}
    xs = [(da[r["uid"]], r.get(key)) for r in rb if r["uid"] in da]
    xs = np.array([
        (x, y)
        for x, y in xs
        if isinstance(x, float) and isinstance(y, float) and not np.isnan(x + y)
    ])
    if len(xs) < 5:
        return None

    d = (xs[:, 1] - xs[:, 0]) * scale
    rng = np.random.default_rng(0)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]

    return {
        "n": int(len(d)),
        "mean_a": float(xs[:, 0].mean() * scale),
        "mean_b": float(xs[:, 1].mean() * scale),
        "mean_diff": float(d.mean()),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "frac_improved_if_higher": float((d > 0).mean()),
        "frac_improved_if_lower": float((d < 0).mean()),
        "wilcoxon_p": float(wilcoxon(xs[:, 0], xs[:, 1]).pvalue),
    }


def part_table(names, where, labels=None):
    lines = []
    for n in names:
        r = rows_of("part_test", n)
        if r is None:
            continue

        t = timing_of("part_test", n)
        ok = (
            (t.get("total_s", 1e9) <= BUDGET_SECONDS)
            and (t.get("peak_mem_gb", 1e9) <= BUDGET_GB)
        )
        lines.append([
            (labels or {}).get(n, f"`{n}`"),
            fmt(mean(r, "miou_majority", where)),
            fmt(mean(r, "miou_hungarian", where)),
            fmt(mean(r, "miou_slot", where)),
            fmt(mean(r, "boundary_f1@0.03", where)),
            fmt(mean(r, "boundary_f1@0.05", where)),
            fmt(mean(r, "v_measure", where)),
            fmt(100 * mean(r, "part_cd_l1", where)),
            fmt(mean(r, "num_primitives", where), 2),
            fmt(t.get("total_s", float("nan")), 2),
            fmt(t.get("peak_mem_gb", float("nan")), 1),
            "yes" if ok else "NO",
        ])

    return md_table(
        [
            "method", "mIoU maj. ↑", "mIoU Hung. ↑", "mIoU slot ↑",
            "BF1@0.03 ↑", "BF1@0.05 ↑", "V-meas. ↑",
            "CD-L1 ×100 ↓", "#prim", "s / object", "peak GB", "in budget",
        ],
        lines,
    )


def scene_rows(subset, method):
    return [
        json.load(open(f))
        for f in sorted(glob.glob(os.path.join(SCN, subset, method, "*.json")))
    ]


def scene_table(subset, names, where=None, gt=False):
    lines = []
    for n in names:
        r = [x for x in scene_rows(subset, n) if where is None or where(x)]
        if not r:
            continue

        m = lambda k, s=1.0: fmt(
            s * float(np.mean([x[k] for x in r if k in x])),
            2 if s != 1 else 3,
        )
        line = [
            f"`{n}`",
            str(len(r)),
            m("cd_l1", 100), m("accuracy", 100), m("completeness", 100),
            m("fscore@0.05"),
            m("obj_cd_l1", 100), m("obj_fscore@0.05"),
            m("band_iou"), m("free_space_violation"),
            fmt(float(np.mean([x["num_primitives"] for x in r])), 1),
            fmt(float(np.mean([x.get("pipeline_s", x["t_total_s"]) for x in r])), 1),
            fmt(float(np.max([x["t_peak_mem_gb"] for x in r])), 1),
        ]
        if gt:
            line += [
                m("gt_cd_l1", 100), m("gt_accuracy", 100), m("gt_completeness", 100),
                m("gt_fscore@0.05"),
            ]
        lines.append(line)

    head = [
        "method", "scenes",
        "CD-L1 cm ↓", "acc. cm ↓", "compl. cm ↓", "F@5cm ↑",
        "obj. CD cm ↓", "obj. F@5cm ↑",
        "band IoU ↑", "free-space viol. ↓",
        "#prim", "s / scene", "peak GB",
    ]
    if gt:
        head += ["GT-mesh CD cm ↓", "GT acc. ↓", "GT compl. ↓", "GT F@5cm ↑"]

    return md_table(head, lines)


def main():
    md, summary = [], {}
    B = [
        "ff_centres_random", "ff_centres_fps", "ff_centres_opaque",
        "ff_footprint", "ff_reference", "ff_reference_raw",
    ]
    T3 = [
        "ff_centres_fps",
        "pc_refine_surface", "pc_refine_surface_twosided",
        "gs_refine", "gs_refine_twosided",
        "gs_refine_wsurf", "gs_refine_fpsurf", "gs_refine_fpinput",
        "gs_refine_normal", "gs_refine_app",
        "oracle_occ", "oracle_full", "oracle_full_raw",
    ]
    AB = [
        "ff_centres_fps",
        "abl_attr_position", "abl_attr_pos_opacity", "abl_attr_pos_cov",
        "gs_refine", "gs_refine_normal", "gs_refine_app",
        "abl_occ_expected_depth", "abl_occ_upper_hemisphere",
        "abl_occ_all_directions", "abl_occ_24views",
        "abl_iters_100", "abl_iters_300",
        "abl_no_deform", "abl_no_overlap", "abl_no_surface", "abl_no_prune",
        "enc_base_ff", "enc_base_refine",
        "enc_unsup_robust_ff", "enc_unsup_robust_refine",
        "enc_robust_ff", "enc_robust_refine",
    ]

    md.append("## Object level (core_test: 300 ShapeSplat objects, 12 categories)\n")
    md.append("Reference = Occupancy-Networks geometry with the watertighting offset removed; "
              "\"raw ref\" = the same data exactly as SuperFlex uses it.\n")
    md.append(
        "### Baselines and input representation\n\n"
        + object_table("core_test", B)
        + "\n"
    )
    md.append(
        "### Track 3: Gaussian-aware fitting losses / refinement\n\n"
        + object_table("core_test", T3)
        + "\n"
    )
    md.append(
        "### Ablations (attributes, free-space estimation, refinement strategy, encoders)\n\n"
        + object_table("core_test", AB)
        + "\n"
    )

    for key, scale, tag in (
        ("iou", 1.0, "IoU"),
        ("cd_l1", 100.0, "CD-L1 x100"),
        ("raw_iou", 1.0, "IoU raw"),
        ("raw_cd_l1", 100.0, "CD raw x100"),
        ("num_primitives", 1.0, "#prim"),
    ):
        p = paired("core_test", "ff_centres_fps", "gs_refine", key, scale)
        if p:
            summary[f"core_test baseline->gs_refine {tag}"] = p

    if summary:
        md.append(
            "### Paired comparison: baseline (`ff_centres_fps`) vs selected method (`gs_refine`)\n"
        )
        lines = [
            [
                k.split(" ", 2)[2],
                str(v["n"]),
                fmt(v["mean_a"]),
                fmt(v["mean_b"]),
                f"{v['mean_diff']:+.3f}",
                f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]",
                fmt(max(v["frac_improved_if_higher"], 0), 2),
                fmt(v["frac_improved_if_lower"], 2),
                f"{v['wilcoxon_p']:.1e}",
            ]
            for k, v in summary.items()
        ]
        md.append(
            md_table(
                [
                    "metric", "n", "baseline", "selected", "mean diff",
                    "95 % CI (bootstrap)", "frac. higher", "frac. lower", "Wilcoxon p",
                ],
                lines,
            )
            + "\n"
        )

    rb, rs = rows_of("core_test", "ff_centres_fps"), rows_of("core_test", "gs_refine")
    if rb and rs:
        md.append("### Per category\n")
        lines = []
        for name in sorted({r["name"] for r in rb}):
            w = lambda r, n=name: r["name"] == n
            lines.append([
                name,
                str(sum(1 for r in rb if r["name"] == name)),
                fmt(mean(rb, "iou", w)),
                fmt(mean(rs, "iou", w)),
                fmt(100 * mean(rb, "cd_l1", w)),
                fmt(100 * mean(rs, "cd_l1", w)),
                fmt(mean(rb, "num_primitives", w), 2),
                fmt(mean(rs, "num_primitives", w), 2),
            ])

        md.append(
            md_table(
                [
                    "category", "n",
                    "IoU baseline", "IoU selected",
                    "CD baseline", "CD selected",
                    "#prim baseline", "#prim selected",
                ],
                lines,
            )
            + "\n"
        )

    md.append(
        "## Structural consistency (part_test: 420 ShapeSplat objects with ShapeNet-Part labels)\n"
    )
    md.append(f"Resource budget fixed in advance: at most {BUDGET_SECONDS:.0f} s per object and {BUDGET_GB:.0f} GB peak GPU memory.\n")
    from gsdecomp import variants

    P = variants.PART_SET
    for title, where in (
        ("All 16 categories", None),
        ("5 categories seen by SuperFlex in training", lambda r: r["cat"] in SEEN),
        ("11 categories never seen by SuperFlex", lambda r: r["cat"] not in SEEN),
    ):
        md.append(f"### {title}\n\n" + part_table(P, where) + "\n")

    for key in (
        "miou_majority", "miou_hungarian", "miou_slot",
        "boundary_f1@0.03", "v_measure", "part_cd_l1", "num_primitives",
    ):
        p = paired(
            "part_test", "ff_centres_fps", "gs_refine", key,
            100.0 if key == "part_cd_l1" else 1.0,
        )
        if p:
            summary[f"part_test baseline->gs_refine {key}"] = p

    pk = [k for k in summary if k.startswith("part_test")]
    if pk:
        lines = [
            [
                k.split(" ", 2)[2],
                str(summary[k]["n"]),
                fmt(summary[k]["mean_a"]),
                fmt(summary[k]["mean_b"]),
                f"{summary[k]['mean_diff']:+.3f}",
                f"[{summary[k]['ci95'][0]:+.3f}, {summary[k]['ci95'][1]:+.3f}]",
                f"{summary[k]['wilcoxon_p']:.1e}",
            ]
            for k in pk
        ]
        md.append(
            "### Paired comparison: baseline vs selected method\n\n"
            + md_table(
                [
                    "metric", "n", "baseline", "selected", "mean diff",
                    "95 % CI (bootstrap)", "Wilcoxon p",
                ],
                lines,
            )
            + "\n"
        )

    rb, rs = rows_of("part_test", "ff_centres_fps"), rows_of("part_test", "gs_refine")
    if rb and rs:
        lines = []
        for cat, name in data_part.CATEGORIES.items():
            w = lambda r, c=cat: r["cat"] == c
            lines.append([
                name + ("" if cat in SEEN else " *"),
                fmt(mean(rb, "miou_majority", w)),
                fmt(mean(rs, "miou_majority", w)),
                fmt(mean(rb, "miou_hungarian", w)),
                fmt(mean(rs, "miou_hungarian", w)),
                fmt(mean(rb, "boundary_f1@0.03", w)),
                fmt(mean(rs, "boundary_f1@0.03", w)),
                fmt(100 * mean(rb, "part_cd_l1", w)),
                fmt(100 * mean(rs, "part_cd_l1", w)),
                fmt(mean(rb, "num_primitives", w), 1),
                fmt(mean(rs, "num_primitives", w), 1),
            ])

        md.append(
            "### Per category (* = not seen by SuperFlex)\n\n"
            + md_table(
                [
                    "category",
                    "mIoU maj. base", "sel.",
                    "mIoU Hung. base", "sel.",
                    "BF1 base", "sel.",
                    "CD base", "sel.",
                    "#prim base", "sel.",
                ],
                lines,
            )
            + "\n"
        )

    md.append("## Scene level (SceneSplat-7K subset)\n")
    main = ["pc_baseline", "pc_baseline_robust", "gs_partition_ff", "gs_input_ff", "gs_refine"]
    names = sorted({
        os.path.basename(os.path.dirname(f))
        for f in glob.glob(os.path.join(SCN, "scene_subset", "*", "*.json"))
    })
    full = [n for n in main if n in names]

    md.append("### All 20 scenes\n\n" + scene_table("scene_subset", full) + "\n")
    for src in ("scannet", "arkitscenes", "scannetpp_v2", "3rscan", "hypersim", "replica"):
        md.append(
            f"### {src}\n\n"
            + scene_table("scene_subset", full, where=lambda x, s=src: x["source"] == s)
            + "\n"
        )

    abl_scenes = {
        x["scene"]
        for n in names
        if n not in main
        for x in scene_rows("scene_subset", n)
    }
    if abl_scenes:
        md.append(
            f"### Ablations on {len(abl_scenes)} scenes of the subset (one per source)\n\n"
            + scene_table(
                "scene_subset",
                full + [n for n in names if n not in main],
                where=lambda x: x["scene"] in abl_scenes,
            )
            + "\n"
        )

    gnames = sorted({
        os.path.basename(os.path.dirname(f))
        for f in glob.glob(os.path.join(SCN, "scene_replica_gt", "*", "*.json"))
    })
    if gnames:
        order = [n for n in main if n in gnames] + [n for n in gnames if n not in main]
        md.append(
            "### Replica rooms with a ground-truth mesh\n\n"
            + scene_table("scene_replica_gt", order, gt=True)
            + "\n"
        )

    for tag in sorted({
        os.path.basename(p)
        for p in glob.glob(os.path.join(SCN, "scene_*_*"))
        if os.path.basename(p) not in ("scene_replica_gt",)
    }):
        tn = sorted({
            os.path.basename(os.path.dirname(f))
            for f in glob.glob(os.path.join(SCN, tag, "*", "*.json"))
        })
        if tn and tag not in ("scene_subset",):
            md.append(
                f"### Partition variant `{tag}`\n\n"
                + scene_table(tag, tn, gt="replica" in tag)
                + "\n"
            )

    for subset in ("scene_subset", "scene_replica_gt"):
        a, b = (
            {x["scene"]: x for x in scene_rows(subset, "pc_baseline")},
            {x["scene"]: x for x in scene_rows(subset, "gs_refine")},
        )
        common = sorted(set(a) & set(b))
        keys = (
            ["cd_l1", "accuracy", "completeness", "fscore@0.05", "band_iou", "num_primitives"]
            + (["gt_cd_l1", "gt_fscore@0.05"] if subset == "scene_replica_gt" else [])
        )
        if len(common) >= 4:
            lines = []
            for k in keys:
                xa, xb = np.array([a[c][k] for c in common]), np.array([b[c][k] for c in common])
                sc = 100.0 if k in ("cd_l1", "accuracy", "completeness", "gt_cd_l1") else 1.0
                better = (
                    (xb < xa)
                    if k in ("cd_l1", "accuracy", "completeness", "gt_cd_l1", "num_primitives")
                    else (xb > xa)
                )
                pv = (
                    wilcoxon(xa, xb).pvalue
                    if len(common) >= 6 and np.any(xa != xb)
                    else float("nan")
                )

                summary[f"{subset} pc_baseline->gs_refine {k}"] = {
                    "n": len(common),
                    "mean_a": float(sc * xa.mean()),
                    "mean_b": float(sc * xb.mean()),
                    "frac_better": float(better.mean()),
                    "wilcoxon_p": float(pv),
                }
                lines.append([
                    k,
                    str(len(common)),
                    fmt(sc * xa.mean()),
                    fmt(sc * xb.mean()),
                    fmt(float(better.mean()), 2),
                    "–" if np.isnan(pv) else f"{pv:.1e}",
                ])

            md.append(
                f"### Paired comparison on `{subset}`: point-cloud baseline vs selected method\n\n"
                + md_table(
                    [
                        "metric", "scenes", "pc_baseline", "gs_refine",
                        "scenes improved", "Wilcoxon p",
                    ],
                    lines,
                )
                + "\n"
            )

    with open(os.path.join(OUT, "tables.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    print("\n".join(md))


if __name__ == "__main__":
    main()
