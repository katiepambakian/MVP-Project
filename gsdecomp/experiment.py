from __future__ import annotations

import csv
import json
import os
import time

import numpy as np

from . import objects, partmetrics, paths, pipeline as P


def variant_dir(subset: str, name: str, root: str | None = None) -> str:
    return os.path.join(root or os.path.join(paths.OUTPUTS, "objects"), subset, name)


def save_rows(path: str, rows: list) -> None:
    keys = []
    for r in rows:
        for k in r:
            if k not in keys and not k.startswith("_"):
                keys.append(k)

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def load_rows(path: str) -> list:
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            row = {}
            for k, v in r.items():
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    row[k] = v
            out.append(row)

    return out


def add_part_metrics(data: list, handler, rows: list) -> None:
    idx = [b for b, d in enumerate(data) if d.parts is not None]
    segs, gts, cats = [], [], []

    for b in idx:
        m = partmetrics.evaluate_object(handler, b, data[b].parts, data[b].rec["cat"])
        segs.append(m.pop("_seg"))
        gts.append(data[b].parts["labels"])
        cats.append(data[b].rec["cat"])
        rows[b].update(m)

    if idx:
        slot = partmetrics.slot_miou(segs, gts, cats)
        for b, v in zip(idx, slot):
            rows[b]["miou_slot"] = float(v)


def run_variant(
    subset: str,
    data: list,
    cfg: P.MethodConfig,
    root: str | None = None,
    force: bool = False,
    with_parts: bool = True,
    verbose: bool = False,
) -> list:
    out = variant_dir(subset, cfg.name, root)
    f_metrics = os.path.join(out, "metrics.csv")
    if os.path.exists(f_metrics) and not force:
        return load_rows(f_metrics)

    os.makedirs(out, exist_ok=True)
    t0 = time.time()

    handler, timing = P.run_method(data, cfg, verbose=verbose)
    rows = P.evaluate(data, handler)
    if with_parts:
        add_part_metrics(data, handler, rows)

    for r in rows:
        r.update(total_s=timing["total_s"], peak_mem_gb=timing["peak_mem_gb"])
    timing["wall_s"] = time.time() - t0

    save_rows(f_metrics, rows)
    with open(os.path.join(out, "timing.json"), "w") as f:
        json.dump(timing, f, indent=1)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=1, default=str)
    handler.save_npz(os.path.join(out, "pred.npz"))

    return rows


def mean_of(rows: list, key: str, where=None) -> float:
    vals = [
        r[key]
        for r in rows
        if key in r and r[key] != "" and (where is None or where(r))
    ]
    vals = [v for v in vals if isinstance(v, (int, float)) and not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def summary_line(name: str, rows: list, timing: dict | None = None) -> str:
    m = lambda k: mean_of(rows, k)

    s = (
        f"{name:38s} | IoU {m('iou'):.3f} CD {100 * m('cd_l1'):.3f} F {m('fscore'):.3f}"
        f" | raw IoU {m('raw_iou'):.3f} CD {100 * m('raw_cd_l1'):.3f} | #prim {m('num_primitives'):.2f}"
    )
    if not np.isnan(m("miou_majority")):
        s += f" | mIoU maj {m('miou_majority'):.3f} hun {m('miou_hungarian'):.3f} BF1 {m('boundary_f1@0.03'):.3f}"
    s += f" | {m('total_s'):.2f}s {m('peak_mem_gb'):.1f}GB"

    return s
