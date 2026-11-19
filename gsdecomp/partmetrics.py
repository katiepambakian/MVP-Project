from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.metrics import homogeneity_completeness_v_measure

from . import data_part, metrics


@torch.no_grad()
def assign_points(handler, index: int, points: np.ndarray, device: str = "cuda") -> np.ndarray:
    sd = metrics.primitive_sdfs(handler, [index], points[None], device)[0]
    if not torch.isfinite(sd).any():
        return np.full(len(points), -1, dtype=np.int64)

    return sd.argmin(dim=0).cpu().numpy()


def _part_ious(pred_lbl: np.ndarray, gt: np.ndarray, part_ids) -> float:
    ious = []
    for l in part_ids:
        p, g = pred_lbl == l, gt == l
        union = (p | g).sum()
        ious.append(1.0 if union == 0 else (p & g).sum() / union)

    return float(np.mean(ious))


def miou_majority(seg: np.ndarray, gt: np.ndarray, part_ids) -> float:
    pred = np.full_like(gt, -1)
    for k in np.unique(seg):
        m = seg == k
        vals, cnt = np.unique(gt[m], return_counts=True)
        pred[m] = vals[cnt.argmax()]

    return _part_ious(pred, gt, part_ids)


def miou_hungarian(seg: np.ndarray, gt: np.ndarray, part_ids) -> float:
    prims = [k for k in np.unique(seg) if k >= 0]
    present = [l for l in part_ids if (gt == l).any()]
    if not prims or not present:
        return _part_ious(np.full_like(gt, -1), gt, part_ids)

    iou = np.zeros((len(prims), len(present)))
    for i, k in enumerate(prims):
        for j, l in enumerate(present):
            p, g = seg == k, gt == l
            iou[i, j] = (p & g).sum() / max((p | g).sum(), 1)

    r, c = linear_sum_assignment(-iou)
    pred = np.full_like(gt, -1)
    for i, j in zip(r, c):
        pred[seg == prims[i]] = present[j]

    return _part_ious(pred, gt, part_ids)


def boundary_points(points: np.ndarray, labels: np.ndarray, k: int = 6, tree=None) -> np.ndarray:
    tree = tree or cKDTree(points)
    _, nn = tree.query(points, k=k + 1)

    src = np.repeat(np.arange(len(points)), k)
    dst = nn[:, 1:].reshape(-1)
    cross = labels[src] != labels[dst]

    return 0.5 * (points[src[cross]] + points[dst[cross]])


def boundary_f1(
    points: np.ndarray,
    seg: np.ndarray,
    gt: np.ndarray,
    tau: float = 0.03,
    k: int = 6,
) -> dict:
    tree = cKDTree(points)
    bp, bg = boundary_points(points, seg, k, tree), boundary_points(points, gt, k, tree)

    if len(bg) == 0 and len(bp) == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "n_gt": 0, "n_pred": 0}
    if len(bg) == 0 or len(bp) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "n_gt": len(bg), "n_pred": len(bp)}

    prec = float((cKDTree(bg).query(bp)[0] <= tau).mean())
    rec = float((cKDTree(bp).query(bg)[0] <= tau).mean())
    f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)

    return {"precision": prec, "recall": rec, "f1": f1, "n_gt": len(bg), "n_pred": len(bp)}


def evaluate_object(handler, index: int, parts: dict, cat: str, taus=(0.03, 0.05)) -> dict:
    pts, gt = parts["points"], parts["labels"]
    part_ids = data_part.SEG_CLASSES[data_part.CATEGORIES[cat]]

    seg = assign_points(handler, index, pts)
    h, c, v = homogeneity_completeness_v_measure(gt, seg)
    out = {
        "miou_majority": miou_majority(seg, gt, part_ids),
        "miou_hungarian": miou_hungarian(seg, gt, part_ids),
        "homogeneity": float(h),
        "completeness": float(c),
        "v_measure": float(v),
        "n_parts_gt": int(len(np.unique(gt))),
        "n_segments": int(len(np.unique(seg))),
    }

    for tau in taus:
        b = boundary_f1(pts, seg, gt, tau)
        tag = f"@{tau:g}"
        out["boundary_f1" + tag] = b["f1"]
        out["boundary_precision" + tag] = b["precision"]
        out["boundary_recall" + tag] = b["recall"]

    out["_seg"] = seg
    return out


def slot_miou(segs, gts, cats, n_slots: int = 16, folds: int = 5, seed: int = 0) -> np.ndarray:
    out = np.full(len(segs), np.nan)
    rng = np.random.default_rng(seed)

    for cat in sorted(set(cats)):
        idx = np.array([i for i, c in enumerate(cats) if c == cat])
        if len(idx) < 2:
            continue

        part_ids = data_part.SEG_CLASSES[data_part.CATEGORIES[cat]]
        lut = {l: j for j, l in enumerate(part_ids)}

        counts = np.zeros((len(idx), n_slots, len(part_ids)))
        for a, i in enumerate(idx):
            ok = segs[i] >= 0
            np.add.at(counts[a], (segs[i][ok], np.array([lut[l] for l in gts[i][ok]])), 1)
            counts[a] /= max(ok.sum(), 1)

        perm = rng.permutation(len(idx))
        for f in range(min(folds, len(idx))):
            test = perm[f::min(folds, len(idx))]
            train = np.setdiff1d(perm, test)
            mapping = counts[train].sum(0).argmax(1)

            for a in test:
                i = idx[a]
                pred = np.array(part_ids)[mapping[np.clip(segs[i], 0, n_slots - 1)]]
                pred[segs[i] < 0] = -1
                out[i] = _part_ious(pred, gts[i], part_ids)

    return out
