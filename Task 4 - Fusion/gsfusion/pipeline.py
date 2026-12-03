import numpy as np

from gsdecomp import pipeline as P, superflex_io as sf
from gsdecomp.refine import RefineConfig, refine as run_refine


def to_handler(pred, samples):
    uids = [s.uid for s in samples]
    return sf.to_handler(pred["out"], pred["points"], uids)


def targets(pred, samples, mode="head", thr=0.5):
    bits = []
    for s in samples:
        bits.append(s.bit("box").cpu().numpy())

    if mode == "carve":
        return bits

    head = []
    for p in pred["p_box"]:
        head.append(p > thr)

    if mode == "head":
        return head

    out = []
    for h, b in zip(head, bits):
        if mode == "head_and_carve":
            out.append(h & b)
        if mode == "head_or_carve":
            out.append(h | b)

    return out


def confidence(pred, floor=0.0, power=1.0):
    out = []

    for p in pred["p_box"]:
        w = np.abs(2.0 * p - 1.0) ** power
        w = np.maximum(w, floor)
        out.append(w.astype(np.float32))

    return out


def parse_mode(mode):
    power = None
    if "+w" in mode:
        mode, w = mode.split("+w", 1)
        power = 1.0
        if w != "":
            power = float(w)

    thr = None
    name = mode
    if "@" in mode:
        name, t = mode.split("@", 1)
        thr = float(t)

    return name, thr, power


def refine(handler, pred, samples, target, rcfg=None, query_weights=None):
    if rcfg is None:
        rcfg = RefineConfig()

    surface = list(pred["points"])

    queries = []
    for s in samples:
        queries.append(s.box_q.cpu().numpy())

    return run_refine(handler, surface, queries, target, rcfg, query_weights=query_weights)


def occupancy_iou(prob, samples, thr=0.5):
    out = []

    for p, s in zip(prob, samples):
        gt = s.gt_occ.cpu().numpy()
        occ = p > thr

        inter = (occ & gt).sum()
        union = (occ | gt).sum()
        out.append(inter / union)

    return np.asarray(out)


def carve_iou(samples):
    out = []

    for s in samples:
        gt = s.gt_occ.cpu().numpy()
        occ = s.bit("gt").cpu().numpy()

        inter = (occ & gt).sum()
        union = (occ | gt).sum()
        out.append(inter / union)

    return np.asarray(out)


def evaluate(data, handler):
    return P.evaluate(data, handler)


def mean(rows, key):
    values = []
    for r in rows:
        values.append(r[key])

    return float(np.mean(values))
