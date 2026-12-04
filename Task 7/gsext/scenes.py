import time

import numpy as np
import torch

from gsdecomp import pipeline as P, superflex_io as sf
from gsfusion import data as D, gmae
from . import parts as PT

R_UP = sf.R_ZUP_TO_YUP


def to_object_frame(g, seg):
    sub = g.subset(seg.idx)

    lo = sub.means.min(0)
    hi = sub.means.max(0)
    centre = (lo + hi) / 2

    s = 1.0 / float((hi - lo).max())
    t = -s * (R_UP @ centre)

    frame = {"R": R_UP, "s": s, "t": t}
    moved = sub.transformed(R=R_UP, t=t, s=s)

    return moved, frame


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def segment_samples(g, segments, occ, name, device="cpu"):
    samples = []
    frames = []
    seconds = {"points_s": 0.0, "features_s": 0.0}

    for i, seg in enumerate(segments):
        t0 = tick()
        gn, frame = to_object_frame(g, seg)
        first = PT.pick(gn)
        t1 = tick()

        z = PT.build(gn, occ, first)
        t2 = tick()

        rec = {}
        rec["cat"] = name
        rec["obj"] = f"seg{i:04d}"
        rec["name"] = seg.kind
        rec["T_gs2can"] = frame

        d = P.ObjectData(rec=rec, g=gn)
        sample = D.to_sample(d, z, occ, True, device)

        samples.append(sample)
        frames.append(frame)

        seconds["points_s"] += t1 - t0
        seconds["features_s"] += t2 - t1

    return samples, frames, seconds


@torch.no_grad()
def attach_tokens(samples, net, device="cuda"):
    for s in samples:
        idx = s.in_idx.to(device)

        means = s.means.to(device)
        scales = s.scales.to(device)
        rotmats = s.rotmats.to(device)
        opacity = s.opacity.to(device)
        rgb = s.rgb.to(device)
        R = s.R_native.to(device)

        x = gmae.pack_input(means[idx], scales[idx], rotmats[idx], opacity[idx], rgb[idx], R)
        o = net(x)

        home = s.means.device

        tokens = o["tokens"].half()
        token_global = o["global"].half()
        centre_idx = o["centre_idx"].to(home)
        centre_gaussians = torch.gather(s.in_idx, 1, centre_idx)

        s.extra["tokens"] = tokens.to(home)
        s.extra["token_global"] = token_global.to(home)
        s.extra["token_xyz"] = s.means[centre_gaussians]


def to_world(handler, frames):
    parts = []

    for i, frame in enumerate(frames):
        R = frame["R"].T
        s = 1.0 / frame["s"]
        t = -s * (R @ frame["t"])

        h = sf.select_handler(handler, [i])
        h = sf.transform_handler(h, R=R, t=t, s=s)

        parts.append(h)

    return sf.concat_handlers(parts)
