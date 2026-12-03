import json
import os
from dataclasses import dataclass, field

import numpy as np
import torch

from gsdecomp import carving, objects, pipeline as P, sampling
from gsdecomp.refine import N_QUERY
from . import CACHE as CACHE_ROOT, SPLITS as SPLIT_DIR, carvefeat, gmae
from .attributes import quat_to_rotmat, rotate_frames

N_POINTS = P.N_POINTS
N_VARIANTS = 6

CACHE = os.path.join(CACHE_ROOT, f"fusion_m{len(carvefeat.MARGINS)}")
TOKEN_CACHE = os.path.join(CACHE_ROOT, "fusion_gmae")
PACK = os.path.join(CACHE_ROOT, "fusion_pack")

SPLITS = {"train": "fusion_train", "val": "core_val", "test": "core_test"}


def subset_path(name):
    f = os.path.join(SPLIT_DIR, f"{name}.json")

    if os.path.exists(f):
        return f

    return objects.subset_path(name)


def load_recs(split, limit_per_category=None):
    name = split
    if split in SPLITS:
        name = SPLITS[split]

    with open(subset_path(name)) as f:
        recs = json.load(f)["objects"]

    if limit_per_category is not None:
        seen = {}
        kept = []

        for r in recs:
            if r["cat"] not in seen:
                seen[r["cat"]] = 0
            seen[r["cat"]] += 1

            if seen[r["cat"]] <= limit_per_category:
                kept.append(r)

        recs = kept

    for r in recs:
        r["has_part"] = False

    return recs


@dataclass
class Sample:
    uid: str
    cat: str
    R_native: torch.Tensor

    means: torch.Tensor
    scales: torch.Tensor
    rotmats: torch.Tensor
    opacity: torch.Tensor
    rgb: torch.Tensor

    in_idx: torch.Tensor

    gt_q: torch.Tensor
    gt_occ: torch.Tensor
    gt_nfree: torch.Tensor
    gt_minacc: torch.Tensor

    box_q: torch.Tensor = None
    box_nfree: torch.Tensor = None
    box_minacc: torch.Tensor = None

    n_views: int = 96
    min_free_views: int = 2
    extra: dict = field(default_factory=dict)

    def carve(self, where, idx=None):
        if where == "gt":
            nf = self.gt_nfree
            ma = self.gt_minacc
        else:
            nf = self.box_nfree
            ma = self.box_minacc

        if idx is not None:
            nf = nf[:, idx]
            ma = ma[:, idx]

        nf = nf.float()

        if ma.dtype == torch.uint8:
            ma = ma.float() / 255.0
        else:
            ma = ma.float()

        frac = (nf / self.n_views).sqrt()
        bit = (nf[carvefeat.M43] < self.min_free_views).float()[None]

        feats = torch.cat([frac, ma, bit], dim=0)
        return feats.T.contiguous()

    def bit(self, where):
        if where == "gt":
            nf = self.gt_nfree
        else:
            nf = self.box_nfree

        return nf[carvefeat.M43] < self.min_free_views


def lean_object(rec, with_ref=True):
    ref = None
    if with_ref:
        ref = objects.reference(rec)

    return P.ObjectData(rec=rec, g=objects.gaussians(rec), ref=ref)


def _views(occ_cfg):
    return {
        "n_views": occ_cfg.n_views,
        "elev_deg": tuple(occ_cfg.elev),
        "up_axis": "y",
        "res": occ_cfg.res,
        "tau": occ_cfg.tau,
        "n_slices": occ_cfg.n_slices,
    }


def _build(d, occ_cfg, with_box, old=None, seed=0):
    g = d.g

    z = {}
    if old is not None:
        z = dict(old)

    if "in_idx" not in z:
        _, first = sampling.sample_centres(g, N_POINTS, "fps", 0.0, seed)

        variants = [first]
        for v in range(1, N_VARIANTS):
            pool = min(16384, len(g))
            idx = sampling.fps_many([g.means], N_POINTS, pool=pool, seed=1000 * v + seed)[0]
            variants.append(idx)

        vis = carvefeat.visibility_features(g, d.ref["query"], **_views(occ_cfg))

        z["in_idx"] = np.stack(variants).astype(np.int32)
        z["gt_nfree"] = vis["n_free"].astype(np.uint8)
        z["gt_minacc"] = vis["min_acc"]
        z["n_views"] = np.int32(vis["n_views"])
        z["gt_q"] = d.ref["query"].astype(np.float32)
        z["gt_occ"] = np.asarray(d.ref["occ"], dtype=bool)

    if with_box and "box_q" not in z:
        lo, hi = g.bbox()
        box_q = carving.box_queries(lo, hi, N_QUERY, occ_cfg.padding, seed=seed)

        vis = carvefeat.visibility_features(g, box_q, **_views(occ_cfg))

        z["box_q"] = box_q
        z["box_nfree"] = vis["n_free"].astype(np.uint8)
        z["box_minacc"] = vis["min_acc"]

    return z


def cache_path(rec):
    return os.path.join(CACHE, objects.uid(rec) + ".npz")


def is_cached(rec, with_box):
    f = cache_path(rec)

    if not os.path.exists(f):
        return False

    with np.load(f) as z:
        if "in_idx" not in z.files:
            return False
        if with_box and "box_q" not in z.files:
            return False

    return True


def cache_object(d, occ_cfg, with_box):
    os.makedirs(CACHE, exist_ok=True)
    f = cache_path(d.rec)

    if is_cached(d.rec, with_box):
        return dict(np.load(f))

    old = None
    if os.path.exists(f):
        old = dict(np.load(f))

    z = _build(d, occ_cfg, with_box, old)
    np.savez(f, **z)

    return z


def to_sample(d, z, occ_cfg, with_box, device="cuda"):
    def tensor(a, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)

    g = d.g
    used, inv = np.unique(z["in_idx"], return_inverse=True)
    in_idx = inv.reshape(z["in_idx"].shape)

    if "gt_q" in z:
        gt_q = z["gt_q"]
        gt_occ = z["gt_occ"]
    else:
        gt_q = d.ref["query"]
        gt_occ = d.ref["occ"]

    s = Sample(
        uid=objects.uid(d.rec),
        cat=d.rec["cat"],
        R_native=tensor(np.asarray(d.rec["T_gs2can"]["R"])),
        means=tensor(g.means[used]),
        scales=tensor(g.scales[used]),
        rotmats=quat_to_rotmat(tensor(g.quats[used])),
        opacity=tensor(g.opacity[used].reshape(-1)),
        rgb=tensor(g.rgb[used]),
        in_idx=tensor(in_idx, torch.long),
        gt_q=tensor(gt_q),
        gt_occ=tensor(gt_occ, torch.bool),
        gt_nfree=tensor(z["gt_nfree"], torch.uint8),
        gt_minacc=tensor(z["gt_minacc"], torch.float16),
        n_views=int(z["n_views"]),
        min_free_views=occ_cfg.min_free_views,
    )

    if with_box:
        s.box_q = tensor(z["box_q"])
        s.box_nfree = tensor(z["box_nfree"], torch.uint8)
        s.box_minacc = tensor(z["box_minacc"], torch.float16)

    return s


def load_samples(data, occ_cfg, with_box=True, device="cuda", verbose=True):
    out = []

    for i, d in enumerate(data):
        z = cache_object(d, occ_cfg, with_box)
        out.append(to_sample(d, z, occ_cfg, with_box, device))

        if verbose and (i + 1) % 100 == 0:
            print(f"[fusion data] {i + 1}/{len(data)} objects ready", flush=True)

    return out


@torch.no_grad()
def attach_tokens(samples, net=None, verbose=True, device="cuda"):
    os.makedirs(TOKEN_CACHE, exist_ok=True)

    for i, s in enumerate(samples):
        f = os.path.join(TOKEN_CACHE, s.uid + ".npz")

        if os.path.exists(f):
            z = np.load(f)
            tok = z["tokens"]
            cidx = z["centre_idx"]
            glob = z["global"]
        else:
            if net is None:
                net = gmae.load(device)

            x = gmae.pack_input(
                s.means[s.in_idx].to(device),
                s.scales[s.in_idx].to(device),
                s.rotmats[s.in_idx].to(device),
                s.opacity[s.in_idx].to(device),
                s.rgb[s.in_idx].to(device),
                s.R_native.to(device),
            )
            o = net(x)

            tok = o["tokens"].half().cpu().numpy()
            cidx = o["centre_idx"].cpu().numpy().astype(np.int16)
            glob = o["global"].half().cpu().numpy()

            arrays = {"tokens": tok, "centre_idx": cidx, "global": glob}
            np.savez(f, **arrays)

        dev = s.means.device
        cidx = torch.as_tensor(cidx.astype(np.int64), device=dev)

        s.extra["tokens"] = torch.as_tensor(tok, device=dev)
        s.extra["token_global"] = torch.as_tensor(glob, device=dev)
        s.extra["token_xyz"] = s.means[torch.gather(s.in_idx, 1, cidx)]

        if verbose and (i + 1) % 200 == 0:
            print(f"[fusion data] tokens for {i + 1}/{len(samples)} objects", flush=True)


def _uniform(lo, hi, B, device, gen):
    return lo + (hi - lo) * torch.rand(B, device=device, generator=gen)


def _rotation(axis, angle, device):
    B = angle.shape[0]
    c = torch.cos(angle)
    s = torch.sin(angle)

    R = torch.eye(3, device=device).repeat(B, 1, 1)

    if axis == "x":
        R[:, 1, 1] = c
        R[:, 1, 2] = -s
        R[:, 2, 1] = s
        R[:, 2, 2] = c

    if axis == "y":
        R[:, 2, 2] = c
        R[:, 2, 0] = -s
        R[:, 0, 2] = s
        R[:, 0, 0] = c

    if axis == "z":
        R[:, 0, 0] = c
        R[:, 0, 1] = -s
        R[:, 1, 0] = s
        R[:, 1, 1] = c

    return R


def random_similarity(B, device, gen):
    tilt = torch.pi / 24

    Ry = _rotation("y", _uniform(-torch.pi, torch.pi, B, device, gen), device)
    Rx = _rotation("x", _uniform(-tilt, tilt, B, device, gen), device)
    Rz = _rotation("z", _uniform(-tilt, tilt, B, device, gen), device)
    R = Ry @ Rx @ Rz

    s = _uniform(0.5, 1.5, B, device, gen)

    tx = _uniform(-0.1, 0.1, B, device, gen)
    ty = _uniform(-0.05, 0.05, B, device, gen)
    tz = _uniform(-0.1, 0.1, B, device, gen)
    t = torch.stack([tx, ty, tz], dim=1)

    return {"R": R, "s": s, "t": t}


def apply_points(T, x):
    rotated = x @ T["R"].transpose(1, 2)
    return T["s"][:, None, None] * rotated + T["t"][:, None]


def _stack(tensors, device):
    return torch.stack(tensors).to(device, non_blocking=True)


def make_inputs(samples, variant, T=None, device="cuda"):
    B = len(samples)

    if isinstance(variant, int):
        v = [variant] * B
    else:
        v = list(variant)

    pts = []
    scales = []
    rot = []
    op = []

    for s, k in zip(samples, v):
        idx = s.in_idx[k]
        pts.append(s.means[idx])
        scales.append(s.scales[idx])
        rot.append(s.rotmats[idx])
        op.append(s.opacity[idx])

    pts = _stack(pts, device)
    scales = _stack(scales, device)
    rot = _stack(rot, device)
    op = _stack(op, device)

    if T is not None:
        pts = apply_points(T, pts)
        scales = scales * T["s"][:, None, None]
        rot = rotate_frames(T["R"], rot)

    out = {"pts": pts, "scales": scales, "rotmats": rot, "opacity": op, "variant": v}

    if "tokens" in samples[0].extra:
        xyz = []
        tokens = []
        token_global = []

        for s, k in zip(samples, v):
            tv = k % s.extra["tokens"].shape[0]
            xyz.append(s.extra["token_xyz"][tv])
            tokens.append(s.extra["tokens"][tv])
            token_global.append(s.extra["token_global"][tv])

        xyz = _stack(xyz, device)
        out["tokens"] = _stack(tokens, device).float()
        out["token_global"] = _stack(token_global, device).float()

        if T is not None:
            xyz = apply_points(T, xyz)
        out["token_xyz"] = xyz

    return out


def compact(s, n_gt=40000, n_var=4, n_tok=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    keep = torch.randperm(s.gt_q.shape[0], generator=g)[:n_gt].to(s.gt_q.device)

    s.gt_q = s.gt_q[keep].clone()
    s.gt_occ = s.gt_occ[keep].clone()
    s.gt_nfree = s.gt_nfree[:, keep].clone()
    s.gt_minacc = (s.gt_minacc[:, keep].float() * 255.0).round().to(torch.uint8)

    used, inv = torch.unique(s.in_idx[:n_var], return_inverse=True)

    s.means = s.means[used]
    s.scales = s.scales[used]
    s.rotmats = s.rotmats[used]
    s.opacity = s.opacity[used]
    s.rgb = None
    s.in_idx = inv

    for k in ("tokens", "token_xyz", "token_global"):
        if k in s.extra:
            s.extra[k] = s.extra[k][:n_tok].clone()

    return s


_FIELDS = ("R_native", "means", "scales", "rotmats", "opacity", "rgb", "in_idx", "gt_q", "gt_occ",
           "gt_nfree", "gt_minacc", "box_q", "box_nfree", "box_minacc")


def pack(samples, name):
    os.makedirs(PACK, exist_ok=True)
    f = os.path.join(PACK, name + ".pt")

    rows = []
    for s in samples:
        row = {}

        for k in _FIELDS:
            value = getattr(s, k)
            if value is not None:
                row[k] = value.cpu()

        for k, value in s.extra.items():
            if torch.is_tensor(value):
                row["x_" + k] = value.cpu()

        row["uid"] = s.uid
        row["cat"] = s.cat
        row["n_views"] = s.n_views
        row["min_free_views"] = s.min_free_views

        rows.append(row)

    torch.save(rows, f)
    return f


def unpack(name, device="cuda", tokens=True, every=1):
    rows = torch.load(os.path.join(PACK, name + ".pt"), mmap=True, weights_only=False)
    rows = rows[::every]

    out = []
    for r in rows:
        fields = {}
        for k in _FIELDS:
            if k in r:
                fields[k] = r[k].to(device)
            else:
                fields[k] = None

        s = Sample(
            uid=r["uid"],
            cat=r["cat"],
            n_views=r["n_views"],
            min_free_views=r["min_free_views"],
            **fields,
        )

        if tokens:
            for k, value in r.items():
                if k.startswith("x_"):
                    s.extra[k[2:]] = value.to(device)

        out.append(s)

    return out
