from __future__ import annotations

import os
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import torch

from . import carving, metrics, objects, paths, sampling
from . import superflex_io as sf
from .gaussians import GaussianCloud
from .refine import RefineConfig, refine as run_refine, N_QUERY

N_POINTS = 4096


@dataclass
class Attrs:
    covariance: bool = True
    opacity: bool = True

    def view(self, g: GaussianCloud, point_radius: float | None = None) -> GaussianCloud:
        scales, quats, opacity = g.scales, g.quats, g.opacity

        if not self.covariance:
            r = point_radius if point_radius is not None else nn_radius(g.means)
            scales = np.full_like(g.scales, r)
            quats = np.tile(np.array([[1, 0, 0, 0]], dtype=np.float32), (len(g), 1))
        if not self.opacity:
            opacity = np.full_like(g.opacity, 0.999)

        return GaussianCloud(g.means, scales, quats, opacity, g.rgb)


@dataclass
class InputConfig:
    kind: str = "centres"
    centre_mode: str = "fps"
    opacity_min: float = 0.0
    alpha_th: float = 0.3
    n_raw: int = 65536
    weight: str = "area"


@dataclass
class OccConfig:
    kind: str = "carve"
    method: str = "transmittance"
    n_views: int = 96
    elev: tuple = (-15.0, 90.0)
    res: int = 256
    margin: float = 0.008
    tau: float = 0.5
    n_slices: int = 256
    margin_px: float = 3.0
    min_free_views: int = 2
    padding: float = 0.1
    point_radius_factor: float = 4.0


@dataclass
class MethodConfig:
    name: str
    ckpt: str = "superflex"
    normalize: bool = False
    input: InputConfig = field(default_factory=InputConfig)
    refine: RefineConfig | None = None
    occ: OccConfig = field(default_factory=OccConfig)
    surf: str = "input"
    surf_weight: str = "uniform"
    normal_conf: str = "planarity"
    attrs: Attrs = field(default_factory=Attrs)
    seed: int = 0

    def to_dict(self):
        return asdict(self)


def nn_radius(x: np.ndarray, max_points: int = 20000) -> float:
    xt = torch.from_numpy(np.ascontiguousarray(x)).float().cuda()
    return carving.median_nn_distance(xt, max_points)


@dataclass
class ObjectData:
    rec: dict
    g: GaussianCloud
    ref: dict | None = None
    ref_raw: dict | None = None
    parts: dict | None = None


def _with_fps(ref: dict, seed: int = 0) -> dict:
    sel = sampling.fps_numpy(ref["points"], N_POINTS, seed=seed)
    ref["points4096"], ref["normals4096"] = ref["points"][sel], ref["normals"][sel]
    return ref


def load_object(rec: dict, cache: bool = True) -> ObjectData:
    g = objects.gaussians(rec)
    d = ObjectData(rec=rec, g=g, parts=objects.parts(rec))

    if rec.get("has_occnet"):
        f = os.path.join(paths.OUTPUTS, "cache", "ref", objects.uid(rec) + ".npz")
        if cache and os.path.exists(f):
            z = np.load(f)
            d.ref = {k[3:]: z[k] for k in z.files if k.startswith("dd_")}
            d.ref_raw = {k[4:]: z[k] for k in z.files if k.startswith("raw_")}
        else:
            d.ref = _with_fps(objects.reference(rec, dedilate=True))
            d.ref_raw = _with_fps(objects.reference(rec, dedilate=False))
            if cache:
                paths.ensure(os.path.dirname(f))
                np.savez_compressed(
                    f,
                    **{"dd_" + k: v for k, v in d.ref.items()},
                    **{"raw_" + k: v for k, v in d.ref_raw.items()},
                )

    return d


def load_objects(recs, verbose: bool = True, workers: int = 8) -> list:
    from concurrent.futures import ThreadPoolExecutor

    out = []
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i, d in enumerate(ex.map(load_object, recs)):
            out.append(d)
            if verbose and (i + 1) % 100 == 0:
                print(
                    f"[data] loaded {i + 1}/{len(recs)} objects ({time.time() - t0:.0f}s)",
                    flush=True,
                )

    return out


def make_input(d: ObjectData, cfg: MethodConfig) -> dict:
    ic = cfg.input
    out = {"normals": None, "gidx": None}

    if ic.kind == "centres":
        pts, gidx = sampling.sample_centres(
            d.g, N_POINTS, ic.centre_mode, ic.opacity_min, cfg.seed
        )
        out.update(points=pts, gidx=gidx)
    elif ic.kind == "footprint":
        g = cfg.attrs.view(d.g)
        pts, nrm, gidx = sampling.sample_footprint(
            g, N_POINTS, ic.n_raw, ic.alpha_th, cfg.seed, ic.weight
        )
        out.update(points=pts, normals=nrm if cfg.attrs.covariance else None, gidx=gidx)
    elif ic.kind in ("reference", "reference_raw"):
        ref = d.ref if ic.kind == "reference" else d.ref_raw
        out.update(points=ref["points4096"], normals=ref["normals4096"])
    else:
        raise ValueError(ic.kind)

    return out


def make_surface(d: ObjectData, cfg: MethodConfig, inp: dict) -> dict:
    if cfg.surf == "input":
        s = dict(inp)
    elif cfg.surf == "centres":
        pts, gidx = sampling.sample_centres(d.g, N_POINTS, "fps", 0.0, cfg.seed)
        s = {"points": pts, "normals": None, "gidx": gidx}
    elif cfg.surf == "footprint":
        g = cfg.attrs.view(d.g)
        pts, nrm, gidx = sampling.sample_footprint(
            g, N_POINTS, cfg.input.n_raw, cfg.input.alpha_th, cfg.seed
        )
        s = {"points": pts, "normals": nrm if cfg.attrs.covariance else None, "gidx": gidx}
    else:
        raise ValueError(cfg.surf)

    gidx = s.get("gidx")
    s["weights"] = None
    if gidx is not None and cfg.surf_weight == "opacity" and cfg.attrs.opacity:
        s["weights"] = d.g.opacity[gidx]

    s["colors"] = d.g.rgb[gidx] if gidx is not None else None

    s["normal_conf"] = None
    if gidx is not None and s.get("normals") is not None and cfg.normal_conf == "planarity":
        s["normal_conf"] = d.g.planarity()[gidx]

    return s


def make_occupancy(d: ObjectData, cfg: MethodConfig) -> dict:
    oc = cfg.occ
    t0 = time.perf_counter()
    if oc.kind in ("reference", "reference_raw"):
        ref = d.ref if oc.kind == "reference" else d.ref_raw
        return {"query": ref["query"], "occ": ref["occ"], "seconds": 0.0}

    lo, hi = d.g.bbox()
    query = carving.box_queries(lo, hi, N_QUERY, oc.padding, seed=cfg.seed)
    if oc.kind == "none":
        return {"query": query, "occ": np.zeros(N_QUERY, dtype=bool), "seconds": 0.0}

    radius = None if cfg.attrs.covariance else oc.point_radius_factor * nn_radius(d.g.means)
    g = cfg.attrs.view(d.g, radius)
    occ = carving.object_pseudo_occupancy(
        g,
        query,
        n_views=oc.n_views,
        elev_deg=tuple(oc.elev),
        up_axis="y",
        res=oc.res,
        min_free_views=oc.min_free_views,
        margin=oc.margin,
        tau=oc.tau,
        n_slices=oc.n_slices,
        method=oc.method,
        margin_px=oc.margin_px,
    )
    torch.cuda.synchronize()
    return {"query": query, "occ": occ, "seconds": time.perf_counter() - t0}


_models = {}


def get_model(name: str):
    if name not in _models:
        _models[name] = sf.load_model(name)
    return _models[name]


def run_method(data: list, cfg: MethodConfig, verbose: bool = False):
    timing = {}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    inputs = [make_input(d, cfg) for d in data]
    torch.cuda.synchronize()
    timing["input_s"] = (time.perf_counter() - t0) / len(data)

    pts = np.stack([i["points"] for i in inputs])
    out, timing["forward_s"] = sf.predict(get_model(cfg.ckpt), pts, normalize=cfg.normalize)
    handler = sf.to_handler(out, pts, [objects.uid(d.rec) for d in data])
    timing["peak_mem_forward_gb"] = torch.cuda.max_memory_allocated() / 1e9

    timing["occupancy_s"] = timing["surface_s"] = timing["refine_s"] = 0.0
    timing["peak_mem_refine_gb"] = 0.0
    if cfg.refine is not None:
        t0 = time.perf_counter()
        surfs = [make_surface(d, cfg, i) for d, i in zip(data, inputs)]
        torch.cuda.synchronize()
        timing["surface_s"] = (
            0.0 if cfg.surf == "input" else (time.perf_counter() - t0) / len(data)
        )

        occs = [make_occupancy(d, cfg) for d in data]
        timing["occupancy_s"] = float(np.mean([o["seconds"] for o in occs]))

        need_n = cfg.refine.w_normal > 0
        need_c = cfg.refine.w_app > 0
        has_w = surfs[0]["weights"] is not None
        has_conf = need_n and surfs[0]["normal_conf"] is not None
        handler, st = run_refine(
            handler,
            [s["points"] for s in surfs],
            [o["query"] for o in occs],
            [o["occ"] for o in occs],
            cfg.refine,
            surf_weights=[s["weights"] for s in surfs] if has_w else None,
            surf_normals=[s["normals"] for s in surfs] if need_n else None,
            normal_conf=[s["normal_conf"] for s in surfs] if has_conf else None,
            surf_colors=[s["colors"] for s in surfs] if need_c else None,
            verbose=verbose,
        )
        timing["refine_s"] = st["sec_per_object"]
        timing["peak_mem_refine_gb"] = st["peak_mem_gb"]

    timing["total_s"] = sum(
        timing[k]
        for k in ("input_s", "forward_s", "surface_s", "occupancy_s", "refine_s")
    )
    timing["peak_mem_gb"] = max(timing["peak_mem_forward_gb"], timing["peak_mem_refine_gb"])
    return handler, timing


def evaluate(data: list, handler, workers: int = 16) -> list:
    from concurrent.futures import ThreadPoolExecutor

    rows = [
        {"uid": objects.uid(d.rec), "cat": d.rec["cat"], "name": d.rec["name"]}
        for d in data
    ]
    nprim = sf.n_primitives(handler)
    for b, r in enumerate(rows):
        r["num_primitives"] = int(nprim[b])

    idx = [b for b, d in enumerate(data) if d.ref is not None]
    for tag, key in (("", "ref"), ("raw_", "ref_raw")):
        for s in range(0, len(idx), 32):
            sub = idx[s:s + 32]
            refs = [getattr(data[b], key) for b in sub]
            iou = metrics.volume_iou(
                handler,
                sub,
                np.stack([r["query"] for r in refs]),
                np.stack([r["occ"] for r in refs]),
            )
            for b, v in zip(sub, iou):
                rows[b][tag + "iou"] = float(v)

    names = (
        ("chamfer-L1", "cd_l1"),
        ("chamfer-L2", "cd_l2"),
        ("f-score", "fscore"),
        ("completeness", "completeness"),
        ("accuracy", "accuracy"),
        ("normals", "normal_consistency"),
    )

    def surf(b):
        d, out = data[b], {}
        pts, nrm = metrics.sample_assembly(handler, b, N_POINTS, seed=b)
        if len(pts) == 0:
            return b, out

        for tag, ref in (("", d.ref), ("raw_", d.ref_raw)):
            if ref is not None:
                m = metrics.surface_scores(pts, nrm, ref["points4096"], ref["normals4096"])
                out.update({tag + k_dst: m[k_src] for k_src, k_dst in names})

        if d.parts is not None:
            out["part_cd_l1"] = metrics.surface_scores(
                pts[:len(d.parts["points"])],
                nrm[:len(d.parts["points"])],
                d.parts["points"],
                d.parts["normals"],
            )["chamfer-L1"]

        return b, out

    with ThreadPoolExecutor(workers) as ex:
        for b, out in ex.map(surf, range(len(data))):
            rows[b].update(out)

    return rows
