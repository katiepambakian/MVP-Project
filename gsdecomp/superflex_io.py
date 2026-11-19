from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import torch
from omegaconf import OmegaConf

from . import paths

warnings.filterwarnings("ignore", category=FutureWarning)
if paths.SUPERFLEX_REPO not in sys.path:
    sys.path.insert(0, paths.SUPERFLEX_REPO)

from superflex.superflex import SuperFlex
from superflex.utils.predictions_handler import PredictionHandler

R_ZUP_TO_YUP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)

MAX_PRIMS = 16


def load_model(name: str = "superflex", device: str = "cuda"):
    folder = paths.superflex_ckpt(name)
    cfg = OmegaConf.load(os.path.join(folder, "config.yaml"))
    key = "superflex" if "superflex" in cfg else "superdec"

    model = SuperFlex(cfg[key]).to(device)
    ckpt = torch.load(os.path.join(folder, "ckpt.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return model


def normalize_batch(points: torch.Tensor):
    t = points.mean(1)
    p = points - t[:, None]
    s = 2 * p.abs().amax(dim=(1, 2)).clamp(min=1e-4)
    return p / s[:, None, None], t, s


def transform_outdict(out: dict, R=None, t=None, s=None) -> dict:
    B = out["scale"].shape[0]
    dev, dt = out["scale"].device, out["scale"].dtype

    if s is not None:
        s = torch.as_tensor(s, device=dev, dtype=dt).reshape(-1).expand(B)
        out["scale"] = out["scale"] * s[:, None, None]
        out["trans"] = out["trans"] * s[:, None, None]
        if "bending_k" in out:
            out["bending_k"] = out["bending_k"] / s[:, None, None]

    if R is not None:
        R = torch.as_tensor(R, device=dev, dtype=dt)
        R = R.expand(B, 3, 3) if R.dim() == 2 else R
        out["trans"] = torch.einsum("bij,bpj->bpi", R, out["trans"])
        out["rotate"] = torch.einsum("bij,bpjk->bpik", R, out["rotate"])

    if t is not None:
        t = torch.as_tensor(t, device=dev, dtype=dt).reshape(-1, 3).expand(B, 3)
        out["trans"] = out["trans"] + t[:, None]

    return out


@torch.no_grad()
def predict(
    model,
    points,
    normalize: bool = True,
    z_up: bool = False,
    batch_size: int = 64,
    device: str = "cuda",
):
    pts_all = torch.as_tensor(np.asarray(points), dtype=torch.float32)
    outs, elapsed = [], 0.0
    Rz = torch.from_numpy(R_ZUP_TO_YUP).to(device)

    for i in range(0, pts_all.shape[0], batch_size):
        p = pts_all[i:i + batch_size].to(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        if z_up:
            p = p @ Rz.T
        if normalize:
            pn, tr, sc = normalize_batch(p)
        else:
            pn, tr, sc = p, None, None

        out = model(pn)
        out = {k: v for k, v in out.items() if torch.is_tensor(v)}
        out = transform_outdict(out, s=sc, t=tr)
        if z_up:
            out = transform_outdict(out, R=Rz.T)

        torch.cuda.synchronize()
        elapsed += time.perf_counter() - t0
        outs.append({k: v.cpu() for k, v in out.items()})

    merged = {k: torch.cat([o[k] for o in outs], 0) for k in outs[0]}
    return merged, elapsed / max(pts_all.shape[0], 1)


def to_handler(outdict: dict, points, names) -> PredictionHandler:
    out = {k: v.clone() for k, v in outdict.items()}
    pts = torch.as_tensor(np.asarray(points), dtype=torch.float32)

    h = PredictionHandler.from_outdict(out, pts, np.asarray(names))
    h.exist = h.exist.reshape(h.exist.shape[0], -1, 1).astype(np.float32)
    return h


def copy_handler(h: PredictionHandler) -> PredictionHandler:
    keys = [
        "names", "pc", "assign_matrix", "scale", "rotation", "translation", "exponents",
        "exist", "tapering", "bending",
    ]
    return PredictionHandler({k: np.array(getattr(h, k), copy=True) for k in keys})


def select_handler(h: PredictionHandler, idx) -> PredictionHandler:
    keys = [
        "names", "pc", "assign_matrix", "scale", "rotation", "translation", "exponents",
        "exist", "tapering", "bending",
    ]
    return PredictionHandler({k: np.array(getattr(h, k)[idx], copy=True) for k in keys})


def concat_handlers(hs) -> PredictionHandler:
    keys = [
        "names", "pc", "assign_matrix", "scale", "rotation", "translation", "exponents",
        "exist", "tapering", "bending",
    ]
    return PredictionHandler({k: np.concatenate([getattr(h, k) for h in hs], 0) for k in keys})


def transform_handler(h: PredictionHandler, R=None, t=None, s: float = 1.0) -> PredictionHandler:
    h = copy_handler(h)
    R = np.eye(3, dtype=np.float32) if R is None else np.asarray(R, dtype=np.float32)
    t = np.zeros(3, dtype=np.float32) if t is None else np.asarray(t, dtype=np.float32)

    h.scale = h.scale * s
    h.translation = s * h.translation @ R.T + t
    h.rotation = np.einsum("ij,bpjk->bpik", R, h.rotation)
    h.bending[..., 0::2] = h.bending[..., 0::2] / s
    h.pc = s * h.pc @ R.T + t

    return h


def exist_mask(h: PredictionHandler) -> np.ndarray:
    return np.asarray(h.exist).reshape(h.scale.shape[0], -1) > 0.5


def n_primitives(h: PredictionHandler) -> np.ndarray:
    return exist_mask(h).sum(1)
