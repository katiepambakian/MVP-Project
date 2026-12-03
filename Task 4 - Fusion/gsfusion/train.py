import math
import os
import time
from dataclasses import dataclass, asdict, field

import numpy as np
import torch
import torch.nn.functional as tF
from omegaconf import OmegaConf

from gsdecomp import paths, superflex_io as sf
from . import carvefeat, data as D
from .attributes import KINDS, attribute_features
from .model import FusionNet

from superflex.loss.loss import IoULoss
from superflex.loss.utils import parametric_to_points_extended

TOKEN_DIMS = {"all": 1152, "last": 384, "mid": 384, "first": 384}
TOKEN_SLICE = {"all": slice(0, 1152), "first": slice(0, 384), "mid": slice(384, 768), "last": slice(768, 1152)}


@dataclass
class TrainConfig:
    name: str = "fusion"
    ckpt: str = "superflex"

    attrs: str = "cov12"
    tokens: str = "none"
    token_global: bool = False
    token_query: bool = True
    token_drop: float = 0.0

    head: bool = True
    head_carve: bool = True
    head_grid: bool = True
    head_local: bool = True
    head_sdf: bool = True
    head_hidden: int = 256
    head_dropout: float = 0.0
    head_ctx: int = 0
    ctx_dropout: float = 0.0

    epochs: int = 60
    batch_size: int = 16
    lr_pretrained: float = 1e-4
    lr_new: float = 1e-3
    weight_decay: float = 0.0
    warmup: float = 0.05
    augment: bool = True
    train_decoder: bool = True

    w_sf: float = 1.0
    sf_loss: dict = field(default_factory=dict)
    w_occ: float = 1.0
    w_distill: float = 0.0
    distill_exist: float = 0.1
    w_feat: float = 0.0

    n_sf_query: int = 20000
    n_head_query: int = 16384
    seed: int = 0

    def to_dict(self):
        return asdict(self)


def build_model(cfg, device="cuda"):
    base = sf.load_model(cfg.ckpt, device)

    token_dim = 0
    if cfg.tokens != "none":
        token_dim = TOKEN_DIMS[cfg.tokens]

    n_carve = 0
    if cfg.head_carve:
        n_carve = carvefeat.N_HEAD

    token_global = 0
    if cfg.token_global:
        token_global = 768

    net = FusionNet(
        base,
        n_attr=KINDS[cfg.attrs],
        token_dim=token_dim,
        head=cfg.head,
        n_carve=n_carve,
        head_grid=cfg.head_grid,
        head_local=cfg.head_local,
        head_sdf=cfg.head_sdf,
        head_hidden=cfg.head_hidden,
        head_dropout=cfg.head_dropout,
        token_global=token_global,
        head_ctx=cfg.head_ctx,
        ctx_dropout=cfg.ctx_dropout,
        token_query=cfg.token_query,
    )

    return net.to(device)


def superflex_loss(ckpt, overrides):
    cfg = OmegaConf.load(os.path.join(paths.superflex_ckpt(ckpt), "config.yaml")).loss
    cfg = OmegaConf.merge(cfg, overrides)

    return IoULoss(cfg)


def encode(net, cfg, inp):
    attrs = attribute_features(inp["scales"], inp["rotmats"], inp["opacity"], cfg.attrs)

    tok = None
    tok_xyz = None
    token_mask = None

    if cfg.tokens != "none":
        tok = inp["tokens"][..., TOKEN_SLICE[cfg.tokens]]
        tok_xyz = inp["token_xyz"]
        if "token_mask" in inp:
            token_mask = inp["token_mask"]

    token_global = None
    if cfg.token_global:
        token_global = inp["token_global"]

    return net.encode(inp["pts"], attrs, tok, tok_xyz, gauss=inp, token_global=token_global, token_mask=token_mask)


def _primitive_points(out, n_eta=8, n_omega=16):
    B = out["scale"].shape[0]
    N = out["scale"].shape[1]
    dev = out["scale"].device

    eta = -math.pi / 2 + math.pi * (torch.arange(n_eta, device=dev) + 0.5) / n_eta
    omega = -math.pi + 2 * math.pi * (torch.arange(n_omega, device=dev) + 0.5) / n_omega

    E, O = torch.meshgrid(eta, omega, indexing="ij")
    etas = E.reshape(1, 1, -1).expand(B, N, -1)
    omegas = O.reshape(1, 1, -1).expand(B, N, -1)

    return parametric_to_points_extended(
        out["trans"], out["rotate"], out["scale"], out["shape"], out["tapering"],
        out["bending_k"], out["bending_a"], etas, omegas,
    )


def distill_loss(out, teacher, w_exist=0.1):
    B = teacher["exist"].shape[0]
    exist = (teacher["exist"].reshape(B, -1) > 0.5).float()

    d = torch.cdist(_primitive_points(out), _primitive_points(teacher))
    to_teacher = d.min(dim=3).values.mean(dim=2)
    to_student = d.min(dim=2).values.mean(dim=2)
    cd = to_teacher + to_student

    geo = (exist * cd).sum() / exist.sum()

    p = out["exist"].reshape(exist.shape).clamp(1e-6, 1 - 1e-6)
    bce = tF.binary_cross_entropy(p, exist)

    return geo + w_exist * bce, geo


def _gather(batch, n, gen, dev, carve):
    q = []
    occ = []
    cv = []

    for s in batch:
        i = torch.randint(0, s.gt_q.shape[0], (n,), generator=gen, device=s.gt_q.device)

        q.append(s.gt_q[i])
        occ.append(s.gt_occ[i])
        if carve:
            cv.append(s.carve("gt", i))

    q = torch.stack(q).to(dev, non_blocking=True)
    occ = torch.stack(occ).to(dev, non_blocking=True)

    if carve:
        cv = torch.stack(cv).to(dev, non_blocking=True)
    else:
        cv = None

    return q, occ, cv


def train(net, samples, cfg, log=print, device="cuda", probe=None, probe_every=4):
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    loss_fn = superflex_loss(cfg.ckpt, cfg.sf_loss)

    teacher = None
    if cfg.w_distill > 0 or cfg.w_feat > 0:
        teacher = FusionNet(sf.load_model(cfg.ckpt, device), head=False).to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    if cfg.train_decoder:
        pre = net.pretrained_parameters()
    else:
        for p in net.pretrained_parameters():
            p.requires_grad_(False)
        for p in net.sf.point_encoder.parameters():
            p.requires_grad_(True)
        pre = list(net.sf.point_encoder.parameters())

    new = net.new_parameters()

    groups = [{"params": pre, "lr": cfg.lr_pretrained}]
    base_lrs = [cfg.lr_pretrained]
    if len(new) > 0:
        groups.append({"params": new, "lr": cfg.lr_new})
        base_lrs.append(cfg.lr_new)

    opt = torch.optim.Adam(groups, weight_decay=cfg.weight_decay)

    steps_per_epoch = len(samples) // cfg.batch_size
    total = cfg.epochs * steps_per_epoch
    warmup_steps = cfg.warmup * total
    n_var = samples[0].in_idx.shape[0]

    history = []
    step = 0
    t0 = time.time()

    net.train()
    for epoch in range(cfg.epochs):
        order = rng.permutation(len(samples))
        acc = {}

        for b in range(steps_per_epoch):
            batch = []
            for i in order[b * cfg.batch_size:(b + 1) * cfg.batch_size]:
                batch.append(samples[i])
            B = len(batch)

            w = 1.0
            if step + 1 < warmup_steps:
                w = (step + 1) / warmup_steps
            scale = w * 0.5 * (1 + math.cos(math.pi * step / total))

            for g, lr in zip(opt.param_groups, base_lrs):
                g["lr"] = lr * scale

            T = None
            if cfg.augment:
                T = D.random_similarity(B, device, gen)

            variant = rng.integers(0, n_var, B).tolist()
            inp = D.make_inputs(batch, variant, T, device)

            if cfg.token_drop > 0 and cfg.tokens != "none":
                keep = torch.rand(B, device=device, generator=gen) >= cfg.token_drop
                inp["token_mask"] = keep.float()

            enc = encode(net, cfg, inp)
            out = net.decode(enc)

            q, occ, _ = _gather(batch, cfg.n_sf_query, gen, device, False)
            if T is not None:
                q = D.apply_points(T, q)

            target = {
                "points": inp["pts"],
                "normals": torch.zeros_like(inp["pts"]),
                "points_iou": q,
                "occupancies": occ,
            }
            l_sf, parts = loss_fn(target, out)

            loss = cfg.w_sf * l_sf
            logs = {"sf": l_sf.item(), "iou": parts["iou"], "prims": parts["expected_prim_num"]}

            if teacher is not None:
                clean = []
                for s in batch:
                    surf = s.extra["surf"]
                    i = torch.randint(0, surf.shape[0], (D.N_POINTS,), generator=gen, device=device)
                    clean.append(surf[i])
                clean = torch.stack(clean)

                if T is not None:
                    clean = D.apply_points(T, clean)

                with torch.no_grad():
                    t_enc = teacher.encode(clean)
                    t_out = teacher.decode(t_enc)

                if cfg.w_distill > 0:
                    l_dis, geo = distill_loss(out, t_out, cfg.distill_exist)
                    loss = loss + cfg.w_distill * l_dis
                    logs["distill"] = geo.item()

                if cfg.w_feat > 0:
                    near = torch.cdist(inp["pts"], clean).argmin(dim=2)
                    batch_idx = torch.arange(B, device=device)[:, None]
                    t_feats = t_enc["feats"][batch_idx, near]

                    l_feat = tF.mse_loss(enc["feats"], t_feats)
                    loss = loss + cfg.w_feat * l_feat
                    logs["feat"] = l_feat.item()

            if net.occ_head is not None and cfg.w_occ > 0:
                q, occ, carve = _gather(batch, cfg.n_head_query, gen, device, cfg.head_carve)
                if T is not None:
                    q = D.apply_points(T, q)

                logit = net.occupancy_logits(enc, q, carve, out)
                l_occ = tF.binary_cross_entropy_with_logits(logit, occ.float())

                loss = loss + cfg.w_occ * l_occ
                logs["occ"] = l_occ.item()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            step += 1

            for k, v in logs.items():
                if k not in acc:
                    acc[k] = 0.0
                acc[k] += float(v) / steps_per_epoch

        history.append(acc)

        last = epoch == cfg.epochs - 1
        probed = probe is not None and ((epoch + 1) % probe_every == 0 or last)

        if probed:
            net.eval()
            for k, v in probe(net).items():
                acc["val_" + k] = v
            net.train()

        if epoch == 0 or (epoch + 1) % 5 == 0 or last or probed:
            msg = " ".join(f"{k} {v:.4f}" for k, v in acc.items())
            log(f"[{cfg.name}] epoch {epoch + 1:3d}/{cfg.epochs} {msg} ({time.time() - t0:.0f}s)")

    net.eval()
    return {"history": history, "seconds": time.time() - t0}


@torch.no_grad()
def head_probs(net, cfg, enc, out, q, carve, chunk=25000):
    p = []

    for a in range(0, q.shape[1], chunk):
        c = None
        if carve is not None:
            c = carve[:, a:a + chunk]

        logit = net.occupancy_logits(enc, q[:, a:a + chunk], c, out)
        p.append(torch.sigmoid(logit))

    return torch.cat(p, dim=1)


def _turn(B, angle, device):
    c = math.cos(angle)
    s = math.sin(angle)

    R = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=device).repeat(B, 1, 1)

    return {"R": R, "s": torch.ones(B, device=device), "t": torch.zeros(B, 3, device=device)}


@torch.no_grad()
def predict(net, samples, cfg, batch_size=8, gt_points=False, box_points=True, device="cuda", tta=(1, 1),
            tokens="on"):
    net.eval()

    if cfg.tokens == "none" or tokens == "on":
        states = [1.0]
    elif tokens == "off":
        states = [0.0]
    else:
        states = [1.0, 0.0]

    views = []
    for m in states:
        for v in range(tta[0]):
            for k in range(tta[1]):
                views.append((v, k, m))

    outs = []
    pts_all = []
    p_box = []
    p_gt = []
    seconds = 0.0

    for b in range(0, len(samples), batch_size):
        batch = samples[b:b + batch_size]
        B = len(batch)

        boxed = net.occ_head is not None and box_points and batch[0].box_q is not None
        gted = net.occ_head is not None and gt_points

        c_box = None
        c_gt = None

        if boxed:
            q_box = torch.stack([s.box_q for s in batch]).to(device, non_blocking=True)
            if cfg.head_carve:
                c_box = torch.stack([s.carve("box") for s in batch]).to(device, non_blocking=True)

        if gted:
            q_gt = torch.stack([s.gt_q for s in batch]).to(device, non_blocking=True)
            if cfg.head_carve:
                c_gt = torch.stack([s.carve("gt") for s in batch]).to(device, non_blocking=True)

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        acc_box = 0.0
        acc_gt = 0.0

        for n, (v, k, m) in enumerate(views):
            T = None
            if k > 0:
                T = _turn(B, 2 * math.pi * k / tta[1], device)

            inp = D.make_inputs(batch, v, T, device)
            if m != 1.0:
                inp["token_mask"] = torch.full((B,), m, device=device)

            enc = encode(net, cfg, inp)
            out = net.decode(enc)

            if n == 0:
                out0 = out
                pts0 = inp["pts"]

            if net.occ_head is None:
                break

            if boxed:
                q = q_box
                if T is not None:
                    q = D.apply_points(T, q_box)
                acc_box = acc_box + head_probs(net, cfg, enc, out, q, c_box)

            if gted:
                q = q_gt
                if T is not None:
                    q = D.apply_points(T, q_gt)
                acc_gt = acc_gt + head_probs(net, cfg, enc, out, q, c_gt)

        torch.cuda.synchronize()
        seconds += time.perf_counter() - t0

        if boxed:
            p_box.append((acc_box / len(views)).cpu())
        if gted:
            p_gt.append((acc_gt / len(views)).cpu())

        row = {}
        for name, value in out0.items():
            if torch.is_tensor(value):
                row[name] = value.cpu()

        outs.append(row)
        pts_all.append(pts0.cpu())

    merged = {}
    for name in outs[0]:
        merged[name] = torch.cat([o[name] for o in outs], 0)

    res = {
        "out": merged,
        "points": torch.cat(pts_all, 0).numpy(),
        "p_box": None,
        "p_gt": None,
        "forward_s": seconds / len(samples),
    }

    if len(p_box) > 0:
        res["p_box"] = torch.cat(p_box, 0).numpy()
    if len(p_gt) > 0:
        res["p_gt"] = torch.cat(p_gt, 0).numpy()

    return res


def save(net, cfg, path, train_seconds):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    ckpt = {"config": cfg.to_dict(), "state": net.state_dict(), "train_seconds": train_seconds}
    torch.save(ckpt, path)


def load(path, device="cuda"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    cfg = TrainConfig(**ckpt["config"])
    net = build_model(cfg, device)
    net.load_state_dict(ckpt["state"])

    return net.eval(), cfg
