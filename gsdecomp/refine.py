from __future__ import annotations

import gc
import time
from dataclasses import dataclass, asdict
from types import SimpleNamespace

import numpy as np
import torch

from . import superflex_io as sf
from superflex.optimization import SuperQOptimization

N_QUERY = 100_000
N_SURF = 4096


@dataclass
class RefineConfig:
    iters: int = 1000
    batch_size: int = 32

    tapering: bool = True
    bending: bool = True
    reorient: bool = False
    pruning: bool = True

    w_iou: float = 1.0
    w_sdf: float = 1.0
    w_bbox: float = 1.0
    w_overlap: float = 1.0
    w_normal: float = 0.0
    w_app: float = 0.0
    w_free: float = 0.0
    w_cd: float = 0.0

    cd_samples: int = 200
    cd_resample: int = 25
    inside_slope: float = 0.01
    recenter: bool = False
    surf_truncation: float = 0.05
    fd_step: float = 0.01
    app_tau: float = 0.02
    lr_scale: float = 1.0

    def tag(self) -> str:
        return "_".join(f"{k}={v}" for k, v in asdict(self).items())


class GaussianAwareRefiner(SuperQOptimization):
    def __init__(
        self, pred_handler, indices, surf_points, query_points, occupancy,
        cfg: RefineConfig, surf_weights=None, surf_normals=None, normal_conf=None,
        surf_colors=None, query_weights=None, device: str = "cuda",
    ):
        t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=device)

        ext = {
            "points": [t(p) for p in surf_points],
            "points_iou": [t(q) for q in query_points],
            "occupancies": [t(o, torch.bool) for o in occupancy],
        }
        base_cfg = SimpleNamespace(
            tapering=cfg.tapering, bending=cfg.bending, reorient=cfg.reorient,
            pruning=cfg.pruning, w_sdf=cfg.w_sdf, w_bbox=cfg.w_bbox,
            w_overlap=cfg.w_overlap,
        )

        object.__setattr__(self, "_recenter", bool(cfg.recenter))
        super().__init__(
            pred_handler=pred_handler, indices=indices, device=device,
            external_data=ext, cfg=base_cfg,
        )
        self.rcfg = cfg
        B = len(indices)

        w = (
            torch.ones(B, N_SURF, device=device)
            if surf_weights is None
            else t(np.stack(surf_weights))
        )
        self.surf_w = w / w.mean(dim=1, keepdim=True).clamp(min=1e-8)
        self.query_w = None if query_weights is None else t(np.stack(query_weights))

        self.normals = None
        if cfg.w_normal > 0:
            assert surf_normals is not None, "the normal term needs splat normals"
            n = torch.nn.functional.normalize(t(np.stack(surf_normals)), dim=-1)
            self.normals = n

            c = (
                torch.ones(B, N_SURF, device=device)
                if normal_conf is None
                else t(np.stack(normal_conf))
            )
            self.normal_w = self.surf_w * c

            a = torch.linalg.cross(n, torch.tensor([1.0, 0.0, 0.0], device=device).expand_as(n))
            bad = a.norm(dim=-1, keepdim=True) < 1e-3
            a = torch.where(
                bad,
                torch.linalg.cross(n, torch.tensor([0.0, 1.0, 0.0], device=device).expand_as(n)),
                a,
            )
            t1 = torch.nn.functional.normalize(a, dim=-1)
            t2 = torch.linalg.cross(n, t1)

            surf = self.points[:, self.M_points_iou:]
            h = cfg.fd_step
            self.fd_points = torch.cat(
                [
                    surf + h * n, surf - h * n,
                    surf + h * t1, surf - h * t1,
                    surf + h * t2, surf - h * t2,
                ],
                dim=1,
            )

        self.colors = None
        if cfg.w_app > 0:
            assert surf_colors is not None, "the appearance term needs splat colours"
            self.colors = t(np.stack(surf_colors))

        if cfg.w_cd > 0:
            from superflex.loss.sampler import EqualDistanceSamplerSQ

            self._cd_sampler = EqualDistanceSamplerSQ(
                n_samples=cfg.cd_samples, D_eta=0.05, D_omega=0.05
            )
            self._cd_step, self._cd_angles = 0, None

    def _surface_points(self):
        from superflex.loss.utils import parametric_to_points_extended

        if self._cd_angles is None or self._cd_step % self.rcfg.cd_resample == 0:
            with torch.no_grad():
                etas, omegas = self._cd_sampler.sample_on_batch(
                    self.scale().detach().cpu().numpy().astype(np.float32),
                    self.exponents().detach().cpu().numpy().astype(np.float32),
                )

            etas = np.clip(etas, -np.pi / 2 + 1e-3, np.pi / 2 - 1e-3)
            etas = np.where(np.abs(etas) < 1e-3, 1e-3, etas)
            k = np.round(omegas / (np.pi / 2))
            omegas = np.where(
                np.abs(omegas - k * np.pi / 2) < 1e-3,
                k * np.pi / 2 + 1e-3,
                omegas,
            )
            self._cd_angles = (
                self.translation.new_tensor(etas),
                self.translation.new_tensor(omegas),
            )
        self._cd_step += 1

        zeros = lambda n: torch.zeros(
            *self.translation.shape[:2], n, device=self.translation.device
        )
        tap = self.tapering() if self.enable_tapering else zeros(2)
        kb, alpha = self.bending() if self.enable_bending else (zeros(3), zeros(3))

        return parametric_to_points_extended(
            self.translation, self.rotation(), self.scale(), self.exponents(),
            tap, kb, alpha, *self._cd_angles,
        )

    @torch.no_grad()
    def normalize(self):
        if not self._recenter:
            return super().normalize()

        surf = self.points[:, -self.M_points_surf:]
        translation = surf.mean(dim=1)
        scale = 2 * (surf - translation[:, None]).abs().amax(dim=(1, 2)).clamp(min=1e-6)

        self.points = (self.points - translation[:, None]) / scale.view(-1, 1, 1)
        self.normalization_translation = translation
        self.normalization_scale = scale

        self.translation.data = (
            (self.translation.data - translation[:, None]) / scale.view(-1, 1, 1)
        )
        new_s = self.scale() / scale.view(-1, 1, 1)
        self.raw_scale.data = torch.log(torch.clamp(new_s - self.minS, min=1e-6))
        return translation, scale

    def forward(self):
        all_sdfs = self.sdf_batch(self.points.transpose(1, 2).contiguous())
        mask = self.exist_mask.unsqueeze(-1).expand_as(all_sdfs)
        all_sdfs = all_sdfs.masked_fill(~mask, float("inf"))

        tau = 0.01
        min_sdf = -tau * torch.logsumexp(-all_sdfs / tau, dim=1)

        indicator = torch.sigmoid(-(all_sdfs + self.truncation) / 1e-3)
        overlap = torch.relu(indicator.sum(dim=1) - 1)

        out = {
            "sdfs": min_sdf,
            "overlap": overlap,
            "all_surf": all_sdfs[:, :, self.M_points_iou:],
        }
        if self.normals is not None:
            out["fd"] = self.sdf_batch(self.fd_points.transpose(1, 2).contiguous())
        return out

    def compute_losses(self, fo):
        cfg = self.rcfg
        sdfs, overlap = fo["sdfs"], fo["overlap"]

        pred = torch.sigmoid(-sdfs[:, :self.M_points_iou] / 1e-3)
        gt = self.occupancies.float()
        if self.query_w is not None:
            inter = (self.query_w * pred * gt).sum(1)
            union = (self.query_w * (pred + gt - pred * gt)).sum(1)
        else:
            inter = (pred * gt).sum(1)
            union = (pred + gt - pred * gt).sum(1)
        iou = inter / union.clamp(min=1.0)
        L_iou = -torch.log(iou + 1e-6)

        s = cfg.surf_truncation * torch.tanh(sdfs[:, self.M_points_iou:] / cfg.surf_truncation)
        per_pt = torch.where(s > 0, s, -cfg.inside_slope * s)
        L_sdf = 16 * (self.surf_w * per_pt).sum(1) / self.surf_w.sum(1)

        poles = self.poles()
        viol = torch.relu(self.bbox_min - poles) + torch.relu(poles - self.bbox_max)
        L_bbox = (torch.linalg.norm(viol, dim=-1) * self.exist_mask.unsqueeze(-1)).sum(2).mean(1)

        L_overlap = 1e-1 * overlap.mean(1)

        loss = (
            cfg.w_iou * L_iou
            + cfg.w_sdf * L_sdf
            + cfg.w_bbox * L_bbox
            + cfg.w_overlap * L_overlap
        )
        parts = {"iou": iou, "sdf": L_sdf, "bbox": L_bbox, "overlap": L_overlap}

        if cfg.w_free > 0:
            wf = (1.0 - gt) if self.query_w is None else (1.0 - gt) * self.query_w
            L_free = (wf * pred).sum(1) / wf.sum(1).clamp(min=1.0)
            loss = loss + cfg.w_free * L_free
            parts["free"] = L_free

        all_surf = fo["all_surf"]
        if self.normals is not None:
            k = all_surf.argmin(dim=1, keepdim=True)
            Ms = all_surf.shape[2]

            fd = fo["fd"].masked_fill(~self.exist_mask.unsqueeze(-1), 0.0)
            fd = torch.gather(
                fd.reshape(fd.shape[0], fd.shape[1], 6, Ms),
                1,
                k.unsqueeze(2).expand(-1, -1, 6, -1),
            ).squeeze(1)
            gn, g1, g2 = fd[:, 0] - fd[:, 1], fd[:, 2] - fd[:, 3], fd[:, 4] - fd[:, 5]
            sin2 = (g1 ** 2 + g2 ** 2) / (gn ** 2 + g1 ** 2 + g2 ** 2 + 1e-10)

            near = (all_surf.min(dim=1).values.abs() < self.truncation).float()
            wn = self.normal_w * near
            L_normal = (wn * sin2).sum(1) / wn.sum(1).clamp(min=1e-6)

            loss = loss + cfg.w_normal * L_normal
            parts["normal"] = L_normal

        if cfg.w_cd > 0:
            P = self._surface_points()
            K = P.shape[2]
            surf = self.points[:, self.M_points_iou:]
            d = torch.cdist(P.reshape(P.shape[0], -1, 3), surf)
            ex = self.exist_mask[:, :, None].expand(-1, -1, K).reshape(P.shape[0], -1)

            L_acc = (d.min(dim=2).values * ex).sum(1) / ex.sum(1).clamp(min=1)
            comp = d.masked_fill(~ex[:, :, None], 1e3).min(dim=1).values
            L_comp = (self.surf_w * comp).sum(1) / self.surf_w.sum(1)
            L_cd = 16 * (L_acc + L_comp)

            loss = loss + cfg.w_cd * L_cd
            parts["cd"] = L_cd

        if self.colors is not None:
            a = torch.softmax(-all_surf / cfg.app_tau, dim=1)
            a = a * self.surf_w.unsqueeze(1)
            mass = a.sum(2, keepdim=True).clamp(min=1e-6)
            mean_c = torch.einsum("bnm,bmc->bnc", a, self.colors) / mass

            d2 = ((self.colors.unsqueeze(1) - mean_c.unsqueeze(2)) ** 2).sum(-1)
            L_app = (a * d2).sum((1, 2)) / a.sum((1, 2)).clamp(min=1e-6)

            loss = loss + cfg.w_app * L_app
            parts["app"] = L_app

        return loss, parts

    def get_param_groups(self):
        groups = super().get_param_groups()
        for g in groups:
            g["lr"] = g["lr"] * self.rcfg.lr_scale
        return groups

    @torch.no_grad()
    def update_handler(self, denormalize: bool = True, compute_meshes: bool = False):
        if self.enable_pruning:
            prune_mask = self.prune()
            keep_any = (self.exist_mask & ~prune_mask).any(dim=1, keepdim=True)
            prune_mask = prune_mask & keep_any
            self.exist_mask &= ~prune_mask
            prune_mask = prune_mask.cpu().numpy()

        S, E, Rm, T = self.scale(), self.exponents(), self.rotation(), self.translation
        TP = self.tapering()
        kb, alpha = self.bending()

        for i, idx in enumerate(self.indices):
            if self.enable_pruning:
                self.pred_handler.exist[idx][prune_mask[i]] = 0.0

            mask = self.exist_mask[i].cpu().numpy()
            if not mask.any():
                continue

            ns = float(self.normalization_scale[i]) if denormalize else 1.0
            nt = self.normalization_translation[i].cpu().numpy() if denormalize else 0.0

            self.pred_handler.scale[idx][mask] = S[i].cpu().numpy()[mask] * ns
            self.pred_handler.translation[idx][mask] = T[i].cpu().numpy()[mask] * ns + nt
            self.pred_handler.exponents[idx][mask] = E[i].cpu().numpy()[mask]
            self.pred_handler.rotation[idx][mask] = Rm[i].cpu().numpy()[mask]

            if self.enable_tapering:
                self.pred_handler.tapering[idx][mask] = TP[i].cpu().numpy()[mask]
            if self.enable_bending:
                comb = torch.stack([kb[i] / ns, alpha[i]], dim=-1).flatten(start_dim=1)
                self.pred_handler.bending[idx][mask] = comb.cpu().numpy()[mask]

        if compute_meshes:
            return (
                self.pred_handler,
                [self.pred_handler.get_mesh(i, resolution=30) for i in self.indices],
            )
        return self.pred_handler


_PARAMS = [
    "raw_scale", "raw_exponents", "raw_rotation",
    "translation", "raw_tapering", "raw_bending",
]


def project_to_so3(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R.astype(np.float64))
    d = np.sign(np.linalg.det(U @ Vt))
    U[..., :, -1] *= d[..., None]
    return (U @ Vt).astype(np.float32)


def ensure_some_primitive(handler) -> None:
    ex = np.asarray(handler.exist).reshape(handler.scale.shape[0], -1)
    for b in np.flatnonzero((ex > 0.5).sum(1) == 0):
        handler.exist[b].reshape(-1)[int(ex[b].argmax())] = 1.0


def refine(
    handler, surf_points, query_points, occupancy, cfg: RefineConfig | None = None,
    surf_weights=None, surf_normals=None, normal_conf=None, surf_colors=None,
    query_weights=None, device: str = "cuda", verbose: bool = False,
):
    cfg = cfg or RefineConfig()

    out = sf.copy_handler(handler)
    ensure_some_primitive(out)
    out.rotation = project_to_so3(out.rotation)
    B = out.scale.shape[0]

    opt = lambda seq, idx: None if seq is None else [seq[i] for i in idx]
    logs = {"iou": np.zeros(B), "loss": np.zeros(B)}

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()

    for s in range(0, B, cfg.batch_size):
        idx = list(range(s, min(s + cfg.batch_size, B)))
        ref = GaussianAwareRefiner(
            out, idx, opt(surf_points, idx), opt(query_points, idx),
            opt(occupancy, idx), cfg, opt(surf_weights, idx),
            opt(surf_normals, idx), opt(normal_conf, idx),
            opt(surf_colors, idx), opt(query_weights, idx), device,
        )
        optim = torch.optim.Adam(ref.get_param_groups())

        best = torch.full((len(idx),), float("inf"), device=device)
        best_iou = torch.zeros(len(idx), device=device)
        best_params = {k: getattr(ref, k).detach().clone() for k in _PARAMS}

        for it in range(cfg.iters):
            optim.zero_grad()
            loss, parts = ref.compute_losses(ref.forward())
            total = loss.mean()
            if not torch.isfinite(total):
                if verbose:
                    print(f"[refine] non-finite loss at iteration {it}, stopping this batch")
                break

            total.backward()
            optim.step()

            with torch.no_grad():
                better = loss.detach() < best
                if it > 0 and better.any():
                    for k in _PARAMS:
                        best_params[k][better] = prev[k][better]
                    best = torch.where(better, loss.detach(), best)
                    best_iou = torch.where(better, parts["iou"].detach(), best_iou)
                elif it == 0:
                    best, best_iou = loss.detach().clone(), parts["iou"].detach().clone()
                prev = {k: getattr(ref, k).detach().clone() for k in _PARAMS}

            if verbose and (it % 200 == 0 or it == cfg.iters - 1):
                msg = " ".join(f"{k} {v.mean().item():.4f}" for k, v in parts.items())
                print(f"[refine] batch {s // cfg.batch_size} it {it:4d} loss {total.item():.4f} {msg}")

        with torch.no_grad():
            loss, parts = ref.compute_losses(ref.forward())
            better = loss < best
            for k in _PARAMS:
                cur = getattr(ref, k).detach()
                best_params[k][better] = cur[better]
                getattr(ref, k).copy_(best_params[k])
            best = torch.where(better, loss, best)
            best_iou = torch.where(better, parts["iou"], best_iou)

        ref.update_handler(compute_meshes=False)
        logs["iou"][idx] = best_iou.cpu().numpy()
        logs["loss"][idx] = best.cpu().numpy()

        del ref, optim, best_params
        gc.collect()
        torch.cuda.empty_cache()

    torch.cuda.synchronize()
    stats = {
        "sec_per_object": (time.perf_counter() - t_start) / B,
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
        "train_iou": logs["iou"],
        "train_loss": logs["loss"],
    }
    return out, stats
