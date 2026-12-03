import copy

import torch
import torch.nn as nn
import torch.nn.functional as tF

from gsdecomp import superflex_io
import superflex.functional as F
from superflex.loss.utils import sdf_batch

ENC_DIM = 128
GRID_DIM = 64 + 128 + 128

N_GEOM = 7
N_LOCAL = 8
N_SDF = 4
K_NEAR = 3


def expand_conv(conv, extra):
    new = type(conv)(
        conv.in_channels + extra,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
    )

    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :conv.in_channels] = conv.weight
        new.bias.copy_(conv.bias)

    return new.to(conv.weight.device)


def _mlp(d_in, d_hidden, d_out, zero_last=False):
    m = nn.Sequential(
        nn.Linear(d_in, d_hidden),
        nn.GELU(),
        nn.Linear(d_hidden, d_out),
    )

    if zero_last:
        nn.init.zeros_(m[2].weight)
        nn.init.zeros_(m[2].bias)

    return m


class FusionNet(nn.Module):
    def __init__(
        self,
        base,
        n_attr=0,
        token_dim=0,
        head=True,
        n_carve=19,
        head_grid=True,
        head_local=True,
        head_sdf=True,
        head_hidden=256,
        head_dropout=0.0,
        token_proj=64,
        token_knn=3,
        token_global=0,
        global_proj=32,
        head_ctx=0,
        ctx_dropout=0.0,
        token_query=True,
    ):
        super().__init__()

        self.sf = copy.deepcopy(base)

        self.n_attr = n_attr
        self.token_dim = token_dim
        self.n_carve = n_carve
        self.token_knn = token_knn
        self.head_grid = head_grid
        self.head_sdf = head_sdf
        self.head_local = head_local and n_attr > 0

        if n_attr > 0:
            first = self.sf.point_encoder.stacked_pvconv[0]
            first.voxel_layers[0] = expand_conv(first.voxel_layers[0], n_attr)
            first.point_features.layers[0] = expand_conv(first.point_features.layers[0], n_attr)

        self.tok_point = None
        self.tok_query = None
        self.tok_global = None

        if token_dim > 0:
            self.tok_point = _mlp(token_dim, 256, ENC_DIM, zero_last=True)
            if head and token_query:
                self.tok_query = _mlp(token_dim, 256, token_proj)

        if token_global > 0 and head:
            self.tok_global = _mlp(token_global, 128, global_proj)

        self.occ_head = None
        self.carve_gain = None
        self.ctx_proj = None

        if head:
            d_ctx = ENC_DIM
            if head_grid:
                d_ctx += GRID_DIM

            if head_ctx > 0:
                self.ctx_proj = nn.Sequential(
                    nn.Linear(d_ctx, head_ctx),
                    nn.GELU(),
                    nn.Dropout(ctx_dropout),
                )
                d_ctx = head_ctx

            d_in = d_ctx + N_GEOM + n_carve
            if self.head_local:
                d_in += K_NEAR * N_LOCAL
            if head_sdf:
                d_in += N_SDF
            if self.tok_query is not None:
                d_in += token_proj
            if token_global > 0:
                d_in += global_proj

            self.occ_head = nn.Sequential(
                nn.Linear(d_in, head_hidden),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden, head_hidden),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden, 1),
            )

            if n_carve > 0:
                nn.init.zeros_(self.occ_head[-1].weight)
                nn.init.zeros_(self.occ_head[-1].bias)
                self.carve_gain = nn.Parameter(torch.tensor(2.0))

    def new_parameters(self):
        out = []

        for m in (self.tok_point, self.tok_query, self.tok_global, self.ctx_proj, self.occ_head):
            if m is not None:
                out += list(m.parameters())

        if self.carve_gain is not None:
            out.append(self.carve_gain)

        return out

    def pretrained_parameters(self):
        return list(self.sf.parameters())

    @staticmethod
    def _frame(coords_t):
        c = coords_t.mean(2, keepdim=True)

        dist = (coords_t - c).norm(dim=1, keepdim=True)
        rho = dist.max(dim=2, keepdim=True).values

        return c, rho

    def _token_lookup(self, proj, x, tokens, token_xyz):
        p = proj(tokens)

        dist = torch.cdist(x, token_xyz)
        d, idx = dist.topk(self.token_knn, dim=2, largest=False)

        w = 1.0 / (d + 1e-3)
        w = w / w.sum(2, keepdim=True)

        batch = torch.arange(x.shape[0], device=x.device)[:, None, None]
        near = p[batch, idx]

        return (w.unsqueeze(-1) * near).sum(2)

    def encode(self, pts, attrs=None, tokens=None, token_xyz=None, gauss=None, token_global=None, token_mask=None):
        coords_t = pts.transpose(1, 2).contiguous()

        if self.n_attr > 0:
            x = torch.cat([pts, attrs], dim=-1).transpose(1, 2).contiguous()
        else:
            x = coords_t

        need_grad = torch.is_grad_enabled()

        grids = []
        for pv in self.sf.point_encoder.stacked_pvconv:
            vox, vcoords = pv.voxelization(x, coords_t)
            vox = pv.voxel_layers(vox)
            grids.append(vox)

            from_voxels = F.trilinear_devoxelize(vox, vcoords, pv.resolution, need_grad)
            from_points = pv.point_features(x)
            x = from_voxels + from_points

        feats = x.transpose(1, 2)

        if self.tok_point is not None:
            add = self._token_lookup(self.tok_point, pts, tokens, token_xyz)
            if token_mask is not None:
                add = add * token_mask.view(-1, 1, 1)
            feats = feats + add

        c, rho = self._frame(coords_t)

        return {
            "feats": feats,
            "grids": grids,
            "centre": c.transpose(1, 2),
            "radius": rho.transpose(1, 2),
            "pts": pts,
            "tokens": tokens,
            "token_xyz": token_xyz,
            "gauss": gauss,
            "token_global": token_global,
            "token_mask": token_mask,
        }

    def decode(self, enc):
        queries, assign = self.sf.layers(self.sf.init_queries, enc["feats"])

        out = self.sf.heads(queries[-1][:, :-1])
        out["assign_matrix"] = torch.softmax(assign[-1], dim=2)

        return out

    def query_grid_features(self, enc, q):
        B = q.shape[0]
        u = (q - enc["centre"]) / (2.0 * enc["radius"]) + 0.5

        out = []
        for grid in enc["grids"]:
            r = grid.shape[-1]

            g = 2.0 * (u * r) / (r - 1) - 1.0
            g = g.flip(-1).view(B, -1, 1, 1, 3)

            s = tF.grid_sample(grid, g, mode="bilinear", padding_mode="zeros", align_corners=True)
            s = s.view(B, grid.shape[1], -1).transpose(1, 2)
            out.append(s)

        return torch.cat(out, dim=-1)

    def query_point_features(self, enc, q):
        pts = enc["pts"]
        feats = enc["feats"]
        c = enc["centre"]
        rho = enc["radius"]

        gauss = None
        if self.head_local:
            gauss = enc["gauss"]

        chunk = max(1, int(3e8 // (q.shape[1] * pts.shape[1])))

        out = []
        for b in range(0, q.shape[0], chunk):
            qb = q[b:b + chunk]
            pb = pts[b:b + chunk]
            rb = rho[b:b + chunk]

            dist = torch.cdist(qb, pb)
            d, idx = dist.topk(K_NEAR, dim=2, largest=False)

            w = 1.0 / (d + 1e-4 * rb)
            w = w / w.sum(2, keepdim=True)

            batch = torch.arange(qb.shape[0], device=q.device)[:, None, None]
            near = pb[batch, idx]
            near_feats = feats[b:b + chunk][batch, idx]

            parts = [
                (w.unsqueeze(-1) * near_feats).sum(2),
                (qb - near[:, :, 0]) / rb,
                d[:, :, :1] / rb,
                (qb - c[b:b + chunk]) / rb,
            ]

            if gauss is not None:
                R = gauss["rotmats"][b:b + chunk][batch, idx]
                s = gauss["scales"][b:b + chunk][batch, idx]
                o = gauss["opacity"][b:b + chunk][batch, idx]

                offset = qb.unsqueeze(2) - near
                local = (R.transpose(-1, -2) @ offset.unsqueeze(-1)).squeeze(-1)

                order = s.argsort(dim=-1, descending=True)
                s = s.gather(-1, order)
                local = local.gather(-1, order).abs()

                r4 = rb.unsqueeze(-1)
                maha = (local / s.clamp_min(1e-5 * r4)).norm(dim=-1, keepdim=True)

                loc = torch.cat([
                    (local / r4 * 20.0).clamp(max=4.0),
                    torch.log1p(maha) / 3.0,
                    o.unsqueeze(-1),
                    (torch.log10(s.clamp_min(1e-6 * r4) / r4) + 2.5) / 1.5,
                ], dim=-1)

                parts.append(loc.flatten(2))

            out.append(torch.cat(parts, dim=-1))

        return torch.cat(out, dim=0)

    @torch.no_grad()
    def query_sdf_features(self, enc, out, q):
        prim = {}
        for k, v in out.items():
            if torch.is_tensor(v):
                prim[k] = v.detach()
        prim["scale"] = prim["scale"].clamp(min=0.01)

        sdf = sdf_batch(q, prim)
        sdf = torch.nan_to_num(sdf, nan=1e3, posinf=1e3, neginf=-1e3)
        sdf = sdf / enc["radius"]

        exist = out["exist"].detach().reshape(sdf.shape[0], -1, 1) > 0.5
        sdf = torch.where(exist, sdf, torch.full_like(sdf, 1e3))

        two = sdf.topk(2, dim=1, largest=False).values
        s1 = two[:, 0].clamp(-0.2, 0.4)
        s2 = two[:, 1].clamp(-0.2, 0.4)

        inside = (s1 < 0).float()
        close = (1.0 - s1.abs() * 25.0).clamp_min(0.0)

        return torch.stack([s1 * 5.0, s2 * 5.0, inside, close], dim=-1)

    def occupancy_logits(self, enc, q, carve=None, out=None):
        pf = self.query_point_features(enc, q)

        if self.ctx_proj is None:
            x = [pf]
            if self.head_grid:
                x.append(self.query_grid_features(enc, q))
        else:
            ctx = [pf[..., :ENC_DIM]]
            if self.head_grid:
                ctx.append(self.query_grid_features(enc, q))
            ctx = self.ctx_proj(torch.cat(ctx, dim=-1))
            x = [ctx, pf[..., ENC_DIM:]]

        if self.n_carve > 0:
            x.append(carve)

        if self.head_sdf:
            x.append(self.query_sdf_features(enc, out, q))

        if self.tok_query is not None:
            t = self._token_lookup(self.tok_query, q, enc["tokens"], enc["token_xyz"])
            if enc["token_mask"] is not None:
                t = t * enc["token_mask"].view(-1, 1, 1)
            x.append(t)

        if self.tok_global is not None:
            g = self.tok_global(enc["token_global"])
            x.append(g[:, None].expand(-1, q.shape[1], -1))

        logit = self.occ_head(torch.cat(x, dim=-1)).squeeze(-1)

        if self.carve_gain is not None:
            logit = logit + self.carve_gain * (2.0 * carve[..., -1] - 1.0)

        return logit

    def forward(self, pts, attrs=None, tokens=None, token_xyz=None):
        enc = self.encode(pts, attrs, tokens, token_xyz)
        return self.decode(enc)
