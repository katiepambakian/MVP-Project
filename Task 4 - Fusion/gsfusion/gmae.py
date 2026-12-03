import os
import shutil

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download

from gsdecomp import paths
from gsdecomp.gaussians import SH_C0
from .attributes import rotate_frames

CKPT = os.path.join(paths.ROOT, "checkpoints", "gaussian_mae", "finetune_modelnet40_enc_full_4k.pth")
HF_REPO = "ShapeSplats/sharing"
HF_FILE = "gaussian_mae_ckpts/release_finetune_modelnet40_enc_full_4k_pretrain_1k_best_acc93.43.pth"

DIM = 384
N_GROUP = 128
GROUP_SIZE = 32
LAYERS = (3, 7, 11)


class Encoder(nn.Module):
    def __init__(self, d_in=14, d_out=DIM):
        super().__init__()

        self.first_conv = nn.Sequential(
            nn.Conv1d(d_in, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1),
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, d_out, 1),
        )

    def forward(self, groups):
        B, G, M, K = groups.shape

        x = groups.reshape(B * G, M, K).transpose(2, 1)
        x = self.first_conv(x)

        x_max = x.max(dim=2, keepdim=True).values
        x = torch.cat([x_max.expand(-1, -1, M), x], dim=1)
        x = self.second_conv(x)

        x = x.max(dim=2).values
        return x.reshape(B, G, -1)


class Mlp(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.fc1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()

        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q = qkv[0]
        k = qkv[1]
        v = qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class Block(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim)
        self.attn = Attention(dim, num_heads)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class Blocks(nn.Module):
    def __init__(self, dim, depth, num_heads):
        super().__init__()

        blocks = []
        for _ in range(depth):
            blocks.append(Block(dim, num_heads))

        self.blocks = nn.ModuleList(blocks)


def farthest_point_sample(xyz, n):
    B, N, _ = xyz.shape

    idx = torch.zeros(B, n, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), float("inf"), device=xyz.device)
    far = torch.zeros(B, dtype=torch.long, device=xyz.device)
    batch = torch.arange(B, device=xyz.device)

    for i in range(n):
        idx[:, i] = far

        centre = xyz[batch, far][:, None]
        d = ((xyz - centre) ** 2).sum(-1)

        dist = torch.minimum(dist, d)
        far = dist.argmax(dim=1)

    return idx


class GaussianMAE(nn.Module):
    def __init__(self, depth=12, num_heads=6, n_cls=40):
        super().__init__()

        self.encoder = Encoder()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, DIM))
        self.cls_pos = nn.Parameter(torch.zeros(1, 1, DIM))
        self.pos_embed = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, DIM))

        self.blocks = Blocks(DIM, depth, num_heads)
        self.norm = nn.LayerNorm(DIM)

        self.cls_head_finetune = nn.Sequential(
            nn.Linear(2 * DIM, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, n_cls),
        )

    @staticmethod
    def group(x):
        B = x.shape[0]
        batch = torch.arange(B, device=x.device)[:, None]
        xyz = x[..., :3]

        cidx = farthest_point_sample(xyz, N_GROUP)
        centre = x[batch, cidx]

        dist = torch.cdist(centre[..., :3], xyz)
        nn_idx = dist.topk(GROUP_SIZE, dim=2, largest=False).indices

        groups = x[batch[:, :, None], nn_idx].clone()
        groups[..., :3] -= centre[..., None, :3]

        return groups, centre, cidx

    @torch.no_grad()
    def forward(self, x):
        B = x.shape[0]

        groups, centre, cidx = self.group(x)
        tok = self.encoder(groups)

        cls_token = self.cls_token.expand(B, -1, -1)
        cls_pos = self.cls_pos.expand(B, -1, -1)

        h = torch.cat([cls_token, tok], dim=1)
        pos = torch.cat([cls_pos, self.pos_embed(centre[..., :3])], dim=1)

        kept = []
        for i, blk in enumerate(self.blocks.blocks):
            h = blk(h + pos)
            if i in LAYERS:
                kept.append(self.norm(h))

        tokens = []
        for k in kept:
            tokens.append(k[:, 1:])
        tokens = torch.cat(tokens, dim=-1)

        last = kept[-1]
        glob = torch.cat([last[:, 0], last[:, 1:].max(dim=1).values], dim=-1)
        logits = self.cls_head_finetune(glob)

        return {"tokens": tokens, "centre_idx": cidx, "global": glob, "logits": logits}


def fetch_checkpoint():
    if not os.path.exists(CKPT):
        os.makedirs(os.path.dirname(CKPT), exist_ok=True)
        downloaded = hf_hub_download(HF_REPO, HF_FILE, repo_type="dataset")
        shutil.copy(downloaded, CKPT)

    return CKPT


def load(device="cuda"):
    ckpt = torch.load(fetch_checkpoint(), map_location="cpu", weights_only=False)

    state = {}
    for k, v in ckpt["base_model"].items():
        state[k.replace("module.", "")] = v

    net = GaussianMAE()
    net.load_state_dict(state, strict=True)

    for p in net.parameters():
        p.requires_grad_(False)

    return net.to(device).eval()


def rotmat_to_quat(R):
    m = R.reshape(-1, 3, 3)

    m00 = m[:, 0, 0]
    m11 = m[:, 1, 1]
    m22 = m[:, 2, 2]
    trace = m00 + m11 + m22

    qw = (1.0 + trace).clamp_min(0).sqrt() * 0.5
    qx = (1.0 + m00 - m11 - m22).clamp_min(0).sqrt() * 0.5
    qy = (1.0 - m00 + m11 - m22).clamp_min(0).sqrt() * 0.5
    qz = (1.0 - m00 - m11 + m22).clamp_min(0).sqrt() * 0.5

    a = m[:, 2, 1] - m[:, 1, 2]
    b = m[:, 0, 2] - m[:, 2, 0]
    c = m[:, 1, 0] - m[:, 0, 1]
    d = m[:, 0, 1] + m[:, 1, 0]
    e = m[:, 0, 2] + m[:, 2, 0]
    f = m[:, 1, 2] + m[:, 2, 1]

    from_w = torch.stack([4.0 * qw ** 2, a, b, c], dim=1)
    from_x = torch.stack([a, 4.0 * qx ** 2, d, e], dim=1)
    from_y = torch.stack([b, d, 4.0 * qy ** 2, f], dim=1)
    from_z = torch.stack([c, e, f, 4.0 * qz ** 2], dim=1)

    largest = torch.stack([qw, qx, qy, qz], dim=1).argmax(dim=1)

    out = from_w.clone()
    out[largest == 1] = from_x[largest == 1]
    out[largest == 2] = from_y[largest == 2]
    out[largest == 3] = from_z[largest == 3]

    out = out / out.norm(dim=1, keepdim=True)

    flip = out[:, 0] < 0
    out[flip] = -out[flip]

    return out.reshape(R.shape[:-2] + (4,))


def pack_input(pts, scales, rotmats, opacity, rgb, R_native):
    B = pts.shape[0]
    centre = pts.mean(dim=1, keepdim=True)

    x = (pts - centre) @ R_native
    rot = rotate_frames(R_native.T.expand(B, 3, 3), rotmats)

    m = x.norm(dim=-1).amax(dim=1)
    m = m[:, None, None]

    xyz = x / m
    opacity = opacity.unsqueeze(-1)
    scale = scales / m
    quat = rotmat_to_quat(rot)
    sh = (rgb - 0.5) / SH_C0

    return torch.cat([xyz, opacity, scale, quat, sh], dim=-1)
