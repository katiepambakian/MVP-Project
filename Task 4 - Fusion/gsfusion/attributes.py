import torch

KINDS = {"none": 0, "opacity": 1, "raw8": 8, "cov12": 12, "cov18": 18}


def quat_to_rotmat(q):
    q = q / q.norm(dim=-1, keepdim=True)

    w = q[..., 0]
    x = q[..., 1]
    y = q[..., 2]
    z = q[..., 3]

    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - w * z)
    r02 = 2 * (x * z + w * y)

    r10 = 2 * (x * y + w * z)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - w * x)

    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)

    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)

    return torch.stack([row0, row1, row2], dim=-2)


def rotate_frames(R, rotmats):
    B = rotmats.shape[0]
    N = rotmats.shape[1]

    cols = rotmats.permute(0, 2, 1, 3).reshape(B, 3, N * 3)
    out = torch.bmm(R, cols)

    return out.reshape(B, 3, N, 3).permute(0, 2, 1, 3)


def rotmat_to_quat(R):
    m00 = R[..., 0, 0]
    m11 = R[..., 1, 1]
    m22 = R[..., 2, 2]

    w = torch.sqrt((1 + m00 + m11 + m22).clamp(min=0)) / 2
    x = torch.sqrt((1 + m00 - m11 - m22).clamp(min=0)) / 2
    y = torch.sqrt((1 - m00 + m11 - m22).clamp(min=0)) / 2
    z = torch.sqrt((1 - m00 - m11 + m22).clamp(min=0)) / 2

    x = torch.copysign(x, R[..., 2, 1] - R[..., 1, 2])
    y = torch.copysign(y, R[..., 0, 2] - R[..., 2, 0])
    z = torch.copysign(z, R[..., 1, 0] - R[..., 0, 1])

    return torch.stack([w, x, y, z], dim=-1)


def _outer6(v):
    x = v[..., 0]
    y = v[..., 1]
    z = v[..., 2]

    return torch.stack([x * x, y * y, z * z, x * y, x * z, y * z], dim=-1)


def attribute_features(scales, rotmats, opacity, kind="cov12"):
    if kind == "none":
        return None

    op = opacity.unsqueeze(-1)

    if kind == "opacity":
        return op

    if kind == "raw8":
        quat = rotmat_to_quat(rotmats)
        return torch.cat([op, scales, quat], dim=-1)

    s, order = torch.sort(scales.clamp(min=1e-7), dim=-1, descending=True)
    axes = torch.take_along_dim(rotmats, order.unsqueeze(-2), dim=-1)

    long_axis = axes[..., :, 0]
    flat_axis = axes[..., :, 2]

    logs = (torch.log10(s.clamp(min=1e-5, max=1.0)) + 2.5) / 1.5
    planarity = 1 - s[..., 2:3] / s[..., 1:2]
    linearity = 1 - s[..., 1:2] / s[..., 0:1]

    parts = [op, logs, _outer6(flat_axis), planarity, linearity]

    if kind == "cov18":
        parts.append(_outer6(long_axis))

    return torch.cat(parts, dim=-1)
