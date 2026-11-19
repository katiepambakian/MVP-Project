from __future__ import annotations

import os
from dataclasses import dataclass, replace

import numpy as np

SH_C0 = 0.28209479177387814


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    R = np.empty(q.shape[:-1] + (3, 3), dtype=q.dtype)
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)

    return R


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    shape = R.shape[:-2]
    q = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat()
    q = np.concatenate([q[:, 3:4], q[:, :3]], axis=1)
    q *= np.where(q[:, :1] < 0, -1.0, 1.0)

    return q.reshape(shape + (4,)).astype(np.float32)


@dataclass
class GaussianCloud:
    means: np.ndarray
    scales: np.ndarray
    quats: np.ndarray
    opacity: np.ndarray
    rgb: np.ndarray

    def __len__(self) -> int:
        return self.means.shape[0]

    @classmethod
    def from_ply(cls, path: str) -> "GaussianCloud":
        from plyfile import PlyData

        v = PlyData.read(path)["vertex"]

        means = np.stack([v["x"], v["y"], v["z"]], -1).astype(np.float32)
        scales = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], -1).astype(np.float32))
        quats = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], -1).astype(np.float32)
        quats /= np.linalg.norm(quats, axis=1, keepdims=True) + 1e-12

        opacity = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], dtype=np.float32)))
        dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], -1).astype(np.float32)
        rgb = np.clip(dc * SH_C0 + 0.5, 0.0, 1.0)

        return cls(means, scales, quats, opacity.astype(np.float32), rgb.astype(np.float32))

    @classmethod
    def from_npy_dir(cls, folder: str) -> "GaussianCloud":
        ld = lambda n: np.load(os.path.join(folder, n))

        means = ld("coord.npy").astype(np.float32)
        scales = ld("scale.npy").astype(np.float32)
        quats = ld("quat.npy").astype(np.float32)
        quats /= np.linalg.norm(quats, axis=1, keepdims=True) + 1e-12
        opacity = ld("opacity.npy").astype(np.float32).reshape(-1)

        color = ld("color.npy")
        rgb = color.astype(np.float32) / (
            255.0 if color.dtype == np.uint8 or color.max() > 1.5 else 1.0
        )

        return cls(means, scales, quats, opacity, rgb.astype(np.float32))

    @classmethod
    def load(cls, path: str) -> "GaussianCloud":
        return cls.from_npy_dir(path) if os.path.isdir(path) else cls.from_ply(path)

    def save_npz(self, path: str) -> None:
        np.savez_compressed(
            path,
            means=self.means,
            scales=self.scales,
            quats=self.quats,
            opacity=self.opacity,
            rgb=self.rgb,
        )

    @classmethod
    def from_npz(cls, path: str) -> "GaussianCloud":
        d = np.load(path)
        return cls(d["means"], d["scales"], d["quats"], d["opacity"], d["rgb"])

    def subset(self, idx) -> "GaussianCloud":
        return GaussianCloud(
            self.means[idx],
            self.scales[idx],
            self.quats[idx],
            self.opacity[idx],
            self.rgb[idx],
        )

    def transformed(self, R=None, t=None, s: float = 1.0) -> "GaussianCloud":
        R = np.eye(3, dtype=np.float32) if R is None else np.asarray(R, dtype=np.float32)
        t = np.zeros(3, dtype=np.float32) if t is None else np.asarray(t, dtype=np.float32)
        assert np.linalg.det(R) > 0, "only proper rotations are supported"

        means = s * self.means @ R.T + t
        rot = R[None] @ quat_to_rotmat(self.quats)

        return GaussianCloud(
            means.astype(np.float32),
            (self.scales * s).astype(np.float32),
            rotmat_to_quat(rot),
            self.opacity.copy(),
            self.rgb.copy(),
        )

    def bbox(self):
        return self.means.min(0), self.means.max(0)

    def rotmats(self) -> np.ndarray:
        return quat_to_rotmat(self.quats)

    def principal_frame(self):
        order = np.argsort(-self.scales, axis=1)
        s = np.take_along_axis(self.scales, order, axis=1)

        R = self.rotmats()
        A = np.take_along_axis(R, order[:, None, :].repeat(3, axis=1), axis=2)

        return s, A

    def normals(self) -> np.ndarray:
        return self.principal_frame()[1][:, :, 2]

    def normals_of(self, idx) -> np.ndarray:
        R = quat_to_rotmat(self.quats[idx])
        k = np.argmin(self.scales[idx], axis=1)
        return np.take_along_axis(R, k[:, None, None].repeat(3, axis=1), axis=2)[:, :, 0]

    def planarity_of(self, idx) -> np.ndarray:
        s = np.sort(self.scales[idx], axis=1)
        return 1.0 - s[:, 0] / np.maximum(s[:, 1], 1e-12)

    def planarity(self) -> np.ndarray:
        s, _ = self.principal_frame()
        return 1.0 - s[:, 2] / np.maximum(s[:, 1], 1e-12)

    def covariances(self) -> np.ndarray:
        R = self.rotmats()
        return np.einsum("nij,nj,nkj->nik", R, self.scales ** 2, R)

    def footprint_radius(self, alpha_th: float = 0.3, r_max: float = 3.0) -> np.ndarray:
        ratio = np.maximum(self.opacity / alpha_th, 1.0)
        return np.minimum(np.sqrt(2.0 * np.log(ratio)), r_max).astype(np.float32)

    def footprint_area(self, alpha_th: float = 0.3) -> np.ndarray:
        s, _ = self.principal_frame()
        r = self.footprint_radius(alpha_th)
        return (np.pi * s[:, 0] * s[:, 1] * r * r).astype(np.float32)

    def summary(self) -> str:
        s, _ = self.principal_frame()
        lo, hi = self.bbox()

        return (
            f"GaussianCloud(N={len(self)}, extent={np.round(hi - lo, 3)}, "
            f"opacity median={np.median(self.opacity):.2f}, "
            f"scale median (s1,s2,s3)={np.round(np.median(s, 0), 4)})"
        )


def concat(clouds) -> GaussianCloud:
    cat = lambda k: np.concatenate([getattr(c, k) for c in clouds], 0)
    return GaussianCloud(cat("means"), cat("scales"), cat("quats"), cat("opacity"), cat("rgb"))
