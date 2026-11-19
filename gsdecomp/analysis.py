from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from . import sampling
from .gaussians import GaussianCloud


def _unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def pca_normals(points: np.ndarray, k: int = 16):
    tree = cKDTree(points)
    _, nn = tree.query(points, k=min(k + 1, len(points)))

    nb = points[nn] - points[nn].mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb) / nb.shape[1]
    w, v = np.linalg.eigh(cov)

    return v[:, :, 0], w[:, 0] / np.maximum(w.sum(1), 1e-20)


def angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(np.abs((_unit(a) * _unit(b)).sum(-1)), 0, 1)))


def geometry_stats(g: GaussianCloud, ref: dict, seed: int = 0) -> dict:
    P, N = ref["points"], _unit(ref["normals"])
    tree = cKDTree(P)
    d, i = tree.query(g.means)
    n_ref = N[i]
    signed = ((g.means - P[i]) * n_ref).sum(1)

    s, A = g.principal_frame()
    opq = g.opacity > 0.5
    lowq = g.opacity < 0.1

    out = {
        "n_gauss": len(g),
        "frac_opaque": float(opq.mean()),
        "frac_low_opacity": float(lowq.mean()),
        "opacity_median": float(np.median(g.opacity)),
        "dist_all_median": float(np.median(d)),
        "dist_opaque_median": float(np.median(d[opq])) if opq.any() else np.nan,
        "dist_low_median": float(np.median(d[lowq])) if lowq.any() else np.nan,
        "signed_opaque_median": float(np.median(signed[opq])) if opq.any() else np.nan,
        "s1_median": float(np.median(s[:, 0])),
        "s2_median": float(np.median(s[:, 1])),
        "s3_median": float(np.median(s[:, 2])),
        "planarity_median": float(np.median(1 - s[:, 2] / np.maximum(s[:, 1], 1e-12))),
        "linearity_median": float(np.median(1 - s[:, 1] / np.maximum(s[:, 0], 1e-12))),
    }
    out["spearman_opacity_dist"] = float(spearmanr(g.opacity, d)[0])

    near = d < 0.02
    ang_cov = angle_deg(A[:, :, 2], n_ref)
    pn, _ = pca_normals(g.means, 16)
    ang_pca = angle_deg(pn, n_ref)
    plan = 1 - s[:, 2] / np.maximum(s[:, 1], 1e-12)

    sel = near & opq
    if sel.sum() > 50:
        out["normal_err_cov_median"] = float(np.median(ang_cov[sel]))
        out["normal_err_pca_median"] = float(np.median(ang_pca[sel]))

        flat = sel & (plan > 0.7)
        blob = sel & (plan < 0.3)
        out["normal_err_cov_flat"] = float(np.median(ang_cov[flat])) if flat.sum() > 20 else np.nan
        out["normal_err_pca_flat"] = float(np.median(ang_pca[flat])) if flat.sum() > 20 else np.nan
        out["normal_err_cov_blob"] = float(np.median(ang_cov[blob])) if blob.sum() > 20 else np.nan

        out["frac_flat"] = float(flat.sum() / sel.sum())
        out["frac_cov_better"] = float((ang_cov[sel] < ang_pca[sel]).mean())
        out["spearman_planarity_normalerr"] = float(spearmanr(plan[sel], ang_cov[sel])[0])

    ctree = cKDTree(g.means)
    dn, _ = ctree.query(g.means, k=2)
    foot = np.sqrt(np.maximum(s[:, 0] * s[:, 1], 1e-20))
    if opq.sum() > 50:
        out["spearman_footprint_spacing"] = float(spearmanr(foot[opq], dn[opq, 1])[0])

    ref4096 = ref["points4096"]
    rtree = cKDTree(ref4096)

    def cloud_quality(x, tag):
        comp = cKDTree(x).query(ref4096)[0]
        acc = rtree.query(x)[0]

        out[f"{tag}_completeness"] = float(comp.mean())
        out[f"{tag}_accuracy"] = float(acc.mean())
        out[f"{tag}_chamfer"] = float(0.5 * (comp.mean() + acc.mean()))
        out[f"{tag}_coverage@0.02"] = float((comp < 0.02).mean())

        nn = cKDTree(x).query(x, k=2)[0][:, 1]
        out[f"{tag}_spacing_cv"] = float(nn.std() / max(nn.mean(), 1e-12))

    c_fps, _ = sampling.sample_centres(g, 4096, "fps", seed=seed)
    c_rnd, _ = sampling.sample_centres(g, 4096, "random", seed=seed)
    c_opq, _ = sampling.sample_centres(g, 4096, "fps", opacity_min=0.3, seed=seed)
    f_fps, _, _ = sampling.sample_footprint(g, 4096, seed=seed)

    cloud_quality(c_rnd, "centres_random")
    cloud_quality(c_fps, "centres_fps")
    cloud_quality(c_opq, "centres_fps_opaque")
    cloud_quality(f_fps, "footprint_fps")

    rng = np.random.default_rng(seed)
    cloud_quality(P[rng.choice(len(P), 4096, replace=False)], "reference_random")

    return out


def binned_profiles(g: GaussianCloud, ref: dict) -> dict:
    P, N = ref["points"], _unit(ref["normals"])
    d, i = cKDTree(P).query(g.means)

    s, A = g.principal_frame()
    plan = 1 - s[:, 2] / np.maximum(s[:, 1], 1e-12)
    pn, _ = pca_normals(g.means, 16)

    return {
        "opacity": g.opacity,
        "dist": d,
        "planarity": plan,
        "ang_cov": angle_deg(A[:, :, 2], N[i]),
        "ang_pca": angle_deg(pn, N[i]),
        "signed": ((g.means - P[i]) * N[i]).sum(1),
        "s3": s[:, 2],
    }


def boundary_cues(
    g: GaussianCloud,
    parts: dict,
    k: int = 12,
    opacity_min: float = 0.3,
    max_label_dist: float = 0.03,
) -> dict:
    keep = g.opacity >= opacity_min
    dl, il = cKDTree(parts["points"]).query(g.means)
    keep &= dl < max_label_dist
    if keep.sum() < 200:
        return {}

    x, lab = g.means[keep], parts["labels"][il[keep]]
    s, A = g.principal_frame()
    s, A = s[keep], A[keep]
    rgb, op = g.rgb[keep], g.opacity[keep]

    tree = cKDTree(x)
    _, nn = tree.query(x, k=k + 1)
    nn = nn[:, 1:]
    y = (lab[nn] != lab[:, None]).any(1)
    if y.sum() < 20 or (~y).sum() < 20:
        return {}

    n_cov = A[:, :, 2]
    n_pca, curv = pca_normals(x, 16)
    cues = {
        "colour": np.linalg.norm(rgb[nn] - rgb[:, None], axis=-1).mean(1),
        "cov_normal": np.degrees(
            np.arccos(np.clip(np.abs((n_cov[nn] * n_cov[:, None]).sum(-1)), 0, 1))
        ).mean(1),
        "small": -np.log(np.maximum(s[:, 0] * s[:, 1], 1e-20)),
        "low_opac": 1 - op,
        "pca_normal": np.degrees(
            np.arccos(np.clip(np.abs((n_pca[nn] * n_pca[:, None]).sum(-1)), 0, 1))
        ).mean(1),
        "curvature": curv,
    }

    out = {"boundary_fraction": float(y.mean()), "n_used": int(keep.sum())}
    for name, v in cues.items():
        out["auc_" + name] = float(roc_auc_score(y, v))

    z = lambda v: (v - v.mean()) / (v.std() + 1e-12)
    out["auc_pos_combined"] = float(roc_auc_score(y, z(cues["pca_normal"]) + z(cues["curvature"])))
    out["auc_gs_combined"] = float(
        roc_auc_score(
            y,
            (
                z(cues["pca_normal"])
                + z(cues["curvature"])
                + z(cues["colour"])
                + z(cues["cov_normal"])
            ),
        )
    )

    mu = rgb.mean(0)
    between = sum(
        (lab == l).sum() * ((rgb[lab == l].mean(0) - mu) ** 2).sum()
        for l in np.unique(lab)
    )
    out["colour_eta2"] = float(between / max(((rgb - mu) ** 2).sum(), 1e-12))

    return out
