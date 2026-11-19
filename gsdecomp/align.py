from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial import cKDTree


def axis_rotations() -> np.ndarray:
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            R = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                R[i, p] = s

            if np.linalg.det(R) > 0:
                mats.append(R)

    return np.array(mats, dtype=np.float64)


def _robust_box(x: np.ndarray, q: float = 0.5):
    lo, hi = np.percentile(x, [q, 100 - q], axis=0)
    return lo, hi


def _trimmed_chamfer(a: np.ndarray, tree_a, b: np.ndarray, tree_b, trim: float = 0.9) -> float:
    d1 = tree_b.query(a)[0]
    d2 = tree_a.query(b)[0]
    k1, k2 = int(len(d1) * trim), int(len(d2) * trim)
    return 0.5 * (np.sort(d1)[:k1].mean() + np.sort(d2)[:k2].mean())


def _fit_scale_translation(src: np.ndarray, dst: np.ndarray):
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    s = float((xs * xd).sum() / max((xs * xs).sum(), 1e-12))
    return s, md - s * ms


def register(
    src: np.ndarray,
    dst: np.ndarray,
    n: int = 6000,
    iters: int = 15,
    trim: float = 0.85,
    seed: int = 0,
    rotations: np.ndarray | None = None,
    prefer: np.ndarray | None = None,
    prefer_margin: float = 0.85,
) -> dict:
    rng = np.random.default_rng(seed)
    a = src[rng.choice(len(src), min(n, len(src)), replace=False)].astype(np.float64)
    b = dst[rng.choice(len(dst), min(n, len(dst)), replace=False)].astype(np.float64)
    tree_b = cKDTree(b)
    blo, bhi = _robust_box(b)

    def coarse(R):
        ar = a @ R.T
        alo, ahi = _robust_box(ar)
        s = float(np.median((bhi - blo) / np.maximum(ahi - alo, 1e-9)))
        t = (blo + bhi) / 2 - s * (alo + ahi) / 2
        x = s * ar + t
        return (_trimmed_chamfer(x, cKDTree(x), b, tree_b, trim), R, s, t)

    best = None
    for R in (axis_rotations() if rotations is None else rotations):
        cand = coarse(np.asarray(R, dtype=np.float64))
        if best is None or cand[0] < best[0]:
            best = cand

    if prefer is not None:
        pref = coarse(np.asarray(prefer, dtype=np.float64))
        if not best[0] < prefer_margin * pref[0]:
            best = pref

    err0, R, s, t = best
    ar = a @ R.T
    for _ in range(iters):
        x = s * ar + t
        tree_x = cKDTree(x)
        d1, i1 = tree_b.query(x)
        d2, i2 = tree_x.query(b)

        k1 = np.argsort(d1)[: int(len(d1) * trim)]
        k2 = np.argsort(d2)[: int(len(d2) * trim)]
        ps = np.concatenate([ar[k1], ar[i2[k2]]])
        pd = np.concatenate([b[i1[k1]], b[k2]])
        s, t = _fit_scale_translation(ps, pd)

    x = s * ar + t
    err = _trimmed_chamfer(x, cKDTree(x), b, tree_b, trim)
    return {
        "R": R.astype(np.float32),
        "s": float(s),
        "t": t.astype(np.float32),
        "residual": float(err),
        "residual_init": float(err0),
    }


def register_with_offset(
    src: np.ndarray,
    dst: np.ndarray,
    dst_normals: np.ndarray,
    s_prior: float | None = None,
    iters: int = 30,
    trim: float = 0.9,
    prior_weight: float = 2e-3,
    seed: int = 0,
    prefer: np.ndarray | None = None,
) -> dict:
    coarse = register(src, dst, seed=seed, prefer=prefer)
    R = coarse["R"].astype(np.float64)

    rng = np.random.default_rng(seed)
    X = src[rng.choice(len(src), min(20000, len(src)), replace=False)].astype(np.float64) @ R.T
    Y = dst.astype(np.float64)
    N = dst_normals.astype(np.float64)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    tree = cKDTree(Y)

    s, t, delta = (
        (s_prior if s_prior is not None else coarse["s"]),
        coarse["t"].astype(np.float64),
        0.0,
    )
    if s_prior is not None:
        d, i = tree.query(s * X + t)
        t = t + np.median(Y[i] - (s * X + t), axis=0)

    for _ in range(iters):
        d, i = tree.query(s * X + t)
        m = d <= np.percentile(d, 100 * trim)
        n, y, x = N[i[m]], Y[i[m]], X[m]

        A = np.concatenate([(n * x).sum(1, keepdims=True), n, np.ones((len(x), 1))], axis=1)
        b = (n * y).sum(1)
        if s_prior is not None:
            lam = np.sqrt(prior_weight * len(x))
            A = np.concatenate([A, [[lam, 0, 0, 0, 0]]], axis=0)
            b = np.concatenate([b, [lam * s_prior]])

        sol = np.linalg.lstsq(A, b, rcond=None)[0]
        s, t, delta = float(sol[0]), sol[1:4], float(sol[4])

    d, i = tree.query(s * X + t)
    r = ((Y[i] - (s * X + t)) * N[i]).sum(1)
    return {
        "R": R.astype(np.float32),
        "s": s,
        "t": t.astype(np.float32),
        "delta": delta,
        "resid_mad": float(np.median(np.abs(r - delta))),
        "resid_median": float(np.median(r)),
        "coarse_s": coarse["s"],
        "coarse_residual": coarse["residual"],
    }


def dedilate_reference(
    points: np.ndarray,
    normals: np.ndarray,
    query: np.ndarray,
    occ: np.ndarray,
    delta: float,
):
    n = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)
    pts = (points - delta * n).astype(np.float32)

    if delta > 0:
        dist = cKDTree(points).query(query)[0]
        occ2 = occ & (dist > delta)
    else:
        occ2 = occ.copy()

    return pts, occ2


def apply(T: dict, x: np.ndarray) -> np.ndarray:
    return (T["s"] * x @ np.asarray(T["R"]).T + np.asarray(T["t"])).astype(np.float32)


def invert(T: dict) -> dict:
    R = np.asarray(T["R"], dtype=np.float64)
    s = 1.0 / T["s"]
    return {
        "R": R.T.astype(np.float32),
        "s": float(s),
        "t": (-s * R.T @ np.asarray(T["t"], dtype=np.float64)).astype(np.float32),
    }


def compose(T2: dict, T1: dict) -> dict:
    R1, R2 = np.asarray(T1["R"], dtype=np.float64), np.asarray(T2["R"], dtype=np.float64)
    t1, t2 = np.asarray(T1["t"], dtype=np.float64), np.asarray(T2["t"], dtype=np.float64)
    return {
        "R": (R2 @ R1).astype(np.float32),
        "s": float(T2["s"] * T1["s"]),
        "t": (T2["s"] * R2 @ t1 + t2).astype(np.float32),
    }


def to_json(T: dict) -> dict:
    return {
        k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v)
        for k, v in T.items()
    }
