from __future__ import annotations

import json
import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import paths

CATEGORIES = {
    "04379243": "table",
    "02958343": "car",
    "03001627": "chair",
    "02691156": "airplane",
    "04256520": "sofa",
    "04090263": "rifle",
    "03636649": "lamp",
    "03691459": "loudspeaker",
    "02933112": "cabinet",
    "03211117": "display",
    "04401088": "telephone",
    "02828884": "bench",
    "04530566": "watercraft",
}

_KEEP = ("pointcloud.npz", "points.npz", ".lst", "metadata.yaml")
_INDEX_FILE = os.path.join(paths.OCCNET, "member_index.json")
_index_cache = None


def build_index(force: bool = False) -> dict:
    global _index_cache
    if _index_cache is not None and not force:
        return _index_cache

    if os.path.exists(_INDEX_FILE) and not force:
        with open(_INDEX_FILE) as f:
            _index_cache = json.load(f)
        return _index_cache

    from remotezip import RemoteZip

    paths.ensure(paths.OCCNET)
    index = {}
    with RemoteZip(paths.OCCNET_ZIP_URL) as z:
        for info in z.infolist():
            if info.filename.endswith(_KEEP):
                index[info.filename] = [
                    info.header_offset,
                    info.compress_size,
                    info.file_size,
                    info.compress_type,
                ]

    with open(_INDEX_FILE, "w") as f:
        json.dump(index, f)

    _index_cache = index
    return index


def _range(session, start: int, end: int, retries: int = 6) -> bytes:
    import time

    for attempt in range(retries):
        try:
            r = session.get(
                paths.OCCNET_ZIP_URL,
                headers={"Range": f"bytes={start}-{end}"},
                timeout=120,
            )
            if r.status_code in (429, 500, 502, 503, 504):
                raise IOError(f"HTTP {r.status_code}")

            r.raise_for_status()
            return r.content
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(3.0 * (attempt + 1))

    raise IOError("unreachable")


def _fetch_member(session, name: str, entry) -> bytes:
    header_offset, csize, fsize, ctype = entry

    head = _range(session, header_offset, header_offset + 29)
    sig, _, _, _, _, _, _, _, _, n, m = struct.unpack("<IHHHHHIIIHH", head)
    assert sig == 0x04034B50, f"bad local header for {name}"

    start = header_offset + 30 + n + m
    raw = _range(session, start, start + csize - 1)

    if ctype == 0:
        data = raw
    elif ctype == 8:
        data = zlib.decompress(raw, -15)
    else:
        raise ValueError(f"unsupported zip compression {ctype} for {name}")

    assert len(data) == fsize, f"size mismatch for {name}"
    return data


def fetch_members(names, workers: int = 16, verbose: bool = True) -> int:
    import requests

    index = build_index()
    todo = [n for n in names if not os.path.exists(os.path.join(paths.OCCNET, n))]

    missing = [n for n in todo if n not in index]
    if missing and verbose:
        print(
            f"[occnet] {len(missing)} requested members are not in the archive, e.g. {missing[:3]}"
        )
    todo = [n for n in todo if n in index]

    def job(name):
        try:
            with requests.Session() as s:
                data = _fetch_member(s, name, index[name])
        except Exception as e:
            return f"{name}: {type(e).__name__}: {e}"

        dst = os.path.join(paths.OCCNET, name)
        os.makedirs(os.path.dirname(dst), exist_ok=True)

        tmp = dst + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, dst)

        return None

    done = 0
    if todo:
        with ThreadPoolExecutor(workers) as ex:
            for err in ex.map(job, todo):
                if err is None:
                    done += 1
                    if verbose and done % 200 == 0:
                        print(f"[occnet] fetched {done}/{len(todo)}")
                else:
                    print(f"[occnet] FAILED {err}")

    return done


def read_split(cat: str, split: str = "test") -> list:
    name = f"ShapeNet/{cat}/{split}.lst"
    fetch_members([name], verbose=False)

    with open(os.path.join(paths.OCCNET, name)) as f:
        return [l.strip() for l in f if l.strip()]


def object_dir(cat: str, obj: str) -> str:
    return os.path.join(paths.OCCNET, "ShapeNet", cat, obj)


def has_object(cat: str, obj: str) -> bool:
    return f"ShapeNet/{cat}/{obj}/pointcloud.npz" in build_index()


def fetch_objects(pairs, workers: int = 16, verbose: bool = True) -> int:
    names = []
    for cat, obj in pairs:
        names += [
            f"ShapeNet/{cat}/{obj}/pointcloud.npz",
            f"ShapeNet/{cat}/{obj}/points.npz",
        ]

    return fetch_members(names, workers=workers, verbose=verbose)


def load_gt(cat: str, obj: str) -> dict:
    d = object_dir(cat, obj)
    pc = np.load(os.path.join(d, "pointcloud.npz"))
    pts = np.load(os.path.join(d, "points.npz"))

    occ = pts["occupancies"]
    q = pts["points"].astype(np.float32)
    if np.issubdtype(occ.dtype, np.uint8):
        occ = np.unpackbits(occ)[: q.shape[0]]

    return {
        "points": pc["points"].astype(np.float32),
        "normals": pc["normals"].astype(np.float32),
        "points_iou": q,
        "occ": occ.astype(bool),
        "loc": pc["loc"].astype(np.float32) if "loc" in pc.files else None,
        "scale": float(pc["scale"]) if "scale" in pc.files else None,
    }
