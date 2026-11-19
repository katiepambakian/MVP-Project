from __future__ import annotations

import json
import os
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import paths
from .gaussians import GaussianCloud

REPO = "ShapeSplats/shapenet_3dgs_preprocessed"
MEMBERS = ("coord.npy", "scale.npy", "quat.npy", "opacity.npy", "color.npy", "normal.npy")

_cache = {}


def _url(cat: str) -> str:
    from huggingface_hub import hf_hub_url

    return hf_hub_url(REPO, f"{cat}.zip", repo_type="dataset")


def _headers() -> dict:
    from huggingface_hub import get_token

    tok = get_token()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def category_index(cat: str, force: bool = False) -> dict:
    if cat in _cache and not force:
        return _cache[cat]

    f = os.path.join(paths.SHAPESPLAT, "_index", f"{cat}.json")
    if os.path.exists(f) and not force:
        with open(f) as fh:
            _cache[cat] = json.load(fh)
        return _cache[cat]

    from remotezip import RemoteZip

    index = {}
    with RemoteZip(_url(cat), headers=_headers()) as z:
        for info in z.infolist():
            if info.filename.endswith("/"):
                continue

            parts = info.filename.split("/")
            obj, member = parts[-2], parts[-1]
            index.setdefault(obj, {})[member] = [
                info.header_offset,
                info.compress_size,
                info.file_size,
                info.compress_type,
                info.filename,
            ]

    paths.ensure(os.path.dirname(f))
    with open(f, "w") as fh:
        json.dump(index, fh)

    _cache[cat] = index
    return index


def list_objects(cat: str) -> list:
    return sorted(category_index(cat).keys())


def object_dir(cat: str, obj: str) -> str:
    return os.path.join(paths.SHAPESPLAT, cat, obj)


def is_downloaded(cat: str, obj: str, members=MEMBERS) -> bool:
    d = object_dir(cat, obj)
    return all(os.path.exists(os.path.join(d, m)) for m in members)


_resolved = {}
_resolve_lock = threading.Lock()


def _wait_seconds(resp, default: float = 20.0) -> float:
    try:
        return min(float(resp.headers.get("Retry-After", default)), 330.0) + 1.0
    except ValueError:
        return default


def _cdn_url(cat: str, session, force: bool = False):
    with _resolve_lock:
        hit = _resolved.get(cat)
        if hit and not force and time.time() - hit[2] < 600:
            return hit[0], hit[1]

        while True:
            r = session.get(
                _url(cat),
                headers={**_headers(), "Range": "bytes=0-0"},
                allow_redirects=False,
                timeout=60,
            )
            if r.status_code == 429:
                time.sleep(_wait_seconds(r))
                continue

            if r.status_code in (301, 302, 303, 307, 308):
                from urllib.parse import urljoin

                entry = (urljoin(_url(cat), r.headers["Location"]), {}, time.time())
            else:
                r.raise_for_status()
                entry = (_url(cat), _headers(), time.time())

            _resolved[cat] = entry
            return entry[0], entry[1]


def _get_range(session, cat: str, start: int, end: int, retries: int = 8) -> bytes:
    force = False
    for attempt in range(retries):
        url, headers = _cdn_url(cat, session, force)
        force = False

        try:
            r = session.get(
                url,
                headers={**headers, "Range": f"bytes={start}-{end}"},
                timeout=300,
            )
            if r.status_code in (401, 403):
                force = True
                continue
            if r.status_code == 429:
                time.sleep(_wait_seconds(r))
                continue
            if r.status_code in (500, 502, 503, 504):
                raise IOError(f"HTTP {r.status_code}")

            r.raise_for_status()
            return r.content
        except (IOError, OSError):
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (attempt + 1))

    raise IOError(f"could not fetch bytes {start}-{end} of {cat}.zip")


def _fetch_object(cat: str, obj: str, entry: dict, members) -> None:
    import requests

    wanted = [m for m in members if m in entry]
    dst = object_dir(cat, obj)
    os.makedirs(dst, exist_ok=True)

    with requests.Session() as s:
        for m in wanted:
            off, csize, fsize, ctype, fname = entry[m]
            blob = _get_range(s, cat, off, off + 30 + len(fname.encode()) + 512 + csize - 1)
            sig, _, _, _, _, _, _, _, _, n, x = struct.unpack("<IHHHHHIIIHH", blob[:30])
            assert sig == 0x04034B50, f"bad local header for {cat}/{obj}/{m}"

            start = 30 + n + x
            if start + csize > len(blob):
                blob = b"\0" * start + _get_range(s, cat, off + start, off + start + csize - 1)

            raw = blob[start:start + csize]
            data = raw if ctype == 0 else zlib.decompress(raw, -15)
            assert len(data) == fsize, f"size mismatch for {cat}/{obj}/{m}"

            tmp = os.path.join(dst, m + ".part")
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, os.path.join(dst, m))


def fetch_objects(pairs, members=MEMBERS, workers: int = 8, verbose: bool = True) -> int:
    todo = [(c, o) for c, o in pairs if not is_downloaded(c, o, members)]

    jobs = []
    for c, o in todo:
        idx = category_index(c)
        if o not in idx:
            if verbose:
                print(f"[shapesplat] {c}/{o} is not in the dataset")
            continue
        jobs.append((c, o, idx[o], members))

    done = 0

    def job(a):
        try:
            _fetch_object(*a)
            return None
        except Exception as e:
            return f"{a[0]}/{a[1]}: {type(e).__name__}: {e}"

    if jobs:
        with ThreadPoolExecutor(workers) as ex:
            for err in ex.map(job, jobs):
                if err is None:
                    done += 1
                    if verbose and done % 100 == 0:
                        print(f"[shapesplat] fetched {done}/{len(jobs)} objects")
                else:
                    print(f"[shapesplat] FAILED {err}")

    return done


def load(cat: str, obj: str) -> GaussianCloud:
    return GaussianCloud.from_npy_dir(object_dir(cat, obj))
