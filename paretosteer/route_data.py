"""Anti-leakage auditing, scene clustering, and split construction for AIO risk-aware routing."""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
import sys
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .backbone import ALL_PROMPT_KEYS
from .data import IMAGE_EXTS, image_pixel_sha256

ROUTE_AXES: Tuple[str, ...] = ("clean", "contrast", "dehaze", "shadow")
ROUTE_STRENGTHS: Tuple[float, ...] = (0.125, 0.25, 0.5, 0.75, 1.0)
ROUTE_TASKS: Tuple[str, ...] = ("denoising", "dehazing", "deraining", "lol", "deblurring")
ROUTE_BUDGETS: Tuple[float, ...] = (0.25, 0.5, 1.0)
PREF_PROFILES: Dict[str, Tuple[float, float]] = {
    "fidelity": (0.25, 0.0),
    "balanced": (0.25, 0.25),
    "perceptual": (0.50, 0.50),
}
ROUTE_COLUMNS = ("id", "scene_id", "task", "dataset", "input_path", "gt_path", "prompt_key")
VALID_ROUTE_SPLITS = ("train", "dev", "cal", "test")


def _dct_matrix(n: int = 32) -> np.ndarray:
    k = np.arange(n, dtype=np.float32)[:, None]
    i = np.arange(n, dtype=np.float32)[None, :]
    c = np.cos(np.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    c[0] *= np.sqrt(1.0 / n)
    c[1:] *= np.sqrt(2.0 / n)
    return c


FINGERPRINT_VERSION = "pil_box_dct32_v2"
_POPCNT8 = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
_DCT32 = _dct_matrix(32)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _d4_views(gray: np.ndarray) -> List[np.ndarray]:
    views, cur = [], gray
    for _ in range(4):
        views.append(cur)
        views.append(np.fliplr(cur))
        cur = np.rot90(cur)
    return views


def _bits_u64(bits: np.ndarray) -> int:
    val = 0
    for b in bits.astype(np.uint8).ravel():
        val = (val << 1) | int(b)
    return val


def _dhash64(gray: np.ndarray) -> int:
    arr = np.asarray(Image.fromarray(gray).resize((9, 8), Image.Resampling.BOX), dtype=np.int16)
    return _bits_u64(arr[:, 1:] > arr[:, :-1])


def _phash64(gray: np.ndarray) -> int:
    arr = np.asarray(Image.fromarray(gray).resize((32, 32), Image.Resampling.BOX), dtype=np.float32)
    dct = (_DCT32 @ arr @ _DCT32.T)[:8, :8]
    ac = dct.ravel()[1:]
    bits = np.zeros(64, dtype=np.uint8)
    bits[1:] = (ac > float(np.median(ac))).astype(np.uint8)
    return _bits_u64(bits)


def _ncc_pair(a: np.ndarray, b: np.ndarray) -> float:
    a0, b0 = a.astype(np.float32) - float(a.mean()), b.astype(np.float32) - float(b.mean())
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    return 0.0 if denom < 1e-8 else float(np.sum(a0 * b0) / denom)


def ncc_max_d4_arrays(ga: np.ndarray, gb: np.ndarray) -> float:
    return max(_ncc_pair(ga, v) for v in _d4_views(gb))


def _thumbnail(im: Image.Image) -> np.ndarray:
    return np.asarray(im.resize((64, 64), Image.Resampling.BOX), dtype=np.uint8)


def decode_thumbnail(fp: dict) -> np.ndarray:
    raw = base64.b64decode(fp["thumb64_b64"], validate=True)
    try:
        return np.frombuffer(zlib.decompress(raw), dtype=np.uint8).reshape(64, 64)
    except zlib.error as exc:
        raise ValueError("Invalid compressed thumbnail") from exc


def ncc_max_d4(path_a: Path, path_b: Path) -> float:
    with Image.open(path_a) as a, Image.open(path_b) as b:
        return ncc_max_d4_arrays(_thumbnail(a.convert("RGB").convert("L")), _thumbnail(b.convert("RGB").convert("L")))


def image_fingerprint(path: Path) -> dict:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        pix_sha = hashlib.sha256(f"{w}x{h}:".encode() + rgb.tobytes()).hexdigest()
        lum = rgb.convert("L")
        gray = np.asarray(lum)
        thumb = base64.b64encode(zlib.compress(_thumbnail(lum).tobytes())).decode("ascii")
    views = _d4_views(gray)
    dhashes = [_dhash64(v) for v in views]
    phashes = [_phash64(v) for v in views]
    return dict(
        path=str(path), width=w, height=h, file_sha256=file_sha256(path), pixel_sha256=pix_sha,
        thumb64_b64=thumb, dhash0=dhashes[0], phash0=phashes[0], dhashes_d4=dhashes, phashes_d4=phashes,
    )


def _min_d4_hamming(arr_d4: np.ndarray, h0: int) -> np.ndarray:
    if len(arr_d4) == 0:
        return np.empty(0, dtype=np.int32)
    xor = np.bitwise_xor(arr_d4, np.uint64(h0))
    return _POPCNT8[xor.view(np.uint8)].reshape(-1, 8, 8).sum(axis=2, dtype=np.uint8).min(axis=1)


def _json_entry(e: dict, version: str, path: Path) -> dict:
    if not isinstance(e, dict):
        raise ValueError(f"Invalid blacklist entry in {path}")
    entry = dict(e, label=e.get("rel") or e.get("label") or path.name)
    for key in ("pixel_sha256", "file_sha256"):
        digest = e.get(key, "")
        if (key == "pixel_sha256" or digest) and (
            not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError(f"Invalid {key} in {path}")
    keys = ("dhashes_d4", "phashes_d4")
    if any(k in e for k in (*keys, "dhash0", "phash0")):
        if version != FINGERPRINT_VERSION:
            raise ValueError(f"Missing or incompatible fingerprint_version in {path}")
        for k in keys:
            if not isinstance(e.get(k), list) or len(e[k]) != 8:
                raise ValueError(f"Invalid {k} in {path}")
            vals = [int(x, 16) if isinstance(x, str) else x for x in e[k]]
            if any(type(x) is not int or not 0 <= x < 2**64 for x in vals):
                raise ValueError(f"Invalid {k} in {path}")
            entry[k] = vals
        if "thumb64_b64" in e:
            decode_thumbnail(e)
    return entry


def _sources(sources):
    for raw in sources or ():
        for tok in str(raw).split(","):
            if not tok.strip():
                raise ValueError("Empty blacklist source")
            yield Path(tok.strip()).resolve()


def _workers(n: int = 12) -> int:
    return max(1, min(n, max(4, (os.cpu_count() or 6) // 2)))


def _progress(msg: str) -> None:
    print(f"[route-data] {msg}", file=sys.stderr, flush=True)


def load_blacklist(sources: Sequence[Path | str] | None) -> List[dict]:
    entries = []
    seen_paths: Dict[Path, str] = {}
    for p in _sources(sources):
        if not p.exists():
            raise FileNotFoundError(p)
        if p.suffix.lower() == ".json" and p.is_file():
            data = json.loads(p.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict) or not isinstance(data.get("entries"), list) or not data["entries"]:
                raise ValueError(f"Expected nonempty blacklist entries in {p}")
            if data.get("n_dev_images", len(data["entries"])) != len(data["entries"]):
                raise ValueError(f"Blacklist size mismatch in {p}")
            entries.extend(_json_entry(e, data.get("fingerprint_version"), p) for e in data["entries"])
            continue
        images = []
        if p.is_dir():
            images = [(f"{p.name}:{x.relative_to(p).as_posix()}", x) for x in sorted(p.rglob("*"))
                      if x.is_file() and x.suffix.lower() in IMAGE_EXTS]
        elif p.suffix.lower() in IMAGE_EXTS:
            images.append((p.name, p))
        elif p.suffix.lower() == ".csv":
            with p.open("r", encoding="utf-8-sig", newline="") as f:
                for idx, row in enumerate(csv.DictReader(f, strict=True), 2):
                    for col in ("input_path", "gt_path"):
                        val = (row.get(col) or "").strip()
                        if val:
                            images.append((f"{p.name}:{row.get('id') or idx}:{col}", (p.parent / val).resolve()))
        else:
            raise ValueError(f"Unsupported blacklist source: {p}")
        if not images:
            raise ValueError(f"Empty blacklist source: {p}")
        for label, img in images:
            seen_paths.setdefault(img, label)
    if seen_paths:
        uniq = list(seen_paths.items())
        if len(uniq) >= 500:
            _progress(f"Fingerprinting {len(uniq)} unique blacklist images...")
        with ThreadPoolExecutor(max_workers=_workers()) as ex:
            for k, ((_, label), fp) in enumerate(zip(uniq, ex.map(image_fingerprint, (img for img, _ in uniq))), 1):
                entries.append(dict(label=label, **fp))
                if len(uniq) >= 500 and (k % 2000 == 0 or k == len(uniq)):
                    _progress(f"  blacklist fingerprints: {k}/{len(uniq)}")
    return entries


def _blacklist_hits(rows, fp_map, entries):
    exact, near = [], []
    hashes = {k: {e[k]: e["label"] for e in entries if e.get(k)} for k in ("pixel_sha256", "file_sha256")}
    d4_uniq: Dict[tuple, dict] = {}
    for e in entries:
        if e.get("dhashes_d4"):
            sig = (tuple(e["dhashes_d4"]), tuple(e["phashes_d4"]), e.get("thumb64_b64", "") or e.get("path", ""))
            d4_uniq.setdefault(sig, e)
    d4 = list(d4_uniq.values())
    ds = np.array([e["dhashes_d4"] for e in d4], dtype=np.uint64)
    ps = np.array([e["phashes_d4"] for e in d4], dtype=np.uint64)

    pending: Dict[str, Tuple[dict, List[Tuple[str, str]]]] = {}
    for row in rows:
        for role in ("input", "gt"):
            if not row[role + "_path"]:
                continue
            fp = fp_map[row[role + "_path"]]
            key = next((k for k in hashes if fp[k] in hashes[k]), None)
            if key:
                exact.append(dict(id=row["id"], role=role, match=hashes[key][fp[key]], kind=key))
            elif d4:
                pending.setdefault(fp["pixel_sha256"], (fp, []))[1].append((row["id"], role))

    if not pending:
        return exact, near

    q_items = list(pending.values())
    if len(q_items) >= 500:
        _progress(f"Scanning {len(q_items)} unique query images vs {len(d4)} unique blacklist signatures...")

    def _scan_one(item):
        fp = item[0]
        dd = _min_d4_hamming(ds, fp["dhash0"])
        pd = _min_d4_hamming(ps, fp["phash0"])
        idx = np.flatnonzero((dd <= 8) | (pd <= 10))
        return [(int(i), int(dd[i]), int(pd[i])) for i in idx]

    thumb_q: Dict[str, np.ndarray] = {}
    thumb_b: Dict[int, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=_workers()) as ex:
        for q_no, ((fp, refs), cands) in enumerate(zip(q_items, ex.map(_scan_one, q_items)), 1):
            for i, d_i, p_i in cands:
                e = d4[i]
                if e.get("thumb64_b64"):
                    tq = thumb_q.setdefault(fp["pixel_sha256"], decode_thumbnail(fp))
                    tb = thumb_b.setdefault(i, decode_thumbnail(e))
                    ncc = ncc_max_d4_arrays(tq, tb)
                elif e.get("path") and Path(e["path"]).is_file():
                    ncc = ncc_max_d4(Path(fp["path"]), Path(e["path"]))
                else:
                    ncc = None
                if ncc is None or ncc >= 0.85 or (d_i <= 4 and p_i <= 6):
                    ncc_r = None if ncc is None else round(ncc, 4)
                    for row_id, role in refs:
                        near.append(dict(id=row_id, role=role, match=e["label"], dhash=d_i, phash=p_i, ncc=ncc_r))
            if len(q_items) >= 500 and (q_no % 2000 == 0 or q_no == len(q_items)):
                _progress(f"  blacklist scan: {q_no}/{len(q_items)} near_hits={len(near)}")
    return exact, near


def _fingerprints(rows, full=True):
    paths = list(dict.fromkeys(r[c] for r in rows for c in ("input_path", "gt_path") if r[c]))

    def read(path):
        return image_fingerprint(Path(path)) if full else dict(pixel_sha256=image_pixel_sha256(Path(path)))

    if full and len(paths) >= 500:
        _progress(f"Fingerprinting {len(paths)} unique manifest images...")
    out: Dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=_workers()) as ex:
        for k, (path, fp) in enumerate(zip(paths, ex.map(read, paths)), 1):
            out[path] = fp
            if full and len(paths) >= 500 and (k % 2000 == 0 or k == len(paths)):
                _progress(f"  manifest fingerprints: {k}/{len(paths)}")
    return out


def _verify_pixels(rows, fp_map):
    for r in rows:
        for role in ("input", "gt"):
            path = r[role + "_path"]
            digest = fp_map[path]["pixel_sha256"] if path else ""
            key = role + "_sha256"
            if r.get(key) and r[key] != digest:
                raise ValueError(f"Stale {key} for {r['id']}")
            r[key] = digest


def ensure_exact_clusters(rows: List[dict]) -> None:
    """Ensure cluster_id merges shared scene/cluster/parent keys and identical input/GT pixels."""
    if not rows:
        return
    uf = _UnionFind(len(rows))
    owners: Dict[str, int] = {}

    def link(key: str, idx: int) -> None:
        if key in owners:
            uf.union(owners[key], idx)
        else:
            owners[key] = idx

    for i, r in enumerate(rows):
        for k, v in _scene_keys(r):
            link(f"{k}:{v}", i)
        for col in ("input_sha256", "gt_sha256"):
            if r.get(col):
                link(f"pix:{r[col]}", i)
    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(rows)):
        groups[uf.find(i)].append(i)
    for root_idx, members in groups.items():
        existing = sorted({rows[m]["cluster_id"] for m in members if rows[m].get("cluster_id")})
        cid = existing[0] if len(existing) == 1 else f"cl_{root_idx:05d}"
        for m in members:
            rows[m]["cluster_id"] = cid


def verify_rows_against_blacklist(rows, exclude_sources):
    entries = load_blacklist(exclude_sources)
    fp_map = _fingerprints(rows, full=bool(entries))
    _verify_pixels(rows, fp_map)
    ensure_exact_clusters(rows)
    if entries:
        exact, near = _blacklist_hits(rows, fp_map, entries)
        if exact or near:
            raise ValueError(f"Blacklist overlap: exact={len(exact)} near={len(near)} first={(exact or near)[0]}")


def collect_excluded_pixel_hashes(sources: Sequence[Path | str] | None) -> Dict[str, str]:
    return {e["pixel_sha256"]: e["label"] for e in load_blacklist(sources) if e.get("pixel_sha256")}


def _read_manifest(path: Path) -> List[dict]:
    path = Path(path).resolve()
    rows: List[dict] = []
    seen = set()
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f, strict=True)
        cols = rd.fieldnames or []
        if len(set(cols)) != len(cols):
            raise ValueError(f"Duplicate CSV headers in {path}")
        if not set(ROUTE_COLUMNS).issubset(cols):
            raise ValueError(f"Manifest {path} missing required columns {ROUTE_COLUMNS}")
        for row in rd:
            if None in row or None in row.values():
                raise ValueError(f"Malformed row {rd.line_num} in {path}")
            r = {k: v.strip() for k, v in row.items()}
            if any(not r[k] for k in ROUTE_COLUMNS if k != "gt_path"):
                raise ValueError(f"Empty required field at row {rd.line_num} in {path}")
            if r["id"] in seen or r["prompt_key"] not in ALL_PROMPT_KEYS:
                raise ValueError(f"Duplicate id or invalid prompt_key at row {rd.line_num}")
            if r["task"] not in ROUTE_TASKS:
                raise ValueError(f"Invalid task at row {rd.line_num}")
            seen.add(r["id"])
            sp = r.get("split", "")
            if sp and sp not in VALID_ROUTE_SPLITS:
                raise ValueError(f"Invalid split '{sp}' at row {rd.line_num}")
            for col in ("input_path", "gt_path"):
                if r[col]:
                    r[col] = str((path.parent / r[col]).resolve())
            rows.append(r)
    if not rows:
        raise ValueError(f"Empty route manifest: {path}")
    if len({bool(r.get("split")) for r in rows}) > 1:
        raise ValueError("Partially assigned split column")
    return rows


def _scene_keys(r):
    for key in ("scene_id", "cluster_id", "parent_id"):
        if r.get(key):
            yield key, r[key]
    yield "parent_id", r["id"]


def load_route_manifest(path: Path, split: Optional[str] = None) -> List[dict]:
    if split is not None and split not in VALID_ROUTE_SPLITS:
        raise ValueError(f"Invalid split {split!r}")
    rows = _read_manifest(path)
    for r in rows:
        if r["gt_path"]:
            with Image.open(r["input_path"]) as x, Image.open(r["gt_path"]) as gt:
                if x.size != gt.size:
                    raise ValueError(f"Native size mismatch for {r['id']}: {x.size} vs {gt.size}")
    if len({r.get("split") for r in rows}) > 1:
        _verify_pixels(rows, _fingerprints(rows, full=False))
        owners = {}
        for r in rows:
            keys = [*_scene_keys(r), ("pix", r["input_sha256"]), ("pix", r["gt_sha256"])]
            for k in keys:
                if k[1] and owners.setdefault(k, r["split"]) != r["split"]:
                    raise ValueError(f"Cross-split leakage for {k} at {r['id']}")
    selected = [r for r in rows if split is None or r.get("split") == split]
    if not selected:
        raise ValueError(f"Empty route manifest (split={split}): {path}")
    return selected


def write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


class _UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def audit_route_manifest(
    manifest: Path,
    out: Path,
    *,
    exclude_sources: Sequence[Path | str] | None = None,
    near_dup_within: bool = True,
    split_ratios: Optional[Tuple[float, float, float, float]] = None,
    seed: int = 2026,
    fail_on_overlap: bool = True,
) -> dict:
    """Audit manifest against blacklist and within-pool duplicates, cluster scenes, and optionally split."""
    manifest = Path(manifest).resolve()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    out_csv = out / "audited_manifest.csv"
    report_path = out / "route_audit_report.json"
    provenance = dict(manifest=str(manifest), manifest_sha256=None,
                      fingerprint_version=FINGERPRINT_VERSION, exclude_sources_sha256={})
    try:
        provenance["manifest_sha256"] = file_sha256(manifest)
        rows = _read_manifest(manifest)
        if split_ratios is not None:
            if rows[0].get("split"):
                raise ValueError("Cannot reassign existing splits with --split-ratios")
            if (len(split_ratios) != 4 or any(not np.isfinite(x) or x < 0 for x in split_ratios)
                    or abs(sum(split_ratios) - 1.0) > 1e-6):
                raise ValueError("Expected four nonnegative split ratios summing to 1")
        for p in _sources(exclude_sources):
            files = sorted(x for x in p.rglob("*") if x.suffix.lower() in IMAGE_EXTS and x.is_file()) if p.is_dir() else [p]
            for file in files:
                provenance["exclude_sources_sha256"][str(file)] = file_sha256(file)
        bl = load_blacklist(exclude_sources)
        fp_map = _fingerprints(rows)
        _verify_pixels(rows, fp_map)
    except (ValueError, OSError, csv.Error) as exc:
        out_csv.unlink(missing_ok=True)
        write_json_atomic(report_path, dict(**provenance, status="FAIL", error=str(exc)))
        raise

    exact_hits, near_hits = _blacklist_hits(rows, fp_map, bl)
    size_errs = []
    uf = _UnionFind(len(rows))
    key_owner: Dict[str, int] = {}

    def link(key: str, idx: int) -> None:
        if key in key_owner:
            uf.union(key_owner[key], idx)
        else:
            key_owner[key] = idx

    unique = {}
    for i, r in enumerate(rows):
        for key, value in _scene_keys(r):
            link(f"{key}:{value}", i)
        x, gt = fp_map[r["input_path"]], fp_map.get(r["gt_path"])
        if gt and (x["width"], x["height"]) != (gt["width"], gt["height"]):
            size_errs.append(dict(id=r["id"], input_wh=[x["width"], x["height"]], gt_wh=[gt["width"], gt["height"]]))
        for fp in (x, gt):
            if fp:
                sha = fp["pixel_sha256"]
                link(f"pix:{sha}", i)
                unique.setdefault(sha, (i, fp))

    # Compare each distinct decoded image once, independently of input/GT role.
    if near_dup_within and len(rows) > 1:
        owners, reps = zip(*unique.values())
        d4_d = np.array([fp["dhashes_d4"] for fp in reps], dtype=np.uint64)
        d4_p = np.array([fp["phashes_d4"] for fp in reps], dtype=np.uint64)
        n_rep = len(reps)
        if n_rep >= 500:
            _progress(f"Within-pool near-duplicate scan across {n_rep} unique images...")

        def _within_one(i: int) -> List[int]:
            dd = _min_d4_hamming(d4_d[i + 1 :], reps[i]["dhash0"])
            pd = _min_d4_hamming(d4_p[i + 1 :], reps[i]["phash0"])
            return [int(j) for j in (np.flatnonzero((dd <= 6) & (pd <= 8)) + i + 1)]

        thumb_cache: Dict[int, np.ndarray] = {}
        with ThreadPoolExecutor(max_workers=_workers()) as ex:
            for i, js in enumerate(ex.map(_within_one, range(max(0, n_rep - 1)))):
                a = owners[i]
                for j in js:
                    b = owners[j]
                    if uf.find(a) != uf.find(b):
                        ta = thumb_cache.setdefault(i, decode_thumbnail(reps[i]))
                        tb = thumb_cache.setdefault(j, decode_thumbnail(reps[j]))
                        if ncc_max_d4_arrays(ta, tb) >= 0.90:
                            uf.union(a, b)
                if n_rep >= 500 and ((i + 1) % 2000 == 0 or i + 1 == n_rep - 1):
                    _progress(f"  within-pool scan: {i + 1}/{n_rep - 1}")

    # Canonical cluster IDs and split-leakage verification
    clusters: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(rows)):
        clusters[uf.find(i)].append(i)
    split_leaks = []
    for root_idx, members in sorted(clusters.items()):
        cid = f"cl_{root_idx:05d}"
        sps = {rows[m].get("split", "") for m in members if rows[m].get("split", "")}
        if len(sps) > 1:
            split_leaks.append(dict(cluster_id=cid, splits=sorted(sps), ids=[rows[m]["id"] for m in members[:6]]))
        for m in members:
            rows[m]["cluster_id"] = cid

    if split_ratios is not None:
        rng = np.random.default_rng(seed)
        by_task_cl: Dict[str, List[int]] = defaultdict(list)
        for root_idx, members in sorted(clusters.items()):
            by_task_cl[rows[members[0]]["task"]].append(root_idx)
        for task, cl_roots in sorted(by_task_cl.items()):
            arr = list(cl_roots)
            rng.shuffle(arr)
            n = len(arr)
            cuts = [int(round(n * sum(split_ratios[:k]))) for k in (1, 2, 3)]
            bounds = [(0, cuts[0], "train"), (cuts[0], cuts[1], "dev"), (cuts[1], cuts[2], "cal"), (cuts[2], n, "test")]
            for lo, hi, sp_name in bounds:
                for root_idx in arr[lo:hi]:
                    for m in clusters[root_idx]:
                        rows[m]["split"] = sp_name

    # Write audited CSV (portable relative paths; remove stale artifact on failure)
    passed = not (exact_hits or near_hits or size_errs or split_leaks)
    if passed:
        tmp = out_csv.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                rec = r.copy()
                for col in ("input_path", "gt_path"):
                    if rec[col]:
                        try:
                            rec[col] = os.path.relpath(rec[col], out).replace("\\", "/")
                        except ValueError:
                            rec[col] = Path(rec[col]).as_posix()
                w.writerow(rec)
        tmp.replace(out_csv)
    else:
        out_csv.unlink(missing_ok=True)

    by_task: Dict[str, dict] = {}
    for task in sorted({r["task"] for r in rows}):
        sub = [r for r in rows if r["task"] == task]
        sp_counts = defaultdict(int)
        for r in sub:
            if r.get("split"):
                sp_counts[r["split"]] += 1
        by_task[task] = dict(
            n_rows=len(sub),
            n_clusters=len({r["cluster_id"] for r in sub}),
            n_unique_inputs=len({r["input_sha256"] for r in sub}),
            n_unique_gt=len({r["gt_sha256"] for r in sub if r["gt_sha256"]}),
            splits=dict(sp_counts),
        )

    report = dict(
        **provenance, status="PASS" if passed else "FAIL",
        audited_manifest=str(out_csv) if passed else None,
        n_rows=len(rows),
        n_clusters=len(clusters),
        n_blacklist=len(bl),
        exact_overlaps=exact_hits,
        near_overlaps=near_hits,
        size_mismatches=size_errs,
        split_leakages=split_leaks,
        by_task=by_task,
    )
    write_json_atomic(report_path, report)
    if fail_on_overlap and not passed:
        raise ValueError(
            f"Route audit FAILED: exact={len(exact_hits)} near={len(near_hits)} "
            f"size_err={len(size_errs)} split_leaks={len(split_leaks)}"
        )
    return report
