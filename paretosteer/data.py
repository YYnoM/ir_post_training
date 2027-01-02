from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch

from .backbone import ALL_PROMPT_KEYS

INPUT_BUCKET_DIRS = {"input", "inputs", "low", "noisy", "hazy", "rainy", "blur", "blurry", "degraded", "in"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
VALID_SPLITS = {"dev", "confirm"}
REQUIRED_COLUMNS = ("id", "scene_id", "task", "split", "input_path", "prompt_key")

_GT_TARGET_TOKENS = {"gt", "gts", "target", "targets", "high", "clean", "sharp", "groundtruth"}


def _has_gt_token(component: str) -> bool:
    tokens = re.findall(r"[a-z0-9]+", component.lower())
    return any(t in _GT_TARGET_TOKENS for t in tokens) or ("ground", "truth") in zip(tokens, tokens[1:])


def _is_gt_target_path(raw_path: Path, resolved: Path, base_dir: Path) -> bool:
    for path in (raw_path, resolved):
        if _has_gt_token(path.stem):
            return True
        if path.is_absolute() and path.is_relative_to(base_dir):
            path = path.relative_to(base_dir)
        if any(_has_gt_token(part) for part in path.parent.parts):
            return True
    return False


FORBIDDEN_BENCHMARK_TOKENS: Tuple[str, ...] = (
    "polyu",
    "rtts",
    "cbsd68",
    "urban100",
    "kodak24",
    "mcmaster",
    "rain100l",
    "rain100h",
    "sots",
    "eval15",
    "gopro_test",
    "realblur_test",
    "exdark",
    "o-haze",
    "ohaze",
    "lime",
    "mef",
)


@dataclass(frozen=True)
class SceneItem:
    id: str
    scene_id: str
    task: str
    split: str
    input_path: Path
    prompt_key: str


def scene_cluster_id(scene_id: str, task: str | None = None) -> str:
    text = str(scene_id)
    leaf = text.split("/")[-1]
    m = re.match(r"^(s\d+)[_-]", leaf, re.I)
    prefix = task or (text.split("/")[0] if "/" in text else "scene")
    return f"{prefix}/{m.group(1).lower()}" if m else text


def _check_forbidden_provenance(path_str: str) -> Optional[str]:
    parts = re.findall(r"[a-z0-9]+", path_str.lower())
    for part in parts:
        if part in FORBIDDEN_BENCHMARK_TOKENS:
            return part
    for pair in zip(parts, parts[1:]):
        if pair in {("o", "haze"), ("gopro", "test"), ("realblur", "test"), ("lol", "eval15")}:
            return "_".join(pair)
    return None


def load_manifest(
    csv_path: Path,
    split: Optional[str] = None,
    allow_benchmark_names: bool = False,
) -> List[SceneItem]:
    csv_path = Path(csv_path).resolve()
    base_dir = csv_path.parent
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty manifest: {csv_path}")
        columns = [col.strip().lower() for col in reader.fieldnames]
        if len(set(columns)) != len(columns):
            raise ValueError("Duplicate manifest columns")
        if set(columns) & (_GT_TARGET_TOKENS | {"gt_path", "ground_truth"}):
            raise ValueError("GT columns are strictly prohibited")
        if set(columns) != set(REQUIRED_COLUMNS):
            raise ValueError(f"Expected exactly {REQUIRED_COLUMNS}")
        reader.fieldnames = columns
        rows = list(reader)

    items: List[SceneItem] = []
    path_splits = {}
    seen_ids = set()
    scene_splits: Dict[str, str] = {}

    for row_idx, r in enumerate(rows, start=2):
        if None in r or None in r.values():
            raise ValueError(f"Malformed row {row_idx}")
        item_id, scene_id, task, sp, raw_path, prompt_key = (r[key].strip() for key in REQUIRED_COLUMNS)

        if not item_id or item_id in seen_ids:
            raise ValueError(f"Row {row_idx}: duplicate or empty id '{item_id}'")
        seen_ids.add(item_id)

        if not scene_id:
            raise ValueError(f"Row {row_idx}: empty scene_id")
        if sp not in VALID_SPLITS:
            raise ValueError(f"Row {row_idx}: invalid split '{sp}' (expected {VALID_SPLITS})")
        if prompt_key not in ALL_PROMPT_KEYS:
            raise ValueError(
                f"Row {row_idx}: invalid prompt_key '{prompt_key}' (expected one of {ALL_PROMPT_KEYS})"
            )

        prev_split = scene_splits.get(scene_id)
        if prev_split is not None and prev_split != sp:
            raise ValueError(
                f"Scene leakage detected: scene_id '{scene_id}' appears in both '{prev_split}' and '{sp}'"
            )
        scene_splits[scene_id] = sp

        p = Path(raw_path)
        resolved = (base_dir / p).resolve()
        if _is_gt_target_path(p, resolved, base_dir):
            raise ValueError(f"Row {row_idx}: GT target path is strictly prohibited: {resolved}")
        if path_splits.setdefault(resolved, sp) != sp:
            raise ValueError(f"Split leakage for {resolved}")
        if not resolved.is_file():
            raise FileNotFoundError(f"Row {row_idx}: input image not found: {resolved}")

        if not allow_benchmark_names:
            hit = _check_forbidden_provenance(str(resolved)) or _check_forbidden_provenance(scene_id)
            if hit is not None:
                raise ValueError(
                    f"Row {row_idx}: forbidden benchmark token '{hit}' detected in input-only manifest "
                    f"({resolved}). Remove official test benchmarks from training/dev manifests."
                )

        items.append(SceneItem(item_id, scene_id, task, sp, resolved, prompt_key))

    if split is not None:
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split filter '{split}'")
        items = [it for it in items if it.split == split]
    return items


def load_image_tensor(
    path: Path,
    crop_size: int = 0,
    max_side: int = 0,
    device: Optional[torch.device | str] = None,
) -> torch.Tensor:
    with Image.open(path) as im:
        if min(im.size) < 16:
            raise ValueError(f"Minimum image dimension is 16: {path}")
        im = im.convert("RGB")
        if max_side > 0 and max(im.size) > max_side:
            w, h = im.size
            scale = max_side / float(max(w, h))
            im = im.resize((max(16, int(round(w * scale))), max(16, int(round(h * scale)))), Image.BICUBIC)
        if crop_size > 0:
            w, h = im.size
            cw = min(crop_size, w)
            ch = min(crop_size, h)
            x0 = (w - cw) // 2
            y0 = (h - ch) // 2
            im = im.crop((x0, y0, x0 + cw, y0 + ch))
        arr = np.asarray(im, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    if device is not None:
        t = t.to(device)
    return t


def tensor_to_pil(img: torch.Tensor) -> Image.Image:
    if img.ndim == 4:
        img = img[0]
    arr = (img.detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def prepare_manifest_from_dir(
    root_dir: Path,
    dest_csv: Path,
    per_task: int = 32,
    confirm_ratio: float = 0.25,
    allow_benchmark_names: bool = False,
    relative_paths: bool = True,
) -> Tuple[Path, Dict[str, int]]:
    if not 0 <= confirm_ratio < 1 or per_task < 1:
        raise ValueError("Expected 0 <= confirm_ratio < 1 and per_task >= 1")
    root_dir = Path(root_dir).resolve()
    dest_csv = Path(dest_csv).resolve()
    rows: List[Dict[str, str]] = []
    counts: Dict[str, int] = {}

    for task_dir in sorted(p for p in root_dir.iterdir() if p.is_dir()):
        task = task_dir.name.lower()
        prompt_key = task if task in ALL_PROMPT_KEYS else ("lol" if "backlit" in task or "low" in task else "ambiguous")
        scenes: Dict[str, Path] = {}
        for p in sorted(task_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            if _is_gt_target_path(p, p.resolve(), root_dir):
                continue
            rel_parts = p.relative_to(task_dir).parts
            if len(rel_parts) > 1 and rel_parts[0].lower() in INPUT_BUCKET_DIRS:
                rel_parts = rel_parts[1:]
            scene_key = f"{task}/{rel_parts[0] if len(rel_parts) > 1 else p.stem}"
            scenes.setdefault(scene_key, p)

        scene_items = list(scenes.items())[:per_task]
        n_confirm = max(1, int(round(len(scene_items) * confirm_ratio))) if confirm_ratio > 0 and len(scene_items) >= 4 else 0
        n_dev = len(scene_items) - n_confirm
        for idx, (scene_id, img_path) in enumerate(scene_items):
            if not allow_benchmark_names:
                hit = _check_forbidden_provenance(str(img_path)) or _check_forbidden_provenance(scene_id)
                if hit is not None:
                    raise ValueError(f"Refusing to add forbidden benchmark token '{hit}' from {img_path}")
            split = "dev" if idx < n_dev else "confirm"
            path = img_path.resolve()
            if relative_paths and path.is_relative_to(dest_csv.parent):
                path = path.relative_to(dest_csv.parent)
            rows.append(dict(
                id=f"{task}_{idx:04d}", scene_id=scene_id, task=task, split=split,
                input_path=path.as_posix(), prompt_key=prompt_key,
            ))
        counts[task] = len(scene_items)

    if not rows:
        raise ValueError("No input images found after excluding paired targets")
    dest_csv.parent.mkdir(parents=True, exist_ok=True)
    with dest_csv.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(REQUIRED_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)

    load_manifest(dest_csv, allow_benchmark_names=allow_benchmark_names)
    return dest_csv, counts


def stratified_select(items: Sequence[SceneItem], limit: int, seed: int) -> Tuple[List[SceneItem], Dict[str, int]]:
    rng = np.random.default_rng(seed)
    groups = {}
    for item in items:
        groups.setdefault(item.task, []).append(item)
    tasks = sorted(groups)
    rng.shuffle(tasks)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    counts = dict.fromkeys(tasks, 0)
    while tasks and len(selected) < limit:
        for task in tasks:
            selected.append(groups[task].pop())
            counts[task] += 1
            if len(selected) == limit:
                break
        tasks = [task for task in tasks if groups[task]]
    return selected, counts


TASK_DEFAULT_MAX_SIDE: Dict[str, int] = {"backlit": 512, "dehazing": 512, "denoising": 0, "deraining": 0, "lol": 0}


def default_max_side_for_task(task: str) -> int:
    return TASK_DEFAULT_MAX_SIDE.get(task.lower().strip(), 0)


def image_pixel_sha256(path: Path) -> str:
    """SHA-256 of decoded RGB dimensions and pixel bytes (catches re-encoded or renamed copies)."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).hexdigest()


def collect_pixel_hashes(path: Path) -> Dict[str, str]:
    """Collect decoded RGB pixel SHA-256 hashes from a CSV manifest, image directory, or image file."""
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        return {
            image_pixel_sha256(img): str(img.relative_to(path))
            for img in sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        }
    if path.suffix.lower() in IMAGE_EXTS:
        return {image_pixel_sha256(path): path.name}
    hashes: Dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = [c for c in ("input_path", "gt_path") if c in (reader.fieldnames or ())]
        if not cols:
            raise ValueError(f"No input_path/gt_path column in {path}")
        for idx, row in enumerate(reader, start=2):
            label = (row.get("id") or f"row{idx}").strip()
            for col in cols:
                raw = (row.get(col) or "").strip()
                if raw:
                    hashes.setdefault(image_pixel_sha256((path.parent / raw).resolve()), f"{path.name}:{label}:{col}")
    return hashes


def _atomic_write(path: Path, content: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf8")
    tmp.replace(path)


def write_rows(path: Path, rows) -> None:
    _atomic_write(path, "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))


def write_report(path: Path, report):
    _atomic_write(path, json.dumps(report, allow_nan=False, indent=2))
    return report
