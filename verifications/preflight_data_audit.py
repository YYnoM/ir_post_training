"""Real-data & visual crop audit (zero mock tensors).

Inspects the actual dev/confirm images in data/dev_manifest.csv using the exact
production loader (crop_size=256, default_max_side_for_task), surfaces degenerate
crops and scene-cluster duplication, and renders a 5-task visual contact sheet so
bad inputs are caught before touching a GPU.
"""

from __future__ import annotations

import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
from PIL import Image, ImageDraw

from paretosteer.data import default_max_side_for_task, image_pixel_sha256, load_image_tensor, load_manifest, tensor_to_pil

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
# Known official benchmark test-image pixel hashes that must never enter dev/confirm manifests
# (e.g. LOL-v1 eval15 1.png & 55.png were renamed into LOL-v2-Real Train/Input as 00001.png & 00055.png).
KNOWN_BENCHMARK_TEST_PIXEL_SHA256 = {
    "a006ab08fe1125e75ab6fae8477c1df066737a95e12503266c6544a6a0598074": "LOL-v1 eval15/1.png",
    "f0661afb088ffbad97cd817f4fd064d60e285c74d5f3a0e23fcd110dc15bdf9b": "LOL-v1 eval15/55.png",
}


def _scene_cluster(scene_id: str) -> str:
    stem = scene_id.split("/", 1)[-1]
    head = stem.split("_", 1)[0]
    # SIDD files share physical scene prefixes s001..s010 across cameras/ISOs
    if len(head) == 4 and head.startswith("s") and head[1:].isdigit():
        return head
    return stem


def _render_contact_sheet(samples_by_task: dict[str, list[tuple[str, Image.Image]]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = sorted(samples_by_task)
    cols = max((len(v) for v in samples_by_task.values()), default=1)
    w, h, pad, hdr = 192, 192, 6, 20
    canvas = Image.new("RGB", (cols * (w + pad) + pad, len(tasks) * (h + hdr + pad) + pad), (22, 22, 22))
    draw = ImageDraw.Draw(canvas)
    for r, task in enumerate(tasks):
        y0 = pad + r * (h + hdr + pad)
        for c, (label, im) in enumerate(samples_by_task[task]):
            x0 = pad + c * (w + pad)
            canvas.paste(im.resize((w, h), Image.BICUBIC), (x0, y0 + hdr))
            draw.text((x0 + 2, y0 + 4), label[:28], fill=(235, 235, 235))
    canvas.save(out_path)


def run() -> list[tuple[str, str]]:
    manifest = ROOT / "data/dev_manifest.csv"
    if not manifest.is_file():
        return [("FAIL", f"D0 missing manifest: {manifest}")]

    dev_items = load_manifest(manifest, split="dev")
    confirm_items = load_manifest(manifest, split="confirm")
    findings: list[tuple[str, str]] = []

    by_task = defaultdict(list)
    for it in dev_items:
        by_task[it.task].append(it)

    print(f"Manifest loaded: dev={len(dev_items)} confirm={len(confirm_items)} tasks={sorted(by_task)}")
    print("task       | n  | clusters | prompt_keys | luma_mean | luma_std | edge_grad | dark(<.12) | flat(std<.06)")

    samples_for_sheet: dict[str, list[tuple[str, Image.Image]]] = defaultdict(list)
    mismatched_prompt_tasks: list[str] = []
    cluster_advisories: list[str] = []
    flat_or_dark_advisories: list[str] = []
    missing_or_tiny = 0

    for task, items in sorted(by_task.items()):
        max_side = default_max_side_for_task(task)
        clusters = Counter(_scene_cluster(it.scene_id) for it in items)
        pkeys = Counter(it.prompt_key for it in items)
        if any(pk != task for pk in pkeys):
            mismatched_prompt_tasks.append(f"{task}->{dict(pkeys)}")

        lumas, stds, grads = [], [], []
        dark_n = flat_n = 0
        for idx, it in enumerate(items):
            x = load_image_tensor(it.input_path, crop_size=256, max_side=max_side)
            if min(x.shape[-2:]) < 256:
                missing_or_tiny += 1
            arr = x[0].permute(1, 2, 0).numpy()
            luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            gx = np.abs(np.diff(luma, axis=1)).mean()
            gy = np.abs(np.diff(luma, axis=0)).mean()
            lm, ls, gr = float(luma.mean()), float(luma.std()), float(0.5 * (gx + gy))
            lumas.append(lm)
            stds.append(ls)
            grads.append(gr)
            if lm < 0.12:
                dark_n += 1
            if ls < 0.06:
                flat_n += 1
            if idx < 5:
                samples_for_sheet[task].append((f"{task}:{it.scene_id.split('/')[-1][:18]}", tensor_to_pil(x)))

        print(
            f"{task:10s} | {len(items):2d} | {len(clusters):8d} | {str(dict(pkeys)):11s} | "
            f"{np.mean(lumas):9.3f} | {np.mean(stds):8.3f} | {np.mean(grads):9.4f} | "
            f"{dark_n:2d}/{len(items):2d}      | {flat_n:2d}/{len(items):2d}"
        )
        if len(clusters) < max(8, len(items) // 2):
            cluster_advisories.append(f"{task} has only {len(clusters)} unique physical scene clusters across {len(items)} dev images")
        if task not in ("lol",) and (flat_n >= len(items) // 4 or dark_n >= len(items) // 3):
            flat_or_dark_advisories.append(f"{task} has flat={flat_n}/{len(items)} dark={dark_n}/{len(items)} post-crop")

    sheet_path = ARTIFACTS / "preflight_dev_crops_5tasks.png"
    _render_contact_sheet(samples_for_sheet, sheet_path)
    print(f"Visual crop contact sheet saved to: {sheet_path}")

    if missing_or_tiny:
        findings.append(("FAIL", f"D1 {missing_or_tiny} dev crops smaller than 256x256"))
    else:
        findings.append(("PASS", f"D1 All {len(dev_items)} dev crops loaded cleanly at >=256x256 (sheet: {sheet_path.name})"))

    if mismatched_prompt_tasks:
        findings.append((
            "ADVISORY",
            f"D2 Manifest prompt_key differs from task ({', '.join(mismatched_prompt_tasks)}) — judge MUST use item.task, never item.prompt_key",
        ))
    else:
        findings.append(("PASS", "D2 Manifest task and prompt_key aligned across all tasks"))

    if cluster_advisories:
        findings.append(("ADVISORY", "D3 Low physical scene diversity: " + "; ".join(cluster_advisories)))
    else:
        findings.append(("PASS", "D3 Healthy physical scene cluster diversity across all tasks"))

    if flat_or_dark_advisories:
        findings.append(("ADVISORY", "D4 Degenerate crop warning: " + "; ".join(flat_or_dark_advisories)))
    else:
        findings.append(("PASS", "D4 No severe flat/dark crop degeneration outside low-light task"))

    seen_hashes: dict[str, str] = {}
    dup_pixels: list[str] = []
    leaked_tests: list[str] = []
    for it in (*dev_items, *confirm_items):
        h = image_pixel_sha256(it.input_path)
        if h in seen_hashes:
            dup_pixels.append(f"{it.id}({it.split})=={seen_hashes[h]}")
        seen_hashes[h] = f"{it.id}({it.split})"
        if h in KNOWN_BENCHMARK_TEST_PIXEL_SHA256:
            leaked_tests.append(f"{it.id}({it.split})=={KNOWN_BENCHMARK_TEST_PIXEL_SHA256[h]}")
    if dup_pixels or leaked_tests:
        findings.append((
            "FAIL",
            f"D5 Pixel-level leakage detected: duplicates={dup_pixels}, benchmark_test_overlaps={leaked_tests}",
        ))
    else:
        findings.append((
            "PASS",
            f"D5 Zero pixel-SHA256 duplicates across {len(seen_hashes)} dev+confirm images and zero known benchmark test overlaps",
        ))

    return findings


if __name__ == "__main__":
    for st, msg in run():
        print(f"{st:10s} {msg}")
