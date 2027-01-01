"""Unit and invariant tests for the AIO two-stage risk-aware routing stack."""
from __future__ import annotations

import csv
import io
from contextlib import redirect_stderr
from unittest.mock import Mock, patch
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from paretosteer import route_cache, route_eval, router
from paretosteer.__main__ import _validate_numbers, build_parser
from paretosteer.backbone import INSTRUCTIR_ROOT, load_frozen_instructir
from paretosteer.gates import load_text_cache
from paretosteer.lora import LoRAInstructIR, compose_lora_backbone
from paretosteer.route_cache import (
    CACHE_SCHEMA_VERSION,
    _config_hash,
    _safe_quantile,
    PHYS_DIM,
    RESP_DIM,
    VIS_DIM,
    _write_shard_atomic,
    base_forward_with_features,
    build_route_cache,
    compute_stage1_phys,
    compute_stage2_response,
    verify_shard,
)
from paretosteer.route_data import (
    FINGERPRINT_VERSION,
    ROUTE_AXES,
    ROUTE_COLUMNS,
    ROUTE_STRENGTHS,
    audit_route_manifest,
    image_fingerprint,
    load_blacklist,
    load_route_manifest,
    verify_rows_against_blacklist,
)
from paretosteer.route_eval import clopper_pearson_upper, scene_bootstrap_ci
from paretosteer.router import (
    FeatureScaler,
    N_STRENGTHS,
    RouteEnsemble,
    RouteHead,
    calibrate_router,
    conformal_threshold,
    resolve_thresholds,
    ensemble_safety_score,
    route_image,
    select_stage2_strength,
    train_router,
)


def _save_pattern_img(path: Path, seed: int, size: tuple[int, int] = (64, 48), rot90: int = 0) -> None:
    rng = np.random.default_rng(seed)
    w, h = size
    low = rng.uniform(0.0, 255.0, size=(8, 8, 3)).astype(np.uint8)
    mid = rng.uniform(0.0, 255.0, size=(16, 16, 3)).astype(np.uint8)
    a = np.asarray(Image.fromarray(low).resize((w, h), Image.BICUBIC), dtype=np.float32)
    b = np.asarray(Image.fromarray(mid).resize((w, h), Image.BICUBIC), dtype=np.float32)
    arr = np.clip(0.65 * a + 0.35 * b, 0, 255).round().astype(np.uint8)
    if rot90:
        arr = np.rot90(arr, k=rot90)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)


class TestRouteAntiLeakage(unittest.TestCase):
    def test_exact_reencode_and_d4_rotation_detection_and_split_leak_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bl_img = root / "blacklist" / "dev_0.png"
            _save_pattern_img(bl_img, seed=11, size=(64, 64))
            # 1) Exact pixel copy saved under renamed BMP
            reenc = root / "imgs" / "renamed_copy.bmp"
            reenc.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(bl_img) as im:
                im.save(reenc)
            gt0 = root / "imgs" / "gt0.png"
            _save_pattern_img(gt0, seed=22, size=(64, 64))
            m_exact = root / "m_exact.csv"
            with m_exact.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(ROUTE_COLUMNS))
                w.writeheader()
                w.writerow(dict(id="x0", scene_id="s0", task="deraining", dataset="d",
                                input_path=str(reenc), gt_path=str(gt0), prompt_key="deraining"))
            with self.assertRaisesRegex(ValueError, "exact=1"):
                audit_route_manifest(m_exact, root / "out_exact", exclude_sources=[root / "blacklist"])

            # 2) 90-degree rotated near-duplicate caught by D4 perceptual hash + NCC
            rot_img = root / "imgs" / "rotated.png"
            _save_pattern_img(rot_img, seed=11, size=(64, 64), rot90=1)
            m_rot = root / "m_rot.csv"
            with m_rot.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(ROUTE_COLUMNS))
                w.writeheader()
                w.writerow(dict(id="x1", scene_id="s1", task="deraining", dataset="d",
                                input_path=str(rot_img), gt_path=str(gt0), prompt_key="deraining"))
            with self.assertRaisesRegex(ValueError, "near=1"):
                audit_route_manifest(m_rot, root / "out_rot", exclude_sources=[root / "blacklist"])

            # 3) Shared GT across two different scene_ids in different splits caught by Union-Find
            in_a, in_b, shared_gt = root / "imgs" / "a.png", root / "imgs" / "b.png", root / "imgs" / "shared_gt.png"
            _save_pattern_img(in_a, seed=31, size=(64, 64))
            _save_pattern_img(in_b, seed=32, size=(64, 64))
            _save_pattern_img(shared_gt, seed=33, size=(64, 64))
            m_leak = root / "m_leak.csv"
            with m_leak.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=[*ROUTE_COLUMNS, "split"])
                w.writeheader()
                w.writerow(dict(id="a", scene_id="sc_a", task="dehazing", dataset="d",
                                input_path=str(in_a), gt_path=str(shared_gt), prompt_key="dehazing", split="train"))
                w.writerow(dict(id="b", scene_id="sc_b", task="dehazing", dataset="d",
                                input_path=str(in_b), gt_path=str(shared_gt), prompt_key="dehazing", split="test"))
            with self.assertRaisesRegex(ValueError, "split_leaks=1"):
                audit_route_manifest(m_leak, root / "out_leak")

            # 4) JSON blacklist support + stratified cluster split keeps shared GT together
            fp = image_fingerprint(bl_img)
            bl_json = root / "bl.json"
            bl_json.write_text(json.dumps({"fingerprint_version": FINGERPRINT_VERSION, "entries": [{
                "rel": "dev_0.png", "pixel_sha256": fp["pixel_sha256"], "file_sha256": fp["file_sha256"],
                "dhashes_d4": [f"{v:016x}" for v in fp["dhashes_d4"]],
                "phashes_d4": [f"{v:016x}" for v in fp["phashes_d4"]],
            }]}), encoding="utf-8")
            m_clean = root / "m_clean.csv"
            with m_clean.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(ROUTE_COLUMNS))
                w.writeheader()
                w.writerow(dict(id="a", scene_id="sc_a", task="dehazing", dataset="d",
                                input_path=str(in_a), gt_path=str(shared_gt), prompt_key="dehazing"))
                w.writerow(dict(id="b", scene_id="sc_b", task="dehazing", dataset="d",
                                input_path=str(in_b), gt_path=str(shared_gt), prompt_key="dehazing"))
                for k in range(6):
                    pi, pg = root / "imgs" / f"i{k}.png", root / "imgs" / f"g{k}.png"
                    _save_pattern_img(pi, seed=100 + k, size=(64, 64))
                    _save_pattern_img(pg, seed=200 + k, size=(64, 64))
                    w.writerow(dict(id=f"c{k}", scene_id=f"sc_{k}", task="dehazing", dataset="d",
                                    input_path=str(pi), gt_path=str(pg), prompt_key="dehazing"))
            rep = audit_route_manifest(m_clean, root / "out_clean", exclude_sources=[bl_json],
                                       split_ratios=(0.5, 0.15, 0.15, 0.2), seed=7)
            self.assertEqual(rep["n_clusters"], 7)  # a and b merged into 1 cluster
            with Path(rep["audited_manifest"]).open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            by_id = {r["id"]: r for r in rows}
            self.assertEqual(by_id["a"]["cluster_id"], by_id["b"]["cluster_id"])
            self.assertEqual(by_id["a"]["split"], by_id["b"]["split"])


class TestRouteGuards(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "manifest.csv"
        self.rows = []
        for i, split in enumerate(("train", "train", "dev", "cal", "cal", "test")):
            inp, gt = self.root / f"x{i}.png", self.root / f"y{i}.png"
            _save_pattern_img(inp, 40 + i)
            _save_pattern_img(gt, 70 + i)
            self.rows.append(dict(id=str(i), scene_id=f"s{i}", task="dehazing", dataset="d", split=split,
                                  input_path=str(inp), gt_path=str(gt), prompt_key="dehazing",
                                  cluster_id=f"c{i}", parent_id=f"p{i}", source="original"))
        self.write()

    def write(self, rows=None):
        rows = rows or self.rows
        with self.manifest.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_portable_blacklist_and_fail_closed(self):
        # Exercise the actual producer's portable JSON without access to its source images.
        import importlib.util

        script = Path(__file__).resolve().parents[1] / "data/drive_benchmarks/audit_and_package.py"
        if not script.exists():
            self.skipTest("Local Drive blacklist producer is absent")
        spec = importlib.util.spec_from_file_location("drive_audit", script)
        producer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(producer)
        producer.DEV_IMGS_ROOT = self.root / "dev"
        producer.DRIVE_ROOT = self.root
        source = producer.DEV_IMGS_ROOT / "orig.png"
        _save_pattern_img(source, 33)
        producer.build_dev_blacklist()
        source.unlink()
        bl = self.root / "dev_blacklist_hashes.json"
        data = json.loads(bl.read_text())
        self.assertEqual(data["fingerprint_version"], FINGERPRINT_VERSION)
        self.assertTrue(data["entries"][0]["thumb64_b64"])
        rot = self.root / "rot.png"
        _save_pattern_img(rot, 33, rot90=1)
        row = dict(self.rows[0], input_path=str(rot), gt_path="")
        with self.assertRaisesRegex(ValueError, "near=1"):
            verify_rows_against_blacklist([row], [bl])
        self.write([row])
        rep = audit_route_manifest(self.manifest, self.root, exclude_sources=[bl], fail_on_overlap=False)
        self.assertGreater(rep["near_overlaps"][0]["ncc"], 0.95)
        self.assertEqual(rep["status"], "FAIL")
        self.assertFalse((self.root / "audited_manifest.csv").exists())
        for bad in ({}, [], {"entries": []}, {"entries": data["entries"]}, dict(data, fingerprint_version="old")):
            bl.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                load_blacklist([bl])
        bl.write_text("")
        for path in (bl, producer.DEV_IMGS_ROOT):
            with self.assertRaises(ValueError):
                load_blacklist([path])

    def test_cross_role_and_provenance(self):
        self.rows[-1]["input_path"] = self.rows[0]["gt_path"]
        self.write()
        with self.assertRaisesRegex(ValueError, "Cross-split"):
            load_route_manifest(self.manifest, "test")
        with self.assertRaisesRegex(ValueError, "split_leaks=1"):
            audit_route_manifest(self.manifest, self.root)
        self.assertFalse((self.root / "audited_manifest.csv").exists())
        self.assertEqual(json.loads((self.root / "route_audit_report.json").read_text())["status"], "FAIL")
        with self.assertRaisesRegex(ValueError, "reassign"):
            audit_route_manifest(self.manifest, self.root, split_ratios=(1, 0, 0, 0))
        for r in self.rows:
            del r["split"]
        self.rows[1]["parent_id"] = self.rows[2]["parent_id"]
        self.rows[3]["cluster_id"] = self.rows[4]["cluster_id"]
        self.write()
        rep = audit_route_manifest(self.manifest, self.root)
        self.assertEqual(rep["status"], "PASS")
        self.assertEqual(rep["n_clusters"], 3)
        rows = load_route_manifest(Path(rep["audited_manifest"]))
        self.assertEqual(rows[0]["source"], "original")
        self.assertEqual(rows[1]["parent_id"], "p2")
        # Failed re-audit into same directory removes stale audited_manifest.csv (including missing manifest)
        self.rows[0]["task"] = "invalid_task"
        self.write()
        with self.assertRaises(ValueError):
            audit_route_manifest(self.manifest, self.root)
        self.assertFalse((self.root / "audited_manifest.csv").exists())
        self.rows[0]["task"] = "dehazing"
        self.write()
        audit_route_manifest(self.manifest, self.root)
        self.assertTrue((self.root / "audited_manifest.csv").exists())
        with self.assertRaises(FileNotFoundError):
            audit_route_manifest(self.root / "missing.csv", self.root)
        self.assertFalse((self.root / "audited_manifest.csv").exists())
        self.assertEqual(json.loads((self.root / "route_audit_report.json").read_text())["status"], "FAIL")
        _save_pattern_img(Path(rows[0]["input_path"]), 998)
        with self.assertRaisesRegex(ValueError, "Stale input_sha256"):
            verify_rows_against_blacklist(rows, None)

    def test_manifest_guards_and_input_only_l3(self):
        with self.assertRaises(ValueError):
            load_route_manifest(self.manifest, "other")
        for change in (dict(task="other"), dict(split=""), dict(cluster_id="c0"), dict(scene_id="s0"), dict(parent_id="p0")):
            self.write([self.rows[0], dict(self.rows[-1], **change)])
            with self.assertRaises(ValueError):
                load_route_manifest(self.manifest)
        self.manifest.write_text(self.manifest.read_text().replace("id,scene_id", "id,id,scene_id"))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_route_manifest(self.manifest)
        self.write()
        x = Path(self.rows[-1]["input_path"])
        _save_pattern_img(x, 40, rot90=1)
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            load_route_manifest(self.manifest)
        _save_pattern_img(Path(self.rows[-1]["gt_path"]), 75, rot90=1)
        with self.assertRaisesRegex(ValueError, "split_leaks=1"):
            audit_route_manifest(self.manifest, self.root)
        self.write([{k: v for k, v in r.items() if k != "split"} for r in self.rows])
        with self.assertRaisesRegex(ValueError, "Explicit split"):
            build_route_cache(self.manifest, self.root, [], self.root)

    def fake_models(self):
        self.cache = self.root / "text.pt"
        self.cache.write_bytes(b"text")
        self.adapters = []
        for axis in ROUTE_AXES:
            p = self.root / f"{axis}.pt"
            p.write_bytes(axis.encode())
            self.adapters.append(f"{axis}={p}")
        self.base = Mock(side_effect=lambda x, proto: x)
        self.forward = Mock(side_effect=lambda base, x, proto: (x, torch.zeros(VIS_DIM)))
        replacements = dict(load_text_cache=lambda path: {"prototypes": {"dehazing": torch.ones(2), "deraining": torch.ones(2)}},
                            load_frozen_instructir=lambda dev: self.base, base_forward_with_features=self.forward,
                            load_route_experts=lambda *args: dict.fromkeys(ROUTE_AXES, self.base))
        for module in (route_cache, router, route_eval):
            patches = patch.multiple(module, **replacements)
            patches.start()
            self.addCleanup(patches.stop)
        assets = patch.object(route_cache, "assets_sha256", return_value={"backbone": "frozen"})
        assets.start()
        self.addCleanup(assets.stop)
        return dict(manifest=self.manifest, cache=self.cache, adapters=self.adapters, out=self.root, device="cpu")

    def test_cache_resume_and_tampering(self):
        args = self.fake_models()
        index = build_route_cache(**args, shard_size=2)
        self.assertEqual(len(index["policy_fingerprint"]["adapter_sha256"]), 4)
        self.assertEqual(self.forward.call_count, 3)
        args.update(resume=True, shard_size=2)
        build_route_cache(**args)
        self.assertEqual(self.forward.call_count, 3)
        shard = self.root / "shard_0001.pt"
        shard.with_suffix(".sha256").unlink()
        shard.write_bytes(b"partial")
        build_route_cache(**args)
        self.assertEqual(self.forward.call_count, 4)
        with self.assertRaisesRegex(ValueError, "config"):
            build_route_cache(**dict(args, shard_size=1))
        adapter = self.root / "clean.pt"
        adapter.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "config"):
            build_route_cache(**args)
        adapter.write_bytes(b"clean")
        self.rows[0]["prompt_key"] = "deraining"
        self.write()
        with self.assertRaisesRegex(ValueError, "config"):
            build_route_cache(**args)
        # Rebuilding without --resume removes stale index so interrupted runs cannot mix generations
        self.rows[0]["prompt_key"] = "dehazing"
        self.write()
        build_route_cache(**args)
        self.rows[0]["prompt_key"] = "deraining"
        self.write()
        with patch.object(route_cache, "_write_shard_atomic", side_effect=RuntimeError("interrupted")):
            with self.assertRaises(RuntimeError):
                build_route_cache(**dict(args, resume=False))
        self.assertFalse((self.root / "index.json").exists())
        self.rows[0]["prompt_key"] = "dehazing"
        self.write()
        build_route_cache(**dict(args, resume=False))
        shard.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "Corrupted shard"):
            build_route_cache(**args)

    def test_policy_calibration_eval_resume(self):
        args = self.fake_models()
        self.rows[3].update(task="deraining", cluster_id="c4")
        self.write()
        build_route_cache(**args)
        train_args = dict(cache_dir=self.root, out=self.root, seeds="4", device="cpu")
        with self.assertRaisesRegex(ValueError, "epochs"):
            train_router(**train_args, epochs=0)
        with patch.object(router, "_train_single_head", return_value=({}, math.nan)):
            with self.assertRaisesRegex(ValueError, "validation loss"):
                train_router(**train_args, epochs=1)
        report = train_router(**train_args, epochs=1)
        args.update(router_ckpt=Path(report["checkpoint"]))
        model = RouteEnsemble.load(args["router_ckpt"], torch.device("cpu"))
        self.assertFalse(model.has_lpips)
        self.assertFalse(model.predict_stage1(torch.ones(PHYS_DIM), torch.ones(VIS_DIM))["l_hat"].any())
        self.assertFalse(model.predict_stage2(torch.ones(PHYS_DIM), torch.ones(VIS_DIM), torch.ones(RESP_DIM), 0)["l_hat"].any())
        for split in ("train", "dev", "test", ""):
            with self.assertRaises(ValueError):
                calibrate_router(**args, split=split)
        with self.assertRaisesRegex(ValueError, "policy fingerprint"):
            calibrate_router(**args, max_side=100)
        cal = calibrate_router(**args)
        self.assertEqual(cal["pooled"]["n_clusters"], 1)
        self.assertTrue(cal["pooled"]["standalone"])
        self.assertEqual(cal["profiles"], ["fidelity"])
        self.assertEqual(cal["by_task"]["deraining"]["strict"]["q_cat"], "+inf")
        self.assertIn("deraining", cal["insufficient_support_tasks"]["balanced"])
        json.dumps(cal, allow_nan=False)
        self.forward.reset_mock()
        self.assertEqual(calibrate_router(**args, resume=True), cal)
        self.forward.assert_not_called()
        ev = dict(args, calibration=self.root / "calibration.json")
        for profile in ("perceptual", "balanced"):
            for fn, params in ((calibrate_router, args), (route_eval.eval_router, ev)):
                with self.assertRaisesRegex(ValueError, "LPIPS"):
                    fn(**params, profiles=profile)
        for split in ("train", "dev", "cal"):
            with self.assertRaises(ValueError):
                route_eval.eval_router(**ev, split=split)
        # Default eval_router profiles=None works seamlessly with no-LPIPS checkpoint (auto-selects cal["profiles"])
        result = route_eval.eval_router(**ev)
        self.assertEqual(result["profiles"], ["fidelity"])
        self.assertEqual(self.forward.call_count, 3)
        self.assertEqual(result["split"], "test")
        self.assertEqual(result["n_images"], 1)
        self.assertEqual(result["simultaneous_across_profiles"]["balanced"]["n_paired_clusters"], 1)
        self.assertEqual(result["simultaneous_across_profiles"]["balanced"]["by_task"]["dehazing"]["n_paired_clusters"], 1)
        self.assertGreater(result["base_only_mean_latency_ms"], 0)
        self.assertGreater(result["stage1_mean_latency_ms"], 0)
        json.dumps(result, allow_nan=False)
        lines = (self.root / "route_eval_rows.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["id"] for line in lines], ["5", "5"])
        self.assertEqual(route_eval.eval_router(**ev, resume=True), result)
        self.assertEqual(self.forward.call_count, 3)
        ev["calibration"].write_text(json.dumps(dict(cal, router_ckpt_sha256="stale")))
        with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
            route_eval.eval_router(**ev)
        # Legacy calibration missing cal_pixel_hashes must fail closed
        ev["calibration"].write_text(json.dumps({k: v for k, v in cal.items() if k != "cal_pixel_hashes"}))
        with self.assertRaisesRegex(ValueError, "provenance"):
            route_eval.eval_router(**ev)
        ev["calibration"].write_text(json.dumps(cal))
        with self.assertRaisesRegex(ValueError, "binding"):
            route_eval.eval_router(**ev, resume=True)
        # Standalone cal/test leakage guard + automatic GT-pixel cluster merging on raw manifests
        raw_cal = [dict(self.rows[-1]), dict(self.rows[-1], id="dup_gt", scene_id="s_other")]
        for r in raw_cal:
            r.pop("split", None)
            r.pop("cluster_id", None)
            r.pop("parent_id", None)
        _save_pattern_img(self.root / "x_extra.png", 199)
        raw_cal[1]["input_path"] = str(self.root / "x_extra.png")
        self.write(raw_cal)
        with self.assertRaisesRegex(ValueError, "binding"):
            calibrate_router(**args, split="", resume=True)
        cal_raw = calibrate_router(**args, split="")
        self.assertEqual(cal_raw["n_rows"], 2)
        self.assertEqual(cal_raw["pooled"]["n_clusters"], 1)  # identical GT merged automatically
        with self.assertRaisesRegex(ValueError, "leakage"):
            route_eval.eval_router(**ev)  # refuses evaluating on the exact same standalone calibration images
        # Unseen external standalone test image passes cleanly
        _save_pattern_img(self.root / "ext_x.png", 301)
        _save_pattern_img(self.root / "ext_y.png", 302)
        self.write([dict(id="ext0", scene_id="ext_s0", task="dehazing", dataset="ext",
                         input_path=str(self.root / "ext_x.png"), gt_path=str(self.root / "ext_y.png"), prompt_key="dehazing")])
        self.assertEqual(route_eval.eval_router(**ev)["split"], "")


class TestRouterMathAndSafety(unittest.TestCase):
    def test_hh1_quantile_and_scaler(self):
        for h, w in ((64, 48), (65, 49)):
            x = ((torch.arange(h)[:, None] + torch.arange(w)) % 2).float().expand(1, 3, h, w)
            self.assertAlmostEqual(float(compute_stage1_phys(x, x, "lol")[15]), 1.4826, places=3)
        big = torch.arange(3 * 3840 * 2160, dtype=torch.float32)
        self.assertEqual(float(_safe_quantile(big, 0.5)), float(torch.quantile(big[::25], 0.5)))
        self.assertEqual(float(_safe_quantile(big[:4], 0.5, 4)), 1.5)
        p, v, r = torch.zeros(2, PHYS_DIM), torch.ones(2, VIS_DIM), torch.ones(2, 4, RESP_DIM)
        p[1, 0] = 4
        with self.assertRaisesRegex(ValueError, "N >= 2"):
            FeatureScaler.fit(p[:1], v[:1], r[:1])
        with self.assertRaisesRegex(ValueError, "pca_dim"):
            FeatureScaler.fit(p, v, r, pca_dim=VIS_DIM + 1)
        scaler = FeatureScaler.fit(p, v, r)
        self.assertEqual(float(scaler.s["p_sd"][0]), 2.0)
        self.assertTrue((scaler.s["r_sd"] == 1).all())
        self.assertFalse(scaler.s["pca"].any())
        p[0, -1] = 1
        self.assertEqual(float(scaler.stage1(p, v)[0, PHYS_DIM - 1]), 1.0)
        v[0, 0] = math.nan
        with self.assertRaises(ValueError):
            FeatureScaler.fit(p, v, r)

    def test_cluster_reporting_and_thresholds(self):
        rows = [dict(cluster_id=str(i % 5), d_psnr=0.0, d_ssim=0.0, adapter="y0",
                     profile="fidelity", n_fwd=1, latency_ms=0.2, safe_v21=True) for i in range(200)]
        summary = route_eval._summarize_group(rows, 0.25, 20)
        self.assertEqual(summary["n_paired_clusters"], 5)
        self.assertEqual(summary["n_paired_images"], 200)
        self.assertAlmostEqual(summary["cluster_viol_1db_cp95_upper"], clopper_pearson_upper(0, 5))
        self.assertIsNone(summary["cond_edited_viol_1db_rate"])
        for i in (0, 5):
            rows[i].update(d_psnr=-1.2, adapter="shadow")
        summary = route_eval._summarize_group(rows, 0.25, 20)
        self.assertEqual(summary["cluster_viol_small_rate"], 0.2)
        self.assertEqual(summary["image_viol_1db_rate"], 0.01)
        extra = dict(rows[1], profile="perceptual", d_psnr=-0.6)
        self.assertEqual(route_eval._violations([*rows, extra])["cluster_viol_small_rate"], 0.4)
        ci = scene_bootstrap_ci([0, 1], ["a", "a"])
        self.assertIsNone(ci["ci_lo"])
        self.assertIsNone(ci["ci_hi"])
        ci = scene_bootstrap_ci([0, 0, 3], ["a", "a", "b"])
        self.assertEqual((ci["mean"], ci["equal_cluster_mean"]), (1, 1.5))
        cal = dict(by_task={}, pooled=dict(strict=dict(q_small="-inf", q_cat=2)))
        self.assertEqual(resolve_thresholds(cal, "lol", "strict"), (math.inf, math.inf))
        self.assertEqual(resolve_thresholds(cal, "lol", "strict", True), (-math.inf, 2))

    def test_invalid_route_cli(self):
        parser = build_parser()
        required = ["--manifest", "m", "--out", "o"]
        cache = [*required, "--cache", "t", "--adapters", "a"]
        cal = [*cache, "--router-ckpt", "r"]
        cases = [
            ("route-audit", required, {"split-ratios": "nan,0,0,1", "seed": "-1"}),
            ("route-cache", cache, {"max-side": "-1", "shard-size": "0", "splits": "train,train"}),
            ("route-cache", cache, {"max-side": "8"}),
            ("train-router", ["--cache-dir", "c", "--out", "o"],
             {"seeds": "", "pca-dim": "0", "epochs": "0", "batch-size": "-1", "lr": "inf",
              "weight-decay": "-1", "dropout": "1"}),
            ("train-router", ["--cache-dir", "c", "--out", "o"], {"seeds": "7,7", "pca-dim": str(VIS_DIM + 1)}),
            ("calibrate-router", cal, {"alpha-small": "nan", "alpha-cat": "0", "delta-family": "1", "max-side": "15"}),
            ("eval-router", [*cal, "--calibration", "c"],
             {"n-boot": "0", "profiles": "fidelity,fidelity", "risk-modes": "", "max-side": "4"}),
        ]
        for cmd, required, invalid in cases:
            for key, value in invalid.items():
                args = parser.parse_args([cmd, *required, "--" + key, value])
                with self.subTest(cmd=cmd, key=key), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    _validate_numbers(parser, args)

    def test_fp64_ensemble_safety_score_no_saturation_and_monotonic(self) -> None:
        # Extreme negative logits (tiny violation prob ~ 1e-22) must NOT saturate to equal values
        l_safe = torch.tensor([[-50.0, -50.0, -50.0], [-52.0, -52.0, -52.0]])
        l_safer = torch.tensor([[-55.0, -55.0, -55.0], [-55.0, -55.0, -55.0]])
        h1 = ensemble_safety_score(l_safe)
        h2 = ensemble_safety_score(l_safer)
        self.assertTrue(torch.isfinite(h1).all() and torch.isfinite(h2).all())
        self.assertTrue((h2 > h1).all())
        # Verify exact identity exp(h) == (1 - p_bar) / p_bar on moderate logits
        logits = torch.tensor([[-2.0, 0.5, -1.0], [-1.0, -0.5, 2.0], [0.2, -1.5, -0.3]])
        h = ensemble_safety_score(logits)
        p_bar = torch.sigmoid(logits.double()).mean(0)
        expected = torch.log((1.0 - p_bar) / p_bar)
        self.assertTrue(torch.allclose(h, expected, atol=1e-12))

    def test_strict_inequality_ties_nan_and_safety_downshift(self) -> None:
        agg = dict(
            mu_p=torch.tensor([0.3, 0.5, 0.5, 0.8, 1.0], dtype=torch.float64),
            sig_p=torch.zeros(5, dtype=torch.float64),
            l_hat=torch.zeros(5, dtype=torch.float64),
            h_safe=torch.tensor([[2.0, 3.0, 4.0], [2.5, 3.0, 4.0], [2.5, 3.0, 4.0], [2.6, 3.0, 4.0], [2.7, 3.0, 4.0]], dtype=torch.float64),
        )
        # Strength 1.0 (idx 4) fails Safety v2.1 -> must downshift cleanly to idx 3 (0.75)
        safe = torch.tensor([True, True, True, True, False])
        self.assertEqual(select_stage2_strength(agg, safe, "fidelity", q_small=2.0, q_cat=3.5), 3)
        # Exact tie h_small == q_small (2.5) must be REJECTED (idx 1 & 2 rejected -> picks none if idx 3 unsafe)
        safe2 = torch.tensor([True, True, True, False, False])
        self.assertIsNone(select_stage2_strength(agg, safe2, "fidelity", q_small=2.5, q_cat=3.5))
        # Equal utility at idx 1 and idx 2 (both 0.5) must pick smaller strength idx 1
        self.assertEqual(select_stage2_strength(agg, safe2, "fidelity", q_small=2.1, q_cat=3.5), 1)
        # Non-finite prediction falls back cleanly to abstain (None)
        agg_nan = {k: v.clone() for k, v in agg.items()}
        agg_nan["mu_p"][:] = float("nan")
        self.assertIsNone(select_stage2_strength(agg_nan, torch.ones(5, dtype=torch.bool), "fidelity", -10.0, -10.0))

    def test_conformal_order_stats_and_bootstrap(self) -> None:
        scores = list(range(1, 501))
        # n=500 balanced: ceil(501*0.9)=451, ceil(501*0.99)=496
        self.assertEqual(conformal_threshold(scores, 0.10, "balanced"), 451.0)
        self.assertEqual(conformal_threshold(scores, 0.01, "balanced"), 496.0)
        # n=500 strict (delta=0.05/6): alpha=0.01 -> rank 500 (500.0); alpha=0.10 -> rank 466
        self.assertEqual(conformal_threshold(scores, 0.01, "strict", 0.05 / 6.0), 500.0)
        self.assertEqual(conformal_threshold(scores, 0.10, "strict", 0.05 / 6.0), 466.0)
        # Small sample n=20 with alpha=0.01 -> conservative +inf (full abstain)
        self.assertTrue(math.isinf(conformal_threshold(list(range(20)), 0.01, "balanced")))
        # Clopper-Pearson upper bound at k=0, n=500, alpha=0.05 -> ~0.00597
        self.assertAlmostEqual(clopper_pearson_upper(0, 500, 0.05), 1.0 - 0.05 ** (1.0 / 500.0), places=5)
        ci = scene_bootstrap_ci([0.2, 0.4, 0.6, 0.8], ["c1", "c1", "c2", "c2"], n_boot=500)
        self.assertAlmostEqual(ci["mean"], 0.5, places=6)
        self.assertEqual(ci["n_clusters"], 2)

    def test_odd_dim_phys_and_resp_and_shard_corruption_and_split_guard(self) -> None:
        # Odd dimensions (e.g. Rain100L 481x321) must not crash _hh1_mad
        x = torch.rand(1, 3, 65, 49)
        y0 = (x * 0.95).clamp(0, 1)
        raw = y0 * 1.15 - 0.05
        cand = raw.clamp(0, 1)
        phys = compute_stage1_phys(x, y0, "deraining")
        resp = compute_stage2_response(y0, cand, raw)
        self.assertEqual(tuple(phys.shape), (PHYS_DIM,))
        self.assertEqual(tuple(resp.shape), (RESP_DIM,))
        self.assertTrue(torch.isfinite(phys).all() and torch.isfinite(resp).all())
        self.assertGreater(float(resp[8].item()), 0.0)  # OOB fraction detected

        # Atomic shard write + tamper detection + cal/test cache guard
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "shard_0000.pt"
            _write_shard_atomic(sp, {"cfg_hash": "abc", "x": torch.ones(2)})
            self.assertEqual(verify_shard(sp, "abc")["cfg_hash"], "abc")
            # Tamper with file bytes -> fail closed
            data = bytearray(sp.read_bytes())
            data[-1] ^= 0xFF
            sp.write_bytes(bytes(data))
            with self.assertRaisesRegex(ValueError, "Corrupted shard"):
                verify_shard(sp, "abc")
            with self.assertRaisesRegex(ValueError, "Refusing to cache cal/test"):
                build_route_cache(Path(td) / "none.csv", Path(td) / "t.pt", "clean=x", Path(td) / "o", splits="cal")

    def test_train_router_synthetic_cache_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "cache"
            cdir.mkdir()
            n, n_ax = 24, len(ROUTE_AXES)
            torch.manual_seed(0)
            policy = dict(schema_version=CACHE_SCHEMA_VERSION, lpips_mode="lpips")
            cfg = dict(policy_fingerprint=policy, splits=["train", "dev"], shard_size=24)
            payload = dict(
                cfg_hash=_config_hash(cfg),
                phys=torch.randn(n, PHYS_DIM),
                vis=torch.randn(n, VIS_DIM),
                resp=torch.randn(n, n_ax, RESP_DIM),
                d_psnr=torch.randn(n, n_ax, N_STRENGTHS) * 0.5,
                d_ssim=torch.randn(n, n_ax, N_STRENGTHS) * 0.01,
                d_lpips=torch.randn(n, n_ax, N_STRENGTHS) * 0.01,
                is_safe=torch.ones(n, n_ax, N_STRENGTHS, dtype=torch.bool),
                s_max=torch.rand(n, n_ax, 3),
                y0_psnr=torch.full((n,), 30.0),
                y0_lpips=torch.full((n,), 0.1),
                meta=[dict(id=f"i{i}", scene_id=f"s{i}", cluster_id=f"c{i}", task="dehazing", dataset="d",
                           input_sha256=f"{i:064x}", gt_sha256=f"{i + 1000:064x}",
                           split="train" if i < 18 else "dev") for i in range(n)],
            )
            shard_digest = _write_shard_atomic(cdir / "shard_0000.pt", payload)
            index = dict(cfg_hash=_config_hash(cfg), config=cfg, policy_fingerprint=policy, n_samples=n,
                         shards=["shard_0000.pt"], shard_sha256={"shard_0000.pt": shard_digest})
            (cdir / "index.json").write_text(json.dumps(index), encoding="utf-8")
            # Legacy index missing shard_sha256 must fail closed
            (cdir / "index.json").write_text(json.dumps({k: v for k, v in index.items() if k != "shard_sha256"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "shard_sha256"):
                route_cache.load_route_cache_dir(cdir)
            (cdir / "index.json").write_text(json.dumps(index), encoding="utf-8")
            rep = train_router(cdir, Path(td) / "out", seeds="1,2", pca_dim=8, epochs=3, batch_size=8, device="cpu")
            self.assertEqual(sum(rep["dev_selected_axes"]["fidelity"].values()), 6)
            ens = RouteEnsemble.load(Path(rep["checkpoint"]), torch.device("cpu"))
            agg1 = ens.predict_stage1(payload["phys"][0], payload["vis"][0])
            self.assertEqual(tuple(agg1["mu_p"].shape), (n_ax, N_STRENGTHS))
            agg2 = ens.predict_stage2(payload["phys"][0], payload["vis"][0], payload["resp"][0, 0], 0)
            self.assertEqual(tuple(agg2["h_safe"].shape), (N_STRENGTHS, 3))


@unittest.skipUnless((INSTRUCTIR_ROOT / "models/im_instructir-7d.pt").is_file(), "InstructIR weights missing")
class TestBackboneIntegration(unittest.TestCase):
    def test_premerged_lora_equivalence_and_forward_count(self) -> None:
        dev = torch.device("cpu")
        base = load_frozen_instructir(dev)
        proto = load_text_cache(Path("runs/text_v2.pt"))["prototypes"]["dehazing"].reshape(1, -1)
        x = torch.rand(1, 3, 49, 65)  # odd size tests unpad hook + _hh1_mad

        # 1) Valid-region cropped hook matches expected 320-dim finite vector
        y0, vis = base_forward_with_features(base, x, proto)
        self.assertEqual(tuple(vis.shape), (VIS_DIM,))
        self.assertTrue(torch.isfinite(vis).all())

        # 2) Pre-merged compose_lora_backbone matches LoRAInstructIR exactly
        ad_path = Path("runs/local_strong_explorers/contrast_strong/adapter_final.pt")
        if ad_path.is_file():
            cfg = torch.load(ad_path, map_location="cpu", weights_only=True)["config"]
            cfg.pop("assets_sha256")
            wrapped = LoRAInstructIR(base, **cfg)
            wrapped.load_adapter(ad_path)
            wrapped.eval()
            merged = compose_lora_backbone(base, [(1.0, ad_path)], device=dev)
            with torch.inference_mode():
                diff = (wrapped(x, proto) - merged(x, proto)).abs().max().item()
            self.assertLess(diff, 1e-4)

            # 3) route_image enforces 1x forward on Stage-1 abstain and 2x forward when active
            scaler = FeatureScaler.fit(torch.randn(10, PHYS_DIM), torch.randn(10, VIS_DIM), torch.randn(10, len(ROUTE_AXES), RESP_DIM), pca_dim=8)
            s1, s2 = RouteHead(PHYS_DIM + 8), RouteHead(PHYS_DIM + 8 + RESP_DIM)
            # Zero weights & negative bias -> guaranteed Stage-1 abstain (n_fwd == 1)
            for p in s1.parameters():
                p.data.zero_()
            s1.net[-1].bias.data[:N_STRENGTHS] = -2.0
            ens = RouteEnsemble(scaler, [s1], [s2], dict(hidden=[64, 32], dropout=0.1)).to(dev)
            experts = {ax: merged for ax in ROUTE_AXES}
            cal = dict(pooled=dict(balanced=dict(q_small=-10.0, q_cat=-10.0)), by_task={})
            out_y, info = route_image(base, experts, ens, x, proto, "dehazing", cal)
            self.assertEqual(info["n_fwd"], 1)
            self.assertEqual(info["adapter"], "y0")
            self.assertTrue(torch.allclose(out_y, y0))

            # Positive Stage-1 bias -> active Stage 2 (n_fwd == 2)
            s1.net[-1].bias.data[:N_STRENGTHS] = 2.0
            for p in s2.parameters():
                p.data.zero_()
            s2.net[-1].bias.data[:N_STRENGTHS] = 2.0
            s2.net[-1].bias.data[3 * N_STRENGTHS : 3 * N_STRENGTHS + N_STRENGTHS * 3] = -5.0  # very safe
            _, info2 = route_image(base, experts, ens, x, proto, "dehazing", cal, allow_pooled_fallback=True)
            self.assertEqual(info2["n_fwd"], 2)
            self.assertIn(info2["adapter"], ROUTE_AXES)
            self.assertIn(info2["strength"], ROUTE_STRENGTHS)


if __name__ == "__main__":
    unittest.main()
