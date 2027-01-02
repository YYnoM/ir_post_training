from __future__ import annotations

from collections import Counter
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image
import torch
import torch.nn.functional as F

from paretosteer import backbone, data, metrics, pixels
from paretosteer.backbone import INSTRUCTIR_ROOT, load_frozen_instructir
from paretosteer.data import load_manifest


def _benign_edits(y0: torch.Tensor) -> dict[str, torch.Tensor]:
    y0c = y0.float().clamp(0.0, 1.0)
    gains = y0c.new_tensor([0.15, -0.03, -0.15]).view(1, 3, 1, 1)
    wb = gains * y0c * (1 - y0c.square())
    return {
        "gamma_bright_0.65": torch.pow(y0c.clamp(1e-5, 1.0), 0.65),
        "gamma_dark_1.55": torch.pow(y0c.clamp(1e-5, 1.0), 1.55),
        "wb_warm_15pct": y0c + wb,
        "wb_cool_15pct": y0c - wb,
        "mild_denoise": (0.7 * y0c + 0.3 * pixels._gaussian_blur(y0c, sigma=0.9, radius=2)).clamp(0.0, 1.0),
    }


def _fixture(root: Path, img_name: str = "noise50.png") -> tuple[Path, Path]:
    manifest = root / "dev.csv"
    cache = root / "cache.pt"
    with manifest.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(data.REQUIRED_COLUMNS)
        for i in range(2):
            writer.writerow([str(i), str(i), "denoising", "dev",
                             str(INSTRUCTIR_ROOT / "images" / img_name), "denoising"])
        (root / "unused.png").touch()
        writer.writerow(["c", "c", "denoising", "confirm", "unused.png", "denoising"])
    torch.save(dict(prototypes={"denoising": torch.eye(256)[0]},
                    vectors={"denoising": torch.eye(256)[:3]}, V_svd=torch.eye(256)[:, :3]), cache)
    return manifest, cache


class CoreDataAndSafetyTests(unittest.TestCase):
    def test_manifest_input_buckets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder, stems in (("lol/low", "012"), ("deraining/input/scene01", "ab")):
                (root / folder).mkdir(parents=True)
                for stem in stems:
                    Image.new("RGB", (16, 16)).save(root / folder / f"{stem}.png")
            manifest, _ = data.prepare_manifest_from_dir(root, root / "data.csv")
            self.assertCountEqual(
                [item.scene_id for item in load_manifest(manifest, split="dev")],
                ["lol/0", "lol/1", "lol/2", "deraining/scene01"],
            )

    def test_manifest_bom_and_external_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "high" / "inputs"
            task = root / "lol"
            task.mkdir(parents=True)
            image = task / "sample.png"
            Image.new("RGB", (8, 8)).save(image)
            csv_path, _ = data.prepare_manifest_from_dir(root, root / "data.csv")
            csv_path.write_bytes(b"\xef\xbb\xbf" + csv_path.read_bytes())
            self.assertEqual(load_manifest(csv_path)[0].id, "lol_0000")
            resolve = Path.resolve
            target = Path(tmp) / "gt" / image.name
            with patch.object(Path, "resolve", lambda p: target if p == image else resolve(p)):
                with self.assertRaisesRegex(ValueError, "No input images"):
                    data.prepare_manifest_from_dir(root, csv_path)

    def test_manifest_gt_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "lol/GT").mkdir(parents=True)
            manifest = root / "data.csv"
            header = "id,scene_id,task,split,input_path,prompt_key\n"
            for name in ("GT/x.png", "x_clean.png", "ground_truth.png"):
                (root / "lol" / name).touch()
                manifest.write_text(header + f"one,lol/one,lol,dev,lol/{name},lol\n", encoding="utf8")
                with self.assertRaisesRegex(ValueError, "GT target path"):
                    load_manifest(manifest)
            (root / "lol/highlight.png").touch()
            data.prepare_manifest_from_dir(root, manifest)
            self.assertEqual([s.input_path.name for s in load_manifest(manifest)], ["highlight.png"])

    def test_manifest_guards_and_sampling(self):
        for name in ("sublime", "timeframe"):
            self.assertIsNone(data._check_forbidden_provenance(name))
        for name in ("PolyU", "GoPro/test", "o-haze", "RealBlur_test"):
            self.assertTrue(data._check_forbidden_provenance(name))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "data.csv"
            task = root / "lol"
            (task / "GT").mkdir(parents=True)
            im = Image.new("RGB", (16, 16))
            im.save(task / "GT/a.png")
            im.save(task / "a_gt.png")
            with self.assertRaises(ValueError):
                data.prepare_manifest_from_dir(root, csv_path)
            for name in ("lol", "denoising", "dehazing"):
                (root / name).mkdir(exist_ok=True)
                for i in range(5):
                    im.save(root / name / f"{i}.png")
            data.prepare_manifest_from_dir(root, csv_path, confirm_ratio=0.0)
            items = load_manifest(csv_path, split="dev")
            self.assertEqual(len(items), 15)
            self.assertIn("lol/0.png", csv_path.read_text())
            selected, counts = data.stratified_select(items, 8, 41)
            self.assertEqual(sorted(counts.values()), [2, 3, 3])
            self.assertEqual(selected, data.stratified_select(items, 8, 41)[0])
            header = ",".join(data.REQUIRED_COLUMNS)
            for bad in [" GT ", "ground_truth", " ID ", "extra"]:
                csv_path.write_text(header + "," + bad)
                with self.assertRaises(ValueError):
                    load_manifest(csv_path)
            csv_path.write_text(header + "\na,s1,lol,dev,lol/0.png,lol\nb,s2,lol,confirm,lol/./0.png,lol")
            with self.assertRaises(ValueError):
                load_manifest(csv_path, split="dev")
            Image.new("RGB", (15, 100)).save(task / "tiny.png")
            with self.assertRaises(ValueError):
                data.load_image_tensor(task / "tiny.png")
        for task in ("backlit", "dehazing", "lol", "denoising", "deraining"):
            self.assertEqual(data.default_max_side_for_task(task), 512 if task in ("backlit", "dehazing") else 0)
        with patch("torch.cuda.is_available", return_value=False), self.assertRaises(RuntimeError):
            backbone._resolve_device("cuda:0")

    def test_identity_gradient(self):
        for val in (0.0, 0.5, 1.0):
            x = torch.full((1, 3, 47, 51), val, requires_grad=True)
            v = metrics.safety_penalty_v2(x, x.detach())
            self.assertTrue(v["is_safe"].all())
            for k in ("s_ms_act", "s_loc_act", "s_loc_min"):
                self.assertAlmostEqual(v[k].item(), 1.0, places=5)
            (v["c_total"] + v["s_ms_act"] + v["s_loc_act"] + v["halo_excess"]).sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_structure_and_halo(self):
        x = 0.25 + 0.5 * torch.rand((1, 3, 95, 97), generator=torch.Generator().manual_seed(9))
        flat = torch.full_like(x, 0.5)
        for a, b in ((flat, x), (x, flat)):
            self.assertLess(float(metrics.ssim_structure_ms_v2(a, b)), 0.9)
        self.assertGreater(float(metrics.ssim_structure_ms_v2(0.9 * x + 0.05, x)), 0.99)
        noise = 0.18 * torch.randn(x.shape, generator=torch.Generator().manual_seed(777))
        local = x.clone()
        local[:, :, :48, 32:80] = (local[:, :, :48, 32:80] + noise[:, :, :48, 32:80]).clamp(0.0, 1.0)
        border = x.clone()
        border[:, :, -16:, :] = (border[:, :, -16:, :] + noise[:, :, -16:, :]).clamp(0.0, 1.0)
        border[:, :, :-16, -16:] = (border[:, :, :-16, -16:] + noise[:, :, :-16, -16:]).clamp(0.0, 1.0)
        for artifact in (local, border):
            self.assertTrue(torch.equal(artifact[:, :, :32, :32], x[:, :, :32, :32]))
            loc = metrics.local_structure_softmin_v2(artifact, x)
            self.assertEqual(loc["n_windows"], 30)
            for field in ("s_loc_act", "s_loc_min"):
                self.assertLess(float(loc[field]), 0.78)
        halo = (x + 2.8 * (x - pixels._gaussian_blur(x, sigma=2.5, radius=6))).clamp(0.0, 1.0)
        self.assertGreater(float(metrics.halo_overshoot_penalty_v2(halo, x)["c_halo"]), 0.02)
        for name, y in _benign_edits(x).items():
            self.assertTrue(metrics.safety_penalty_v2(y, x)["is_safe"].all(), name)
        for hw in ((95, 97), (20, 20), (12, 12)):
            a = torch.rand((2, 3, *hw), generator=torch.Generator().manual_seed(13))
            b = torch.rand((2, 3, *hw), generator=torch.Generator().manual_seed(14))
            v2 = metrics.safety_penalty_v2(a, b)
            torch.testing.assert_close(v2["s_ms_act"], metrics.ssim_structure_ms_v2(a, b))
            torch.testing.assert_close(v2["s_loc_act"], metrics.local_structure_softmin_v2(a, b)["s_loc_act"])
            torch.testing.assert_close(v2["s_loc_min"], metrics.local_structure_softmin_v2(a, b)["s_loc_min"])
            torch.testing.assert_close(v2["c_halo"], metrics.halo_overshoot_penalty_v2(a, b)["c_halo"])
        tiny_a = torch.rand((1, 3, 12, 12), generator=torch.Generator().manual_seed(15))
        tiny_b = torch.rand((1, 3, 12, 12), generator=torch.Generator().manual_seed(16))
        torch.testing.assert_close(
            metrics.ssim_structure_ms_v2(tiny_a, tiny_b, weights=(0.5, 0.3, 0.2)),
            metrics.ssim_structure_ms_v2(tiny_a, tiny_b, weights=(1.0,)),
        )
        for bad_w in ((), (-0.1, 1.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
            with self.assertRaises(ValueError):
                metrics.ssim_structure_ms_v2(tiny_a, tiny_b, weights=bad_w)
            with self.assertRaises(ValueError):
                metrics.safety_penalty_v2(tiny_a, tiny_b, weights=bad_w)

    def test_clipping(self):
        x = torch.full((1, 3, 20, 20), 0.5)
        raw = x.clone()
        raw[:, 0, :2] = 1.2
        raw.requires_grad_()
        v = metrics.added_clipping_penalty_v2(raw, x, y_raw=raw)
        self.assertAlmostEqual(v["c_clip"].item(), 0.08, places=5)
        v["c_oob"].sum().backward()
        self.assertTrue((raw.grad[:, 0, :2] > 0).all())

    def test_offline_iqa_cache(self):
        import os
        import socket
        from paretosteer.check_pyiqa_cache import check_cache

        def create_metric(name, device):
            metric = Mock(metric_mode="FR" if name == "lpips" else "NR")
            metric.eval.return_value = metric

            def forward(*xs):
                self.assertEqual(len(xs), 2 if name == "lpips" else 1)
                self.assertEqual(tuple(xs[0].shape), (1, 3, 224, 224))
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
                with self.assertRaisesRegex(RuntimeError, "Network disabled"):
                    socket.getaddrinfo("localhost", 80)
                return xs[0].mean()

            metric.side_effect = forward
            return metric

        with patch.dict("sys.modules", pyiqa=SimpleNamespace(create_metric=create_metric)):
            result = check_cache("topiq_nr,liqe,lpips", "cpu", True)
        self.assertEqual(set(result["scores"]), {"topiq_nr", "liqe", "lpips"})
        self.assertTrue(result["cache_paths"])


class PostTrainAndEvalTests(unittest.TestCase):
    def test_adapters(self):
        from paretosteer.lora import LoRAConv1x1, LoRAInstructIR

        torch.manual_seed(2026)
        base = load_frozen_instructir("cpu")
        x = torch.rand(2, 3, 32, 32)
        text = F.normalize(torch.randn(2, 256))
        expected = base(x, text)
        model = LoRAInstructIR(base)
        replay = LoRAInstructIR(base, use_checkpoint=True)
        self.assertEqual(model.num_trainable_params(), 279040)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter.pt"
            model.save_adapter(path)
            replay.load_adapter(path)
            for net in (model, replay):
                y = net(x, text)
                self.assertTrue(torch.equal(expected, y))
                y.square().mean().backward()
                for m in net.modules():
                    if isinstance(m, LoRAConv1x1):
                        self.assertEqual(m.lora_a.weight.grad.abs().max().item(), 0)
                        grad = m.lora_b.weight.grad
                        self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0)
            for a, b in zip(model.trainable_parameters(), replay.trainable_parameters()):
                torch.testing.assert_close(a.grad, b.grad, atol=1e-5, rtol=0)
            torch.optim.AdamW(model.trainable_parameters(), lr=0.001).step()
            for name, p in model.backbone.named_parameters():
                if not p.requires_grad:
                    self.assertIsNone(p.grad)
                    self.assertTrue(torch.equal(p, base.get_parameter(name.replace(".base.", "."))))
            model.save_adapter(path)
            replay.load_adapter(path)
            actual = model(x, text)
            self.assertTrue(torch.equal(actual, replay(x, text)))
            with self.assertRaisesRegex(ValueError, "pref_u requires a preference-gated adapter"):
                replay(x, text, pref_u=0.0)
            with self.assertRaisesRegex(ValueError, "pref_u_fixed requires a preference-gated adapter"):
                replay.export_merged_backbone(torch.zeros(3))
            merged = replay.export_merged_backbone()
            self.assertFalse(any(isinstance(m, LoRAConv1x1) for m in merged.modules()))
            torch.testing.assert_close(actual, merged(x, text), atol=1e-5, rtol=0)

    def test_compose_lora_backbone(self):
        from paretosteer.lora import LoRAConv1x1, LoRAInstructIR, compose_lora_backbone

        base = load_frozen_instructir("cpu")
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            paths = [Path(tmp) / f"{i}.pt" for i in range(2)]
            deltas = []
            for path, rank, alpha in zip(paths, (2, 4), (3.0, 2.0)):
                model = LoRAInstructIR(base, rank=rank, alpha=alpha, use_checkpoint=True)
                for module in model.modules():
                    if isinstance(module, LoRAConv1x1):
                        module.lora_b.weight.normal_(std=0.01)
                model.save_adapter(path)
                delta = {}
                for name, module in model.backbone.named_modules():
                    if isinstance(module, LoRAConv1x1):
                        a, b = module.lora_a.weight.flatten(1), module.lora_b.weight.flatten(1)
                        key = name.replace(".block.", ".") + ".weight"
                        delta[key] = ((alpha / rank) * (b.double() @ a.double())).view_as(module.base.weight)
                deltas.append(delta)
            merged = model.export_merged_backbone()
            one = compose_lora_backbone(base, [(1.0, paths[1])])
            mixed = compose_lora_backbone(base, [(0.75, paths[0]), (-0.25, paths[1])], device="cpu")
            self.assertFalse(mixed.training)
            for name, weight in base.named_parameters():
                torch.testing.assert_close(one.get_parameter(name), merged.get_parameter(name), atol=1e-7, rtol=0)
                if name in deltas[0]:
                    expected = weight.double() + 0.75 * deltas[0][name] - 0.25 * deltas[1][name]
                    torch.testing.assert_close(mixed.get_parameter(name), expected.float(), atol=1e-8, rtol=1.2e-7)
                else:
                    self.assertTrue(torch.equal(mixed.get_parameter(name), weight))
            with self.assertRaises(ValueError):
                compose_lora_backbone(base, [])
            data_in = torch.load(paths[1], weights_only=True)
            for key, value in (("assets_sha256", {}), ("pref_dim", 1), ("target_modules", ()), ("target_roots", ())):
                bad = dict(data_in, config=dict(data_in["config"], **{key: value}))
                torch.save(bad, paths[1])
                with self.subTest(key=key), self.assertRaises(ValueError):
                    compose_lora_backbone(base, [(1.0, paths[0]), (1.0, paths[1])])
            state = data_in["state_dict"]
            state[next(iter(state))] = torch.zeros(1)
            torch.save(data_in, paths[1])
            with self.assertRaisesRegex(ValueError, "shapes"):
                compose_lora_backbone(base, [(1.0, paths[1])])

    def test_gates(self):
        from paretosteer.lora import LoRAConv1x1, LoRAInstructIR, PreferenceLoRAGate

        for dim in (1, 3):
            gate = PreferenceLoRAGate(dim)
            u = torch.zeros(2, dim)
            self.assertTrue(torch.equal(gate(u), torch.zeros(2, 8, 1, 1)))
            self.assertTrue(torch.equal(gate(u[0]), gate(u[:1])))
            for bad in (torch.zeros(1, dim + 1), u.unsqueeze(0), u + float("inf"), u + float("nan")):
                with self.assertRaises(ValueError):
                    gate(bad)
            if dim == 1:
                self.assertTrue(torch.equal(gate(u[:, 0]), gate(u)))
                self.assertTrue(torch.equal(gate(u + 1), torch.ones(2, 8, 1, 1)))
        base = load_frozen_instructir("cpu")
        model = LoRAInstructIR(base, pref_dim=1, use_checkpoint=True)
        for m in model.modules():
            if isinstance(m, LoRAConv1x1):
                torch.nn.init.normal_(m.lora_b.weight, std=0.001)
        x, t = torch.rand(1, 3, 32, 32), torch.randn(1, 256)
        self.assertTrue(torch.equal(model(x, t, torch.zeros(1, 1)), base(x, t)))
        with self.assertRaisesRegex(ValueError, "pref_u is required"):
            model(x, t)
        with self.assertRaisesRegex(ValueError, "pref_u_fixed is required"):
            model.export_merged_backbone()
        self.assertTrue(torch.equal(model(x, t, 0.0), base(x, t)))
        self.assertTrue(torch.equal(model.export_merged_backbone(pref_u_fixed=0.0)(x, t), base(x, t)))
        u = torch.tensor([[0.4]])
        y = model(x, t, u)
        y.mean().backward()
        self.assertGreater(model.pref_gate.net[-1].bias.grad.abs().sum(), 0)
        torch.testing.assert_close(y, model.export_merged_backbone(u)(x, t), atol=1e-5, rtol=0)
        with tempfile.TemporaryDirectory() as td:
            p1_path = Path(td) / "p1.pt"
            p1 = LoRAInstructIR(base)
            for m in p1.modules():
                if isinstance(m, LoRAConv1x1):
                    torch.nn.init.normal_(m.lora_b.weight, std=0.002)
            p1.save_adapter(p1_path)
            p2 = LoRAInstructIR(base, pref_dim=1)
            p2.load_adapter(p1_path, allow_pref_upgrade=True)
            torch.testing.assert_close(p1(x, t), p2(x, t, torch.ones(1, 1)), atol=1e-6, rtol=0)
            bf_conv = LoRAConv1x1(torch.nn.Conv2d(4, 4, 1).bfloat16(), rank=2, alpha=2.0)
            self.assertEqual(bf_conv.merged_conv().weight.dtype, torch.bfloat16)

    def test_checker(self):
        ref = torch.full((1, 3, 67, 71), 0.5)
        y = ref.clone().requires_grad_()
        check = metrics.checkerboard_penalty_v21
        penalty = check(y, ref)["c_checker"]
        self.assertEqual(penalty.item(), 0)
        penalty.sum().backward()
        self.assertTrue(y.grad.isfinite().all())
        i, j = torch.arange(67)[:, None], torch.arange(71)
        ramp = check(ref + 0.001 * (i + j), ref)
        for period in (2, 4):
            self.assertLess(ramp[f"e_p{period}"].item(), 1e-7)
            tile = (-1.0) ** (i // (period // 2) + j // (period // 2))
            for rgb in ([1, 1, 1], [1, -0.299 / 0.587, 0]):
                for amplitude in (0.5, 2, 4):
                    y = ref + tile * torch.tensor(rgb)[:, None, None] * amplitude / 255
                    out = check(y, ref)
                    self.assertAlmostEqual(out[f"e_p{period}"].item(), amplitude / 255, places=5)
                    self.assertEqual(out["c_checker"].item() > 0, amplitude >= 2)
        old = metrics.safety_penalty_v2(y, ref)
        new = metrics.safety_penalty_v21(y, ref)
        for key, value in old.items():
            self.assertTrue(torch.equal(value, new[key]))
        from paretosteer.losses import lightweight_liqe_loss

        y_bf = ref.clone().requires_grad_()
        res_bf = lightweight_liqe_loss(
            y_bf, ref, lambda t: (2.0 + t.mean((1, 2, 3))).bfloat16(), lambda_ref=0.0, lambda_safe=0.0
        )
        res_bf["loss"].backward()
        self.assertIsNotNone(y_bf.grad)
        self.assertGreater(float(y_bf.grad.abs().sum().item()), 0.0)

    def test_losses(self):
        from paretosteer.losses import calibrate_task_betas, lightweight_liqe_loss, margin_ranking_loss, rwr_loss, sc_dpo_loss

        ref = torch.rand(2, 3, 32, 32) * 0.5
        y = ref.clone().requires_grad_()
        win = ref + 0.1
        loss = sc_dpo_loss(y, ref, win, ref, beta=torch.tensor([20.0, 50.0]))
        loss["loss"].backward()
        self.assertTrue(y.grad.isfinite().all())
        self.assertLess(y.grad.mean(), 0)
        for terms in (margin_ranking_loss(y, ref, win, ref), rwr_loss(y, ref, win)):
            grad = torch.autograd.grad(terms["loss"], y)[0]
            self.assertTrue(grad.isfinite().all())
            self.assertLess(grad.mean(), 0)

        def delta(winner, loser):
            return sc_dpo_loss(ref + 0.05, ref, winner, loser)["delta_mean"].item()

        self.assertGreater(delta(win, ref), 0)
        self.assertEqual(delta(win, ref), -delta(ref, win))
        self.assertEqual(delta(win, win), 0)
        self.assertEqual(calibrate_task_betas(dict(a=[0], b=[1], c=[0.01, 0.03])), dict(a=200, b=10, c=50))
        out = lightweight_liqe_loss(win, ref, lambda x: x.mean((1, 2, 3)) + 2, liqe_y0=torch.ones(2))
        self.assertLess(out["l_lift"].item(), 0)
        self.assertEqual(out["l_drop"].item(), 0)

    def test_abstention_keeps_only_anchor_and_safety(self):
        from paretosteer.losses import margin_ranking_loss, sc_dpo_loss

        ref = torch.full((2, 3, 16, 16), 0.4)
        y = (ref - 0.1).requires_grad_()
        for loss in (margin_ranking_loss, sc_dpo_loss):
            args = y, ref, ref + 0.1, ref
            full = loss(*args)
            self.assertEqual(full["loss"], loss(*args, quality_weight=1)["loss"])
            zero = loss(*args, quality_weight=0)
            for key in ("l_pref", "l_win", "l_pos"):
                if key in full:
                    self.assertGreater(full[key], 0)
                    self.assertEqual(zero[key], 0)
            anchor = 0.05 * zero["l_ref"] + 2 * zero["l_safe"]
            self.assertEqual(zero["loss"], anchor)
            mixed = loss(*args, quality_weight=[0, 1])
            grad = torch.autograd.grad(mixed["loss"] - anchor, y)[0]
            self.assertEqual(grad[0].abs().sum(), 0)
            self.assertGreater(grad[1].abs().sum(), 0)

    def test_reference_gradient_and_relative_margin(self):
        from paretosteer.losses import charbonnier_distance, margin_ranking_loss, sc_dpo_loss

        ref = torch.full((1, 3, 32, 32), 0.4)
        lose = ref + 0.002
        y = ref.clone().requires_grad_()
        out = sc_dpo_loss(y, ref, ref, lose)
        out["loss"].backward()
        self.assertEqual(y.grad.abs().max().item(), 0)
        self.assertEqual(sc_dpo_loss(ref, ref, ref + 3e-5, lose)["l_pref"], 0)
        self.assertGreater(sc_dpo_loss(lose, ref, ref, lose)["l_pref"], 0)
        self.assertEqual(sc_dpo_loss(ref - 0.1, ref, ref, lose)["l_pref"], 0)
        self.assertAlmostEqual(sc_dpo_loss(ref, ref, lose, ref)["l_pref"].item(), math.log(2) / 50.0)
        neg_away = sc_dpo_loss(ref - 0.002, ref, ref, lose, lambda_safe=0.0)
        self.assertEqual(neg_away["l_win"].item(), 0.0)
        self.assertEqual(neg_away["l_pos"].item(), 0.0)
        y_base = torch.linspace(0.2, 0.8, 16 * 16 * 3).reshape(1, 3, 16, 16)
        y_w = y_base + 0.01
        beta_cal = 1.0 / charbonnier_distance(y_w, y_base).item()
        l_at_1 = sc_dpo_loss(y_w, y_base, y_w, y_base, beta=beta_cal, lambda_safe=0.0)["loss"].item()
        l_at_12 = sc_dpo_loss(y_base + 0.012, y_base, y_w, y_base, beta=beta_cal, lambda_safe=0.0)["loss"].item()
        self.assertLess(l_at_1, l_at_12)
        sep = charbonnier_distance(ref, lose).item()
        self.assertAlmostEqual(margin_ranking_loss(lose, ref, ref, lose)["l_pref"].item(), 1.5 * sep)
        for size in (12, 16, 35):
            img = torch.rand(2, 3, size, size)
            base = img * 0.1
            halo = metrics.halo_overshoot_penalty_v2(img, base)
            for weights in ((1.0,), (0.5, 0.3, 0.2)):
                combined = metrics.safety_penalty_v2(img, base, weights=weights)
                for key in halo:
                    torch.testing.assert_close(combined[key], halo[key], atol=1e-7, rtol=0)

    def test_oob_safety_and_psnr_cap(self):
        y = torch.ones(1, 3, 16, 16)
        for penalty, key in ((metrics.safety_penalty_v2, "is_safe"), (metrics.safety_penalty_v21, "is_safe_v21")):
            self.assertTrue(penalty(y, y)[key])
            bad = penalty(y, y, y_raw=y + 0.02)
            self.assertTrue(bad["fail_oob"])
            self.assertFalse(bad[key])
            self.assertTrue(penalty(y, y, y_raw=y + 0.02, tau_oob=0.03)[key])
        base = torch.tensor([0.4, 0.4, 0.5, 0.5, 0.4]).view(-1, 1, 1, 1)
        cand = torch.tensor([0.1, 0.8, 0.5, 0.7, 0.4]).view_as(base)
        gt = torch.full_like(base, 0.5)
        cap = metrics.exact_psnr_strength_cap
        with self.assertRaises(ValueError):
            cap(base, cand, gt, -0.1)
        torch.testing.assert_close(cap(base, cand, gt, 0), torch.tensor([0.0, 0.5, 1.0, 0.0, 1.0]))
        s = cap(base, cand, gt, 0.5)
        at_cap = base + s[:, None, None, None] * (cand - base)
        drop = metrics.psnr_batch(base, gt) - metrics.psnr_batch(at_cap, gt)
        torch.testing.assert_close(drop, torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0]), atol=1e-5, rtol=0)
        small = (y * 0.004).half()
        self.assertAlmostEqual(cap(small, small * 2, small * 0, 0.5).item(), 10**0.025 - 1, places=6)
        raw = torch.tensor([[-0.2, 0.5], [1.2, 0.25], [0.25, 1.2]]).view(3, 2, 1, 1, 1)
        torch.testing.assert_close(cap(*raw, 0.5), cap(*raw.clamp(0, 1), 0.5))
        half = torch.tensor([0.2, 1.0, 0.5], dtype=torch.float16).view(3, 1, 1, 1, 1)
        torch.testing.assert_close(cap(*half, 0), cap(*half.float(), 0))

    def test_photometric_guards_and_border_thresholds(self):
        ramp = torch.linspace(0.05, 0.95, 64).view(1, 1, 1, 64).expand(1, 3, 32, 64)
        ref = ramp * torch.tensor([1.0, 0.90, 0.75]).view(1, 3, 1, 1)
        gray = pixels.rgb_to_luma(ref)
        for flag, y in (("bleach", 0.12 * ref + 0.88 * gray), ("graywash", 0.28 + 0.72 * ref.sqrt())):
            y.requires_grad_()
            s = metrics.safety_penalty_v21(y, ref)
            self.assertTrue(s[f"fail_{flag}"] and s["fail_photo"] and not s["is_safe_v21"])
            self.assertGreater(s["c_total_v21"].item(), s["c_total"].item())
            grad = torch.autograd.grad(s["c_photo"].sum(), y)[0]
            self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0)
        for name, image in _benign_edits(ref).items():
            self.assertFalse(metrics.safety_penalty_v21(image, ref)["fail_photo"], name)
            if name.startswith("wb"):
                self.assertGreater((image - ref).abs().mean().item(), 0.015)
                self.assertLess(image.max().item(), 0.985)
        dark = 0.03 + ramp * 0.08
        self.assertFalse(metrics.safety_penalty_v21(dark.pow(1.55), dark)["fail_clip"])
        self.assertTrue(metrics.safety_penalty_v21(torch.zeros_like(dark), dark)["fail_clip"])

        gx = torch.linspace(0.05, 0.90, 256).view(1, 1, 1, 256)
        gy = torch.linspace(0.0, 0.05, 256).view(1, 1, 256, 1)
        ref256 = ((gx + gy).clamp(0, 1).expand(1, 3, 256, 256) * torch.tensor([1.0, 0.85, 0.65]).view(1, 3, 1, 1)).clone()
        gw = (0.28 + 0.72 * ref256.sqrt()).clamp(0, 1)
        gw[:, :, :5, :] = 0.0
        self.assertTrue(bool(metrics.safety_penalty_v21(gw, ref256)["fail_graywash"].item()))
        x16 = torch.linspace(0.2, 0.65, 256).view(1, 1, 1, 256).expand(1, 3, 256, 256).clone()
        for bval in (0.0, 1 / 255, 0.004, 0.005, 2 / 255, 0.02, 0.05):
            xb = x16.clone()
            yb = (0.28 + 0.72 * xb.sqrt()).clamp(0, 1)
            xb[:, :, :16] = bval
            yb[:, :, :16] = bval
            spb = metrics.safety_penalty_v21(yb, xb, y_raw=yb)
            self.assertTrue(bool(spb["fail_graywash"].item()) and not bool(spb["is_safe_v21"].item()), f"border={bval}")
        for bval in (1 / 255, 2 / 255):
            for mode in ("frame16", "letterbox32"):
                xp = x16.clone()
                yp = (0.28 + 0.72 * xp.sqrt()).clamp(0, 1)
                if mode == "frame16":
                    for img in (xp, yp):
                        img[:, :, :16, :] = img[:, :, -16:, :] = img[:, :, :, :16] = img[:, :, :, -16:] = bval
                else:
                    for img in (xp, yp):
                        img[:, :, :32, :] = img[:, :, -32:, :] = bval
                spp = metrics.safety_penalty_v21(yp, xp, y_raw=yp)
                self.assertTrue(bool(spp["fail_graywash"].item()) and not bool(spp["is_safe_v21"].item()), f"{mode}@{bval}")
        self.assertEqual(float(metrics.checkerboard_penalty_v21(ref256 + 0.01 * gx, ref256)["c_checker"].item()), 0.0)
        gray256 = pixels.rgb_to_luma(ref256)
        chroma0 = float((ref256.amax(1) - ref256.amin(1)).square().mean().sqrt().item())
        scale_bl = (0.45 * chroma0 - 0.014) / chroma0
        sp_bl = metrics.safety_penalty_v21((gray256 + scale_bl * (ref256 - gray256)).clamp(0, 1), ref256)
        self.assertTrue(0.010 < float(sp_bl["c_bleach"].item()) < 0.020 and bool(sp_bl["fail_bleach"].item()))
        flat = torch.full((1, 3, 64, 64), 0.10)
        sp_gw2 = metrics.safety_penalty_v21(flat + 0.225, flat)
        self.assertTrue(0.040 < float(sp_gw2["c_graywash"].item()) < 0.055 and bool(sp_gw2["fail_graywash"].item()))

    def test_low_liqe_gradients_and_explorer_directions(self):
        from paretosteer.losses import _safety_buffers, lightweight_liqe_loss

        ref = torch.full((1, 3, 32, 32), 0.25)
        for value in (0.90, 1.0, 1.05, 1.10):
            q = torch.tensor(value, requires_grad=True)
            terms = lightweight_liqe_loss(ref, ref, lambda _: q, liqe_y0=value)
            self.assertLessEqual(torch.autograd.grad(terms["loss"], q)[0].item(), -0.85 * 0.5)
            self.assertTrue(0.85 <= terms["active_rate"] <= 1.0)
        noise = 0.02 * torch.randn(ref.shape, generator=torch.Generator().manual_seed(42))
        wave = 0.08 * torch.sin(torch.linspace(0, 2 * math.pi, 32)).view(1, 1, 1, 32).expand_as(ref)
        for objective, residual, sign in (("clean", noise, 1), ("contrast", wave, -1)):
            base = ref + residual
            y = base.clone().requires_grad_()
            terms = lightweight_liqe_loss(y, base, lambda _: 1.0, objective=objective)
            grad = torch.autograd.grad(terms["loss"], y)[0]
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(sign * (grad * residual).sum().item(), 0)
        ref3 = torch.full((1, 3, 32, 32), 0.3)
        for obj, sign in (("dehaze_vivid", 1), ("shadow_lift", -1)):
            y = ref3.clone().requires_grad_()
            terms = lightweight_liqe_loss(y, ref3, None, objective=obj, lambda_lift=0, lambda_drop=0)
            self.assertEqual(terms["l_buf"].item(), 0.0)
            self.assertGreater(sign * torch.autograd.grad(terms["loss"], y)[0].sum().item(), 0.0)
        safe = dict(s_ms_act=0.93, s_loc_act=0.85, delta_hi=0.022, delta_lo=0.002, c_graywash=0.025, c_bleach=0.014)
        buf = _safety_buffers({key: torch.tensor(val) for key, val in safe.items()})
        self.assertAlmostEqual(buf.item(), 0.01 + 0.01 + 0.025 + 0.015 + 0.015, places=6)

    def test_conditional_dpo_statistics_and_sampler(self):
        from paretosteer.losses import sc_dpo_loss
        from paretosteer.train_lora import sample_training_batches

        ref = torch.full((2, 3, 16, 16), 0.4)
        win = ref.clone()
        win[0] += 0.05
        lose = ref - 0.02
        y = ref + 0.01
        mixed = sc_dpo_loss(y, ref, win, lose, beta=[10.0, 100.0])
        pref = sc_dpo_loss(y[:1], ref[:1], win[:1], lose[:1], beta=10.0)
        hinge = sc_dpo_loss(y, ref, ref, lose)
        self.assertEqual(mixed["pref_active_rate"], 0.5)
        self.assertEqual(mixed["hinge_rate"], 0.5)
        for key in ("delta_mean", "logit_mean"):
            torch.testing.assert_close(mixed[f"pref_{key}"], pref[key])
            self.assertEqual(hinge[f"pref_{key}"], 0)

        items = [SimpleNamespace(id=i, task="a", scene_id=i % 4) for i in range(7)]
        items.append(SimpleNamespace(id=7, task="b", scene_id=4))
        batches = list(sample_training_batches(items, steps=30, batch_size=4, seed=7))
        self.assertEqual(batches, list(sample_training_batches(items, 30, 4, 7)))
        self.assertNotEqual(batches, list(sample_training_batches(items, 30, 4, 8)))
        self.assertTrue(all(len(batch) == 4 for batch in batches))
        counts = Counter(item.scene_id for batch in batches for item in batch)
        self.assertEqual(counts, {0: 20, 1: 20, 2: 20, 3: 20, 4: 40})
        self.assertEqual(sum(item.id == 0 for batch in batches for item in batch), 10)
        views = [SimpleNamespace(task="a", scene_id=s) for s in ("s1_a", "S1-b", "s2_a")]
        counts = Counter(i.scene_id for b in sample_training_batches(views, 10, 2, 7) for i in b)
        self.assertEqual(counts, {"s1_a": 5, "S1-b": 5, "s2_a": 10})

    def test_training_and_cli_validation(self):
        from paretosteer.__main__ import build_parser, main
        from paretosteer.losses import LIGHT_OBJECTIVES, _contrast_loss, _local_mean, lightweight_liqe_loss
        from paretosteer.train_lora import LIGHT_DEFAULTS, train_lora_light, train_lora_pref

        self.assertEqual(LIGHT_OBJECTIVES, ("liqe", "clean", "contrast", "dehaze_vivid", "shadow_lift"))
        self.assertEqual(tuple(LIGHT_DEFAULTS), LIGHT_OBJECTIVES)
        flat = torch.full((1, 3, 32, 32), 0.4)
        self.assertEqual(_contrast_loss(flat + 0.1, flat).item(), 0.0)
        tiny = flat[:, :, :2, :3]
        self.assertTrue(torch.equal(_local_mean(tiny, 9), tiny))
        with self.assertRaisesRegex(ValueError, "LIQE"):
            lightweight_liqe_loss(flat, flat, None, objective="clean", lambda_lift=0)

        parser = build_parser()
        common = ["--manifest", "m", "--cache", "c", "--out", "o"]
        light = ["train-lora-light", *common, "--objective", "shadow_lift"]
        args = parser.parse_args(light)
        self.assertEqual((args.lr, args.ref_weight, args.safe_weight, args.cosine_lr), (None,) * 4)
        self.assertTrue(parser.parse_args([*light, "--cosine-lr"]).cosine_lr)
        self.assertIs(parser.parse_args([*light, "--no-cosine-lr"]).cosine_lr, False)
        pref = parser.parse_args(["train-lora-pref", *common])
        self.assertEqual((pref.lr, pref.ref_weight, pref.safe_weight, pref.cosine_lr), (1e-4, 0.05, 2.0, True))
        self.assertEqual(parser.parse_args(["check-pyiqa-cache", "--offline"]).models, "liqe,maniqa-pipal,musiq,topiq_nr")
        self.assertEqual(parser.parse_args(["eval-adapters", *common, "--adapters", "a"]).pyiqa_models, "maniqa-pipal,musiq,topiq_nr")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, cache = _fixture(root)
            img = INSTRUCTIR_ROOT / "images/noise50.png"
            opts = dict(device="cpu", crop=32, steps=1, batch_size=1, save_every=1)
            for obj, want in LIGHT_DEFAULTS.items():
                with self.subTest(obj=obj), patch.dict("sys.modules", pyiqa=None):
                    rep = train_lora_light(manifest, cache, root / obj, objective=obj, mock_iqa=obj == "liqe", **opts)
                    self.assertEqual((rep["lift_weight"], rep["drop_weight"], rep["drop_deadband"]), want)
                    self.assertEqual(rep["objective"], obj)
                    self.assertEqual(rep["mock_iqa"], obj == "liqe")
                    self.assertEqual(rep["cosine_lr"], obj != "liqe")
                    self.assertGreater(rep["last_step"]["grad_norm"], 0)
            override = train_lora_light(
                manifest, cache, root / "override", objective="contrast", mock_iqa=True, lift_weight=0.01,
                drop_weight=1.0, ref_weight=0.1, safe_weight=2.0, lr=1e-4, cosine_lr=False, **opts,
            )
            self.assertTrue(override["mock_iqa"] and override["last_step"]["active_rate"] > 0)
            self.assertFalse(override["cosine_lr"])

            t = data.load_image_tensor(img, crop_size=32)
            torch.save((t + 0.03).clamp(0, 1), root / "win.pt")
            rows = [
                dict(id="p", task="denoising", prompt_key="denoising", input_path=str(img),
                     split="dev", win_is_safe_v21=True, win_path="win.pt", lose_path=str(img),
                     pair_type="safe_beats_y0", win_cand_id="adapter_0", weight=1.0, crop_size=32, max_side=0),
                dict(id="u", task="denoising", prompt_key="denoising", input_path=str(img),
                     split="dev", win_is_safe_v21=True, win_path=str(img), lose_path="win.pt",
                     pair_type="safe_vs_unsafe", win_cand_id="y0", weight=1.0, crop_size=32, max_side=0),
            ]
            pair_path = root / "pairs.jsonl"
            pair_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf8")
            rep_rwr = train_lora_pref(pair_path, cache, root / "rwr", loss_type="rwr", **opts)
            self.assertEqual(rep_rwr["filtered_y0_unsafe_pairs"], 1)
            self.assertEqual(rep_rwr["filtered_baseline_win_vs_unsafe"], 1)
            rep_cos = train_lora_pref(
                pair_path, cache, root / "cos", loss_type="sc_dpo_win", exclude_unsafe_pairs=True,
                cosine_lr=True, device="cpu", crop=32, steps=2, batch_size=1, lr=1e-4, save_every=2,
            )
            self.assertEqual(rep_cos["excluded_unsafe_pairs"], 1)
            self.assertTrue(rep_cos["cosine_lr"] and rep_cos["final_lr"] < rep_cos["lr"])
            rep_flat = train_lora_pref(
                pair_path, cache, root / "flat", loss_type="sc_dpo_win", cosine_lr=False,
                device="cpu", crop=32, steps=2, batch_size=1, lr=1e-4, save_every=2,
            )
            self.assertFalse(rep_flat["cosine_lr"])
            self.assertAlmostEqual(rep_flat["final_lr"], rep_flat["lr"])
            pair_path.write_text(json.dumps(rows[1]), encoding="utf8")
            with patch("paretosteer.train_lora._train") as train_fn, self.assertRaisesRegex(ValueError, "RWR"):
                train_lora_pref(pair_path, cache, root / "empty_rwr", loss_type="rwr", device="cpu")
            train_fn.assert_not_called()
            with self.assertRaisesRegex(ValueError, "excluding safe_vs_unsafe"):
                train_lora_pref(pair_path, cache, root / "empty_exc", exclude_unsafe_pairs=True, device="cpu")
            pair_path.write_text(json.dumps(dict(rows[1], lose_path=str(img))), encoding="utf8")
            fallback = train_lora_pref(pair_path, cache, root / "fallback", **opts)
            self.assertEqual(fallback["task_betas"], {"denoising": 200.0})
            missing = [{k: v for k, v in rows[0].items() if k != key} for key in ("split", "win_is_safe_v21")]
            for bad_row in (*missing, dict(rows[0], split="confirm"), dict(rows[0], win_is_safe_v21=False)):
                pair_path.write_text(json.dumps(bad_row), encoding="utf8")
                with self.assertRaises(ValueError):
                    train_lora_pref(pair_path, cache, root / "badrow", device="cpu")

            for argv in (
                ["prog", "prepare", "root", "out", "--per-task", "0"],
                ["prog", "prepare", "root", "out", "--confirm-ratio", "1"],
                ["prog", "text", "--seed", "-1"],
                ["prog", "train-lora-light", "--manifest", str(manifest), "--cache", str(cache), "--out", tmp, "--rank", "0"],
                ["prog", "train-lora-light", "--manifest", str(manifest), "--cache", str(cache), "--out", tmp, "--lr", "inf"],
                ["prog", "train-lora-light", "--manifest", str(manifest), "--cache", str(cache), "--out", tmp, "--safe-weight", "-1"],
                ["prog", "train-lora-pref", "--manifest", str(manifest), "--cache", str(cache), "--out", tmp, "--loss-type", "invalid"],
            ):
                with patch("sys.argv", argv), patch("sys.stderr"), self.assertRaises(SystemExit) as exc:
                    main()
                self.assertEqual(exc.exception.code, 2)

    def test_eval_adapters_cli_iqa_bootstrap_and_audit(self):
        from paretosteer.__main__ import main
        from paretosteer.eval_adapters import eval_adapters
        from paretosteer.train_lora import train_lora_light

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, cache = _fixture(root)
            Image.new("RGB", (32, 32), (80, 90, 100)).save(root / "unused.png")
            for objective in ("clean", "contrast"):
                report = train_lora_light(
                    manifest, cache, root / objective, objective=objective, mock_iqa=True,
                    device="cpu", steps=1, batch_size=1, crop=32,
                )
                self.assertEqual(report["objective"], objective)
                self.assertGreater(report["last_step"]["grad_norm"], 0)
            args = ["prog", "eval-adapters", "--manifest", str(manifest), "--cache", str(cache),
                    "--device", "cpu", "--crop", "32", "--limit", "1", "--out", tmp, "--splits", "dev,confirm",
                    "--adapters", f"denoise={root}/clean/adapter_final.pt,{root}/contrast/adapter_final.pt"]
            pyiqa = Mock()
            pyiqa.create_metric.return_value.eval.return_value = lambda t: t.mean()
            with patch.dict("sys.modules", pyiqa=pyiqa), patch("sys.argv", args), patch("sys.stdout"):
                main()
            result = json.loads((root / "eval_report.json").read_text())
            self.assertEqual(set(result["splits"]), {"dev", "confirm"})
            for split in result["splits"].values():
                self.assertEqual(split["n_scenes"], 1)
                self.assertEqual(split["matrix_order"], ["denoise", "contrast"])
                self.assertEqual(split["pairwise_l1"][0][0], 0.0)
                self.assertGreater(split["pairwise_l1"][0][1], 0.0)
                self.assertAlmostEqual(split["residual_cosine"][0][0], 1.0, places=4)
            with Image.open(root / result["contact_sheet"]) as sheet:
                self.assertEqual(sheet.format, "PNG")
                sheet.verify()

            ad = root / "clean/adapter_final.pt"

            class LowerMetric:
                lower_better = True

                def eval(self):
                    return self

                def __call__(self, t):
                    return t.mean()

            with patch.dict("sys.modules", pyiqa=SimpleNamespace(create_metric=lambda *_a, **_kw: LowerMetric())):
                rep = eval_adapters(
                    manifest, cache, root / "eval_on", adapters=[f"a={ad}"], splits="dev,confirm",
                    device="cpu", crop_size=32, pyiqa_models="niqe", require_all_iqa=True, blind_audit=True,
                )
            self.assertTrue((root / "eval_on/eval_blind_audit.html").is_file())
            self.assertTrue((root / "eval_on/eval_answer_key.json").is_file())
            ad_stats = rep["splits"]["dev"]["adapters"]["a"]
            for k in ("dnoise_rel", "fail_clip", "fail_oob", "fail_struct", "fail_loc", "fail_halo",
                      "fail_checker", "fail_bleach", "fail_graywash", "niqe_delta_ci95", "niqe_win_rate_vs_y0"):
                self.assertIn(k, ad_stats)
            self.assertEqual(rep["splits"]["dev"]["n_clusters"], 2)
            self.assertLessEqual(ad_stats["niqe_delta_ci95"][0], ad_stats["niqe_delta_ci95"][1])
            self.assertIsNone(rep["splits"]["confirm"]["adapters"]["a"]["niqe_delta_ci95"])
            self.assertAlmostEqual(ad_stats["niqe_delta"], ad_stats["niqe_y0"] - ad_stats["niqe"], places=6)
            with self.assertRaisesRegex(RuntimeError, "Missing required offline IQA"):
                eval_adapters(manifest, cache, root / "eval_empty", adapters=[f"a={ad}"], splits="dev",
                              device="cpu", crop_size=32, pyiqa_models="", require_all_iqa=True)
            with patch.dict("sys.modules", pyiqa=SimpleNamespace(create_metric=lambda *_a, **_kw: LowerMetric())):
                rep_no = eval_adapters(manifest, cache, root / "eval_off", adapters=[f"a={ad}"], splits="dev",
                                       device="cpu", crop_size=32, pyiqa_models="niqe", blind_audit=False)
            self.assertIsNone(rep_no["blind_audit_html"])
            self.assertFalse((root / "eval_off/eval_blind_audit.html").exists())
            with patch.dict("sys.modules", pyiqa=SimpleNamespace(create_metric=Mock(side_effect=RuntimeError("missing")))):
                with self.assertRaisesRegex(RuntimeError, "Missing required offline IQA"):
                    eval_adapters(manifest, cache, root / "eval_fail", adapters=[f"a={ad}"], splits="dev",
                                  device="cpu", crop_size=32, pyiqa_models="musiq", require_all_iqa=True)

    def test_paired_tiles_manifest_and_offline_guards(self):
        from paretosteer.eval_paired import _manifest, _predict, _y601, eval_paired

        x = torch.rand(1, 3, 39, 53)

        def pointwise(t, p):
            return t * 1.2 + p

        for tile, overlap in ((64, 8), (24, 7), (44, 0)):
            torch.testing.assert_close(_predict(pointwise, x, 0.1, tile, overlap), _predict(pointwise, x, 0.1, 0, 0))
        torch.testing.assert_close(_y601(torch.eye(3).view(3, 3, 1, 1)).flatten(),
                                   (16 + torch.tensor([65.481, 128.553, 24.966])) / 255)
        for key in ("nr_iqa", "fr_iqa"):
            for name in ("LIQE", "deqa-score", "Q_Align", "fgresq"):
                with self.assertRaisesRegex(ValueError, "forbidden"):
                    eval_paired(None, None, None, **{key: name})
        for invalid in (dict(tile=16, tile_overlap=16), dict(strengths="0,nan"), dict(psnr_budgets="-1")):
            with self.assertRaises(ValueError):
                eval_paired(None, None, None, **invalid)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (19, 24)).save(root / "x.png")
            Image.new("RGB", (19, 25)).save(root / "g.png")
            manifest = root / "paired.csv"
            header = "id,scene_id,task,dataset,input_path,gt_path,prompt_key\n"
            line = "a,s1,rain,id,x.png,,deraining\n"
            padded = " a , s1 , rain , id , x.png ,   , deraining \n"
            manifest.write_text(header + padded)
            self.assertEqual(list(_manifest(manifest)), [dict(id="a", scene_id="s1", task="rain", dataset="id",
                             input_path=str(root / "x.png"), gt_path="", prompt_key="deraining")])
            for bad in (header + line + padded, header + line.replace("s1", " "), header + line.rsplit(",", 1)[0],
                        header + line.replace("deraining", "bad"), header + line.replace(",,", ",g.png,"),
                        header.replace("gt_path", "target") + line, header + line.strip() + ",extra"):
                manifest.write_text(bad)
                with self.assertRaises(ValueError):
                    _manifest(manifest)
            manifest.write_text(header + line.replace(",,", ",missing.png,"))
            with self.assertRaises(FileNotFoundError):
                _manifest(manifest)

    def test_paired_sweep_oracles_and_candidates(self):
        import os
        from paretosteer import eval_paired as ep

        def create_metric(name, device):
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            metric = Mock(metric_mode="FR" if name == "lpips" else "NR")
            metric.eval.return_value = metric
            metric.side_effect = lambda t, g=0: (t - g).abs().mean()
            return metric

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, cache = _fixture(root)
            for name, v in (("x", 51), ("gt", 153)):
                Image.new("RGB", (31, 25), (v,) * 3).save(root / f"{name}.png")
            manifest.write_text("id,scene_id,task,dataset,input_path,gt_path,prompt_key\n"
                                "a,s1,clean,id,x.png,gt.png,denoising\n"
                                "b,s2,clean,id,x.png,x.png,denoising\n"
                                "c,s3,other,ood,gt.png,,denoising\n")
            ad, gated, dest = root / "test.pt", root / "gated.pt", root / "candidates"
            torch.save(dict(config=dict(assets_sha256={})), ad)
            torch.save(dict(config=dict(assets_sha256={}, pref_dim=1)), gated)
            base = Mock(side_effect=lambda t, p: t + (t > 0.5))
            model = Mock(side_effect=lambda t, p: t + 1)
            model.eval.return_value = model
            with (patch.object(ep, "load_frozen_instructir", return_value=base),
                  patch.object(ep, "LoRAInstructIR", return_value=model) as build,
                  patch.dict("sys.modules", pyiqa=SimpleNamespace(create_metric=create_metric))):
                leak_dir = root / "leak_train"
                leak_dir.mkdir()
                Image.new("RGB", (31, 25), (153,) * 3).save(leak_dir / "renamed_gt.bmp")
                with self.assertRaisesRegex(ValueError, "Pixel overlap detected.*gt_sha256"):
                    ep.eval_paired(manifest, cache, root, device="cpu", exclude_sources=[leak_dir])
                with self.assertRaisesRegex(ValueError, "gated[.]pt"):
                    ep.eval_paired(manifest, cache, root, device="cpu", adapters=[gated])
                build.assert_not_called()
                report = ep.eval_paired(manifest, cache, root, device="cpu", adapters=[ad], strengths="0,.25,.5,.999,1",
                                        fr_iqa="lpips", nr_iqa="niqe", save_candidates_dir=dest)
                self.assertEqual((base.call_count, model.call_count), (3, 3))
                only = ep.eval_paired(manifest, cache, root / "baseline", device="cpu")
                self.assertEqual(only["overall"]["adapters"], {})
                self.assertEqual(only["overall"]["oracle_headroom"], {"psnr_gt": 0})
                self.assertEqual((only["overall"]["n_unique_inputs"], only["overall"]["n_unique_gt"]), (2, 2))
            rows = [json.loads(line) for line in (root / "paired_rows.jsonl").read_text().splitlines()]
            index = [json.loads(line) for line in (dest / "index.jsonl").read_text().splitlines()]
            self.assertEqual((len(rows), len(index)), (18, 18))
            self.assertEqual(len(list(dest.glob("*.png"))), len(index) - 3)
            for i in range(0, len(rows), 6):
                self.assertEqual(index[i]["path"], index[i + 1]["path"])
                self.assertEqual([r["c_oob"] for r in rows[i:i + 2]], [0, 0])
            y0, zero, quarter, half, near, full = rows[:6]
            self.assertEqual([r["strength"] for r in rows[:6]], [0, 0, 0.25, 0.5, 0.999, 1])
            self.assertEqual(zero["L1_255"], 0)
            self.assertTrue(quarter["is_safe_v21"])
            self.assertFalse(half["fail_oob"])
            self.assertTrue(half["fail_graywash"])
            self.assertTrue(near["fail_oob"] and full["fail_oob"])
            self.assertAlmostEqual(near["c_oob"], 0.199, places=6)
            self.assertAlmostEqual(full["c_oob"], 0.2, places=6)
            self.assertAlmostEqual(rows[-3]["c_oob"], 0.3, places=6)
            self.assertEqual(half["psnr_gt"], 100)
            self.assertNotEqual(half["psnr_y0"], half["psnr_gt"])
            with Image.open(dest / index[3]["path"]) as im:
                self.assertEqual((im.size, im.getpixel((0, 0))), ((31, 25), (153, 153, 153)))
            self.assertIn("niqe", rows[-1])
            self.assertFalse({"psnr_gt", "ssim_gt", "psnr_y_gt", "ssim_y_gt", "lpips", "s_max"} & rows[-1].keys())
            self.assertEqual(report["by_task"]["other"]["oracle_headroom"], {})
            self.assertEqual(report["by_task"]["other"]["safe_oracle_headroom"], {})
            self.assertEqual(report["by_dataset"]["id"]["n_gt"], 2)
            summary = report["overall"]
            self.assertEqual(ep._summary(rows[::-1]), summary)
            self.assertEqual(summary["y0"]["safe_rate"], 1)
            self.assertEqual(summary["adapters"]["test"]["0.0"]["safe_rate"], 1)
            self.assertEqual(summary["adapters"]["test"]["1.0"]["safe_rate"], 0)
            self.assertEqual(summary["s_max"]["test"]["0.5"]["p50"], 0.5)
            self.assertAlmostEqual(summary["oracle_headroom"]["lpips"], 0.2)
            self.assertAlmostEqual(summary["oracle_headroom"]["psnr_gt"], (100 - y0["psnr_gt"]) / 2)
            self.assertAlmostEqual(summary["safe_oracle_headroom"]["lpips"], 0.1)
            self.assertAlmostEqual(summary["safe_oracle_headroom"]["psnr_gt"], (quarter["psnr_gt"] - y0["psnr_gt"]) / 2)


if __name__ == "__main__":
    unittest.main()
