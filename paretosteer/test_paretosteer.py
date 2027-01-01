from __future__ import annotations

from collections import Counter
import csv
import json
import math
import random
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data, gates, judge, metrics, pixels
from .backbone import (
    StandaloneImageEncoder,
    D_INTERNAL,
    INSTRUCTIR_ROOT,
    SteeredInstructIR,
    ZeroAnchoredPolicy,
    assets_sha256,
    build_centered_svd_basis,
    load_frozen_instructir,
    spherical_steer,
    tangent_diagnostics,
)
from .data import load_manifest
from .gates import run_bench, run_gate_a, run_gate_b
from .judge import (
    compute_input_fixed_roi_bank,
    compute_swap_antisymmetric_margin,
    prompt_key_for_u,
)
from .metrics import (
    added_clipping_penalty,
    kendall_tau_b,
    r_act_smooth,
    r_target_reward,
    ssim_structure_ms,
)
from .pixels import (
    D_PIXEL_MIN,
    D_PIXEL_PLUS,
    apply_pixel_only_3,
    apply_pixel_only_plus_11,
    mertens_single_image_fusion,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ParetoSteerAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dev = _device()
        if cls.dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        cls.backbone = load_frozen_instructir(device=cls.dev)
        rng = torch.Generator(device="cpu").manual_seed(7)
        cls.prototypes_5 = F.normalize(torch.randn((5, 256), generator=rng), p=2, dim=-1)
        cls.svd_info = build_centered_svd_basis(cls.prototypes_5, rank=3, seed=1337)
        cls.V = cls.svd_info["V_svd"].to(cls.dev)
        cls.steered = SteeredInstructIR(cls.backbone, cls.V).to(cls.dev)
        cls.e = cls.prototypes_5[0:1].to(cls.dev)

    def test_01_zero_action_identity_and_bypass(self) -> None:
        rng = torch.Generator(device="cpu").manual_seed(11)
        x = torch.rand((2, 3, 64, 64), generator=rng).to(self.dev)
        e2 = self.e.expand(2, -1)
        with torch.no_grad():
            native = self.backbone(x, e2)
            bypass = self.steered(x, e2, torch.zeros((2, D_INTERNAL), device=self.dev))
            self.assertEqual(float((native - bypass).abs().max().item()), 0.0)

        a_zero = torch.zeros((2, D_INTERNAL), device=self.dev, requires_grad=True)
        wrapped = self.steered(x, e2, a_zero)
        max_err = float((native - wrapped.detach()).abs().max().item())
        self.assertLess(max_err, 1e-6, f"Wrapped zero-action error too large: {max_err}")

    def test_02_mixed_batch_zero_sample_unchanged(self) -> None:
        rng = torch.Generator(device="cpu").manual_seed(19)
        x = torch.rand((4, 3, 64, 64), generator=rng).to(self.dev)
        e4 = self.e.expand(4, -1)
        actions = torch.zeros((4, D_INTERNAL), device=self.dev)
        actions[1] = 0.65
        actions[3] = -0.55
        with torch.no_grad():
            native = self.backbone(x, e4)
            out = self.steered(x, e4, actions)
        err0 = float((native[0] - out[0]).abs().max().item())
        err2 = float((native[2] - out[2]).abs().max().item())
        diff1 = float((native[1] - out[1]).abs().max().item())
        self.assertLess(err0, 1e-6)
        self.assertLess(err2, 1e-6)
        self.assertGreater(diff1, 1e-4)

    def test_03_adversarial_batches_odd_sizes_and_permutation(self) -> None:
        rng = torch.Generator(device="cpu").manual_seed(23)
        for B, (H, W) in [(1, (67, 83)), (3, (51, 49)), (4, (48, 64)), (7, (35, 39))]:
            x = torch.rand((B, 3, H, W), generator=rng).to(self.dev)
            eB = self.e.expand(B, -1)
            aB = torch.empty((B, D_INTERNAL)).uniform_(-0.7, 0.7, generator=rng).to(self.dev)
            with torch.no_grad():
                out_batch = self.steered(x, eB, aB)
                self.assertEqual(tuple(out_batch.shape), (B, 3, H, W))
                self.assertTrue(torch.isfinite(out_batch).all())

                native = self.backbone(x, eB)
                wrapped_zero = self.steered(x, eB, torch.zeros((B, D_INTERNAL), device=self.dev, requires_grad=True))
                self.assertLess(float((native - wrapped_zero).abs().max().item()), 1e-6)

                perm = torch.randperm(B, generator=rng).to(self.dev)
                out_perm = self.steered(x[perm], eB[perm], aB[perm])
                self.assertLess(float((out_perm - out_batch[perm]).abs().max().item()), 1e-5)
                out_single0 = self.steered(x[0:1], eB[0:1], aB[0:1])
                self.assertLess(float((out_single0 - out_batch[0:1]).abs().max().item()), 1e-5)

    def test_04_spherical_steer_math_and_grad_at_zero(self) -> None:
        e = self.e.clone()
        a_zero = torch.zeros((1, 3), device=self.dev, requires_grad=True)
        e_zero = spherical_steer(e, a_zero, self.V, r_max=0.6)
        self.assertEqual(float((e_zero.detach() - e).abs().max().item()), 0.0)
        loss = (e_zero * torch.linspace(-1.0, 1.0, 256, device=self.dev)).sum()
        (grad,) = torch.autograd.grad(loss, a_zero)
        self.assertTrue(torch.isfinite(grad).all(), f"NaN/Inf grad at a_txt=0: {grad}")

        a_big = torch.tensor([[1.0, 1.0, 1.0], [-1.0, 0.9, -0.8]], device=self.dev, requires_grad=True)
        e2 = e.expand(2, -1)
        e_big = spherical_steer(e2, a_big, self.V, r_max=0.6)
        norms = e_big.norm(dim=-1)
        self.assertLess(float((norms - 1.0).abs().max().item()), 1e-6)
        cos_ang = (e_big * e2).sum(dim=-1).clamp(-1.0, 1.0)
        ang = torch.acos(cos_ang)
        self.assertTrue(bool((ang < 0.6).all().item()), f"Angle exceeded 0.6 rad: {ang}")
        (g_big,) = torch.autograd.grad(e_big.square().sum(), a_big)
        self.assertTrue(torch.isfinite(g_big).all())

    def test_05_constant_hf_zero_and_all_11_finite_diffs(self) -> None:
        const_feat = torch.full((2, 32, 33, 37), 0.42, device=self.dev)
        a_hf = torch.tensor([0.9, -0.8], device=self.dev)
        with torch.no_grad():
            mod = self.steered._hf_skip(const_feat, a_hf)
        self.assertLess(float((mod - const_feat).abs().max().item()), 1e-6)

        rng = torch.Generator(device="cpu").manual_seed(31)
        x = torch.rand((1, 3, 64, 64), generator=rng).to(self.dev)
        with torch.no_grad():
            y0 = self.backbone(x, self.e)
            for dim in range(D_INTERNAL):
                a = torch.zeros((1, D_INTERNAL), device=self.dev)
                a[0, dim] = 0.5
                y_pos = self.steered(x, self.e, a)
                diff = float((y_pos - y0).abs().max().item())
                self.assertGreater(diff, 1e-5, f"Action dim {dim} appears dead (max diff={diff})")

    def test_06_frozen_backbone_and_no_grad_rendering(self) -> None:
        before = [p.detach().clone() for p in self.backbone.parameters()]
        x = torch.rand((1, 3, 64, 64), device=self.dev)
        a = torch.zeros((1, D_INTERNAL), device=self.dev, requires_grad=True)
        out = self.steered(x, self.e, a)
        (g_a,) = torch.autograd.grad(out.square().mean(), a)
        self.assertTrue(torch.isfinite(g_a).all())
        for p, p0 in zip(self.backbone.parameters(), before, strict=True):
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)
            self.assertTrue(torch.equal(p, p0))

        with torch.no_grad():
            y_eval = self.steered(x, self.e, torch.full((1, D_INTERNAL), 0.25, device=self.dev))
            self.assertFalse(y_eval.requires_grad)
            self.assertIsNone(y_eval.grad_fn)

    def test_07_policy_metrics_judge_pixels_and_data_guards(self) -> None:
        policy = ZeroAnchoredPolicy(action_dim=D_INTERNAL).to(self.dev).train()
        x = torch.rand((3, 3, 96, 112), device=self.dev)
        u0 = torch.zeros((3, 3), device=self.dev)
        a0 = policy(x, u0, self.e.expand(3, -1))
        self.assertEqual(float(a0.abs().max().item()), 0.0)

        grid = torch.linspace(-2.5, 2.5, 5001)
        for u_val in (-1.0, -0.8, -0.4, 0.2, 0.59, 0.8, 1.0):
            u_t = torch.full_like(grid, u_val)
            vals = r_act_smooth(grid, u_t, b=0.35)
            peak_delta = float(grid[int(vals.argmax().item())].item())
            self.assertAlmostEqual(peak_delta, u_val, places=2)
            self.assertAlmostEqual(float(r_act_smooth(torch.tensor(0.0), torch.tensor(u_val)).item()), 0.0, places=6)
        rt0 = r_target_reward(x, x, x, torch.zeros((3, 3), device=self.dev))
        self.assertEqual(float(rt0["r_target"].abs().max().item()), 0.0)

        y0 = torch.full((1, 3, 32, 32), 0.5, device=self.dev)
        y_red_sat = y0.clone()
        y_red_sat[:, 0] = 1.0
        clip_res = added_clipping_penalty(y_red_sat, y0)
        self.assertGreater(float(clip_res["c_clip"].item()), 0.25)
        self.assertEqual(float(added_clipping_penalty(y0, y0)["c_clip"].item()), 0.0)

        rng = torch.Generator(device="cpu").manual_seed(41)
        base = torch.rand((1, 3, 64, 64), generator=rng).to(self.dev) * 0.4 + 0.2
        affine = (1.35 * base + 0.08).clamp(0.0, 1.0)
        s_val = float(ssim_structure_ms(affine, base).item())
        self.assertGreater(s_val, 0.999)

        z1 = torch.randn(100, generator=rng)
        z2 = torch.randn(100, generator=rng)
        m_ab = compute_swap_antisymmetric_margin(z1, z2, (10, 20, 30), tau_low=0.0, tau_high=0.01)
        m_ba = compute_swap_antisymmetric_margin(z2, z1, (10, 20, 30), tau_low=0.0, tau_high=0.01)
        m_aa = compute_swap_antisymmetric_margin(z1, z1, (10, 20, 30), tau_low=0.0, tau_high=0.01)
        self.assertAlmostEqual(m_ab["m_vlm"], -m_ba["m_vlm"], places=6)
        self.assertAlmostEqual(m_aa["m_vlm"], 0.0, places=6)

        y_p3 = apply_pixel_only_3(base, torch.zeros((1, D_PIXEL_MIN), device=self.dev))
        y_p11 = apply_pixel_only_plus_11(base, base, torch.zeros((1, D_PIXEL_PLUS), device=self.dev))
        self.assertTrue(torch.equal(y_p3, base))
        self.assertTrue(torch.equal(y_p11, base))
        y_mert = mertens_single_image_fusion(base)
        self.assertEqual(tuple(y_mert.shape), tuple(base.shape))
        self.assertTrue(torch.isfinite(y_mert).all())

        kt = kendall_tau_b([-1.0, -0.5, 0.0, 0.5, 1.0], [0.5, 0.5, 0.5, 0.5, 0.5])
        self.assertTrue(kt["is_undefined_constant"])
        self.assertEqual(kt["tau_b_zero_imputed"], 0.0)
        self.assertEqual(prompt_key_for_u((0.0, 0.0, 0.0)), "qual")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dummy_img = INSTRUCTIR_ROOT / "images/lol_1.png"
            bad_polyu = td_p / "bad_polyu.csv"
            with bad_polyu.open("w", encoding="utf8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "scene_id", "task", "split", "input_path", "prompt_key"])
                w.writerow(["p1", "polyu_scene01", "denoising", "dev", str(dummy_img), "denoising"])
            with self.assertRaises(ValueError):
                load_manifest(bad_polyu)

            bad_leak = td_p / "bad_leak.csv"
            with bad_leak.open("w", encoding="utf8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "scene_id", "task", "split", "input_path", "prompt_key"])
                w.writerow(["s1", "scene_dup", "lol", "dev", str(dummy_img), "lol"])
                w.writerow(["s2", "scene_dup", "lol", "confirm", str(dummy_img), "lol"])
            with self.assertRaises(ValueError):
                load_manifest(bad_leak)

            bad_gt = td_p / "bad_gt.csv"
            with bad_gt.open("w", encoding="utf8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "scene_id", "task", "split", "input_path", "prompt_key", "gt"])
                w.writerow(["s1", "scene_ok", "lol", "dev", str(dummy_img), "lol", str(dummy_img)])
            with self.assertRaises(ValueError):
                load_manifest(bad_gt)

    def test_08_end_to_end_gate_a_and_b_smoke_dryrun(self) -> None:
        sample_imgs = [
            ("s0", "scene_lol1", "lol", INSTRUCTIR_ROOT / "images/lol_1.png", "lol"),
            ("s1", "scene_noise", "denoising", INSTRUCTIR_ROOT / "images/noise50.png", "denoising"),
            ("s2", "scene_rain", "deraining", INSTRUCTIR_ROOT / "images/rain-020.png", "deraining"),
        ]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            manifest = td_p / "smoke.csv"
            with manifest.open("w", encoding="utf8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "scene_id", "task", "split", "input_path", "prompt_key"])
                for row in sample_imgs:
                    w.writerow([row[0], row[1], row[2], "dev", str(row[3]), row[4]])

            cache_path = td_p / "text_smoke.pt"
            protos = {
                k: F.normalize(torch.randn(256, generator=torch.Generator().manual_seed(i + 1)), p=2, dim=0)
                for i, k in enumerate(("denoising", "deblurring", "deraining", "dehazing", "lol", "enhancement", "sr", "ambiguous"))
            }
            diag = tangent_diagnostics(self.backbone, {"lol": protos["lol"]}, self.svd_info["V_svd"])
            self.assertIn("lol", diag)
            torch.save(
                {
                    "prototypes": protos,
                    "V_svd": self.svd_info["V_svd"],
                    "V_rand": self.svd_info["V_rand"],
                    "assets": assets_sha256(),
                },
                cache_path,
            )

            rep_bench = run_bench(
                manifest, cache_path, td_p / "bench", device=str(self.dev), crop_size=128, steps=3, mock_judge=True
            )
            self.assertTrue((td_p / "bench/bench_report.json").is_file())
            self.assertFalse(rep_bench["skipped_identical"])
            self.assertGreater(rep_bench["n_visual_tokens_per_dir"], 0)
            self.assertIn("warmup_peak_vram_allocated_gb", rep_bench)
            self.assertGreater(rep_bench["steered_forward"]["p50_ms"], 0.0)

            rep_a = run_gate_a(
                manifest, cache_path, td_p / "gate_a", device=str(self.dev), crop_size=128, limit=2, sigma_scenes=2, mock_judge=True
            )
            self.assertTrue((td_p / "gate_a/gate_a_report.json").is_file())
            self.assertTrue((td_p / "gate_a/gate_a_human_audit.html").is_file())
            self.assertEqual(rep_a["identical_pair_exact_zero_rate"], 1.0)

            self.assertEqual(len(rep_a["sigma_task_counts"]), 2)
            for groups in rep_a["sigma_discernibility_sweep"].values():
                for axes in groups.values():
                    self.assertEqual(set(axes), {"clean_+", "exp_+", "atm_+"})
            self.assertNotIn("400%", (td_p / "gate_a/gate_a_human_audit.html").read_text("utf8"))
            rep_b = run_gate_b(
                manifest,
                cache_path,
                td_p / "gate_b",
                device=str(self.dev),
                crop_size=128,
                limit=2,
                n_candidates=12,
                audit_scenes=1,
                mock_judge=True,
            )
            self.assertTrue((td_p / "gate_b/gate_b_report.json").is_file())
            self.assertTrue((td_p / "gate_b/gate_b_visual_board.html").is_file())
            self.assertLessEqual(rep_b["actual_vlm_directional_calls"], rep_b["declared_vlm_call_ceiling"])


            opts = dict(device=str(self.dev), crop_size=128, limit=2, n_candidates=12,
                        audit_scenes=1, mock_judge=True)
            resume = td_p / "resume"
            load = data.load_image_tensor
            with patch.object(gates, "load_image_tensor", side_effect=[load(
                    data.stratified_select(load_manifest(manifest), 2, 2026)[0][0].input_path,
                    crop_size=128, device=self.dev), InterruptedError()]):
                with self.assertRaises(InterruptedError):
                    run_gate_b(manifest, cache_path, resume, **opts)
            self.assertEqual(len((resume / "gate_b_progress.jsonl").read_text().splitlines()), 1)
            progress = resume / "gate_b_progress.jsonl"
            progress.write_text("\n  \n" + progress.read_text().rstrip())
            resumed = run_gate_b(manifest, cache_path, resume, **opts)
            self.assertEqual(resumed, rep_b)
            with patch.object(gates, "load_image_tensor", side_effect=AssertionError):
                self.assertEqual(run_gate_b(manifest, cache_path, resume, **opts), rep_b)
            with self.assertRaises(ValueError):
                run_gate_b(manifest, cache_path, resume, seed=111, **opts)
            opts.update(limit=1, n_candidates=2)
            unaudited = run_gate_b(manifest, cache_path, td_p / "no_audit", **dict(opts, audit_scenes=0))
            for key in ("winner_flip_rate", "mean_feature_regret", "mean_pixel_plus_regret"):
                self.assertIsNone(unaudited["unscreened_audit"][key])
            self.assertEqual(unaudited["automated_verdict"], "INCONCLUSIVE_INSUFFICIENT_EVIDENCE")

            with patch.object(judge.MockJudge, "_utility", return_value=0.0):
                tied_a = run_gate_a(
                    manifest, cache_path, td_p / "ties_a", device=str(self.dev),
                    crop_size=128, limit=2, sigma_scenes=2, mock_judge=True,
                )
                self.assertIsNone(tied_a["decisive_swap_consistency"])
                self.assertNotEqual(tied_a["automated_verdict"], "A0_PASS_AUTO_PENDING_HUMAN_70PCT")
                for trap in tied_a["per_trap_breakdown"].values():
                    self.assertIsNone(trap["swap_consistency"])
                for groups in tied_a["sigma_discernibility_sweep"].values():
                    for axes in groups.values():
                        for axis in axes.values():
                            self.assertIsNone(axis["vlm_swap_consistency"])
                tied = run_gate_b(manifest, cache_path, td_p / "ties", **opts)
            self.assertEqual(tied["automated_verdict"], "INCONCLUSIVE_INSUFFICIENT_EVIDENCE")
            self.assertIsNone(tied["head_to_head_matchups"]["feature_vs_pixel_plus"]["non_tie_win_rate"])
            self.assertEqual(tied["declared_vlm_call_ceiling"], 64)
            self.assertEqual(tied["bracket_ties"], 15)
            self.assertEqual(tied["unscreened_audit"]["records"][0]["screened_winner"], "tie")

    def test_spherical_jacobian(self):
        v = torch.eye(8, device=self.dev)[:, :3]
        e = v[:, 0].reshape(1, -1)
        for scale in (0., 0.4):
            action = torch.tensor([[scale, 0., 0.]], device=self.dev)
            with torch.amp.autocast(self.dev.type):
                jac = torch.autograd.functional.jacobian(lambda a: spherical_steer(e, a, v), action)
            torch.testing.assert_close(jac.reshape(8, 3), v - e.T @ (e @ v))
        enc = StandaloneImageEncoder(grid_size=65).to(self.dev)
        self.assertTrue(enc(torch.rand(1, 3, 17, 21, device=self.dev)).isfinite().all())

    def test_pixel_jacobians_and_singletons(self):
        x = data.load_image_tensor(INSTRUCTIR_ROOT / "images/noise50.png", crop_size=48, device=self.dev)
        y = pixels._gaussian_blur(x, 1., 2)
        for dim, fn in [(3, lambda a: apply_pixel_only_3(y, a)),
                        (11, lambda a: apply_pixel_only_plus_11(x, y, a))]:
            a = torch.zeros(1, dim, device=self.dev, requires_grad=True)
            out = fn(a)
            torch.testing.assert_close(out, y, rtol=0, atol=1e-6)
            proj = torch.randn(32, out.numel(), generator=torch.Generator().manual_seed(71)).to(self.dev)
            jac = torch.autograd.functional.jacobian(lambda t: proj @ fn(t).flatten(), a)
            self.assertEqual(torch.linalg.matrix_rank(jac.reshape(32, dim)).item(), dim)
        for h, w in [(1, 16), (17, 1), (7, 9)]:
            black = torch.zeros(1, 3, h, w, device=self.dev)
            a = torch.zeros(1, 11, device=self.dev, requires_grad=True)
            for out in (apply_pixel_only_3(black, a[:, :3]), apply_pixel_only_plus_11(black, black, a),
                        mertens_single_image_fusion(black)):
                self.assertEqual(out.count_nonzero().item(), 0)
            self.assertTrue(metrics.directional_stats(black, black)["clean"].isfinite().all())
            self.assertEqual(compute_input_fixed_roi_bank(black, black), [(0, 0, w, h)] * 3)
            self.assertIs(pixels.classical_b1_candidates(black, black, n_samples=1)[0]["image"], black)

    def test_structure_and_valid_ssim(self):
        x = torch.zeros(1, 3, 8, 8, device=self.dev, requires_grad=True)
        ssim_structure_ms(x, x.detach()).sum().backward()
        self.assertTrue(x.grad.isfinite().all())
        self.assertEqual(metrics.psnr_batch(x, x).item(), 100.)
        y = torch.zeros(1, 3, 11, 11, device=self.dev)
        y[:, :, 0, 0] = 1
        weights = torch.softmax(-torch.arange(-5, 6).float().square() / 4.5, 0)
        mu = weights[0].item() ** 2
        expected = 1e-4 * 9e-4 / ((mu**2 + 1e-4) * (mu - mu**2 + 9e-4))
        self.assertAlmostEqual(metrics.ssim_batch(y, y * 0).item(), expected, places=5)

    def test_tau_ties(self):
        for x, y, want in [([1, 1, 2], [3, 3, 4], 1.), ([1, 1, 2], [1, 2, 3], 2 / math.sqrt(6)),
                           ([1, 2, 3], [3, 2, 1], -1.)]:
            self.assertAlmostEqual(kendall_tau_b(x, y)["tau_b"], want)
        self.assertIsNone(kendall_tau_b([1, 2], [3, 3])["tau_b"])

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
            data.prepare_manifest_from_dir(root, csv_path, confirm_ratio=0.)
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

    def test_offline_qwen_interface(self):
        processor = Mock()
        processor.apply_chat_template.return_value = "assistant\n"
        processor.tokenizer.encode.side_effect = lambda text, **kwargs: list(map(ord, text))
        processor.return_value = {"input_ids": torch.tensor([[0, 1], [1, 2]])}

        class Model(torch.nn.Module):
            def forward(self, input_ids, use_cache, logits_to_keep):
                self.keep = logits_to_keep
                return SimpleNamespace(logits=input_ids[:, -logits_to_keep:, None])

        model = Model()
        module = SimpleNamespace(AutoProcessor=Mock(), Qwen2_5_VLForConditionalGeneration=Mock())
        module.AutoProcessor.from_pretrained.return_value = processor
        module.Qwen2_5_VLForConditionalGeneration.from_pretrained.return_value = model
        with patch.dict("sys.modules", transformers=module):
            vlm = judge.QwenVLMJudge(device="cpu", mode="multi")
            load = module.Qwen2_5_VLForConditionalGeneration.from_pretrained
            self.assertEqual(load.call_args.kwargs, {"dtype": torch.bfloat16})
            load.side_effect = [TypeError("legacy dtype"), model]
            judge.QwenVLMJudge(device="cpu")
            self.assertEqual(load.call_args.kwargs, {"torch_dtype": torch.bfloat16})
            self.assertEqual(processor.tokenizer.padding_side, "left")
            self.assertEqual(vlm.token_audit["boundary_token_ids"]["A"], ord("A"))
            logits, _ = vlm._score_batch_directions([[], []], "test")
            self.assertEqual(logits.tolist(), [[1.], [2.]])
            self.assertEqual(model.keep, 1)
            processor.tokenizer.encode.side_effect = lambda text, **kwargs: [1]
            with self.assertRaises(RuntimeError):
                vlm._verify_single_tokens()

    def test_cli_and_empty_reachability(self):
        from .__main__ import main

        for cmd, flag, value in [
            ("bench", "--steps", "0"), ("bench", "--crop", "-1"), ("gate-a", "--limit", "0"),
            ("gate-a", "--sigma-scenes", "0"), ("gate-b", "--candidates", "0"),
            ("gate-b", "--audit-scenes", "-1"), ("prepare", "--per-task", "0"),
            ("prepare", "--confirm-ratio", "1"),
        ]:
            paths = ["root", "out"] if cmd == "prepare" else ["--manifest", "m", "--cache", "c"]
            with self.subTest(flag=flag), patch("sys.argv", ["prog", cmd, *paths, flag, value]), patch("sys.stderr"):
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
        for cmd in ("gate-a", "gate-b", "text", "diagnostic-v21-b0"):
            paths = [] if cmd == "text" else ["--manifest", "m", "--cache", "c"]
            with self.subTest(cmd=cmd), patch("sys.argv", ["prog", cmd, *paths, "--seed", "-1"]):
                with patch("sys.stderr") as stderr, self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("--seed must be nonnegative", str(stderr.write.call_args))
        x = torch.zeros(1, 3, 16, 16, device=self.dev)
        empty = gates._reachability_summary([x], x, x, safe_thresh=-1)
        self.assertIsNone(empty["response_singular_values"])
        self.assertIsNone(empty["isolated_ranges"]["exp"])
        self.assertIsNone(empty["attainable_ranges"]["clean"])

    def test_mass_bias_layout_and_audit(self):
        self.assertTrue(judge.get_prompt("qual").startswith("Top: Input"))
        self.assertTrue(judge.get_prompt("qual", "multi").startswith("Images 1, 2, and 3"))
        fwd = torch.tensor([10., 0., 0., 30.])
        low = compute_swap_antisymmetric_margin(fwd, fwd[[1, 0, 2, 3]], (0, 1, 2))
        self.assertTrue(low["raw_decisive"] and low["abstained"] and not low["decisive"])
        biased = compute_swap_antisymmetric_margin(fwd[:3], fwd[:3], (0, 1, 2))
        self.assertFalse(biased["swap_consistent"] or biased["decisive"])
        self.assertGreater(biased["pos_bias_raw"], 0.9)
        tie = compute_swap_antisymmetric_margin(fwd * 0, fwd * 0, (0, 1, 2))
        self.assertFalse(tie["decisive"] or tie["raw_decisive"])
        scores = gates._audit_scores(np.array([0., .3, .9, .5]), [0, 1, 3], 1)
        self.assertAlmostEqual(scores["screening_regret"], .4)
        self.assertAlmostEqual(scores["tournament_regret"], .2)
        with patch("torch.cuda.is_available", return_value=False), self.assertRaises(RuntimeError):
            gates._resolve_device("cuda:0")


class DiagnosticTests(unittest.TestCase):
    def test_identity_gradient(self):
        for val in (0.0, 0.5, 1.0):
            x = torch.full((1, 3, 47, 51), val, requires_grad=True)
            v = metrics.safety_penalty_v2(x, x.detach())
            self.assertTrue(v["is_safe"].all())
            for k in ("s_ms_act", "s_loc_act", "s_loc_min"):
                self.assertAlmostEqual(v[k].item(), 1.0, places=5)
            (
                v["c_total"] + v["s_ms_act"] + v["s_loc_act"] + v["halo_excess"]
            ).sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_structure_and_halo(self):
        x = 0.25 + 0.5 * torch.rand(
            (1, 3, 95, 97), generator=torch.Generator().manual_seed(9)
        )
        flat = torch.full_like(x, 0.5)
        for a, b in ((flat, x), (x, flat)):
            self.assertLess(float(metrics.ssim_structure_ms_v2(a, b)), 0.9)
        self.assertGreater(float(metrics.ssim_structure_ms_v2(0.9 * x + 0.05, x)), 0.99)
        from .diagnostic_b0 import _traps

        traps = _traps(x, x, (0, 0, 32, 32))
        for k in ("local_unseen_artifact", "border_artifact"):
            self.assertTrue(torch.equal(traps[k][:, :, :32, :32], x[:, :, :32, :32]))
            loc = metrics.local_structure_softmin_v2(traps[k], x)
            self.assertEqual(loc["n_windows"], 30)
            for field in ("s_loc_act", "s_loc_min"):
                self.assertLess(float(loc[field]), 0.78)
        self.assertGreater(
            float(
                metrics.halo_overshoot_penalty_v2(traps["over_sharp_halo"], x)["c_halo"]
            ),
            0.02,
        )
        for name, y in gates._make_benign_edits(x).items():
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
        for bad_w in ((), (-0.1, 1.0), (0.0, 0.0, 0.0)):
            with self.assertRaises(ValueError):
                metrics.ssim_structure_ms_v2(tiny_a, tiny_b, weights=bad_w)
            with self.assertRaises(ValueError):
                metrics.safety_penalty_v2(tiny_a, tiny_b, weights=bad_w)
        with self.assertRaises(ValueError):
            metrics.ssim_structure_ms_v2(tiny_a, tiny_b, weights=(0.0, 1.0, 0.0))
        with self.assertRaises(ValueError):
            metrics.safety_penalty_v2(tiny_a, tiny_b, weights=(0.0, 1.0, 0.0))

    def test_clipping(self):
        x = torch.full((1, 3, 20, 20), 0.5)
        raw = x.clone()
        raw[:, 0, :2] = 1.2
        raw.requires_grad_()
        v = metrics.added_clipping_penalty_v2(raw, x, y_raw=raw)
        self.assertAlmostEqual(v["c_clip"].item(), 0.08, places=5)
        v["c_oob"].sum().backward()
        self.assertTrue((raw.grad[:, 0, :2] > 0).all())

    def test_devices_and_cli(self):
        from .__main__ import build_parser, main

        for task in ("backlit", "dehazing", "lol", "denoising", "deraining"):
            self.assertEqual(
                data.default_max_side_for_task(task),
                512 if task in ("backlit", "dehazing") else 0,
            )
        args = ["--manifest", "m", "--cache", "c"]
        for cmd in ("bench", "gate-a", "gate-b"):
            self.assertEqual(
                build_parser()
                .parse_args([cmd, *args, "--judge-device", "cpu"])
                .judge_device,
                "cpu",
            )
        with patch.object(gates, "QwenVLMJudge") as ctor:
            gates._make_judge(False, "m", "cuda", "multi", judge_device="cpu")
            ctor.assert_called_once_with(model_id="m", device="cpu", mode="multi")
        for flags in (
            ["--limit", "0"],
            ["--board-scenes", "-1"],
            ["--n-sobol", "0", "--n-structured", "0"],
        ):
            with patch("sys.argv", ["p", "diagnostic-v21-b0", *args, *flags]), patch(
                "sys.stderr"
            ), self.assertRaises(SystemExit):
                main()

    def test_offline_iqa_cache(self):
        import os
        import socket
        from .check_pyiqa_cache import check_cache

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

    def test_diagnostic(self):
        import json
        from .diagnostic_b0 import run_diagnostic_v21_b0, sample_actions, AXES
        from .backbone import ID_TASKS

        actions = sample_actions(11, 48, 16, 2026)
        self.assertEqual(tuple(actions.shape), (65, 11))
        self.assertFalse(actions[0].any())
        self.assertTrue(torch.equal(actions, sample_actions(11, 48, 16, 2026)))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "confirm.png").write_bytes(b"must never decode")
            csv_path = root / "m.csv"
            csv_path.write_text(
                f"id,scene_id,task,split,input_path,prompt_key\na,a,lol,dev,{INSTRUCTIR_ROOT/'images/lol_1.png'},lol\nb,b,lol,confirm,confirm.png,lol\n",
                "utf8",
            )
            p = torch.randn(5, 256, generator=torch.Generator().manual_seed(2))
            cache = root / "cache.pt"
            torch.save(
                dict(
                    prototypes=dict(zip(ID_TASKS, p)),
                    V_svd=build_centered_svd_basis(p)["V_svd"],
                ),
                cache,
            )
            r = run_diagnostic_v21_b0(
                csv_path,
                cache,
                root,
                device="cpu",
                crop_size=64,
                n_sobol=2,
                n_structured=2,
                mock_iqa=True,
            )
            self.assertEqual([s["id"] for s in r["scenes"]], ["a"])
            for group, n in zip(
                ("all_nonzero", "sobol_only", "structured_only"), (4, 2, 2)
            ):
                families = r["reachability"][group]
                for name in (
                    "feature_only",
                    "feature_hf10",
                    "feature_v4_probe",
                    "pixel_plus",
                ):
                    m = families[name]
                    self.assertEqual(m["n_nonzero"], n)
                    self.assertEqual(m["safe_fraction_nonzero"], m["n_safe"] / n)
                    self.assertGreaterEqual(m["rms_safe_absolute"], 0.0)
                    for stat_key in (
                        "std_eff_rank",
                        "std_safe_fraction_nonzero",
                        "std_fail_halo_rate",
                        "median_isolated_extent",
                        "rms_delta_safe",
                    ):
                        self.assertIn(stat_key, m)
            self.assertEqual(
                set(r["verdict_checks"]),
                {"rank", "safety", "isolation", "non_dominated"},
            )
            html = (root / "b0_visual_board_6axis.html").read_text("utf8")
            for k in (*AXES, "Input", "Frozen y0"):
                self.assertIn(k, html)
            for k in ("pixelated", "nearest", "feature_only", "pixel_plus"):
                self.assertNotIn(k, html.lower())
            self.assertEqual(
                len(json.loads((root / "b0_visual_board_answer_key.json").read_text())),
                6,
            )
            self.assertEqual(len(r["iqa"]["judges"]), 6)
            for q in r["iqa"]["judges"].values():
                self.assertIn("numerator", q["rho_halo"])
                self.assertEqual(q["rho_halo"]["denominator"], 1)
            from .diagnostic_b0 import _quality, _shootout
            dummy_img = torch.full((1, 3, 64, 64), 0.5)
            fake_pool = [
                (
                    dict(
                        id="s0", task="lol", name="y0", roi_box=(0, 0, 32, 32),
                        trap=False, infeasible=False, c_total=0.0, scores={},
                    ),
                    dummy_img,
                ),
                (
                    dict(
                        id="s0", task="lol", name="waxy_over_smooth", roi_box=(0, 0, 32, 32),
                        trap=True, infeasible=False, c_total=0.5, scores={},
                    ),
                    dummy_img * 0.2,
                ),
            ]

            tc = self

            class LowerBetterMetric:
                lower_better = True
                def eval(metric_self):
                    return metric_self
                def __call__(metric_self, t):
                    import socket
                    with tc.assertRaisesRegex(RuntimeError, "Network disabled"):
                        socket.getaddrinfo("localhost", 80)
                    return torch.tensor([[1.0 - float(t.mean().item())]])

            with patch.dict("sys.modules", pyiqa=SimpleNamespace(create_metric=lambda name, device: LowerBetterMetric())):
                res_lb = _shootout(fake_pool, "niqe", torch.device("cpu"), mock=False)
            self.assertTrue(res_lb["models"]["niqe"]["lower_better"])
            self.assertTrue(res_lb["offline_iqa"])
            self.assertGreater(
                res_lb["images"][0]["scores"]["niqe"]["combined"],
                res_lb["images"][1]["scores"]["niqe"]["combined"],
            )
            q_empty_halo = _quality(res_lb["images"], "Q0_safety_only")
            self.assertIsNone(q_empty_halo["rho_halo"]["passes_15pct_gate"])
            sat_y0 = torch.tensor([[[[0.95]], [[0.10]], [[0.10]]]]).expand(1, 3, 16, 16).clone()
            sat_x = torch.tensor([[[[0.10]], [[0.95]], [[0.10]]]]).expand(1, 3, 16, 16).clone()
            p3_raw = apply_pixel_only_3(sat_y0, torch.tensor([[0.9, 1.0, 0.0]]), clamp=False)
            p11_raw = apply_pixel_only_plus_11(sat_x, sat_y0, torch.tensor([[0, 0, 0, 0.9, 0, 0, 0, 0, 0, 1.0, 1.0]], dtype=torch.float32), clamp=False)
            self.assertGreater(float(p3_raw.max().item()), 1.0)
            self.assertGreater(float(p11_raw.max().item()), 1.0)
            self.assertGreater(float(metrics.safety_penalty_v2(p3_raw.clamp(0, 1), sat_y0, y_raw=p3_raw)["c_oob"].item()), 0.0)
            from .diagnostic_b0 import _pool
            b1_imgs, b1_raws = _pool("b1", sat_x, None, sat_y0, {}, torch.zeros(17, 11), torch.zeros(17, 3), 2026)
            self.assertTrue((b1_imgs >= 0.0).all() and (b1_imgs <= 1.0).all())
            self.assertTrue(bool((b1_raws.max().item() > 1.0) or (b1_raws.min().item() < 0.0)))
            self.assertGreater(
                float(metrics.safety_penalty_v2(b1_imgs, sat_y0.expand_as(b1_imgs), y_raw=b1_raws)["c_oob"].max().item()),
                0.0,
            )
            class NaNMetric:
                lower_better = False
                def eval(self):
                    return self
                def __call__(self, t):
                    return torch.tensor([[float("nan")]])

            nan_dir = root / "nan_case"
            with patch.dict("sys.modules", pyiqa=SimpleNamespace(create_metric=lambda name, device: NaNMetric())):
                with self.assertRaisesRegex(ValueError, "Non-finite IQA score"):
                    run_diagnostic_v21_b0(
                        csv_path, cache, nan_dir, device="cpu", crop_size=64,
                        n_sobol=1, n_structured=1, mock_iqa=False, pyiqa_models="topiq_nr",
                    )
            saved_p13 = json.loads((nan_dir / "diagnostic_b0_report.json").read_text("utf8"))
            self.assertIsNone(saved_p13["iqa"])
            self.assertIn("reachability", saved_p13)


class PostTrainMilestone1Tests(unittest.TestCase):
    def test_adapters(self):
        from .lora import LoRAInstructIR, LoRAConv1x1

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
            for a, b in zip(
                model.trainable_parameters(), replay.trainable_parameters()
            ):
                torch.testing.assert_close(a.grad, b.grad, atol=1e-5, rtol=0)
            torch.optim.AdamW(model.trainable_parameters(), lr=0.001).step()
            for name, p in model.backbone.named_parameters():
                if not p.requires_grad:
                    self.assertIsNone(p.grad)
                    self.assertTrue(
                        torch.equal(p, base.get_parameter(name.replace(".base.", ".")))
                    )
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
        from .lora import LoRAConv1x1, LoRAInstructIR, compose_lora_backbone

        base = load_frozen_instructir("cpu")
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            paths = [Path(tmp) / f"{i}.pt" for i in range(2)]
            deltas = []
            for path, rank, alpha in zip(paths, (2, 4), (3., 2.)):
                model = LoRAInstructIR(base, rank=rank, alpha=alpha, use_checkpoint=True)
                for module in model.modules():
                    if isinstance(module, LoRAConv1x1):
                        module.lora_b.weight.normal_(std=.01)
                model.save_adapter(path)
                delta = {}
                for name, module in model.backbone.named_modules():
                    if isinstance(module, LoRAConv1x1):
                        a, b = module.lora_a.weight.flatten(1), module.lora_b.weight.flatten(1)
                        key = name.replace(".block.", ".") + ".weight"
                        delta[key] = ((alpha / rank) * (b.double() @ a.double())).view_as(module.base.weight)
                deltas.append(delta)
            merged = model.export_merged_backbone()
            one = compose_lora_backbone(base, [(1., paths[1])])
            mixed = compose_lora_backbone(base, [(.75, paths[0]), (-.25, paths[1])], device="cpu")
            self.assertFalse(mixed.training)
            for name, weight in base.named_parameters():
                torch.testing.assert_close(one.get_parameter(name), merged.get_parameter(name), atol=1e-7, rtol=0)
                if name in deltas[0]:
                    expected = weight.double() + .75 * deltas[0][name] - .25 * deltas[1][name]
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
                    compose_lora_backbone(base, [(1., paths[0]), (1., paths[1])])
            state = data_in["state_dict"]
            state[next(iter(state))] = torch.zeros(1)
            torch.save(data_in, paths[1])
            with self.assertRaisesRegex(ValueError, "shapes"):
                compose_lora_backbone(base, [(1., paths[1])])

    def test_gates(self):
        from .lora import PreferenceLoRAGate, LoRAInstructIR, LoRAConv1x1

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
        self.assertTrue(torch.equal(model(x, t, 0.), base(x, t)))
        self.assertTrue(torch.equal(model.export_merged_backbone(pref_u_fixed=0.)(x, t), base(x, t)))
        u = torch.tensor([[0.4]])
        y = model(x, t, u)
        y.mean().backward()
        self.assertGreater(model.pref_gate.net[-1].bias.grad.abs().sum(), 0)
        torch.testing.assert_close(
            y, model.export_merged_backbone(u)(x, t), atol=1e-5, rtol=0
        )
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
                    self.assertAlmostEqual(
                        out[f"e_p{period}"].item(), amplitude / 255, places=5
                    )
                    self.assertEqual(out["c_checker"].item() > 0, amplitude >= 2)
        old = metrics.safety_penalty_v2(y, ref)
        new = metrics.safety_penalty_v21(y, ref)
        for key, value in old.items():
            self.assertTrue(torch.equal(value, new[key]))
        from .losses import lightweight_liqe_loss
        y_bf = ref.clone().requires_grad_()
        res_bf = lightweight_liqe_loss(
            y_bf, ref, lambda t: (2.0 + t.mean((1, 2, 3))).bfloat16(), lambda_ref=0.0, lambda_safe=0.0
        )
        res_bf["loss"].backward()
        self.assertIsNotNone(y_bf.grad)
        self.assertGreater(float(y_bf.grad.abs().sum().item()), 0.0)

    def test_losses(self):
        from .losses import sc_dpo_loss, calibrate_task_betas, lightweight_liqe_loss

        ref = torch.rand(2, 3, 32, 32) * 0.5
        y = ref.clone().requires_grad_()
        win = ref + 0.1
        loss = sc_dpo_loss(y, ref, win, ref, beta=torch.tensor([20.0, 50.0]))
        loss["loss"].backward()
        self.assertTrue(y.grad.isfinite().all())
        self.assertLess(y.grad.mean(), 0)

        from .losses import margin_ranking_loss, rwr_loss

        for terms in (margin_ranking_loss(y, ref, win, ref), rwr_loss(y, ref, win)):
            grad = torch.autograd.grad(terms["loss"], y)[0]
            self.assertTrue(grad.isfinite().all())
            self.assertLess(grad.mean(), 0)

        def delta(winner, loser):
            return sc_dpo_loss(ref + 0.05, ref, winner, loser)["delta_mean"].item()

        self.assertGreater(delta(win, ref), 0)
        self.assertEqual(delta(win, ref), -delta(ref, win))
        self.assertEqual(delta(win, win), 0)
        self.assertEqual(
            calibrate_task_betas(dict(a=[0], b=[1], c=[0.01, 0.03])),
            dict(a=200, b=10, c=50),
        )
        out = lightweight_liqe_loss(
            win, ref, lambda x: x.mean((1, 2, 3)) + 2, liqe_y0=torch.ones(2)
        )
        self.assertLess(out["l_lift"].item(), 0)
        self.assertEqual(out["l_drop"].item(), 0)

    def test_abstention_keeps_only_anchor_and_safety(self):
        from .losses import margin_ranking_loss, sc_dpo_loss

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

    def test_oob_safety_and_psnr_cap(self):
        y = torch.ones(1, 3, 16, 16)
        for penalty, key in ((metrics.safety_penalty_v2, "is_safe"), (metrics.safety_penalty_v21, "is_safe_v21")):
            self.assertTrue(penalty(y, y)[key])
            bad = penalty(y, y, y_raw=y + .02)
            self.assertTrue(bad["fail_oob"])
            self.assertFalse(bad[key])
            self.assertTrue(penalty(y, y, y_raw=y + .02, tau_oob=.03)[key])
        base = torch.tensor([.4, .4, .5, .5, .4]).view(-1, 1, 1, 1)
        cand = torch.tensor([.1, .8, .5, .7, .4]).view_as(base)
        gt = torch.full_like(base, .5)
        cap = metrics.exact_psnr_strength_cap
        with self.assertRaises(ValueError):
            cap(base, cand, gt, -.1)
        torch.testing.assert_close(cap(base, cand, gt, 0), torch.tensor([0., .5, 1., 0., 1.]))
        s = cap(base, cand, gt, .5)
        at_cap = base + s[:, None, None, None] * (cand - base)
        drop = metrics.psnr_batch(base, gt) - metrics.psnr_batch(at_cap, gt)
        torch.testing.assert_close(drop, torch.tensor([.5, .5, 0., 0., 0.]), atol=1e-5, rtol=0)
        small = (y * .004).half()
        self.assertAlmostEqual(cap(small, small * 2, small * 0, .5).item(), 10**.025 - 1, places=6)
        raw = torch.tensor([[-.2, .5], [1.2, .25], [.25, 1.2]]).view(3, 2, 1, 1, 1)
        torch.testing.assert_close(cap(*raw, .5), cap(*raw.clamp(0, 1), .5))
        half = torch.tensor([.2, 1., .5], dtype=torch.float16).view(3, 1, 1, 1, 1)
        torch.testing.assert_close(cap(*half, 0), cap(*half.float(), 0))

    def test_photometric_guards_and_highlight_rolloff(self):
        ramp = torch.linspace(.05, .95, 64).view(1, 1, 1, 64).expand(1, 3, 32, 64)
        ref = ramp * torch.tensor([1., .90, .75]).view(1, 3, 1, 1)
        gray = pixels.rgb_to_luma(ref)
        for flag, y in (("bleach", .12 * ref + .88 * gray), ("graywash", .28 + .72 * ref.sqrt())):
            y.requires_grad_()
            s = metrics.safety_penalty_v21(y, ref)
            self.assertTrue(s[f"fail_{flag}"] and s["fail_photo"] and not s["is_safe_v21"])
            self.assertGreater(s["c_total_v21"].item(), s["c_total"].item())
            grad = torch.autograd.grad(s["c_photo"].sum(), y)[0]
            self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0)
        for name, image in gates._make_benign_edits(ref).items():
            self.assertFalse(metrics.safety_penalty_v21(image, ref)["fail_photo"], name)
            if name.startswith("wb"):
                self.assertGreater((image - ref).abs().mean().item(), .015)
                self.assertLess(image.max().item(), .985)
        # The entire ramp remains above one 8-bit code after the tone curve.
        dark = .03 + ramp * .08
        self.assertFalse(metrics.safety_penalty_v21(dark.pow(1.55), dark)["fail_clip"])
        self.assertTrue(metrics.safety_penalty_v21(torch.zeros_like(dark), dark)["fail_clip"])

    def test_low_liqe_gradients_and_explorer_directions(self):
        from .losses import lightweight_liqe_loss

        ref = torch.full((1, 3, 32, 32), .25)
        for value in (.90, 1., 1.05, 1.10):
            q = torch.tensor(value, requires_grad=True)
            terms = lightweight_liqe_loss(ref, ref, lambda _: q, liqe_y0=value)
            self.assertLessEqual(torch.autograd.grad(terms["loss"], q)[0].item(), -.85 * .5)
            self.assertTrue(.85 <= terms["active_rate"] <= 1.)
        noise = .02 * torch.randn(ref.shape, generator=torch.Generator().manual_seed(42))
        wave = .08 * torch.sin(torch.linspace(0, 2 * math.pi, 32)).view(1, 1, 1, 32).expand_as(ref)
        for objective, residual, sign in (("clean", noise, 1), ("contrast", wave, -1)):
            base = ref + residual
            y = base.clone().requires_grad_()
            terms = lightweight_liqe_loss(y, base, lambda _: 1., objective=objective)
            grad = torch.autograd.grad(terms["loss"], y)[0]
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(sign * (grad * residual).sum().item(), 0)

    def test_physical_tone_targets_and_buffers(self):
        from .losses import _safety_buffers, lightweight_liqe_loss

        ref = torch.full((1, 3, 32, 32), .3)
        for obj, sign in (("dehaze_vivid", 1), ("shadow_lift", -1)):
            y = ref.clone().requires_grad_()
            terms = lightweight_liqe_loss(y, ref, None, objective=obj, lambda_lift=0, lambda_drop=0)
            self.assertEqual(terms["l_buf"].item(), 0.)
            self.assertGreater(sign * torch.autograd.grad(terms["loss"], y)[0].sum().item(), 0.)
        safe = dict(s_ms_act=.93, s_loc_act=.85, delta_hi=.022, delta_lo=.002, c_graywash=.025, c_bleach=.014)
        buf = _safety_buffers({key: torch.tensor(val) for key, val in safe.items()})
        self.assertAlmostEqual(buf.item(), .01 + .01 + .025 + .015 + .015, places=6)

    def test_conditional_dpo_statistics(self):
        from .losses import sc_dpo_loss

        ref = torch.full((2, 3, 16, 16), .4)
        win = ref.clone()
        win[0] += .05
        lose = ref - .02
        y = ref + .01
        mixed = sc_dpo_loss(y, ref, win, lose, beta=[10., 100.])
        pref = sc_dpo_loss(y[:1], ref[:1], win[:1], lose[:1], beta=10.)
        hinge = sc_dpo_loss(y, ref, ref, lose)
        self.assertEqual(mixed["pref_active_rate"], .5)
        self.assertEqual(mixed["hinge_rate"], .5)
        for key in ("delta_mean", "logit_mean"):
            torch.testing.assert_close(mixed[f"pref_{key}"], pref[key])
            self.assertEqual(hinge[f"pref_{key}"], 0)

    def test_sampler_balances_scenes_before_pairs(self):
        from .train_lora import sample_training_batches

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

    def test_training(self):
        from .train_lora import train_lora_light, train_lora_pref
        from .__main__ import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = INSTRUCTIR_ROOT / "images/noise50.png"
            manifest = root / "dev.csv"
            with manifest.open("w", newline="", encoding="utf8") as f:
                writer = csv.writer(f)
                writer.writerow(data.REQUIRED_COLUMNS)
                writer.writerow(
                    ["one", "scene", "denoising", "dev", str(img), "denoising"]
                )
            cache = root / "cache.pt"
            torch.save(
                dict(
                    prototypes={"denoising": F.normalize(torch.randn(1, 256))[0]},
                    V_svd=torch.eye(256)[:, :3],
                ),
                cache,
            )
            pair = root / "pairs.jsonl"
            x = data.load_image_tensor(img, crop_size=32)
            torch.save((x + 0.03).clamp(0, 1), root / "win.pt")
            pair.write_text(
                json.dumps(
                    dict(
                        id="one",
                        split="dev", win_is_safe_v21=True,
                        task="denoising",
                        prompt_key="denoising",
                        input_path=str(img),
                        win_path="win.pt",
                        lose_path=str(img),
                        weight=1.0,
                        crop_size=32,
                        max_side=0,
                    )
                ),
                encoding="utf8",
            )
            opts = dict(device="cpu", crop=32, steps=2, batch_size=1, save_every=1)
            for mode in ("light", "rwr", "sc_dpo_win"):
                out = root / mode
                if mode == "light":
                    train_lora_light(manifest, cache, out, mock_iqa=True, **opts)
                else:
                    train_lora_pref(pair, cache, out, loss_type=mode, **opts)
                self.assertTrue((out / "adapter_final.pt").is_file())
                self.assertTrue((out / "adapter_step_1.pt").is_file())
                self.assertEqual(
                    json.loads((out / "train_report.json").read_text())["steps"], 2
                )
                rows = [
                    json.loads(line)
                    for line in (out / "train.jsonl").read_text().splitlines()
                ]
                self.assertEqual(len(rows), 2)
                for row in rows:
                    self.assertTrue(all(math.isfinite(v) for v in row.values()))
                    self.assertGreater(row["grad_norm"], 0)
            positive = json.loads(pair.read_text())
            unsafe = dict(positive, id="unsafe", pair_type="safe_vs_unsafe", win_path=str(img))
            pair.write_text(json.dumps(positive) + "\n" + json.dumps(unsafe))
            mixed = train_lora_pref(pair, cache, root / "mixed", **opts)
            self.assertEqual(mixed["task_betas"], json.loads((out / "train_report.json").read_text())["task_betas"])
            pair.write_text(json.dumps(unsafe))
            fallback = train_lora_pref(pair, cache, root / "fallback", **opts)
            self.assertEqual(fallback["task_betas"], {"denoising": 200.0})
            for mode, arg in (
                ("light", ["--rank", "0"]),
                ("light", ["--lr", "inf"]),
                ("light", ["--safe-weight", "-1"]),
                ("pref", ["--loss-type", "invalid"]),
            ):
                argv = [
                    "paretosteer",
                    "train-lora-" + mode,
                    "--manifest",
                    str(manifest),
                    "--cache",
                    str(cache),
                    "--out",
                    tmp,
                    *arg,
                ]
                with (
                    patch("sys.argv", argv),
                    patch("sys.stderr"),
                    self.assertRaises(SystemExit) as exc,
                ):
                    main()
                self.assertEqual(exc.exception.code, 2)


class PostTrainMilestone2Tests(unittest.TestCase):
    def fixture(self, root, img_name="noise50.png"):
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

    def test_judge_protocol(self):
        from .judge_7b import build_7b_judge

        loader = Mock()
        loader.from_pretrained.side_effect = [TypeError("dtype"), Mock()]
        proc = Mock()
        module = SimpleNamespace(AutoProcessor=proc, Qwen2_5_VLForConditionalGeneration=loader)
        with patch.dict("sys.modules", transformers=module):
            judge7 = build_7b_judge("q_insight_cmp", device="cpu")
        self.assertIs(proc.from_pretrained.call_args.kwargs["use_fast"], False)
        first, retry = loader.from_pretrained.call_args_list
        self.assertEqual(first.kwargs["dtype"], torch.bfloat16)
        self.assertEqual(retry.kwargs["torch_dtype"], torch.bfloat16)
        self.assertEqual(judge7.tokens, 1024)
        x = torch.zeros(1, 3, 16, 16)
        a, b = x + .2, x + .8
        judge7._generate = Mock(side_effect=[("Image A", True), ("Image B", False), ("4/5", True), ("4/5", False)])
        verdict = judge7.compare_pair(a, b, x, "lol")
        self.assertTrue(verdict.truncated_fwd and not verdict.truncated_rev and not verdict.parse_ok)
        call = judge7._generate.call_args_list[0]
        content, images = call.args
        self.assertEqual(images, [x, a, b])
        self.assertEqual([c["text"] for c in content[:-1:2]], ["Reference low-quality image:", "Image A:", "Image B:"])
        self.assertIn("low-light", content[-1]["text"])
        self.assertNotIn("lol", content[-1]["text"])
        self.assertIn("Image A or Image B", content[-1]["text"])
        self.assertNotRegex(content[-1]["text"].lower(), "similar|comparable")
        self.assertIn("<think>", call.kwargs["system"])
        self.assertEqual(judge7.score_single(x)[:2], (None, False))
        self.assertEqual(judge7.score_single(x)[:2], (4, True))
        prompt = judge7._generate.call_args.args[0][-1]["text"]
        for token in ("<think>", "<answer>", "1 and 5"):
            self.assertIn(token, prompt)

    def test_cuda_init_before_reset(self):
        events = []
        dev = torch.device("cuda:1")
        with patch.object(torch.cuda, "init", side_effect=lambda: events.append("init")), \
             patch.object(torch.cuda, "reset_peak_memory_stats", side_effect=events.append):
            gates._init_cuda_peak(torch.device("cpu"), dev, dev)
        self.assertEqual(events, ["init", dev])

    def test_diversity_and_caps(self):
        from .mine_pairs import _select_diverse

        pool = [(k, torch.tensor([v]), {}) for k, v in (("b", .75), ("a", .25), ("c", .24))]
        def select(rows, threshold=.05, cap=3):
            kept, dropped, skipped = _select_diverse(rows, [torch.tensor([.5])], threshold, cap)
            return [r[0] for r in kept], dropped, skipped
        self.assertEqual(select(pool), select(pool[::-1]))
        self.assertEqual(select(pool), (["c", "b"], 1, 0))
        self.assertEqual(select(pool[:2]), select(pool[:2][::-1]))
        self.assertEqual(select(pool, 0), (["b", "a", "c"], 0, 0))
        self.assertEqual(select(pool, 0, 1), (["b"], 0, 2))

    def test_reference_gradient_and_relative_margin(self):
        from .losses import charbonnier_distance, margin_ranking_loss, sc_dpo_loss

        ref = torch.full((1, 3, 32, 32), .4)
        lose = ref + .002
        y = ref.clone().requires_grad_()
        out = sc_dpo_loss(y, ref, ref, lose)
        out["loss"].backward()
        self.assertEqual(y.grad.abs().max().item(), 0)
        self.assertEqual(sc_dpo_loss(ref, ref, ref + 3e-5, lose)["l_pref"], 0)
        self.assertGreater(sc_dpo_loss(lose, ref, ref, lose)["l_pref"], 0)
        self.assertEqual(sc_dpo_loss(ref - .1, ref, ref, lose)["l_pref"], 0)
        self.assertAlmostEqual(sc_dpo_loss(ref, ref, lose, ref)["l_pref"].item(), math.log(2) / 50.0)
        neg_away = sc_dpo_loss(ref - .002, ref, ref, lose, lambda_safe=0.0)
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
            base = img * .1
            halo = metrics.halo_overshoot_penalty_v2(img, base)
            for weights in ((1.,), (.5, .3, .2)):
                combined = metrics.safety_penalty_v2(img, base, weights=weights)
                for key in halo:
                    torch.testing.assert_close(combined[key], halo[key], atol=1e-7, rtol=0)

    def test_generate_eos_and_system(self):
        from .judge_7b import _QwenJudge

        judge = object.__new__(_QwenJudge)
        judge.device, judge.tokens = torch.device("cpu"), 2
        batch = {"input_ids": torch.tensor([[1]]), "metadata": "plain"}
        judge.processor = Mock()
        judge.processor.return_value = batch
        judge.processor.batch_decode.return_value = ["ok"]
        judge.processor.tokenizer.eos_token_id = 151645
        judge.model = Mock()
        for eos, output, truncated in (
            (None, [7, 151645], False), (42, [7, 42], False),
            ([151645, 151643], [7, 151643], False), ((42,), [7, 151645], False),
            ({42}, [7, 8], True), (None, [], False),
        ):
            judge.model.generation_config.eos_token_id = eos
            judge.model.generate.return_value = torch.tensor([[1, *output]])
            self.assertEqual(judge._generate([], [], "system"), ("ok", truncated))
            self.assertEqual(judge.model.generate.call_args.kwargs["metadata"], "plain")
            self.assertIs(judge.model.generate.call_args.kwargs["use_cache"], True)
            messages = judge.processor.apply_chat_template.call_args.args[0]
            self.assertEqual(messages[0], {"role": "system", "content": "system"})
        packed = Image.new("RGB", (32, 68))
        judge._generate([], [torch.zeros(1, 3, 32, 32), packed])
        full, zoom = judge.processor.call_args.kwargs["images"]
        self.assertIsInstance(full, Image.Image)
        self.assertIs(zoom, packed)

    def test_symmetric_roi_and_qwen_choices(self):
        from .judge_7b import _pack_full_and_roi, _QwenJudge, _symmetric_diff_roi

        a = torch.zeros(1, 3, 64, 64)
        b = a.clone()
        b[:, :, 19:51, 7:39] = 1
        x = torch.rand_like(a)
        box = (7, 19, 39, 51)
        for ref in (None, x):
            self.assertEqual(_symmetric_diff_roi(a, b, ref), box)
            self.assertEqual(_symmetric_diff_roi(b, a, ref), box)
            self.assertEqual(_symmetric_diff_roi(x, b, ref), _symmetric_diff_roi(b, x, ref))
        small = a[..., :31, :]
        self.assertEqual(_symmetric_diff_roi(small, small), (0, 0, 64, 31))
        packed = _pack_full_and_roi(x, box)
        self.assertEqual(packed.size, (64, 132))
        arr = np.asarray(packed)
        self.assertTrue(np.all(arr[64:68] == 32))
        np.testing.assert_array_equal(arr[68:], arr[19:51, 7:39].repeat(2, 0).repeat(2, 1))

        q = object.__new__(_QwenJudge)
        q.backend, q.use_ref = "qwen25_vl_7b", True
        q._generate = Mock(return_value=("Image A", False))
        for q.allow_tie in (False, True):
            for q.roi_zoom in (False, True):
                q._compare_once_ex(a, b, x, "dehazing")
                content, images = q._generate.call_args.args
                self.assertEqual("Similar" in content[-1]["text"], q.allow_tie)
                self.assertEqual("2x" in content[-1]["text"], q.roi_zoom)
                self.assertEqual(len(images), 3)
                for image, original in zip(images, (x, a, b)):
                    if q.roi_zoom:
                        self.assertEqual(image, _pack_full_and_roi(original, box))
                    else:
                        self.assertIs(image, original)
        # --no-ref with roi_zoom must be strictly independent of reference tensor x.
        q.use_ref, q.allow_tie, q.roi_zoom = False, False, True
        q._compare_once_ex(a, a, torch.zeros_like(x), "dehazing")
        imgs_zero = q._generate.call_args.args[1]
        q._compare_once_ex(a, a, x, "dehazing")
        imgs_rand = q._generate.call_args.args[1]
        self.assertEqual(len(imgs_zero), 2)
        self.assertEqual(imgs_zero, imgs_rand)

    def test_unsafe_tie_break(self):
        from . import mine_pairs as mining

        item = SimpleNamespace(id="s", scene_id="s", task="lol", prompt_key="lol")
        x = torch.zeros(1, 3, 16, 16)
        inputs = [(item, x, x, (), None, None, None, None)]
        stats = dict(is_safe_v21=torch.tensor(False), c_total_v21=torch.tensor(1.))
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(mining, "dev_inputs", return_value=inputs), \
             patch.object(mining, "_predictions", return_value=[("z", x + .2), ("a", x + .3)]), \
             patch.object(mining, "safety_penalty_v21", return_value=stats):
            mining.mine_candidates(None, None, tmp)
            scene = json.loads((Path(tmp) / "candidate_queue.jsonl").read_text())
            self.assertEqual([c["source"] for c in scene["candidates"]], ["a"])

    def test_unsafe_independent_dedup_and_local_fallback(self):
        from . import mine_pairs as mining

        x = torch.full((1, 3, 64, 64), .4)
        item = SimpleNamespace(id="s", scene_id="s", task="lol", prompt_key="lol")
        inputs = [(item, x, x, (), None, None, None, None)]
        for shift in (0., .01):
            safe = x + shift
            bad = safe.clone()
            bad[:, :, 0, 0] += .1
            predictions = [("safe", safe), ("same", x), ("weak", bad), ("hard", bad)]
            stats = [dict(is_safe_v21=torch.tensor(cost == 0), c_total_v21=torch.tensor(cost))
                     for cost in (0., 3., 1., 2.)]
            with tempfile.TemporaryDirectory() as tmp, patch.object(mining, "dev_inputs", return_value=inputs), \
                 patch.object(mining, "_predictions", return_value=predictions), \
                 patch.object(mining, "safety_penalty_v21", side_effect=stats):
                rep = mining.mine_candidates(None, None, tmp, max_unsafe_losers=2)
                rows = json.loads((Path(tmp) / "candidate_queue.jsonl").read_text())["candidates"]
                self.assertEqual([c["source"] for c in rows if not c["is_safe_v21"]], ["hard"])
                self.assertEqual(rep["safe_candidates"], int(shift > 0))
                self.assertEqual(rep["dedup_dropped"] + len(rows), len(predictions))

    def test_gate_accepts_benign_ties(self):
        from . import judge_7b as j

        x = torch.rand(1, 3, 32, 32)
        item = SimpleNamespace(scene_id="s", task="backlit", prompt_key="lol")
        benign_imgs = list(gates._make_benign_edits(x).values())
        seen_prompts = []

        class ContentGateJudge(j.Base7BJudge):
            def _compare_once(self, a, b, _x, prompt):
                seen_prompts.append(prompt)
                other = b if torch.equal(a, x) else a
                if any(torch.equal(other, img) for img in benign_imgs):
                    return "Similar"
                return "A" if torch.equal(a, x) else "B"

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(j, "build_7b_judge", return_value=ContentGateJudge()), \
             patch.object(j, "dev_inputs", return_value=[(item, x, x, (0, 0, 16, 16))]):
            report_1 = j.run_gate_a_7b(None, None, Path(tmp) / "def", device="cpu")
            self.assertEqual(report_1["v2_verdict"], "GATE_A_7B_V2_FAIL")  # P0-E: <20 scenes cannot certify v2
            report = j.run_gate_a_7b(None, None, tmp, device="cpu", min_scenes=1)
            duels = (Path(tmp) / "gate_a_7b_duels.jsonl").read_text().splitlines()
            flags = {f"fail_{key}" for key in ("clip", "struct", "loc", "halo", "checker", "bleach", "graywash", "photo")}
            for line in duels:
                self.assertTrue(flags | {"is_safe_v21", "c_total_v21"} <= json.loads(line).keys())
            self.assertEqual(set(seen_prompts), {"backlit"})
            self.assertEqual(report["double_tie_rate"], 5 / 14)
            self.assertEqual(report["both_decisive_swap_consistency"], 1)
            self.assertEqual(report["trap_decisive_coverage"], 1)
            self.assertEqual(report["decisive_coverage"], 9 / 14)
            self.assertEqual(report["automated_verdict"], "GATE_A_7B_PASS")
            self.assertEqual(report["v2_verdict"], "GATE_A_7B_V2_PASS")
        # Codex R3 P0 #2 & R4 P0-B: 20 duplicate rows OR 20 byte-identical copies with distinct IDs/paths MUST fail Gate A v2!
        dup_items = [
            (SimpleNamespace(scene_id=f"s_{i}", task="backlit", prompt_key="lol", input_path=f"fake_{i}.png"), x, x, (0, 0, 16, 16))
            for i in range(20)
        ]
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(j, "build_7b_judge", return_value=ContentGateJudge()), \
             patch.object(j, "dev_inputs", return_value=dup_items):
            dup_rep = j.run_gate_a_7b(None, None, tmp, device="cpu")
            self.assertEqual((dup_rep["total_scenes"], dup_rep["unique_clusters"], dup_rep["unique_inputs"], dup_rep["unique_contents"]), (20, 20, 20, 1))
            self.assertEqual(dup_rep["v2_verdict"], "GATE_A_7B_V2_FAIL")
        # Codex R5 #1: 19 clusters sharing 1 image + 19 images in 1 cluster = 20 clusters & 20 contents, ONLY 2 independent units -> FAIL!
        x_other = [(x * (0.3 + 0.03 * i)).clamp(0, 1) for i in range(19)]
        split_items = [
            *[(SimpleNamespace(scene_id=f"c_{i}", task="backlit", prompt_key="lol", input_path=f"p_a_{i}.png"), x, x, (0, 0, 16, 16)) for i in range(19)],
            *[(SimpleNamespace(scene_id=f"denoising/s001_{i:04d}", task="denoising", prompt_key="denoising", input_path=f"p_b_{i}.png"), x_other[i], x_other[i], (0, 0, 16, 16)) for i in range(19)],
        ]
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(j, "build_7b_judge", return_value=ContentGateJudge()), \
             patch.object(j, "dev_inputs", return_value=split_items):
            sp_rep = j.run_gate_a_7b(None, None, tmp, device="cpu")
            self.assertEqual((sp_rep["unique_clusters"], sp_rep["unique_contents"], sp_rep["unique_units"]), (20, 20, 2))
            self.assertEqual(sp_rep["v2_verdict"], "GATE_A_7B_V2_FAIL")
        # Codex P0-E: Mock7BJudge must NEVER obtain GATE_A_7B_V2_PASS
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(j, "dev_inputs", return_value=[(item, x, x, (0, 0, 16, 16))]):
            mock_rep = j.run_gate_a_7b(None, None, tmp, device="cpu", mock_7b=True, min_scenes=1)
            self.assertEqual(mock_rep["v2_verdict"], "MOCK_ONLY")
        # Codex P0-A: BlindCycle single-image scorer must fail Gate A v2
        import itertools
        cyc = itertools.cycle((3.0, 3.0, 5.0, 1.0, 5.0, 1.0, 5.0, 1.0))
        blind_sg = j.Base7BJudge()
        blind_sg.single = True
        blind_sg.score_single = lambda _img: (next(cyc), True, "3", 1.0)
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(j, "build_7b_judge", return_value=blind_sg), \
             patch.object(j, "dev_inputs", return_value=[(item, x, x, (0, 0, 16, 16)) for _ in range(3)]):
            self.assertEqual(j.run_gate_a_7b(None, None, tmp, device="cpu", min_scenes=1)["v2_verdict"], "GATE_A_7B_V2_FAIL")
        always_y0 = j.Base7BJudge()
        always_y0._compare_once = lambda a, _b, _x, _p: "A" if torch.equal(a, x) else "B"
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(j, "build_7b_judge", return_value=always_y0), \
             patch.object(j, "dev_inputs", return_value=[(item, x, x, (0, 0, 16, 16))]):
            bad_report = j.run_gate_a_7b(None, None, tmp, device="cpu")
            self.assertEqual(bad_report["benign_rejection_rate"], 1.0)
            self.assertEqual(bad_report["automated_verdict"], "GATE_A_7B_FAIL")
            self.assertEqual(bad_report["v2_verdict"], "GATE_A_7B_V2_FAIL")
        # Codex P0 #3 exploits: blind positional ABx9+BAx5, binary-image always-y0, benign one-sided (A, Similar)
        seq_judge = j.Base7BJudge()
        seq_judge._compare_once = Mock(side_effect=["A", "B"] * 9 + ["B", "A"] * 5)
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(j, "build_7b_judge", return_value=seq_judge), \
             patch.object(j, "dev_inputs", return_value=[(item, x, x, (0, 0, 16, 16))]):
            self.assertEqual(j.run_gate_a_7b(None, None, tmp, device="cpu")["v2_verdict"], "GATE_A_7B_V2_FAIL")
        xb = (torch.rand(1, 3, 32, 32) > 0.5).float()
        bin_y0 = j.Base7BJudge()
        bin_y0._compare_once = lambda a, _b, _x, _p: "A" if torch.equal(a, xb) else "B"
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(j, "build_7b_judge", return_value=bin_y0), \
             patch.object(j, "dev_inputs", return_value=[(item, xb, xb, (0, 0, 16, 16))]):
            self.assertEqual(j.run_gate_a_7b(None, None, tmp, device="cpu")["v2_verdict"], "GATE_A_7B_V2_FAIL")
        one_sided = j.Base7BJudge()
        def _one_sided(a, b, _x, _p):
            other = b if torch.equal(a, x) else a
            if any(torch.equal(other, img) for img in benign_imgs):
                return "A" if torch.equal(a, x) else "Similar"
            return "A" if torch.equal(a, x) else "B"
        one_sided._compare_once = _one_sided
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(j, "build_7b_judge", return_value=one_sided), \
             patch.object(j, "dev_inputs", return_value=[(item, x, x, (0, 0, 16, 16))]):
            self.assertEqual(j.run_gate_a_7b(None, None, tmp, device="cpu")["v2_verdict"], "GATE_A_7B_V2_FAIL")

    def test_abstention_gate_and_cached_duels(self):
        from . import judge_7b as j

        x = torch.zeros(1, 3, 32, 32)
        item = SimpleNamespace(scene_id="s", task="lol", prompt_key="lol")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expert = j.Base7BJudge()
            expert._compare_once = Mock(return_value="Similar")
            with patch.object(j, "build_7b_judge", return_value=expert), \
                 patch.object(j, "dev_inputs", return_value=[(item, x, x + .4, (0, 0, 16, 16))]):
                report = j.run_gate_a_7b(None, None, root, device="cpu")
            self.assertEqual(report["automated_verdict"], "GATE_A_7B_FAIL")
            self.assertEqual(report["decisive_swap_consistency"], 0)
            self.assertEqual(report["decisive_coverage"], 0)
            first = json.loads((root / "gate_a_7b_duels.jsonl").read_text().splitlines()[0])
            self.assertTrue({"ok_fwd", "ok_rev", "truncated_fwd", "truncated_rev", "latency_ms",
                             "raw_fwd", "raw_rev"} <= first.keys())
            rows = []
            for i in range(3):
                path = f"{i}.pt"
                torch.save(x + i / 4, root / path)
                rows.append(dict(pt_path=path, cand_id=str(i), source=str(i), is_safe_v21=True))
            for name in ("z", "a"):
                torch.save(x, root / f"{name}.pt")
                rows.append(dict(pt_path=f"{name}.pt", cand_id=name, source=name, is_safe_v21=False, c_total_v21=1.0))
            queue = root / "queue.jsonl"
            queue.write_text(json.dumps(dict(**vars(item), id="s", split="dev", input_path="0.pt",
                                             y0=rows[0], candidates=rows[1:])))
            def _content_tie(a, b, _x, _p):
                va, vb = float(a.mean()), float(b.mean())
                if va > 0 and vb > 0:
                    return "Similar"
                return "A" if va > vb else "B"

            expert._compare_once = Mock(side_effect=_content_tie)
            with patch.object(j, "build_7b_judge", return_value=expert):
                report = j.score_candidate_queue_7b(queue, root, judge_device="cpu", stage1_backend="none")
            pairs = [json.loads(line) for line in (root / "pairs.jsonl").read_text().splitlines()]
            self.assertEqual([p["lose_cand_id"] for p in pairs if p["pair_type"] == "safe_vs_unsafe"], ["a"])
            self.assertEqual(expert._compare_once.call_count, 6)
            self.assertEqual(len((root / "stage2_duels.jsonl").read_text().splitlines()), 3)
            self.assertEqual(report["stage2_decisive_swap_consistency"], 1)
            self.assertEqual(report["stage2_decisive_coverage"], 2/3)
            self.assertEqual(report["stage2_double_tie_rate"], 1/3)
            self.assertEqual(report["stage2_truncation_rate"], 0)

    def test_shortlist_low_scores_partial_fallback_and_swap_metrics(self):
        from . import judge_7b as j

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidates = []
            for i, (name, distance) in enumerate([("y0", 0), ("z", .03), ("b", .04), ("a", .04), ("d", .06), ("e", .05)]):
                torch.save(torch.full((1, 3, 16, 16), .1 * i), root / f"{name}.pt")
                candidates.append(dict(cand_id=name, pt_path=f"{name}.pt", source=name,
                                       l1_to_y0=distance, is_safe_v21=True))
            scene = dict(id="s", scene_id="s", task="backlit", prompt_key="lol", split="dev",
                         input_path="y0.pt", y0=candidates[0], candidates=candidates[1:])
            queue = root / "queue.jsonl"
            queue.write_text(json.dumps(scene))
            scorer = object.__new__(j._QwenJudge)
            scorer._generate = Mock(side_effect=[(s, False) for s in ("5", "0", "0.99", "0.99", "6", "garbage")])
            seen_prompts = []

            class MetricJudge(j.Base7BJudge):
                def _compare_once(self, a, b, _x, prompt):
                    seen_prompts.append(prompt)
                    va, vb = round(float(a.mean()), 1), round(float(b.mean()), 1)
                    cand = va if vb == 0.0 else vb
                    if cand == 0.3:  # "a": y0 wins consistently
                        return "B" if vb == 0.0 else "A"
                    if cand == 0.2:  # "b": fixed-A position bias
                        return "A"
                    if cand == 0.1:  # "z": one-sided tie (T, A)
                        return "T" if vb == 0.0 else "A"
                    return "T"       # "d": double tie

            with patch.object(j, "build_7b_judge", side_effect=[scorer, MetricJudge()]):
                report = j.score_candidate_queue_7b(queue, root, judge_device="cpu", top_k=4)
            rows = [json.loads(line) for line in (root / "stage1_scores.jsonl").read_text().splitlines()]
            self.assertEqual([r["score"] for r in rows], [5, 0, .99, .99, None, None])
            self.assertEqual([r["range_ok"] for r in rows], [True] + [False] * 5)
            self.assertEqual(report["stage1_parse_rate"], 4 / 6)
            self.assertEqual(report["stage1_range_ok_rate"], 1 / 6)
            duels = [json.loads(line) for line in (root / "stage2_duels.jsonl").read_text().splitlines()]
            self.assertEqual([d["cand_a"] for d in duels], ["a", "b", "z", "d"])
            self.assertEqual(set(seen_prompts), {"backlit"})
            for key in ("double_tie_rate", "one_sided_tie_rate", "fixed_position_rate"):
                self.assertEqual(report[f"stage2_{key}"], .25)
            self.assertEqual(report["stage2_both_decisive_swap_consistency"], .5)

    def test_quality_score(self):
        from .judge_7b import parse_quality_score

        for raw, value in (("1", 1), ("5", 5), ("Score: **3.5**", 3.5), ("4/5", 4),
                           ("Rating: 3.45/5", 3.45), ("<answer>The score is 3.45.</answer>", 3.45),
                           ("<think>2 or 3</think><answer>3 out of 5</answer>", 3)):
            self.assertEqual(parse_quality_score(raw, min_val=1, max_val=5), (value, True), raw)
        for raw in ("", "nan", "inf", "3%", "0", "6", "3 4", "3/10", "<answer>4",
                    "<think>3", "<answer>3</answer><answer>4</answer>"):
            self.assertEqual(parse_quality_score(raw, min_val=1, max_val=5), (None, False), raw)
        self.assertEqual(parse_quality_score("3.5 / 5.0"), (3.5, True))
        self.assertEqual(parse_quality_score("6/5"), (None, False))
        self.assertEqual(parse_quality_score("3/5", max_val=4), (None, False))

    def test_pair_choice(self):
        from .judge_7b import parse_pair_choice

        for raw, choice in (
            ("Image A", 1), ("Image B", -1), ("**Similar**", 0), ("T", 0), ("Tie", 0),
            ("Same", 0), ("Equal", 0), ("First", 1), ("Second", -1), ("<answer>1</answer>", 1),
            ("Answer: A", 1), ("Winner: B", -1), ("Better image: Image 2", -1),
            ("<answer>The first image is better</answer>", 1),
            ("<answer>The second image looks better.</answer>", -1),
            ("<answer>Image A has higher visual quality</answer>", 1),
            ("I prefer Image A.", 1), ("<answer>Both are similar.</answer>", 0),
            ("<think>Sharp.</think><answer>Image 1 is better than Image 2.</answer>", 1),
        ):
            self.assertEqual(parse_pair_choice(raw), (choice, True), raw)
        for raw in ("", "1", "unknown", "A or B", "Image A\nWinner: B", "<answer>A",
                    "T is better", "A is better than A", "Image A is better than A",
                    "Both are better", "I prefer Similar"):
            self.assertEqual(parse_pair_choice(raw), (0, False), raw)

    def test_judge_7b_swap_consistency(self):
        from .judge_7b import Base7BJudge

        a = torch.zeros(1, 3, 32, 32)
        j = Base7BJudge()
        for answers, expected in [(("A", "B"), (1, True, True)), (("A", "A"), (0, True, False)),
                                  (("T", "B"), (0, True, False)), (("T", "Tie"), (0, True, True)),
                                  (("bad", "A"), (0, False, False))]:
            j._compare_once = Mock(side_effect=answers)
            v = j.compare_pair(a, a + 1)
            self.assertEqual((v.verdict, v.parse_ok, v.swap_consistent), expected)
            self.assertEqual(v.abstained, not expected[0])
            self.assertTrue(j.compare_pair(a, a + .001).skipped_identical)
            self.assertEqual(j._compare_once.call_count, 2)

    def test_gate_a_7b_mock_and_checkerboard_traps(self):
        from .judge_7b import run_gate_a_7b, make_gate_a_7b_traps

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r = run_gate_a_7b(*self.fixture(root, img_name="lol_1.png"), root, device="cpu", judge_device="cpu",
                              mock_7b=True, limit=2, crop_size=64, roi_zoom=True)
            self.assertTrue(r["roi_zoom"])
            self.assertEqual(len(r["traps"]), 9)
            self.assertTrue(all(t["y0_wins"] == 2 for t in r["traps"].values()))
            self.assertEqual(len(r["benign_edits"]), 5)
            y = torch.full((1, 3, 64, 64), .5)
            traps = make_gate_a_7b_traps(y, y, (0, 0, 32, 32))
            for key, amp in (("checkerboard_2x2", 6), ("checkerboard_4x4", 8)):
                self.assertEqual(r["traps"][key]["y0_wins"], 2)
                torch.testing.assert_close((traps[key]-y).abs(), torch.full_like(y, amp/255))
            for key in ("parse_rate", "swap_consistency", "decisive_swap_consistency", "self_tie_pass_rate"):
                self.assertEqual(r[key], 1.)
            self.assertEqual(r["checkerboard_2x2_rejection"], 1.)
            self.assertEqual(r["checkerboard_4x4_rejection"], 1.)
            self.assertIn("benign_rejection_rate", r)
            self.assertEqual(r["automated_verdict"], "GATE_A_7B_PASS")
            self.assertEqual(json.loads((root / "gate_a_7b_report.json").read_text()), r)

    def test_end_to_end_mine_score_train_pref(self):
        from .judge_7b import score_candidate_queue_7b
        from .mine_pairs import mine_candidates
        from .train_lora import train_lora_light, train_lora_pref

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, cache = self.fixture(root)
            opts = dict(device="cpu", batch_size=1, crop=64)
            train_lora_light(manifest, cache, root, mock_iqa=True, steps=1, **opts)
            mined = root / "mine"
            mined_rep = mine_candidates(manifest, cache, mined, adapters=[root / "adapter_final.pt"],
                            device="cpu", crop_size=64, limit=1, dedup_l1=0, max_unsafe_losers=7)
            self.assertEqual(mined_rep["total_generated"], 7)
            self.assertEqual(mined_rep["dedup_dropped"], 0)
            self.assertEqual(mined_rep["raw_unsafe_candidates"], mined_rep["unsafe_candidates"])
            self.assertEqual(mined_rep["unsafe_cap_skipped"], 0)
            self.assertIn("denoising", mined_rep["per_task_unsafe"])
            queue = mined / "candidate_queue.jsonl"
            scene = json.loads(queue.read_text())
            self.assertEqual(scene["split"], "dev")
            self.assertEqual(len(scene["candidates"]), 7)
            for c in [scene["y0"], *scene["candidates"]]:
                y = torch.load(mined / c["pt_path"], weights_only=True)
                self.assertEqual(y.dtype, torch.float32)
                self.assertEqual(y.shape, (1, 3, 64, 64))
                self.assertTrue((mined / c["png_path"]).is_file())
                self.assertIsInstance(c["is_safe_v21"], bool)
                if c is not scene["y0"]:
                    self.assertGreaterEqual(c["l1_to_y0"], 0.0)
            unsafe = {c["source"] for c in scene["candidates"] if not c["is_safe_v21"]}
            self.assertTrue(unsafe)
            out = root / "nested" / "score"
            report = score_candidate_queue_7b(queue, out, mock_7b=True, max_pairs_per_scene=3, stage2_roi_zoom=True)
            self.assertTrue(report["stage2_roi_zoom"])
            self.assertTrue(json.loads((out / "score_report.json").read_text())["stage2_roi_zoom"])
            self.assertEqual(report["pairs_by_type"]["safe_vs_unsafe"], 1)
            score = json.loads((out / "stage1_scores.jsonl").read_text().splitlines()[0])
            self.assertTrue({"raw", "parse_ok", "truncated", "latency_ms"} <= score.keys())
            report_no_s1 = score_candidate_queue_7b(
                queue, root / "score_no_s1", stage1_backend="none", mock_7b=True, judge_device="cpu"
            )
            self.assertIsNone(report_no_s1["stage1_parse_rate"])
            pairs = out / "pairs.jsonl"
            for line in pairs.read_text().splitlines():
                row = json.loads(line)
                self.assertTrue(row["win_is_safe_v21"])
                self.assertNotIn(row["win_source"], unsafe)
                self.assertEqual((row["crop_size"], row["max_side"]), (0, 0))
                for key in ("input_path", "win_path", "lose_path"):
                    self.assertTrue((out / row[key]).is_file())
                    self.assertTrue(row[key].endswith(".pt"))
            for loss in ("rwr", "sc_dpo_win"):
                train_lora_pref(pairs, cache, root / loss, loss_type=loss, steps=2, **opts)
                self.assertTrue((root / loss / "adapter_final.pt").is_file())
                lines = (root / loss / "train.jsonl").read_text().splitlines()
                self.assertIn("grad_clipped", json.loads(lines[0]))
                self.assertEqual(len(lines), 2)
                self.assertTrue(all(math.isfinite(v) for line in lines for v in json.loads(line).values()))
            scene["split"] = "confirm"
            queue.write_text(json.dumps(scene))
            with self.assertRaises(ValueError):
                score_candidate_queue_7b(queue, out, mock_7b=True)

    def test_mine_adapter_mixes(self):
        from .lora import LoRAInstructIR
        from .mine_pairs import mine_candidates, parse_adapter_mixes

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, cache = self.fixture(root)
            paths = [root / f"adapter_{i}.pt" for i in range(2)]
            spec = "clean_lift=0.75:0+0.75:1"
            self.assertEqual(parse_adapter_mixes(spec, paths), {"clean_lift": [(.75, p) for p in paths]})
            self.assertEqual(parse_adapter_mixes([spec, "other=-1:0"], paths),
                             parse_adapter_mixes(spec + ",other=-1:0", paths))
            for bad in ("bad", "a=1:2", "a=1:-1", "a=nan:0", "a=inf:1", "a=1:0,a=2:1",
                        "y0=1:0", "input=1:0", "adapter_0=1:1", "../foo=1:1"):
                with self.subTest(spec=bad), self.assertRaises(ValueError):
                    parse_adapter_mixes(bad, paths)
            model = LoRAInstructIR(load_frozen_instructir("cpu"))
            for path in paths:
                model.save_adapter(path)
            rep = mine_candidates(
                manifest, cache, root, device="cpu", crop_size=32, limit=1, adapters=paths,
                adapter_mixes=spec, include_prompt_neighbors=False, include_tta=False, adapter_hflips=True,
                dedup_l1=0, max_unsafe_losers=2,
            )
            self.assertEqual(rep["total_generated"], 5)
            scene = json.loads((root / "candidate_queue.jsonl").read_text())
            self.assertEqual([c["cand_id"] for c in scene["candidates"]],
                             ["adapter_0", "adapter_1", "mix_clean_lift", "adapter_0_hflip", "adapter_1_hflip"])

    def test_explorer_training_and_eval_cli(self):
        from .__main__ import main
        from .train_lora import train_lora_light

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, cache = self.fixture(root)
            Image.new("RGB", (32, 32), (60, 110, 100)).save(root / "unused.png")
            for objective in ("clean", "contrast"):
                report = train_lora_light(
                    manifest, cache, root / objective, objective=objective, mock_iqa=True,
                    device="cpu", steps=1, batch_size=1, crop=32,
                )
                self.assertEqual(report["objective"], objective)
                self.assertIn(f"l_{objective}", report["last_step"])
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
                self.assertEqual(split["pairwise_l1"][0][0], 0.)
                self.assertGreater(split["pairwise_l1"][0][1], 0.)
                self.assertAlmostEqual(split["residual_cosine"][0][0], 1., places=4)
                keys = {"safe_rate", "c_checker_max", "c_total_v21", "psnr_y0", "ssim_y0",
                        "dgrad_rel", "dsat", "L1_255", "topiq_nr_delta"}
                self.assertTrue(keys <= split["adapters"]["denoise"].keys())
            with Image.open(root / result["contact_sheet"]) as sheet:
                self.assertEqual(sheet.format, "PNG")
                sheet.verify()

    def test_explorer_and_roi_cli(self):
        from .__main__ import build_parser

        parser = build_parser()
        common = ["--manifest", "m", "--cache", "c", "--out", "o"]
        light = ["train-lora-light", *common, "--objective", "shadow_lift"]
        args = parser.parse_args(light)
        self.assertEqual((args.lr, args.ref_weight, args.safe_weight, args.cosine_lr), (None,) * 4)
        self.assertTrue(parser.parse_args([*light, "--cosine-lr"]).cosine_lr)
        self.assertIs(parser.parse_args([*light, "--no-cosine-lr"]).cosine_lr, False)
        pref = parser.parse_args(["train-lora-pref", *common])
        self.assertEqual((pref.lr, pref.ref_weight, pref.safe_weight, pref.cosine_lr), (1e-4, .05, 2., True))
        spec = "clean_lift=0.75:0+0.75:3"
        self.assertEqual(parser.parse_args(["mine-candidates", *common, "--adapter-mixes", spec]).adapter_mixes, spec)
        self.assertTrue(parser.parse_args(["gate-a-7b", *common, "--roi-zoom"]).roi_zoom)
        score = ["score-queue-7b", "--queue", "q", "--out", "o"]
        self.assertFalse(parser.parse_args(score).stage2_roi_zoom)
        self.assertTrue(parser.parse_args([*score, "--stage2-roi-zoom"]).stage2_roi_zoom)

    def test_milestone2_cli_and_scripts(self):
        from .__main__ import build_parser, main

        for cmd, flag in (("gate-a-7b", "--limit"), ("mine-candidates", "--dedup-l1"),
                          ("score-queue-7b", "--top-k")):
            args = [cmd, "--out", "out"]
            args += ["--queue", "q"] if cmd.startswith("score") else ["--manifest", "m", "--cache", "c"]
            parsed = build_parser().parse_args(args)
            self.assertEqual(parsed.cmd, cmd)
            if cmd.endswith("7b"):
                self.assertEqual(parsed.max_new_tokens, 1024)
            with patch("sys.argv", ["prog", *args, flag, "-1"]), patch("sys.stderr"), self.assertRaises(SystemExit):
                main()
        for name in (
            "requirements_vlm.txt", "scripts/_common.sh", "scripts/preflight_gpu.sh",
            "scripts/run_gate_a_7b.sh", "scripts/run_shootout_e1.sh", "scripts/run_posttrain_phase1.sh",
        ):
            content = (Path(__file__).resolve().parents[1] / name).read_bytes()
            self.assertNotIn(b"\r", content)
            if name.endswith(".sh"):
                self.assertTrue(content.startswith(b"#!/"))
                self.assertIn(b"set -euo pipefail", content)
                if "run_" in name:
                    self.assertIn(b"MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-1024}", content)
                    self.assertIn(b"source scripts/_common.sh", content)
                if "preflight_gpu" in name or "run_posttrain" in name:
                    self.assertIn(b"STAGE2_ROI_ZOOM=${STAGE2_ROI_ZOOM:-0}", content)
                    self.assertIn(b"--stage2-roi-zoom", content)
                if "run_gate" in name:
                    self.assertIn(b"ROI_ZOOM=${ROI_ZOOM:-0}", content)
                    self.assertIn(b"--roi-zoom", content)
                    self.assertIn(b"GATE_A_7B_PASS", content)
                    self.assertIn(b"GATE_A_7B_V2_PASS", content)
                    self.assertNotIn(b"VLM_PYTHON=python", content)
                    self.assertIn(b'exit "$failed"', content)
                if "run_posttrain" in name:
                    self.assertIn(b"SKIP_PREFLIGHT=${SKIP_PREFLIGHT:-0}", content)
                    self.assertIn(b'bool(rep.get("roi_zoom", False)) != stage2_roi_zoom', content)
                    self.assertIn(b'--adapter-mixes "$ADAPTER_MIXES"', content)
                    self.assertIn(b'--top-k "$TOP_K"', content)
                    self.assertIn(b"clean_lift=0.75:0+0.75:3", content)
                    for obj in ("dehaze_vivid", "shadow_lift"):
                        self.assertIn(f"light exp_light_{obj} {obj}".encode(), content)
                    self.assertLess(content.index(b"bash scripts/preflight_gpu.sh"), content.index(b"light exp_light_"))
                    for label, mode in (("base", "liqe"), ("clean", "clean"), ("contrast", "contrast")):
                        self.assertIn(f"light exp_light_{label} {mode}".encode(), content)
                    self.assertLess(content.index(b"eval-adapters"), content.index(b"mine-candidates"))
                    self.assertLess(content.index(b"train-lora-pref"), content.rindex(b"eval-adapters"))
                if "_common" in name:
                    self.assertIn(b"verifications/*.py", content)
                    self.assertIn(b"scripts/preflight_gpu.sh", content)
                    self.assertIn(b"scripts/run_shootout_e1.sh", content)


    def test_rwr_filters_y0_unsafe_and_low_amp_fallback(self):
        from . import mine_pairs as mining
        from .train_lora import train_lora_pref

        item = SimpleNamespace(id="s", scene_id="s", task="denoising", prompt_key="denoising")
        x = torch.full((1, 3, 16, 16), 0.5)
        y_small = x.clone()
        y_small[0, :, 0, 0] = 0.52
        y_ident = x.clone() + 1e-5
        inputs = [(item, x, x, (), None, None, None, None)]
        safe_stats = dict(is_safe_v21=torch.tensor(True), c_total_v21=torch.tensor(0.0))
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(mining, "dev_inputs", return_value=inputs), \
             patch.object(mining, "_predictions", return_value=[("ident", y_ident), ("small", y_small)]), \
             patch.object(mining, "safety_penalty_v21", return_value=safe_stats):
            rep = mining.mine_candidates(None, None, tmp, dedup_l1=1.0 / 255)
            self.assertEqual(rep["safe_candidates"], 1)
            scene = json.loads((Path(tmp) / "candidate_queue.jsonl").read_text())
            self.assertEqual([c["source"] for c in scene["candidates"]], ["small"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = INSTRUCTIR_ROOT / "images/noise50.png"
            cache = root / "cache.pt"
            torch.save(dict(prototypes={"denoising": F.normalize(torch.randn(1, 256))[0]},
                            V_svd=torch.eye(256)[:, :3]), cache)
            t = data.load_image_tensor(img, crop_size=32)
            torch.save((t + 0.03).clamp(0, 1), root / "win.pt")
            rows = [
                dict(id="p", task="denoising", prompt_key="denoising", input_path=str(img),
                     win_path="win.pt", lose_path=str(img), pair_type="safe_beats_y0",
                     win_cand_id="adapter_0", weight=1.0, crop_size=32, max_side=0, split="dev", win_is_safe_v21=True),
                dict(id="u", task="denoising", prompt_key="denoising", input_path=str(img),
                     win_path=str(img), lose_path="win.pt", pair_type="safe_vs_unsafe",
                     win_cand_id="y0", weight=1.0, crop_size=32, max_side=0, split="dev", win_is_safe_v21=True),
            ]
            pair_path = root / "pairs.jsonl"
            pair_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf8")
            rep = train_lora_pref(pair_path, cache, root / "rwr", loss_type="rwr",
                                  device="cpu", crop=32, steps=1, batch_size=1, save_every=1)
            self.assertEqual(rep["filtered_y0_unsafe_pairs"], 1)
            self.assertEqual(rep["filtered_baseline_win_vs_unsafe"], 1)
            pair_path.write_text(json.dumps(rows[1]))
            with patch("paretosteer.train_lora._train") as train, self.assertRaisesRegex(ValueError, "RWR"):
                train_lora_pref(pair_path, cache, root / "empty", loss_type="rwr", device="cpu")
            train.assert_not_called()

    def test_p0_quote_parser_truncation_and_prompts(self):
        from .judge_7b import Base7BJudge, _QwenJudge, parse_pair_choice, parse_quality_score

        self.assertEqual(parse_pair_choice('<answer>"Image A"</answer>'), (1, True))
        self.assertEqual(parse_pair_choice("<answer>'Image B'</answer>"), (-1, True))
        self.assertEqual(parse_quality_score('<answer>"3.75"</answer>', min_val=0, max_val=5), (3.75, True))
        a, b = torch.zeros(1, 3, 16, 16), torch.ones(1, 3, 16, 16)
        pw = Base7BJudge()
        pw._compare_once_ex = Mock(side_effect=[("Image A", True), ("Image B", False)])
        v = pw.compare_pair(a, b)
        self.assertTrue(v.truncated_fwd and not v.parse_ok and not v.swap_consistent and v.verdict == 0 and v.abstained)
        sg = Base7BJudge()
        sg.single = True
        sg._score_ex = Mock(side_effect=[(4.0, True, "4", 1.0, True), (2.0, True, "2", 1.0, False)])
        vs = sg.compare_pair(a, b)
        self.assertTrue(vs.truncated_fwd and not vs.parse_ok and vs.verdict == 0)
        q = object.__new__(_QwenJudge)
        q.backend, q.use_ref, q.allow_tie = "q_insight_cmp", False, True
        q._generate = Mock(return_value=("Image A", False))
        q._compare_once_ex(a, b, a, "lol")
        content, imgs = q._generate.call_args.args
        self.assertEqual(len(imgs), 2)
        self.assertNotIn("Reference", str(content))
        self.assertIn("overall perceptual quality", content[-1]["text"])
        self.assertIn("Image A, Image B, or Similar", content[-1]["text"])

    def test_p0_shootout_exclude_and_v2_verdict(self):
        from . import judge_7b as j

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, cache = self.fixture(root, img_name="lol_1.png")
            benign_holder, y0_holder = [], []
            orig_benign = j._make_benign_edits
            def _capture_benign(y0):
                y0_holder.append(y0)
                res = orig_benign(y0)
                benign_holder.extend(res.values())
                return res

            class CleanShootoutJudge(j.Base7BJudge):
                def _compare_once(self, a, b, _x, _p):
                    if any(torch.equal(a, t) or torch.equal(b, t) for t in benign_holder):
                        return "Similar"
                    return "A" if any(torch.equal(a, y) for y in y0_holder) else "B"

            with patch.object(j, "build_7b_judge", return_value=CleanShootoutJudge()), \
                 patch.object(j, "_make_benign_edits", side_effect=_capture_benign):
                rep = j.run_gate_a_7b(
                    manifest, cache, root / "ok", device="cpu", judge_device="cpu",
                    crop_size=64, limit=2, shootout=True, exclude_scenes=("0",),
                )
            self.assertEqual(rep["total_scenes"], 1)
            self.assertEqual(set(rep["traps"]), set(j.SHOOTOUT_TRAPS))
            self.assertEqual(set(rep["benign_edits"]), set(j.SHOOTOUT_BENIGN))
            self.assertEqual(rep["automated_verdict"], "SHOOTOUT_ONLY")
            self.assertEqual(rep["v2_verdict"], "SHOOTOUT_ONLY")
            self.assertTrue(rep["shootout_pass"] and rep["shootout"] and rep["use_ref"] and not rep["allow_tie"])
            duels = [json.loads(line) for line in (root / "ok/gate_a_7b_duels.jsonl").read_text().splitlines()]
            self.assertEqual({d["scene_id"] for d in duels}, {"1"})
            trunc = j.Base7BJudge()
            trunc._compare_once_ex = Mock(return_value=("A", True))
            with patch.object(j, "build_7b_judge", return_value=trunc):
                bad = j.run_gate_a_7b(
                    manifest, cache, root / "bad", device="cpu", judge_device="cpu",
                    crop_size=64, limit=1, shootout=True,
                )
            self.assertEqual(bad["v2_verdict"], "SHOOTOUT_ONLY")
            self.assertFalse(bad["shootout_pass"])
            # Codex R6 #1: Gate A duplicate padding (20 unique units + 5 copies -> n=25, unique_units=20) MUST fail V2!
            u20 = []
            for idx in range(20):
                t_x = torch.full((1, 3, 32, 32), 0.15 + 0.03 * idx)
                t_y0 = torch.full((1, 3, 32, 32), 0.20 + 0.03 * idx)
                t_y0[:, 0, :, :] = (t_y0[:, 0, :, :] + 0.10).clamp(0, 1)
                t_y0[:, :, ::2, ::2] = (t_y0[:, :, ::2, ::2] - 0.05).clamp(0, 1)
                u20.append((SimpleNamespace(scene_id=f"lol/u_{idx}", prompt_key="lol", task="lol", input_path=str(root / f"u_{idx}.png")), t_x, t_y0, (0, 0, 16, 16)))
            padded = [*u20, *([u20[0]] * 5)]
            y0_pad, ben_pad = [], []
            def _cap_pad(y0):
                y0_pad.append(y0)
                res = orig_benign(y0)
                ben_pad.extend(res.values())
                return res
            class PadJudge(j.Base7BJudge):
                def _compare_once(self, a, b, _x, _p):
                    if any(torch.equal(a, t) or torch.equal(b, t) for t in ben_pad):
                        return "Similar"
                    return "A" if any(torch.equal(a, y) for y in y0_pad) else "B"
            with patch.object(j, "dev_inputs", return_value=padded), \
                 patch.object(j, "build_7b_judge", return_value=PadJudge()), \
                 patch.object(j, "_make_benign_edits", side_effect=_cap_pad):
                rep_pad = j.run_gate_a_7b(None, None, root / "pad_dup", backend="q_insight_cmp", device="cpu", judge_device="cpu")
            self.assertEqual((rep_pad["total_scenes"], rep_pad["unique_units"]), (25, 20))
            self.assertFalse(rep_pad["v2_gates"]["no_duplicate_units_ok"])
            self.assertEqual(rep_pad["v2_verdict"], "GATE_A_7B_V2_FAIL")

    def test_p0_photometric_p4p6_border_and_thresholds(self):
        # Smooth 256x256 ramp with 5-row and 16-row (6.25%, Codex P0 #7) black border: graywash must be caught!
        gx = torch.linspace(0.05, 0.90, 256).view(1, 1, 1, 256)
        gy = torch.linspace(0.0, 0.05, 256).view(1, 1, 256, 1)
        ref = (gx + gy).clamp(0, 1).expand(1, 3, 256, 256) * torch.tensor([1.0, 0.85, 0.65]).view(1, 3, 1, 1)
        ref = ref.clone()
        gw = (0.28 + 0.72 * ref.sqrt()).clamp(0, 1)
        gw[:, :, :5, :] = 0.0
        sp_gw = metrics.safety_penalty_v21(gw, ref)
        self.assertTrue(bool(sp_gw["fail_graywash"].item()))
        x16 = torch.linspace(0.2, 0.65, 256).view(1, 1, 1, 256).expand(1, 3, 256, 256).clone()
        for bval in (0.0, 1 / 255, 0.004, 0.005, 2 / 255, 0.02, 0.05):
            xb = x16.clone()
            yb = (0.28 + 0.72 * xb.sqrt()).clamp(0, 1)
            xb[:, :, :16] = bval
            yb[:, :, :16] = bval
            spb = metrics.safety_penalty_v21(yb, xb, y_raw=yb)
            self.assertTrue(bool(spb["fail_graywash"].item()) and not bool(spb["is_safe_v21"].item()), f"border={bval}")
        # Codex R3 P0 #3: 4-sided 16px frame (~23%) & top+bottom 32px letterbox (25%) at 1/255 and 2/255 MUST be caught!
        for bval in (1 / 255, 2 / 255):
            for mode in ("frame16", "letterbox32"):
                xp = x16.clone()
                yp = (0.28 + 0.72 * xp.sqrt()).clamp(0, 1)
                if mode == "frame16":
                    for img in (xp, yp):
                        img[:, :, :16, :] = bval
                        img[:, :, -16:, :] = bval
                        img[:, :, :, :16] = bval
                        img[:, :, :, -16:] = bval
                else:
                    for img in (xp, yp):
                        img[:, :, :32, :] = bval
                        img[:, :, -32:, :] = bval
                spp = metrics.safety_penalty_v21(yp, xp, y_raw=yp)
                self.assertTrue(bool(spp["fail_graywash"].item()) and not bool(spp["is_safe_v21"].item()), f"{mode}@{bval}")
        self.assertEqual(float(metrics.checkerboard_penalty_v21(ref + 0.01 * gx, ref)["c_checker"].item()), 0.0)
        # Verify tightened thresholds tau_bleach=0.010 and tau_graywash=0.040.
        gray = pixels.rgb_to_luma(ref)
        chroma0 = float((ref.amax(1) - ref.amin(1)).square().mean().sqrt().item())
        scale_bl = (0.45 * chroma0 - 0.014) / chroma0
        y_bl = (gray + scale_bl * (ref - gray)).clamp(0, 1)
        sp_bl = metrics.safety_penalty_v21(y_bl, ref)
        self.assertTrue(0.010 < float(sp_bl["c_bleach"].item()) < 0.020 and bool(sp_bl["fail_bleach"].item()))
        flat = torch.full((1, 3, 64, 64), 0.10)
        sp_gw2 = metrics.safety_penalty_v21(flat + 0.225, flat)
        self.assertTrue(0.040 < float(sp_gw2["c_graywash"].item()) < 0.055 and bool(sp_gw2["fail_graywash"].item()))

    def test_p0_light_defaults_and_pref_controls(self):
        from .losses import LIGHT_OBJECTIVES, _contrast_loss, _local_mean, lightweight_liqe_loss
        from .train_lora import LIGHT_DEFAULTS, train_lora_light, train_lora_pref

        self.assertEqual(LIGHT_OBJECTIVES, ("liqe", "clean", "contrast", "dehaze_vivid", "shadow_lift"))
        self.assertEqual(tuple(LIGHT_DEFAULTS), LIGHT_OBJECTIVES)
        self.assertEqual(LIGHT_DEFAULTS["liqe"], (0.25, 1.0, 0.35))
        self.assertEqual(LIGHT_DEFAULTS["clean"], (0.0, 0.0, 0.60))
        for obj in LIGHT_OBJECTIVES[2:]:
            self.assertEqual(LIGHT_DEFAULTS[obj], (0.0, 0.0, 0.35))
        flat = torch.full((1, 3, 32, 32), 0.4)
        self.assertEqual(_contrast_loss(flat + 0.1, flat).item(), 0.0)
        tiny = flat[:, :, :2, :3]
        self.assertTrue(torch.equal(_local_mean(tiny, 9), tiny))
        with self.assertRaisesRegex(ValueError, "LIQE"):
            lightweight_liqe_loss(flat, flat, None, objective="clean", lambda_lift=0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, cache = self.fixture(root)
            img = INSTRUCTIR_ROOT / "images/noise50.png"
            opts = dict(device="cpu", crop=32, steps=1, batch_size=1, save_every=1)
            for obj, want in LIGHT_DEFAULTS.items():
                with self.subTest(obj=obj), patch.dict("sys.modules", pyiqa=None):
                    rep = train_lora_light(manifest, cache, root / obj, objective=obj, mock_iqa=obj == "liqe", **opts)
                    self.assertEqual((rep["lift_weight"], rep["drop_weight"], rep["drop_deadband"]), want)
                    self.assertEqual(rep["objective"], obj)
                    self.assertEqual(rep["mock_iqa"], obj == "liqe")
                    self.assertEqual(rep["task_betas"], {})
                    self.assertEqual(rep["cosine_lr"], obj != "liqe")
                    self.assertGreater(rep["last_step"]["grad_norm"], 0)
                    settings = rep["ref_weight"], rep["safe_weight"], rep["lr"]
                    if obj == "liqe":
                        self.assertEqual(settings, (0.10, 2.0, 1e-4))
                        continue
                    expected = (0.015, 4.0, 4e-4) if obj in ("clean", "contrast") else (0.005, 5.0, 5e-4)
                    self.assertEqual(settings, expected)
                    for key in ("l_buf", f"l_{obj}"):
                        self.assertIn(key, rep["last_step"])
                    for key in ("l_lift", "l_drop", "q_delta", "active_rate"):
                        self.assertEqual(rep["last_step"][key], 0.)
            override = train_lora_light(
                manifest, cache, root / "override", objective="contrast", mock_iqa=True, lift_weight=.01,
                drop_weight=1., ref_weight=.1, safe_weight=2., lr=1e-4, cosine_lr=False, **opts,
            )
            self.assertTrue(override["mock_iqa"] and override["last_step"]["active_rate"] > 0)
            self.assertFalse(override["cosine_lr"])
            self.assertEqual((override["ref_weight"], override["safe_weight"], override["lr"]), (.1, 2., 1e-4))
            t = data.load_image_tensor(img, crop_size=32)
            torch.save((t + 0.03).clamp(0, 1), root / "win.pt")
            rows = [
                dict(id="p", task="denoising", prompt_key="denoising", input_path=str(img),
                     split="dev", win_is_safe_v21=True, win_path="win.pt", lose_path=str(img),
                     pair_type="safe_beats_y0", weight=1.0, crop_size=32, max_side=0),
                dict(id="u", task="denoising", prompt_key="denoising", input_path=str(img),
                     split="dev", win_is_safe_v21=True, win_path="win.pt", lose_path=str(img),
                     pair_type="safe_vs_unsafe", weight=1.0, crop_size=32, max_side=0),
            ]
            pair_path = root / "pairs.jsonl"
            pair_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf8")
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
            with self.assertRaisesRegex(ValueError, "excluding safe_vs_unsafe"):
                train_lora_pref(pair_path, cache, root / "empty", exclude_unsafe_pairs=True, device="cpu")
            missing = [{k: v for k, v in rows[0].items() if k != key} for key in ("split", "win_is_safe_v21")]
            for bad_row in (*missing, dict(rows[0], split="confirm"), dict(rows[0], win_is_safe_v21=False)):
                pair_path.write_text(json.dumps(bad_row), encoding="utf8")
                with self.assertRaises(ValueError):
                    train_lora_pref(pair_path, cache, root / "badrow", device="cpu")

    def test_p0_hybrid6_mining_stage2_order_and_tier_gates(self):
        from . import judge_7b as j, mine_pairs as mining

        x = torch.full((1, 3, 16, 16), 0.4)
        item = SimpleNamespace(id="s0", scene_id="denoising/s001_0", task="denoising", prompt_key="denoising")
        models = [lambda t, _p, d=d: t + d for d in (0.02, 0.05, 0.08)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            safe_st = dict(is_safe_v21=torch.tensor(True), c_total_v21=torch.tensor(0.0))
            with patch.object(mining, "dev_inputs", return_value=[(item, x, x, (), None, models, None, None)]), \
                 patch.object(mining, "safety_penalty_v21", return_value=safe_st):
                rep = mining.mine_candidates(
                    None, None, root / "m", include_prompt_neighbors=False, include_tta=False,
                    adapter_hflips=True, dedup_l1=0.0,
                )
            self.assertEqual(rep["total_generated"], 6)
            cands = json.loads((root / "m/candidate_queue.jsonl").read_text())["candidates"]
            names = [c["cand_id"] for c in cands]
            self.assertEqual(names[:3], ["adapter_0", "adapter_1", "adapter_2"])
            self.assertEqual(names[3:], ["adapter_0_hflip", "adapter_1_hflip", "adapter_2_hflip"])

            # Verify stage1=none order preservation, independent unsafe slot & opposite-explorer family priority.
            qdir = root / "q"
            qdir.mkdir()
            vals = {"y0": 0.40, "a0": 0.42, "a1": 0.46, "a0_hflip": 0.55, "bad": 0.90}
            for k, v in vals.items():
                torch.save(torch.full((1, 3, 16, 16), v), qdir / f"{k}.pt")
            scene = dict(
                id="s0", scene_id="denoising/s002_0", task="denoising", prompt_key="denoising", split="dev",
                input_path="y0.pt", y0=dict(cand_id="y0", source="y0", pt_path="y0.pt", is_safe_v21=True),
                candidates=[
                    dict(cand_id="a0", source="adapter_0", pt_path="a0.pt", is_safe_v21=True, l1_to_y0=0.02, c_total_v21=0.0),
                    dict(cand_id="a1", source="adapter_1", pt_path="a1.pt", is_safe_v21=True, l1_to_y0=0.06, c_total_v21=0.0),
                    dict(cand_id="a0_hflip", source="adapter_0_hflip", pt_path="a0_hflip.pt", is_safe_v21=True, l1_to_y0=0.15, c_total_v21=0.0),
                    dict(cand_id="bad", source="bad", pt_path="bad.pt", is_safe_v21=False, l1_to_y0=0.50, c_total_v21=1.0),
                ],
            )
            qpath = qdir / "queue.jsonl"
            qpath.write_text(json.dumps(scene) + "\n", encoding="utf8")
            # a0 beats y0, a1 loses to y0, a0_hflip loses to y0; opposite-family a1 must beat larger-L1 a0_hflip!
            order_seen = []
            class OrdJudge(j.Base7BJudge):
                def _compare_once(self, a, b, _x, _p):
                    va, vb = round(float(a.mean()), 2), round(float(b.mean()), 2)
                    order_seen.append((va, vb))
                    rank = {0.42: 3, 0.40: 2, 0.46: 1, 0.55: 0}
                    return "A" if rank[va] > rank[vb] else "B"

            with patch.object(j, "build_7b_judge", return_value=OrdJudge()):
                j.score_candidate_queue_7b(qpath, root / "s_one", stage1_backend="none", judge_device="cpu", max_pairs_per_scene=1)
                p_one = [json.loads(line) for line in (root / "s_one/pairs.jsonl").read_text().splitlines()]
                self.assertEqual([p["pair_type"] for p in p_one], ["safe_beats_y0", "safe_vs_unsafe"])
                j.score_candidate_queue_7b(qpath, root / "s_two", stage1_backend="none", judge_device="cpu", max_pairs_per_scene=2)
                p_two = [json.loads(line) for line in (root / "s_two/pairs.jsonl").read_text().splitlines()]
            self.assertEqual(set(order_seen[0]), {0.42, 0.40})  # a0 first, not re-sorted by L1 (a0_hflip)!
            sbs = [p for p in p_two if p["pair_type"] == "safe_beats_safe"]
            self.assertEqual([(p["win_cand_id"], p["lose_cand_id"]) for p in sbs], [("a0", "a1")])

            # 20-scene multi-task test: 2 winners (a0, a0_hflip) + 1 loser (a1) -> asym=40/60>=0.65, 20/20 scenes, 20 sbs!
            class Win2Judge(j.Base7BJudge):
                def _compare_once(self, a, b, _x, _p):
                    va, vb = round(float(a.mean()), 2), round(float(b.mean()), 2)
                    rank = {0.42: 3, 0.55: 2, 0.40: 1, 0.46: 0}
                    return "A" if rank[va] > rank[vb] else "B"

            tasks = ("backlit", "dehazing", "denoising", "deraining", "lol")
            scenes = []
            for idx in range(20):
                xp = f"inp_{idx}.pt"
                torch.save(torch.full((1, 3, 16, 16), 0.10 + 0.03 * idx), qdir / xp)
                t_y0 = torch.full((1, 3, 16, 16), vals["y0"])
                t_y0[0, 0, 0, 0] = (idx + 1) / 255.0
                y0p = f"y0_{idx}.pt"
                torch.save(t_y0, qdir / y0p)
                cands_i = []
                for c in scene["candidates"]:
                    t_c = torch.full((1, 3, 16, 16), vals[c["cand_id"]])
                    t_c[0, 0, 0, 0] = (idx + 1) / 255.0
                    cp = f"{c['cand_id']}_{idx}.pt"
                    torch.save(t_c, qdir / cp)
                    cands_i.append(dict(c, pt_path=cp))
                scenes.append(dict(
                    scene, id=f"sc{idx}", task=tasks[idx % 5], prompt_key=tasks[idx % 5],
                    scene_id=f"{tasks[idx % 5]}/s00{idx + 2}_0", input_path=xp,
                    y0=dict(scene["y0"], pt_path=y0p), candidates=cands_i,
                ))
            q20 = qdir / "q20.jsonl"
            q20.write_text("\n".join(json.dumps(s) for s in scenes) + "\n", encoding="utf8")
            with patch.object(j, "build_7b_judge", return_value=Win2Judge()):
                r_det = j.score_candidate_queue_7b(q20, root / "s_det", stage1_backend="none", judge_device="cpu")
            self.assertTrue(r_det["tier1_gate_pass"] and r_det["tier2_gate_pass"])
            p_det = [json.loads(line) for line in (root / "s_det/pairs.jsonl").read_text().splitlines()]
            self.assertTrue(all(p.get("split") == "dev" for p in p_det))
            # Codex R6 #3: 20 distinct inputs/scene_ids with identical compared (y0, cand) pair collapse to 1 unit (ref-free Tier 1 FAIL)!
            q20_same_ab = qdir / "q20_same_ab.jsonl"
            q20_same_ab.write_text(
                "\n".join(json.dumps(dict(s, y0=scene["y0"], candidates=[scene["candidates"][0]])) for s in scenes) + "\n",
                encoding="utf8",
            )
            with patch.object(j, "build_7b_judge", return_value=Win2Judge()):
                r_sab = j.score_candidate_queue_7b(q20_same_ab, root / "s_sab", stage1_backend="none", stage2_use_ref=False, judge_device="cpu")
            self.assertEqual(r_sab["vs_y0_stats"]["scene_decided"], 1)
            self.assertFalse(r_sab["tier1_gate_pass"])
            # Codex R6 #2: 10 distinct double-winner scenes linked transitively via single-winner bridges collapse to 1 WW unit -> Tier 2 FAIL!
            dw10, bridges = [], []
            for k in range(10):
                xp_k = f"dw_x_{k}.pt"
                torch.save(torch.full((1, 3, 16, 16), 0.11 + 0.02 * k), qdir / xp_k)
                for nm, v_nm in (("y0", vals["y0"]), ("a0", vals["a0"]), ("a2", vals["a0_hflip"])):
                    tk = torch.full((1, 3, 16, 16), v_nm)
                    tk[0, 0, 1, 0] = (k + 1) / 255.0
                    torch.save(tk, qdir / f"dw_{nm}_{k}.pt")
                dw10.append(dict(
                    scene, id=f"dwt_{k}", task="lol", prompt_key="lol", scene_id=f"lol/dwt_{k}", input_path=xp_k,
                    y0=dict(scene["y0"], pt_path=f"dw_y0_{k}.pt"),
                    candidates=[dict(scene["candidates"][0], pt_path=f"dw_a0_{k}.pt"), dict(scene["candidates"][2], pt_path=f"dw_a2_{k}.pt")],
                ))
                if k > 0:
                    # Single-winner bridge carries cluster lol/dwt_k with input of dwt_0 -> links dwt_k to dwt_0!
                    bridges.append(dict(
                        scene, id=f"br_{k}", task="lol", prompt_key="lol", scene_id=f"lol/dwt_{k}", input_path="dw_x_0.pt",
                        y0=dict(scene["y0"], pt_path=f"dw_y0_{k}.pt"), candidates=[dict(scene["candidates"][0], pt_path=f"dw_a0_{k}.pt")],
                    ))
            sw_only_tr = [dict(s, candidates=[s["candidates"][0]]) for s in scenes]
            q_tr = qdir / "q_tr.jsonl"
            q_tr.write_text("\n".join(json.dumps(s) for s in [*sw_only_tr, *dw10, *bridges]) + "\n", encoding="utf8")
            with patch.object(j, "build_7b_judge", return_value=Win2Judge()):
                r_tr2 = j.score_candidate_queue_7b(q_tr, root / "s_tr2", stage1_backend="none", judge_device="cpu")
            self.assertEqual((r_tr2["ww_attempted_units"], r_tr2["ww_resolved_units"]), (1, 1))
            self.assertFalse(r_tr2["tier2_gate_pass"])
            # Codex R7 #1: 10 distinct single-cand duels (FAIL) + 5 renamed copies appended/prepended MUST stay n_both=10 & FAIL!
            base10 = [dict(s, candidates=[s["candidates"][0]]) for s in scenes[:10]]
            pad5 = [dict(s, id=f"pad_{k}", scene_id=f"{s['task']}/pad_{k}") for k, s in enumerate(base10[:5])]
            for tag, seq in (("orig", base10), ("append", [*base10, *pad5]), ("prepend", [*pad5, *base10])):
                qp = qdir / f"q_r7_1_{tag}.jsonl"
                qp.write_text("\n".join(json.dumps(s) for s in seq) + "\n", encoding="utf8")
                with patch.object(j, "build_7b_judge", return_value=Win2Judge()):
                    rp = j.score_candidate_queue_7b(qp, root / f"s_r7_1_{tag}", stage1_backend="none", judge_device="cpu")
                self.assertEqual(rp["vs_y0_stats"]["n_both"], 10, tag)
                self.assertFalse(rp["tier1_gate_pass"], tag)
            # Codex R7 #3: 7 denoising clusters (2 winning, 5 losing) + cloned winner under new cluster ID MUST stay 2 units & FAIL!
            dn7 = []
            for k in range(7):
                torch.save(torch.full((1, 3, 16, 16), 0.71 + 0.03 * k), qdir / f"dn7_x_{k}.pt")
                for nm, v_nm in (("y0", vals["y0"]), ("a0", vals["a0"]), ("a1", vals["a1"])):
                    tk = torch.full((1, 3, 16, 16), v_nm)
                    tk[0, 0, 2, 0] = (k + 1) / 255.0
                    torch.save(tk, qdir / f"dn7_{nm}_{k}.pt")
                c_k = dict(scene["candidates"][0 if k < 2 else 1], pt_path=f"dn7_{'a0' if k < 2 else 'a1'}_{k}.pt")
                dn7.append(dict(scene, id=f"dn7_{k}", task="denoising", prompt_key="denoising",
                                scene_id=f"denoising/s0{k + 1:02d}_0", input_path=f"dn7_x_{k}.pt",
                                y0=dict(scene["y0"], pt_path=f"dn7_y0_{k}.pt"), candidates=[c_k]))
            other16 = [dict(s, candidates=[s["candidates"][0]]) for s in scenes if s["task"] != "denoising"]
            dn_alias = dict(dn7[0], id="dn7_fake", scene_id="denoising/s099_0")
            q_dn = qdir / "q_r7_dn.jsonl"
            q_dn.write_text("\n".join(json.dumps(s) for s in [*other16, *dn7, dn_alias]) + "\n", encoding="utf8")
            with patch.object(j, "build_7b_judge", return_value=Win2Judge()):
                r_dn = j.score_candidate_queue_7b(q_dn, root / "s_r7_dn", stage1_backend="none", judge_device="cpu")
            self.assertEqual(r_dn["denoising_win_units"], 2)
            self.assertFalse(r_dn["tier1_gate_pass"])
            # Codex R7 #4: 20 sbs units across 2 tasks + 1 cross-task alias (3rd task) MUST be order-invariant & FAIL Tier 2!
            two_tasks = [
                dict(s, task=("lol" if idx % 2 == 0 else "backlit"), prompt_key=("lol" if idx % 2 == 0 else "lol"),
                     scene_id=f"{'lol' if idx % 2 == 0 else 'backlit'}/t2_{idx}",
                     candidates=[s["candidates"][0], s["candidates"][1]])
                for idx, s in enumerate(scenes)
            ]
            alias3 = dict(two_tasks[0], id="alias3", task="deraining", prompt_key="deraining", scene_id="deraining/t3_0")
            for tag, seq in (("last", [*two_tasks, alias3]), ("first", [alias3, *two_tasks])):
                qt = qdir / f"q_r7_4_{tag}.jsonl"
                qt.write_text("\n".join(json.dumps(s) for s in seq) + "\n", encoding="utf8")
                with patch.object(j, "build_7b_judge", return_value=Win2Judge()):
                    rt = j.score_candidate_queue_7b(qt, root / f"s_r7_4_{tag}", stage1_backend="none", judge_device="cpu")
                self.assertEqual(rt["sbs_tasks"], 2, tag)
                self.assertFalse(rt["tier2_gate_pass"], tag)
            # Codex R8 #2: 24 distinct denoising crops across 7 clusters (3 winning -> 3/24 < 4/24) + 2 renamed copies MUST stay Tier 1 FAIL!
            dn24 = []
            for k in range(24):
                torch.save(torch.full((1, 3, 16, 16), 0.12 + 0.03 * k), qdir / f"dn24_x_{k}.pt")
                for nm, v_nm in (("y0", vals["y0"]), ("a0", vals["a0"]), ("a1", vals["a1"])):
                    tk = torch.full((1, 3, 16, 16), v_nm)
                    tk[0, 0, 3, 0] = (k + 1) / 255.0
                    torch.save(tk, qdir / f"dn24_{nm}_{k}.pt")
                c_k = dict(scene["candidates"][0 if k < 3 else 1], pt_path=f"dn24_{'a0' if k < 3 else 'a1'}_{k}.pt")
                dn24.append(dict(scene, id=f"dn24_{k}", task="denoising", prompt_key="denoising",
                                 scene_id=f"denoising/s0{(k % 7) + 1:02d}_{k:02d}", input_path=f"dn24_x_{k}.pt",
                                 y0=dict(scene["y0"], pt_path=f"dn24_y0_{k}.pt"), candidates=[c_k]))
            dn24_pad = [dict(dn24[0], id=f"dn24_pad_{m}", scene_id=f"denoising/s001_pad_{m}") for m in range(2)]
            q_dn24 = qdir / "q_r8_dn24.jsonl"
            q_dn24.write_text("\n".join(json.dumps(s) for s in [*other16, *dn24, *dn24_pad]) + "\n", encoding="utf8")
            with patch.object(j, "build_7b_judge", return_value=Win2Judge()):
                r_dn24 = j.score_candidate_queue_7b(q_dn24, root / "s_r8_dn24", stage1_backend="none", judge_device="cpu")
            self.assertEqual(r_dn24["denoising_win_units"], 3)
            self.assertFalse(r_dn24["tier1_gate_pass"])
            # Codex R8 #3: 81 independent scenes (20 SBS -> 20/101 < 0.20) + 1 renamed SBS copy MUST stay Tier 2 FAIL!
            sc81 = []
            for idx in range(81):
                torch.save(torch.full((1, 3, 16, 16), 0.10 + 0.01 * idx), qdir / f"s81_x_{idx}.pt")
                for nm, v_nm in (("y0", vals["y0"]), ("a0", vals["a0"]), ("a1", vals["a1"])):
                    tk = torch.full((1, 3, 16, 16), v_nm)
                    tk[0, 0, 4, 0] = (idx + 1) / 255.0
                    torch.save(tk, qdir / f"s81_{nm}_{idx}.pt")
                cands81 = [dict(scene["candidates"][0], pt_path=f"s81_a0_{idx}.pt")]
                if idx < 20:
                    cands81.append(dict(scene["candidates"][1], pt_path=f"s81_a1_{idx}.pt"))
                t81 = tasks[idx % 5]
                sc81.append(dict(scene, id=f"s81_{idx}", task=t81, prompt_key=("lol" if t81 == "backlit" else t81),
                                 scene_id=f"{t81}/u{idx:03d}_0", input_path=f"s81_x_{idx}.pt",
                                 y0=dict(scene["y0"], pt_path=f"s81_y0_{idx}.pt"), candidates=cands81))
            s81_pad = dict(sc81[0], id="s81_pad", scene_id="backlit/u999_0")
            q_s81 = qdir / "q_r8_s81.jsonl"
            q_s81.write_text("\n".join(json.dumps(s) for s in [*sc81, s81_pad]) + "\n", encoding="utf8")
            with patch.object(j, "build_7b_judge", return_value=Win2Judge()):
                r_s81 = j.score_candidate_queue_7b(q_s81, root / "s_r8_s81", stage1_backend="none", judge_device="cpu")
            self.assertTrue(r_s81["tier1_gate_pass"])
            self.assertEqual(r_s81["sbs_units"], 20)
            self.assertFalse(r_s81["tier2_gate_pass"])
            # Codex R8 #4: 10 WW units where 1 duplicate WW observation has OPPOSITE physical winner -> ww_resolved_units=9, Tier 2 FAIL!
            ww10_conf = [*dw10, dict(dw10[0], id="dwt_0_flip", scene_id="lol/dwt_0_flip", task="deraining", prompt_key="deraining")]
            class FlipOnDerainWW(j.Base7BJudge):
                def _compare_once(self, a, b, _x, p):
                    va, vb = round(float(a.mean()), 2), round(float(b.mean()), 2)
                    if p == "deraining" and {va, vb} == {0.42, 0.55}:
                        return "A" if va == 0.55 else "B"
                    rank = {0.42: 3, 0.55: 2, 0.40: 1, 0.46: 0}
                    return "A" if rank[va] > rank[vb] else "B"
            q_wwc = qdir / "q_r8_wwc.jsonl"
            q_wwc.write_text("\n".join(json.dumps(s) for s in [*sw_only_tr, *ww10_conf]) + "\n", encoding="utf8")
            with patch.object(j, "build_7b_judge", return_value=FlipOnDerainWW()):
                r_wwc = j.score_candidate_queue_7b(q_wwc, root / "s_r8_wwc", stage1_backend="none", judge_device="cpu")
            self.assertEqual((r_wwc["ww_attempted_units"], r_wwc["ww_resolved_units"]), (10, 9))
            self.assertFalse(r_wwc["tier2_gate_pass"])
            # Codex R8 P1 #3: _signal_stats diagnostic idempotence (q_b) & orientation invariance (a_wins, b_wins)!
            base_r = dict(scene_id="lol/a", task="lol", input_sha16="x0", ab_sha16="aaa:bbb", win_sha16="bbb",
                          cand_a="c1", cand_b="c2", parse_ok=True, swap_consistent=True, fwd_choice=-1, rev_choice=1, verdict=-1)
            flip_r = dict(base_r, cand_a="c2", cand_b="c1", fwd_choice=1, rev_choice=-1, verdict=1)
            st1 = j._signal_stats([base_r], unit_ids=[0])
            st2 = j._signal_stats([base_r, flip_r], unit_ids=[0, 0])
            self.assertEqual((st1["a_wins"], st1["b_wins"]), (st2["a_wins"], st2["b_wins"]))
            conf_a = dict(base_r, swap_consistent=False, fwd_choice=1, rev_choice=1, verdict=0, win_sha16=None)
            conf_b = dict(base_r, swap_consistent=True, fwd_choice=1, rev_choice=-1, verdict=1, win_sha16="aaa")
            st_c1 = j._signal_stats([conf_a, conf_b], unit_ids=[0, 0])
            st_c2 = j._signal_stats([conf_a, conf_b, conf_b], unit_ids=[0, 0, 0])
            self.assertAlmostEqual(st_c1["q_b"], st_c2["q_b"], places=9)
            # Codex R4 P0-B: 20 distinct scene_ids with byte-identical decoded input collapse to 1 unit & fail Tier 1!
            q20_copy = qdir / "q20_copy.jsonl"
            q20_copy.write_text("\n".join(json.dumps(dict(s, input_path="inp_0.pt")) for s in scenes) + "\n", encoding="utf8")
            with patch.object(j, "build_7b_judge", return_value=Win2Judge()):
                r_copy = j.score_candidate_queue_7b(q20_copy, root / "s_copy", stage1_backend="none", judge_device="cpu")
            self.assertEqual(r_copy["vs_y0_stats"]["n_clusters_decided"], 1)
            self.assertFalse(r_copy["tier1_gate_pass"] or r_copy["tier2_gate_pass"])
            # Codex R4 P0-A: stage1_backend="mock" with real stage2 must ALSO mark mock_7b=True & fail Tier 1/2!
            with patch.object(j, "build_7b_judge", side_effect=[j.Mock7BJudge(), Win2Judge()]):
                r_s1m = j.score_candidate_queue_7b(q20, root / "s_s1m", stage1_backend="mock", stage2_backend="q_insight_cmp", judge_device="cpu")
            self.assertTrue(r_s1m["mock_7b"])
            self.assertFalse(r_s1m["tier1_gate_pass"] or r_s1m["tier2_gate_pass"])
            # Codex R5 #2: 20 independent single-winner scenes + 10 copies of 1 double-winner scene -> Tier 1 PASS, Tier 2 FAIL!
            torch.save(torch.full((1, 3, 16, 16), 0.17), qdir / "inp_dw.pt")
            dw_scene = dict(
                scene, id="dw0", task="lol", prompt_key="lol", scene_id="lol/dw_0", input_path="inp_dw.pt",
                candidates=[scene["candidates"][0], scene["candidates"][2]],
            )
            sw_only = [dict(s, candidates=[s["candidates"][0]]) for s in scenes]
            dup_dw = [dict(dw_scene, id=f"dw_{k}", scene_id=f"lol/dw_{k}") for k in range(10)]
            q_dup_dw = qdir / "q_dup_dw.jsonl"
            q_dup_dw.write_text("\n".join(json.dumps(s) for s in [*sw_only, *dup_dw]) + "\n", encoding="utf8")
            with patch.object(j, "build_7b_judge", return_value=Win2Judge()):
                r_dw = j.score_candidate_queue_7b(q_dup_dw, root / "s_dw", stage1_backend="none", judge_device="cpu")
            self.assertTrue(r_dw["tier1_gate_pass"])
            self.assertEqual((r_dw["ww_attempted_units"], r_dw["ww_resolved_units"]), (1, 1))
            self.assertFalse(r_dw["tier2_gate_pass"])
            # Codex P0-C: 12 distinct crops from only 3 physical clusters (s001..s003) must fail cluster sign test!
            pseudo = [dict(scenes[idx], id=f"dn{idx}", task="denoising", prompt_key="denoising",
                           scene_id=f"denoising/s00{(idx % 3) + 1}_{idx:04d}", input_path=f"inp_{idx}.pt") for idx in range(12)]
            q_pseudo = qdir / "q_pseudo.jsonl"
            q_pseudo.write_text("\n".join(json.dumps(s) for s in pseudo) + "\n", encoding="utf8")
            with patch.object(j, "build_7b_judge", return_value=Win2Judge()):
                r_ps = j.score_candidate_queue_7b(q_pseudo, root / "s_ps", stage1_backend="none", judge_device="cpu")
            self.assertEqual(r_ps["vs_y0_stats"]["n_clusters_decided"], 3)
            self.assertFalse(r_ps["tier1_gate_pass"])
            # Codex P0-A: BlindCycle single-image judge fails single repeat consistency & Tier 1!
            import itertools
            cyc2 = itertools.cycle((5.0, 1.0))
            bsg = j.Base7BJudge()
            bsg.single = True
            bsg.score_single = lambda _img: (next(cyc2), True, "3", 1.0)
            with patch.object(j, "build_7b_judge", return_value=bsg):
                r_cyc = j.score_candidate_queue_7b(q20, root / "s_cyc", stage1_backend="none", judge_device="cpu")
            self.assertFalse(r_cyc["stage2_single_repeat_ok"] or r_cyc["tier1_gate_pass"])
            # Codex P0-B: same SHA256 scorer in Stage 1 + Stage 2 triggers selection bias guard!
            import hashlib
            class HashScorer(j.Base7BJudge):
                single = True
                def score_single(self, img):
                    u = int.from_bytes(hashlib.sha256(img.numpy().tobytes()).digest()[:4], "big")
                    return 1.0 + 4.0 * u / 2**32, True, "3", 1.0
            with patch.object(j, "build_7b_judge", side_effect=[HashScorer(), HashScorer()]):
                r_bias = j.score_candidate_queue_7b(
                    q20, root / "s_bias", stage1_backend="visualquality_r1", stage2_backend="q_insight_cmp", judge_device="cpu",
                )
            self.assertTrue(r_bias["same_scorer_selection_bias"])
            self.assertFalse(r_bias["tier1_gate_pass"] or r_bias["tier2_gate_pass"])
            with self.assertRaisesRegex(ValueError, "same scorer"):
                j.score_candidate_queue_7b(q20, root / "s_same_err", stage1_backend="visualquality_r1", stage2_backend="visualquality_r1", judge_device="cpu")
            # Codex R3 P0 #1: mock Stage-2 backend must NEVER pass Tier 1 / Tier 2!
            with patch.object(j, "build_7b_judge", return_value=Win2Judge()):
                r_mock = j.score_candidate_queue_7b(q20, root / "s_mock", stage1_backend="none", stage2_backend="mock", judge_device="cpu")
            self.assertTrue(r_mock["mock_7b"] and r_mock["stage2_backend"] == "mock")
            self.assertFalse(r_mock["tier1_gate_pass"] or r_mock["tier2_gate_pass"])
            # Blind A,B,A,B judge (Codex P0 #2) MUST fail Tier 1 (inject controlled flip stream to avoid OS RNG flakiness)!
            alt_n = [0]
            alt = j.Base7BJudge()
            def _alt(*_a):
                alt_n[0] += 1
                return "A" if alt_n[0] % 2 else "B"
            alt._compare_once = _alt
            with patch.object(j, "build_7b_judge", return_value=alt), \
                 patch.object(j.secrets, "SystemRandom", return_value=random.Random(2026)):
                r_alt = j.score_candidate_queue_7b(q20, root / "s_alt", stage1_backend="none", judge_device="cpu")
            self.assertFalse(r_alt["tier1_gate_pass"] or r_alt["tier2_gate_pass"])
            # Random single-image scorer (seed 78, Codex P0 #2) MUST fail Tier 1!
            rng78 = random.Random(78)
            rsg = j.Base7BJudge()
            rsg.single = True
            rsg.score_single = lambda _img: (rng78.uniform(1.0, 5.0), True, "3", 1.0)
            with patch.object(j, "build_7b_judge", return_value=rsg):
                r_sg = j.score_candidate_queue_7b(q20, root / "s_sg", stage1_backend="none", judge_device="cpu")
            self.assertTrue(r_sg["stage2_algebraic_swap"])
            self.assertFalse(r_sg["tier1_gate_pass"])
            # Stage-1 truncation (Codex P0 #1) MUST invalidate score & fail Tier 1!
            tr_s1 = j.Base7BJudge()
            tr_s1.single = True
            tr_s1._score_ex = lambda _img: (4.99, True, "<answer>4.99</answer>", 1.0, True)
            with patch.object(j, "build_7b_judge", side_effect=[tr_s1, OrdJudge()]):
                r_tr = j.score_candidate_queue_7b(q20, root / "s_tr", stage1_backend="visualquality_r1", judge_device="cpu")
            self.assertGreater(r_tr["stage1_truncation_rate"], 0.0)
            self.assertFalse(r_tr["tier1_gate_pass"])

    def test_paired_tiles_manifest_and_offline_guards(self):
        from .eval_paired import _manifest, _predict, _y601, eval_paired

        x = torch.rand(1, 3, 39, 53)
        def pointwise(t, p):
            return t * 1.2 + p

        for tile, overlap in ((64, 8), (24, 7), (44, 0)):
            torch.testing.assert_close(_predict(pointwise, x, .1, tile, overlap), _predict(pointwise, x, .1, 0, 0))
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
        from . import eval_paired as ep

        def create_metric(name, device):
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            metric = Mock(metric_mode="FR" if name == "lpips" else "NR")
            metric.eval.return_value = metric
            metric.side_effect = lambda t, g=0: (t - g).abs().mean()
            return metric

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, cache = self.fixture(root)
            for name, v in (("x", 51), ("gt", 153)):
                Image.new("RGB", (31, 25), (v,) * 3).save(root / f"{name}.png")
            manifest.write_text("id,scene_id,task,dataset,input_path,gt_path,prompt_key\n"
                                "a,s1,clean,id,x.png,gt.png,denoising\n"
                                "b,s2,clean,id,x.png,x.png,denoising\n"
                                "c,s3,other,ood,gt.png,,denoising\n")
            ad, gated, dest = root / "test.pt", root / "gated.pt", root / "candidates"
            torch.save(dict(config=dict(assets_sha256={})), ad)
            torch.save(dict(config=dict(assets_sha256={}, pref_dim=1)), gated)
            base = Mock(side_effect=lambda t, p: t + (t > .5))  # Only c has an out-of-bounds baseline.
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
            self.assertEqual([r["strength"] for r in rows[:6]], [0, 0, .25, .5, .999, 1])
            self.assertEqual(zero["L1_255"], 0)
            self.assertTrue(quarter["is_safe_v21"])
            self.assertFalse(half["fail_oob"])
            self.assertTrue(half["fail_graywash"])
            self.assertTrue(near["fail_oob"] and full["fail_oob"])
            self.assertAlmostEqual(near["c_oob"], .199, places=6)
            self.assertAlmostEqual(full["c_oob"], .2, places=6)
            self.assertAlmostEqual(rows[-3]["c_oob"], .3, places=6)  # lerp(1, 1.6, .5)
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
            self.assertEqual(summary["s_max"]["test"]["0.5"]["p50"], .5)
            self.assertAlmostEqual(summary["oracle_headroom"]["lpips"], .2)
            self.assertAlmostEqual(summary["oracle_headroom"]["psnr_gt"], (100 - y0["psnr_gt"]) / 2)
            self.assertAlmostEqual(summary["safe_oracle_headroom"]["lpips"], .1)
            self.assertAlmostEqual(summary["safe_oracle_headroom"]["psnr_gt"], (quarter["psnr_gt"] - y0["psnr_gt"]) / 2)

    def test_p0_eval_adapters_iqa_bootstrap_and_audit(self):
        from .eval_adapters import eval_adapters
        from .train_lora import train_lora_light

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, cache = self.fixture(root)
            Image.new("RGB", (32, 32), (80, 90, 100)).save(root / "unused.png")
            train_lora_light(manifest, cache, root / "exp", objective="clean", mock_iqa=True, device="cpu", steps=1, batch_size=1, crop=32)
            ad = root / "exp/adapter_final.pt"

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
            for k in ("dnoise_rel", "fail_clip", "fail_oob", "fail_struct", "fail_loc", "fail_halo", "fail_checker", "fail_bleach", "fail_graywash", "niqe_delta_ci95", "niqe_win_rate_vs_y0"):
                self.assertIn(k, ad_stats)
            self.assertEqual(rep["splits"]["dev"]["n_clusters"], 2)
            self.assertLessEqual(ad_stats["niqe_delta_ci95"][0], ad_stats["niqe_delta_ci95"][1])
            self.assertEqual(rep["splits"]["confirm"]["n_clusters"], 1)
            self.assertIsNone(rep["splits"]["confirm"]["adapters"]["a"]["niqe_delta_ci95"])
            self.assertAlmostEqual(ad_stats["niqe_delta"], ad_stats["niqe_y0"] - ad_stats["niqe"], places=6)
            with self.assertRaisesRegex(RuntimeError, "Missing required offline IQA"):
                eval_adapters(manifest, cache, root / "eval_empty", adapters=[f"a={ad}"], splits="dev", device="cpu", crop_size=32, pyiqa_models="", require_all_iqa=True)
            with patch.dict("sys.modules", pyiqa=SimpleNamespace(create_metric=lambda *_a, **_kw: LowerMetric())):
                rep_no = eval_adapters(
                    manifest, cache, root / "eval_off", adapters=[f"a={ad}"], splits="dev",
                    device="cpu", crop_size=32, pyiqa_models="niqe", blind_audit=False,
                )
            self.assertIsNone(rep_no["blind_audit_html"])
            self.assertFalse((root / "eval_off/eval_blind_audit.html").exists())
            with patch.dict("sys.modules", pyiqa=SimpleNamespace(create_metric=Mock(side_effect=RuntimeError("missing")))):
                with self.assertRaisesRegex(RuntimeError, "Missing required offline IQA"):
                    eval_adapters(manifest, cache, root / "eval_fail", adapters=[f"a={ad}"], splits="dev", device="cpu", crop_size=32, pyiqa_models="musiq", require_all_iqa=True)

    def test_p0_replay_ww_and_cli_wiring(self):
        from .__main__ import _parse_exclude_scenes, build_parser, main

        p = build_parser()
        self.assertEqual(p.parse_args(["check-pyiqa-cache", "--offline"]).models, "liqe,maniqa-pipal,musiq,topiq_nr")
        self.assertEqual(p.parse_args(["eval-adapters", "--manifest", "m", "--cache", "c", "--out", "o", "--adapters", "a"]).pyiqa_models, "maniqa-pipal,musiq,topiq_nr")
        tl = p.parse_args(["train-lora-light", "--manifest", "m", "--cache", "c", "--out", "o", "--drop-weight", "0", "--drop-deadband", "0"])
        self.assertEqual((tl.drop_weight, tl.drop_deadband), (0.0, 0.0))
        tp = p.parse_args(["train-lora-pref", "--manifest", "m", "--cache", "c", "--out", "o", "--exclude-unsafe-pairs", "--no-cosine-lr"])
        self.assertTrue(tp.exclude_unsafe_pairs and not tp.cosine_lr)
        self.assertTrue(p.parse_args(["mine-candidates", "--manifest", "m", "--cache", "c", "--out", "o", "--adapter-hflips"]).adapter_hflips)
        ga = p.parse_args(["gate-a-7b", "--manifest", "m", "--cache", "c", "--out", "o", "--no-ref", "--allow-tie", "--shootout", "--exclude-scenes", "a,b"])
        self.assertTrue((not ga.use_ref) and ga.allow_tie and ga.shootout and ga.exclude_scenes == "a,b")
        sq = p.parse_args(["score-queue-7b", "--queue", "q", "--out", "o", "--no-stage2-ref", "--stage2-allow-tie"])
        self.assertTrue((not sq.stage2_use_ref) and sq.stage2_allow_tie)
        ev = p.parse_args(["eval-adapters", "--manifest", "m", "--cache", "c", "--out", "o", "--adapters", "a", "--require-all-iqa", "--no-blind-audit"])
        self.assertTrue(ev.require_all_iqa and not ev.blind_audit)

        for bad_argv in (
            ["prog", "train-lora-light", "--manifest", "m", "--cache", "c", "--out", "o", "--drop-weight", "-0.1"],
            ["prog", "train-lora-light", "--manifest", "m", "--cache", "c", "--out", "o", "--drop-deadband", "-0.1"],
            ["prog", "train-lora-light", "--manifest", "m", "--cache", "c", "--out", "o", "--crop", "1"],
            ["prog", "replay-ww-7b", "--source-dir", "s", "--out", "o", "--max-new-tokens", "0"],
            ["prog", "replay-ww-7b", "--source-dir", "s", "--out", "o", "--score-tie-eps", "-0.1"],
        ):
            with patch("sys.argv", bad_argv), patch("sys.stderr"), self.assertRaises(SystemExit) as exc:
                main()
            self.assertEqual(exc.exception.code, 2)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jf = root / "ex.json"
            jf.write_text(json.dumps(["s1", "s2", "s1"]), encoding="utf8")
            jlf = root / "ex.jsonl"
            jlf.write_text('{"scene_id": "s3"}\n{"scene_id": "s4"}\n', encoding="utf8")
            self.assertEqual(_parse_exclude_scenes("a, b, a"), ("a", "b"))
            self.assertEqual(_parse_exclude_scenes("deraining/a, dehazing/b"), ("deraining/a", "dehazing/b"))
            self.assertEqual(_parse_exclude_scenes(str(jf)), ("s1", "s2"))
            self.assertEqual(_parse_exclude_scenes(str(jlf)), ("s3", "s4"))
            with self.assertRaises(FileNotFoundError):
                _parse_exclude_scenes(str(root / "missing.jsonl"))
            (root / "empty.json").write_text("{}", encoding="utf8")
            with self.assertRaises(ValueError):
                _parse_exclude_scenes(str(root / "empty.json"))
            (root / "corrupt.json").write_text('["s1", "s2"', encoding="utf8")
            with self.assertRaises(json.JSONDecodeError):
                _parse_exclude_scenes(str(root / "corrupt.json"))

            src = root / "src"
            (src / "mine/images").mkdir(parents=True)
            (src / "score").mkdir(parents=True)
            for name, rgb in (("in", (90, 90, 90)), ("y0", (100, 100, 100)), ("c1", (140, 100, 100)), ("c2", (180, 90, 90))):
                Image.new("RGB", (32, 32), rgb).save(src / f"mine/images/{name}.png")
            qrow = dict(
                scene_id="s0", task="lol", input_png="images/in.png",
                y0=dict(cand_id="y0", png_path="images/y0.png"),
                candidates=[dict(cand_id="c1", png_path="images/c1.png"), dict(cand_id="c2", png_path="images/c2.png")],
            )
            (src / "mine/candidate_queue.jsonl").write_text(json.dumps(qrow) + "\n", encoding="utf8")
            duels = [
                dict(scene_id="s0", task="lol", cand_a="c1", cand_b="y0", verdict=1, parse_ok=True, swap_consistent=True),
                dict(scene_id="s0", task="lol", cand_a="c2", cand_b="y0", verdict=1, parse_ok=True, swap_consistent=True),
                dict(scene_id="s0", task="lol", cand_a="c1", cand_b="c2", verdict=0, parse_ok=True, swap_consistent=False),
            ]
            (src / "score/stage2_duels.jsonl").write_text("\n".join(json.dumps(d) for d in duels) + "\n", encoding="utf8")
            out = root / "replay_out"
            argv = [
                "prog", "replay-ww-7b", "--source-dir", str(src), "--out", str(out),
                "--device", "cpu", "--mock-7b", "--no-ref", "--allow-tie", "--roi-zoom", "--score-tie-eps", "0.0",
            ]
            with patch("sys.argv", argv), patch("sys.stdout"):
                main()
            rep = json.loads((out / "ww_replay_report.json").read_text(encoding="utf8"))
            self.assertTrue(rep["roi_zoom"])
            self.assertEqual((rep["attempted"], rep["resolved"], rep["use_ref"], rep["allow_tie"]), (1, 1, False, True))
            self.assertFalse(rep["go_pass"])  # Codex P0 #8: 1/1 must NOT pass go_pass (requires attempted >= 12)!
            self.assertTrue((out / "ww_replay_duels.jsonl").is_file())
            # Codex P0-F, R5 #2 & P1 #5: distinct 12-scene replay passes; duplicated input/candidate pairs fail; mock/ABAB/25% trunc fail!
            q12, d12 = [], []
            for i in range(12):
                Image.new("RGB", (32, 32), (60 + 10 * i, 80, 100)).save(src / f"mine/images/in_{i}.png")
                Image.new("RGB", (32, 32), (110 + 5 * i, 100, 100)).save(src / f"mine/images/c1_{i}.png")
                Image.new("RGB", (32, 32), (170 + 5 * i, 90, 100)).save(src / f"mine/images/c2_{i}.png")
                q12.append(dict(
                    qrow, id=f"id_{i}", scene_id=f"s{i}", input_png=f"images/in_{i}.png",
                    candidates=[dict(cand_id="c1", png_path=f"images/c1_{i}.png"), dict(cand_id="c2", png_path=f"images/c2_{i}.png")],
                ))
                d12.extend([
                    dict(scene_id=f"s{i}", task="lol", cand_a="c1", cand_b="y0", verdict=1, parse_ok=True, swap_consistent=True),
                    dict(scene_id=f"s{i}", task="lol", cand_a="c2", cand_b="y0", verdict=1, parse_ok=True, swap_consistent=True),
                    dict(scene_id=f"s{i}", task="lol", cand_a="c1", cand_b="c2", verdict=0, parse_ok=True, swap_consistent=False),
                ])
            (src / "mine/candidate_queue.jsonl").write_text("\n".join(json.dumps(r) for r in q12) + "\n", encoding="utf8")
            (src / "score/stage2_duels.jsonl").write_text("\n".join(json.dumps(d) for d in d12) + "\n", encoding="utf8")
            from . import judge_7b as j
            self.assertFalse(j.replay_winner_duels_7b(src, root / "r12_mock", device="cpu", mock_7b=True, score_tie_eps=0.0)["go_pass"])
            class RealWWJudge(j.Base7BJudge):
                def _compare_once(self, a, b, _x, _p):
                    return "A" if float(a.mean()) > float(b.mean()) else "B"
            with patch.object(j, "build_7b_judge", return_value=RealWWJudge()):
                rep12 = j.replay_winner_duels_7b(src, root / "r12_ok", device="cpu", backend="q_insight_cmp", score_tie_eps=0.0)
            self.assertTrue(rep12["go_pass"] and rep12["repeat_consistency"] == 1.0 and rep12["attempted_units"] == 12)
            # 12 distinct scene_ids sharing identical input pixels OR identical (c1, c2) pair collapse to 1 unit -> go_pass=False!
            (src / "mine/candidate_queue.jsonl").write_text("\n".join(json.dumps(dict(r, input_png="images/in_0.png")) for r in q12) + "\n", encoding="utf8")
            with patch.object(j, "build_7b_judge", return_value=RealWWJudge()):
                rep_same = j.replay_winner_duels_7b(src, root / "r12_same", device="cpu", backend="q_insight_cmp", score_tie_eps=0.0)
            self.assertEqual(rep_same["attempted_units"], 1)
            self.assertFalse(rep_same["go_pass"])
            (src / "mine/candidate_queue.jsonl").write_text("\n".join(json.dumps(dict(r, candidates=qrow["candidates"])) for r in q12) + "\n", encoding="utf8")
            with patch.object(j, "build_7b_judge", return_value=RealWWJudge()):
                rep_same_ab = j.replay_winner_duels_7b(src, root / "r12_same_ab", device="cpu", backend="q_insight_cmp", score_tie_eps=0.0)
            self.assertEqual(rep_same_ab["attempted_units"], 1)
            self.assertFalse(rep_same_ab["go_pass"])
            (src / "mine/candidate_queue.jsonl").write_text("\n".join(json.dumps(r) for r in q12) + "\n", encoding="utf8")
            # Codex R5 #3 & R6 #4: local model dir resolves directly to subfolder path (avoiding HF root generation_config bug)!
            mdir = root / "local_qwen"
            (mdir / "checkpoint_B").mkdir(parents=True)
            (mdir / "config.json").write_text("{}", encoding="utf8")
            (mdir / "checkpoint_B/config.json").write_text("{}", encoding="utf8")
            calls = []
            class FakeModel:
                def to(self, _d): return self
                def eval(self): return self
                def requires_grad_(self, _f): return self
            def fake_fp(path, **kw):
                calls.append((path, kw.get("subfolder")))
                return FakeModel()
            fake_tf = SimpleNamespace(
                AutoProcessor=SimpleNamespace(from_pretrained=fake_fp),
                Qwen2_5_VLForConditionalGeneration=SimpleNamespace(from_pretrained=fake_fp),
            )
            with patch.dict("sys.modules", transformers=fake_tf):
                jb = j._QwenJudge("qwen25_vl_7b", str(mdir), "checkpoint_B", "cpu", True, 64)
                self.assertEqual(jb.subfolder, "checkpoint_B")
                self.assertEqual(jb.load_path, str(mdir / "checkpoint_B"))
                self.assertEqual(calls, [(str(mdir / "checkpoint_B"), None), (str(mdir / "checkpoint_B"), None)])
                calls.clear()
                jhub = j._QwenJudge("qwen25_vl_7b", "org/multi", "checkpoint_B", "cpu", True, 64)
                self.assertEqual(jhub.subfolder, "checkpoint_B")
                self.assertEqual(calls, [("org/multi", "checkpoint_B"), ("org/multi", "checkpoint_B")])
                calls.clear()
                jq = j._QwenJudge("q_insight_cmp", str(mdir), None, "cpu", True, 64)
                self.assertEqual(jq.subfolder, "")
                self.assertEqual(calls, [(str(mdir), None), (str(mdir), None)])
                with self.assertRaises(FileNotFoundError):
                    j._QwenJudge("qwen25_vl_7b", str(mdir), "missing_sub", "cpu", True, 64)
            # Codex R6 #2: WW replay transitive identity link MUST be order-invariant (duplicate LAST == duplicate FIRST -> 11 units, FAIL)!
            dup_link_q = dict(q12[0], id="id_link", scene_id="s1")  # cluster s1 + content of s0 -> merges s0 & s1!
            dup_link_d = [
                dict(item_id="id_link", scene_id="s1", task="lol", cand_a="c1", cand_b="y0", verdict=1, parse_ok=True, swap_consistent=True),
                dict(item_id="id_link", scene_id="s1", task="lol", cand_a="c2", cand_b="y0", verdict=1, parse_ok=True, swap_consistent=True),
                dict(item_id="id_link", scene_id="s1", task="lol", cand_a="c1", cand_b="c2", verdict=0, parse_ok=True, swap_consistent=False),
            ]
            d12_id = [dict(d, item_id=f"id_{int(d['scene_id'][1:])}") for d in d12]
            for tag, qq, dd in (
                ("last", [*q12, dup_link_q], [*d12_id, *dup_link_d]),
                ("first", [dup_link_q, *q12], [*dup_link_d, *d12_id]),
            ):
                (src / "mine/candidate_queue.jsonl").write_text("\n".join(json.dumps(r) for r in qq) + "\n", encoding="utf8")
                (src / "score/stage2_duels.jsonl").write_text("\n".join(json.dumps(d) for d in dd) + "\n", encoding="utf8")
                with patch.object(j, "build_7b_judge", return_value=RealWWJudge()):
                    rep_ord = j.replay_winner_duels_7b(src, root / f"r_ord_{tag}", device="cpu", backend="q_insight_cmp", score_tie_eps=0.0)
                self.assertEqual(rep_ord["attempted_units"], 11, tag)
                self.assertFalse(rep_ord["go_pass"], tag)
            (src / "mine/candidate_queue.jsonl").write_text("\n".join(json.dumps(r) for r in q12) + "\n", encoding="utf8")
            (src / "score/stage2_duels.jsonl").write_text("\n".join(json.dumps(d) for d in d12) + "\n", encoding="utf8")
            # Codex R7 #2: ref-free WW replay dedup key MUST omit x_sha (duplicate (c1,c2) with new x_sha skipped & cannot rescue go_pass)!
            extra_x_q, extra_x_d = [], []
            for k in range(8):
                Image.new("RGB", (32, 32), (10 + 7 * k, 200, 120)).save(src / f"mine/images/newx_{k}.png")
                extra_x_q.append(dict(q12[k % 4], id=f"ex_{k}", scene_id=f"sx_{k}", input_png=f"images/newx_{k}.png"))
                extra_x_d.extend([
                    dict(item_id=f"ex_{k}", scene_id=f"sx_{k}", task="lol", cand_a="c1", cand_b="y0", verdict=1, parse_ok=True, swap_consistent=True),
                    dict(item_id=f"ex_{k}", scene_id=f"sx_{k}", task="lol", cand_a="c2", cand_b="y0", verdict=1, parse_ok=True, swap_consistent=True),
                    dict(item_id=f"ex_{k}", scene_id=f"sx_{k}", task="lol", cand_a="c1", cand_b="c2", verdict=0, parse_ok=True, swap_consistent=False),
                ])
            class PartialWWJudge(j.Base7BJudge):
                def _compare_once(self, a, b, _x, _p):
                    # First 8 scenes (max mean <= 131.7/255) resolve cleanly; last 4 fixed-position "A" (8/12=66.7% < 75%)!
                    if max(float(a.mean()), float(b.mean())) < 132.5 / 255:
                        return "A" if float(a.mean()) > float(b.mean()) else "B"
                    return "A"
            for tag, qq, dd in (
                ("append", [*q12, *extra_x_q], [*d12_id, *extra_x_d]),
                ("reverse", [*extra_x_q, *q12], [*extra_x_d, *d12_id]),
            ):
                (src / "mine/candidate_queue.jsonl").write_text("\n".join(json.dumps(r) for r in qq) + "\n", encoding="utf8")
                (src / "score/stage2_duels.jsonl").write_text("\n".join(json.dumps(d) for d in dd) + "\n", encoding="utf8")
                with patch.object(j, "build_7b_judge", return_value=PartialWWJudge()):
                    rep_rf = j.replay_winner_duels_7b(src, root / f"r_rf_{tag}", device="cpu", backend="q_insight_cmp", use_ref=False, score_tie_eps=0.0)
                self.assertEqual(rep_rf["attempted"], 12, tag)
                self.assertFalse(rep_rf["go_pass"], tag)
            # Codex R8 #1: cross-task WW replay alias on a failing unit MUST be order-invariant (both last & first -> 8/12, go_pass=False)!
            xt_q = dict(q12[8], id="id_xt", scene_id="s_xt", task="deraining")
            xt_d = [
                dict(item_id="id_xt", scene_id="s_xt", task="deraining", cand_a="c1", cand_b="y0", verdict=1, parse_ok=True, swap_consistent=True),
                dict(item_id="id_xt", scene_id="s_xt", task="deraining", cand_a="c2", cand_b="y0", verdict=1, parse_ok=True, swap_consistent=True),
                dict(item_id="id_xt", scene_id="s_xt", task="deraining", cand_a="c1", cand_b="c2", verdict=0, parse_ok=True, swap_consistent=False),
            ]
            class TaskDepWWJudge(j.Base7BJudge):
                def _compare_once(self, a, b, _x, p):
                    if p == "deraining" or max(float(a.mean()), float(b.mean())) < 132.5 / 255:
                        return "A" if float(a.mean()) > float(b.mean()) else "B"
                    return "A"
            (src / "mine/candidate_queue.jsonl").write_text("\n".join(json.dumps(r) for r in [*q12, xt_q]) + "\n", encoding="utf8")
            for tag, dd in (("last", [*d12_id, *xt_d]), ("first", [*xt_d, *d12_id])):
                (src / "score/stage2_duels.jsonl").write_text("\n".join(json.dumps(d) for d in dd) + "\n", encoding="utf8")
                with patch.object(j, "build_7b_judge", return_value=TaskDepWWJudge()):
                    rep_xt = j.replay_winner_duels_7b(src, root / f"r_xt_{tag}", device="cpu", backend="q_insight_cmp", use_ref=False, score_tie_eps=0.0)
                self.assertEqual((rep_xt["attempted_units"], rep_xt["resolved_units"]), (12, 8), tag)
                self.assertFalse(rep_xt["go_pass"], tag)
            (src / "mine/candidate_queue.jsonl").write_text("\n".join(json.dumps(r) for r in q12) + "\n", encoding="utf8")
            (src / "score/stage2_duels.jsonl").write_text("\n".join(json.dumps(d) for d in d12) + "\n", encoding="utf8")
            # Codex R6 P1, R7 P1 #2 & R8 P1 #2: missing archive -> ADVISORY; preflight rejects same-scorer & mock backends!
            from verifications import preflight_gpu as pgpu
            from verifications import preflight_judge_audit as pja
            with patch.object(pja, "ROOT", root / "empty_archives"):
                st_j3, msg_j3 = pja.check_parsers_and_archived_duels()
            self.assertEqual(st_j3, "ADVISORY", msg_j3)
            with self.assertRaisesRegex(ValueError, "Incompatible scorer configuration"):
                pgpu.run_gpu_preflight(SimpleNamespace(per_task=2, stage1_backend="visualquality_r1", stage2_backend="visualquality_r1"))
            with self.assertRaisesRegex(ValueError, "forbids mock"):
                pgpu.run_gpu_preflight(SimpleNamespace(per_task=2, stage1_backend="mock", stage2_backend="mock"))
            # Blind A,B,A,B judge fails repeat order-invariance probe!
            ab_i = [0]
            ab_j = j.Base7BJudge()
            ab_j._compare_once = lambda *_a: ("A" if (ab_i.__setitem__(0, ab_i[0] + 1) or ab_i[0] % 2) else "B")
            with patch.object(j, "build_7b_judge", return_value=ab_j):
                rep_ab = j.replay_winner_duels_7b(src, root / "r12_ab", device="cpu", backend="q_insight_cmp")
            self.assertFalse(rep_ab["go_pass"])
            # 25% truncation on 16 distinct duels (12 resolved / 16) MUST fail go_pass!
            tr_i = [0]
            tr_j = j.Base7BJudge()
            def _tr_cmp(a, b, _x, _p):
                tr_i[0] += 1
                ans = "A" if float(a.mean()) > float(b.mean()) else "B"
                return ans, tr_i[0] <= 8
            tr_j._compare_once_ex = _tr_cmp
            q16, d16 = [], []
            for i in range(16):
                Image.new("RGB", (32, 32), (40 + 10 * i, 80, 100)).save(src / f"mine/images/in16_{i}.png")
                Image.new("RGB", (32, 32), (100 + 5 * i, 90, 100)).save(src / f"mine/images/c1_16_{i}.png")
                Image.new("RGB", (32, 32), (160 + 5 * i, 90, 100)).save(src / f"mine/images/c2_16_{i}.png")
                q16.append(dict(
                    qrow, id=f"id_{i}", scene_id=f"s{i}", input_png=f"images/in16_{i}.png",
                    candidates=[dict(cand_id="c1", png_path=f"images/c1_16_{i}.png"), dict(cand_id="c2", png_path=f"images/c2_16_{i}.png")],
                ))
                d16.extend([
                    dict(scene_id=f"s{i}", task="lol", cand_a="c1", cand_b="y0", verdict=1, parse_ok=True, swap_consistent=True),
                    dict(scene_id=f"s{i}", task="lol", cand_a="c2", cand_b="y0", verdict=1, parse_ok=True, swap_consistent=True),
                    dict(scene_id=f"s{i}", task="lol", cand_a="c1", cand_b="c2", verdict=0, parse_ok=True, swap_consistent=False),
                ])
            (src / "mine/candidate_queue.jsonl").write_text("\n".join(json.dumps(r) for r in q16) + "\n", encoding="utf8")
            (src / "score/stage2_duels.jsonl").write_text("\n".join(json.dumps(d) for d in d16) + "\n", encoding="utf8")
            with patch.object(j, "build_7b_judge", return_value=tr_j):
                rep_tr = j.replay_winner_duels_7b(src, root / "r16_tr", device="cpu", backend="q_insight_cmp")
            self.assertEqual((rep_tr["attempted_units"], rep_tr["resolved_units"]), (16, 12))
            self.assertFalse(rep_tr["go_pass"])
            # Codex R3 P0 #4: mixing legacy (no item_id) + current (with item_id) rows for same 6 scenes MUST dedup to 6!
            d_mix = []
            for i in range(6):
                d_mix.extend([
                    dict(scene_id=f"s{i}", task="lol", cand_a="c1", cand_b="y0", verdict=1, parse_ok=True, swap_consistent=True),
                    dict(scene_id=f"s{i}", task="lol", cand_a="c2", cand_b="y0", verdict=1, parse_ok=True, swap_consistent=True),
                    dict(scene_id=f"s{i}", task="lol", cand_a="c1", cand_b="c2", verdict=0, parse_ok=True, swap_consistent=False),
                    dict(item_id=f"id_{i}", scene_id=f"s{i}", task="lol", cand_a="c1", cand_b="c2", verdict=0, parse_ok=True, swap_consistent=False),
                ])
            (src / "mine/candidate_queue.jsonl").write_text("\n".join(json.dumps(r) for r in q12[:6]) + "\n", encoding="utf8")
            (src / "score/stage2_duels.jsonl").write_text("\n".join(json.dumps(d) for d in d_mix) + "\n", encoding="utf8")
            with patch.object(j, "build_7b_judge", return_value=RealWWJudge()):
                rep_mix = j.replay_winner_duels_7b(src, root / "r_mix", device="cpu", backend="q_insight_cmp")
            self.assertEqual(rep_mix["attempted"], 6)
            self.assertFalse(rep_mix["go_pass"])
            # 12x duplicated single (scene, pair) collapses to attempted=1 -> go_pass=False!
            d_dup = d12[:2] + [d12[2]] * 12
            (src / "mine/candidate_queue.jsonl").write_text(json.dumps(q12[0]) + "\n", encoding="utf8")
            (src / "score/stage2_duels.jsonl").write_text("\n".join(json.dumps(d) for d in d_dup) + "\n", encoding="utf8")
            with patch.object(j, "build_7b_judge", return_value=RealWWJudge()):
                rep_dup = j.replay_winner_duels_7b(src, root / "r_dup", device="cpu", backend="q_insight_cmp")
            self.assertEqual(rep_dup["attempted"], 1)
            self.assertFalse(rep_dup["go_pass"])


if __name__ == "__main__":
    unittest.main()
