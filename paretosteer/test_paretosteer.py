"""Mandatory executable acceptance tests for ParetoSteer v2.1 (Codex Round-2 checklist).

Run on GPU (or CPU):
    python -m unittest paretosteer.test_paretosteer -v
"""

from __future__ import annotations

import csv
import json
import math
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
        # Disable TF32 for strict FP32 numerical identity checks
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

    # Test 1 & 2: Native vs wrapped zero action (< 1e-6 before clipping) + exact zero bypass
    def test_01_zero_action_identity_and_bypass(self) -> None:
        rng = torch.Generator(device="cpu").manual_seed(11)
        x = torch.rand((2, 3, 64, 64), generator=rng).to(self.dev)
        e2 = self.e.expand(2, -1)
        with torch.no_grad():
            native = self.backbone(x, e2)
            # Explicit bypass path (requires_grad=False, exact zero)
            bypass = self.steered(x, e2, torch.zeros((2, D_INTERNAL), device=self.dev))
            self.assertEqual(float((native - bypass).abs().max().item()), 0.0)

        # Full wrapped execution path (requires_grad=True forces non-bypass steered path)
        a_zero = torch.zeros((2, D_INTERNAL), device=self.dev, requires_grad=True)
        wrapped = self.steered(x, e2, a_zero)
        max_err = float((native - wrapped.detach()).abs().max().item())
        self.assertLess(max_err, 1e-6, f"Wrapped zero-action error too large: {max_err}")

    # Test 3: Mixed batch containing zero and nonzero actions preserves zero samples exactly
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

    # Test 4 & 5 & 6: Adversarial B in {1,3,4,7}, awkward/odd spatial sizes, permutation equivariance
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

                # Check zero-action native padding/cropping match on odd sizes
                native = self.backbone(x, eB)
                wrapped_zero = self.steered(x, eB, torch.zeros((B, D_INTERNAL), device=self.dev, requires_grad=True))
                self.assertLess(float((native - wrapped_zero).abs().max().item()), 1e-6)

                # Check batch permutation & single-sample independence (no cross-sample leakage)
                perm = torch.randperm(B, generator=rng).to(self.dev)
                out_perm = self.steered(x[perm], eB[perm], aB[perm])
                self.assertLess(float((out_perm - out_batch[perm]).abs().max().item()), 1e-5)
                out_single0 = self.steered(x[0:1], eB[0:1], aB[0:1])
                self.assertLess(float((out_single0 - out_batch[0:1]).abs().max().item()), 1e-5)

    # Test 7: Spherical tangent steering exact zero, unit norm, angle < 0.6 rad, finite grad at 0
    def test_04_spherical_steer_math_and_grad_at_zero(self) -> None:
        e = self.e.clone()
        a_zero = torch.zeros((1, 3), device=self.dev, requires_grad=True)
        e_zero = spherical_steer(e, a_zero, self.V, r_max=0.6)
        # Bit-exact zero retention
        self.assertEqual(float((e_zero.detach() - e).abs().max().item()), 0.0)
        # Finite non-NaN backward gradient right at v == 0
        loss = (e_zero * torch.linspace(-1.0, 1.0, 256, device=self.dev)).sum()
        (grad,) = torch.autograd.grad(loss, a_zero)
        self.assertTrue(torch.isfinite(grad).all(), f"NaN/Inf grad at a_txt=0: {grad}")

        # Extreme action stays unit-norm and angle < 0.6 rad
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

    # Test 8: Constant-image HF skip residual == 0 + nonzero finite-difference on all 11 actions
    def test_05_constant_hf_zero_and_all_11_finite_diffs(self) -> None:
        const_feat = torch.full((2, 32, 33, 37), 0.42, device=self.dev)
        a_hf = torch.tensor([0.9, -0.8], device=self.dev)
        with torch.no_grad():
            mod = self.steered._hf_skip(const_feat, a_hf)
        self.assertLess(float((mod - const_feat).abs().max().item()), 1e-6)

        # Nonzero finite-difference sensitivity across every one of the 11 action dims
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

    # Test 9: Frozen backbone integrity + reward-only rendering zero autograd retention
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

    # Test 10: Zero-anchored policy, r_act unique max, C_clip per-channel, C_struct affine invariance,
    # swap antisymmetry, pixel zero-identity, and manifest scene/PolyU guards
    def test_07_policy_metrics_judge_pixels_and_data_guards(self) -> None:
        # 10a. Zero-anchored deterministic policy bit-exact cancellation at u == 0
        policy = ZeroAnchoredPolicy(action_dim=D_INTERNAL).to(self.dev).train()
        x = torch.rand((3, 3, 96, 112), device=self.dev)
        u0 = torch.zeros((3, 3), device=self.dev)
        a0 = policy(x, u0, self.e.expand(3, -1))
        self.assertEqual(float(a0.abs().max().item()), 0.0)

        # 10b. r_act_smooth unique global max strictly at delta == u for ALL u in [-1, 1]
        grid = torch.linspace(-2.5, 2.5, 5001)
        for u_val in (-1.0, -0.8, -0.4, 0.2, 0.59, 0.8, 1.0):
            u_t = torch.full_like(grid, u_val)
            vals = r_act_smooth(grid, u_t, b=0.35)
            peak_delta = float(grid[int(vals.argmax().item())].item())
            self.assertAlmostEqual(peak_delta, u_val, places=2)
            # Zero at delta == 0
            self.assertAlmostEqual(float(r_act_smooth(torch.tensor(0.0), torch.tensor(u_val)).item()), 0.0, places=6)
        # R_target safely returns 0 at u == 0 (no div-by-zero)
        rt0 = r_target_reward(x, x, x, torch.zeros((3, 3), device=self.dev))
        self.assertEqual(float(rt0["r_target"].abs().max().item()), 0.0)

        # 10c. C_clip per-RGB-channel check catches single-channel red saturation relative to y0
        y0 = torch.full((1, 3, 32, 32), 0.5, device=self.dev)
        y_red_sat = y0.clone()
        y_red_sat[:, 0] = 1.0  # red clipped, G/B still 0.5 (luma Y = 0.606 < 0.96!)
        clip_res = added_clipping_penalty(y_red_sat, y0)
        self.assertGreater(float(clip_res["c_clip"].item()), 0.25)
        # Zero penalty at y == y0
        self.assertEqual(float(added_clipping_penalty(y0, y0)["c_clip"].item()), 0.0)

        # 10d. C_struct positive-affine luminance invariance
        rng = torch.Generator(device="cpu").manual_seed(41)
        base = torch.rand((1, 3, 64, 64), generator=rng).to(self.dev) * 0.4 + 0.2
        affine = (1.35 * base + 0.08).clamp(0.0, 1.0)
        s_val = float(ssim_structure_ms(affine, base).item())
        self.assertGreater(s_val, 0.999)

        # 10e. Swap antisymmetry m(B, A) == -m(A, B) and m(A, A) == 0
        z1 = torch.randn(100, generator=rng)
        z2 = torch.randn(100, generator=rng)
        m_ab = compute_swap_antisymmetric_margin(z1, z2, (10, 20, 30), tau_low=0.0, tau_high=0.01)
        m_ba = compute_swap_antisymmetric_margin(z2, z1, (10, 20, 30), tau_low=0.0, tau_high=0.01)
        m_aa = compute_swap_antisymmetric_margin(z1, z1, (10, 20, 30), tau_low=0.0, tau_high=0.01)
        self.assertAlmostEqual(m_ab["m_vlm"], -m_ba["m_vlm"], places=6)
        self.assertAlmostEqual(m_aa["m_vlm"], 0.0, places=6)

        # 10f. Pixel-only & Pixel-only+ exact zero identity + Mertens sanity
        y_p3 = apply_pixel_only_3(base, torch.zeros((1, D_PIXEL_MIN), device=self.dev))
        y_p11 = apply_pixel_only_plus_11(base, base, torch.zeros((1, D_PIXEL_PLUS), device=self.dev))
        self.assertTrue(torch.equal(y_p3, base))
        self.assertTrue(torch.equal(y_p11, base))
        y_mert = mertens_single_image_fusion(base)
        self.assertEqual(tuple(y_mert.shape), tuple(base.shape))
        self.assertTrue(torch.isfinite(y_mert).all())

        # 10g. Kendall tau-b constant-output reporting & prompt router
        kt = kendall_tau_b([-1.0, -0.5, 0.0, 0.5, 1.0], [0.5, 0.5, 0.5, 0.5, 0.5])
        self.assertTrue(kt["is_undefined_constant"])
        self.assertEqual(kt["tau_b_zero_imputed"], 0.0)
        self.assertEqual(prompt_key_for_u((0.0, 0.0, 0.0)), "qual")

        # 10h. Manifest loader rejects GT column, scene split leakage, and PolyU provenance
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dummy_img = INSTRUCTIR_ROOT / "images/lol_1.png"
            # Bad: PolyU provenance
            bad_polyu = td_p / "bad_polyu.csv"
            with bad_polyu.open("w", encoding="utf8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "scene_id", "task", "split", "input_path", "prompt_key"])
                w.writerow(["p1", "polyu_scene01", "denoising", "dev", str(dummy_img), "denoising"])
            with self.assertRaises(ValueError):
                load_manifest(bad_polyu)

            # Bad: scene leakage across dev & confirm
            bad_leak = td_p / "bad_leak.csv"
            with bad_leak.open("w", encoding="utf8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "scene_id", "task", "split", "input_path", "prompt_key"])
                w.writerow(["s1", "scene_dup", "lol", "dev", str(dummy_img), "lol"])
                w.writerow(["s2", "scene_dup", "lol", "confirm", str(dummy_img), "lol"])
            with self.assertRaises(ValueError):
                load_manifest(bad_leak)

            # Bad: GT column present
            bad_gt = td_p / "bad_gt.csv"
            with bad_gt.open("w", encoding="utf8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "scene_id", "task", "split", "input_path", "prompt_key", "gt"])
                w.writerow(["s1", "scene_ok", "lol", "dev", str(dummy_img), "lol", str(dummy_img)])
            with self.assertRaises(ValueError):
                load_manifest(bad_gt)

    # Test 11: End-to-end live dry-run of bench + Gate A + Gate B on real InstructIR sample images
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

            # Build lightweight mock text cache using real SHA + valid SVD basis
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
            # A full-rank projection proves full column rank of the image Jacobian.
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
        # Single-pass safety_penalty_v2 matches standalone components across large & small sizes.
        for hw in ((95, 97), (20, 20), (12, 12)):
            a = torch.rand((2, 3, *hw), generator=torch.Generator().manual_seed(13))
            b = torch.rand((2, 3, *hw), generator=torch.Generator().manual_seed(14))
            v2 = metrics.safety_penalty_v2(a, b)
            torch.testing.assert_close(v2["s_ms_act"], metrics.ssim_structure_ms_v2(a, b))
            torch.testing.assert_close(v2["s_loc_act"], metrics.local_structure_softmin_v2(a, b)["s_loc_act"])
            torch.testing.assert_close(v2["s_loc_min"], metrics.local_structure_softmin_v2(a, b)["s_loc_min"])
            torch.testing.assert_close(v2["c_halo"], metrics.halo_overshoot_penalty_v2(a, b)["c_halo"])
        # Verify ssim_structure_ms_v2 breaks when min(H, W) < 16 (matches single-scale score).
        tiny_a = torch.rand((1, 3, 12, 12), generator=torch.Generator().manual_seed(15))
        tiny_b = torch.rand((1, 3, 12, 12), generator=torch.Generator().manual_seed(16))
        torch.testing.assert_close(
            metrics.ssim_structure_ms_v2(tiny_a, tiny_b, weights=(0.5, 0.3, 0.2)),
            metrics.ssim_structure_ms_v2(tiny_a, tiny_b, weights=(1.0,)),
        )
        # Invalid/zero active scale weights must raise ValueError cleanly.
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

        def forward(x):
            self.assertEqual(tuple(x.shape), (1, 3, 224, 224))
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
            with self.assertRaisesRegex(RuntimeError, "Network disabled"):
                socket.getaddrinfo("localhost", 80)
            return x.mean()

        factory = Mock()
        factory.return_value.eval.return_value = forward
        with patch.dict("sys.modules", pyiqa=SimpleNamespace(create_metric=factory)):
            result = check_cache("topiq_nr,liqe", "cpu", True)
        self.assertEqual(set(result["scores"]), {"topiq_nr", "liqe"})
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
            # Verify lower_better metric sign inversion and empty halo guard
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
                    # Verify offline_guard blocks sockets during non-mock shootout
                    import socket
                    with tc.assertRaisesRegex(RuntimeError, "Network disabled"):
                        socket.getaddrinfo("localhost", 80)
                    # Lower raw score for y0 (mean=0.5 -> raw=0.5) than trap (mean=0.1 -> raw=0.9)
                    return torch.tensor([[1.0 - float(t.mean().item())]])

            with patch.dict("sys.modules", pyiqa=SimpleNamespace(create_metric=lambda name, device: LowerBetterMetric())):
                res_lb = _shootout(fake_pool, "niqe", torch.device("cpu"), mock=False)
            self.assertTrue(res_lb["models"]["niqe"]["lower_better"])
            self.assertTrue(res_lb["offline_iqa"])
            self.assertGreater(
                res_lb["images"][0]["scores"]["niqe"]["combined"],
                res_lb["images"][1]["scores"]["niqe"]["combined"],
            )
            # Empty halo list must not raise TypeError
            q_empty_halo = _quality(res_lb["images"], "Q0_safety_only")
            self.assertIsNone(q_empty_halo["rho_halo"]["passes_15pct_gate"])
            # Pre-clamp raw pixel & B1 outputs expose out-of-range values for c_oob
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
            # Non-finite IQA raises clear ValueError AND Phase 1-3 report is already saved before Phase 4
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
            with self.assertRaisesRegex(ValueError, "pref_u_fixed requires a preference-gated adapter"):
                replay.export_merged_backbone(torch.zeros(3))
            merged = replay.export_merged_backbone()
            self.assertFalse(any(isinstance(m, LoRAConv1x1) for m in merged.modules()))
            torch.testing.assert_close(actual, merged(x, text), atol=1e-5, rtol=0)

    def test_gates(self):
        from .lora import PreferenceLoRAGate, LoRAInstructIR, LoRAConv1x1

        for dim in (1, 3):
            gate = PreferenceLoRAGate(dim)
            u = torch.zeros(2, dim)
            self.assertTrue(torch.equal(gate(u), torch.zeros(2, 8, 1, 1)))
            if dim == 1:
                self.assertTrue(torch.equal(gate(u + 1), torch.ones(2, 8, 1, 1)))
        base = load_frozen_instructir("cpu")
        model = LoRAInstructIR(base, pref_dim=1, use_checkpoint=True)
        for m in model.modules():
            if isinstance(m, LoRAConv1x1):
                torch.nn.init.normal_(m.lora_b.weight, std=0.001)
        x, t = torch.rand(1, 3, 32, 32), torch.randn(1, 256)
        self.assertTrue(torch.equal(model(x, t, torch.zeros(1, 1)), base(x, t)))
        self.assertTrue(torch.equal(model(x, t), model(x, t, torch.ones(1, 1))))
        u = torch.tensor([[0.4]])
        y = model(x, t, u)
        y.mean().backward()
        self.assertGreater(model.pref_gate.net[-1].bias.grad.abs().sum(), 0)
        torch.testing.assert_close(
            y, model.export_merged_backbone(u)(x, t), atol=1e-5, rtol=0
        )
        # Verify Phase 1 -> Phase 2 adapter upgrade preserves LoRA weights cleanly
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
            # Verify merged_conv preserves non-FP32 base dtype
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
        # Verify BF16 metric output preserves autograd through _batch in lightweight_liqe_loss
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
        self.assertEqual(out["l_lift"].item(), 0)
        self.assertEqual(out["l_drop"].item(), 0)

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
    def fixture(self, root):
        manifest = root / "dev.csv"
        cache = root / "cache.pt"
        with manifest.open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(data.REQUIRED_COLUMNS)
            for i in range(2):
                writer.writerow([str(i), str(i), "denoising", "dev",
                                 str(INSTRUCTIR_ROOT / "images/noise50.png"), "denoising"])
            (root / "unused.png").touch()
            writer.writerow(["c", "c", "denoising", "confirm", "unused.png", "denoising"])
        torch.save(dict(prototypes={"denoising": torch.eye(256)[0]},
                        vectors={"denoising": torch.eye(256)[:3]}, V_svd=torch.eye(256)[:, :3]), cache)
        return manifest, cache

    def test_judge_protocol(self):
        from .judge_7b import build_7b_judge

        loader = Mock()
        loader.from_pretrained.side_effect = [TypeError("dtype"), Mock()]
        module = SimpleNamespace(AutoProcessor=Mock(), Qwen2_5_VLForConditionalGeneration=loader)
        with patch.dict("sys.modules", transformers=module):
            judge7 = build_7b_judge("q_insight_cmp", device="cpu")
        first, retry = loader.from_pretrained.call_args_list
        self.assertEqual(first.kwargs["dtype"], torch.bfloat16)
        self.assertEqual(retry.kwargs["torch_dtype"], torch.bfloat16)
        self.assertEqual(judge7.tokens, 1024)
        x = torch.zeros(1, 3, 16, 16)
        a, b = x + .2, x + .8
        judge7._generate = Mock(side_effect=[("Image A", True), ("Image B", False), ("4/5", True)])
        verdict = judge7.compare_pair(a, b, x, "lol")
        self.assertTrue(verdict.truncated_fwd and not verdict.truncated_rev)
        call = judge7._generate.call_args_list[0]
        content, images = call.args
        self.assertEqual(images, [x, a, b])
        self.assertEqual([c["text"] for c in content[:-1:2]], ["Reference low-quality image:", "Image A:", "Image B:"])
        self.assertIn("low-light", content[-1]["text"])
        self.assertNotIn("lol", content[-1]["text"])
        self.assertIn("<think>", call.kwargs["system"])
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
        self.assertAlmostEqual(sc_dpo_loss(ref, ref, lose, ref)["l_pref"].item(), math.log(2))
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
            messages = judge.processor.apply_chat_template.call_args.args[0]
            self.assertEqual(messages[0], {"role": "system", "content": "system"})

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

    def test_gate_accepts_benign_ties(self):
        from . import judge_7b as j

        x = torch.rand(1, 3, 32, 32)
        item = SimpleNamespace(scene_id="s", task="lol", prompt_key="lol")
        expert = j.Base7BJudge()
        expert._compare_once = Mock(side_effect=["A", "B"] * 9 + ["Similar"] * 10)
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(j, "build_7b_judge", return_value=expert), \
             patch.object(j, "dev_inputs", return_value=[(item, x, x, (0, 0, 16, 16))]):
            report = j.run_gate_a_7b(None, None, tmp, device="cpu")
            self.assertEqual(report["trap_decisive_coverage"], 1)
            self.assertEqual(report["decisive_coverage"], 9 / 14)
            self.assertEqual(report["automated_verdict"], "GATE_A_7B_PASS")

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
            expert._compare_once = Mock(side_effect=["A", "B", "A", "B", "Similar", "Similar"])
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

    def test_quality_score(self):
        from .judge_7b import parse_quality_score

        for raw, value in (("1", 1), ("5", 5), ("Score: **3.5**", 3.5), ("4/5", 4),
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
            ("<think>Sharp.</think><answer>Image 1 is better than Image 2.</answer>", 1),
        ):
            self.assertEqual(parse_pair_choice(raw), (choice, True), raw)
        for raw in ("", "1", "unknown", "A or B", "Image A\nWinner: B", "<answer>A",
                    "T is better", "A is better than A", "Image A is better than A"):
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
            r = run_gate_a_7b(*self.fixture(root), root, device="cpu", judge_device="cpu",
                              mock_7b=True, limit=2, crop_size=64)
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
            report = score_candidate_queue_7b(queue, out, mock_7b=True, max_pairs_per_scene=3)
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
        for name in ("requirements_vlm.txt", "scripts/_common.sh", "scripts/run_gate_a_7b.sh", "scripts/run_posttrain_phase1.sh"):
            content = (Path(__file__).resolve().parents[1] / name).read_bytes()
            self.assertNotIn(b"\r", content)
            if name.endswith(".sh"):
                self.assertTrue(content.startswith(b"#!/"))
                self.assertIn(b"set -euo pipefail", content)
                if "run_" in name:
                    self.assertIn(b"MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-1024}", content)
                    self.assertIn(b"source scripts/_common.sh", content)
                if "run_gate" in name:
                    self.assertIn(b"GATE_A_7B_PASS", content)
                    self.assertIn(b'exit "$failed"', content)



if __name__ == "__main__":
    unittest.main()
