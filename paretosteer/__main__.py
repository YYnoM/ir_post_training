"""CLI entry point for ParetoSteer v2.1 Gate A & Gate B feasibility suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .backbone import build_text_cache
from .data import prepare_manifest_from_dir
from .gates import run_bench, run_gate_a, run_gate_b


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m paretosteer", description="ParetoSteer v2.1 Gate A/B CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    # 1. text cache
    pt = sub.add_parser("text", help="Encode prompts and compute centered 5-task SVD basis + ICB rank audit")
    pt.add_argument("--cache", type=Path, default=Path("runs/text_v2.pt"))
    pt.add_argument("--encoder", type=str, default="TaylorAI/bge-micro-v2")
    pt.add_argument("--revision", type=str, default=None)
    pt.add_argument("--seed", type=int, default=1337)

    # 2. prepare input-only manifest
    pp = sub.add_parser("prepare", help="Create scene-grouped input-only CSV manifest from image folder")
    pp.add_argument("root_dir", type=Path)
    pp.add_argument("dest_csv", type=Path)
    pp.add_argument("--per-task", type=int, default=32)
    pp.add_argument("--confirm-ratio", type=float, default=0.25)
    pp.add_argument("--allow-benchmark-names", action="store_true")

    # 3. bench
    pb = sub.add_parser("bench", help="Benchmark implemented forward, policy, and VLM duel latency + VRAM")
    pb.add_argument("--manifest", type=Path, required=True)
    pb.add_argument("--cache", type=Path, required=True)
    pb.add_argument("--out", type=Path, default=Path("runs/bench"))
    pb.add_argument("--device", type=str, default="cuda")
    pb.add_argument("--crop", type=int, default=256)
    pb.add_argument("--steps", type=int, default=20)
    pb.add_argument("--judge-mode", choices=("packed", "multi"), default="packed")
    pb.add_argument("--vlm", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    pb.add_argument("--mock-judge", action="store_true")

    # 4. gate-a
    pa = sub.add_parser("gate-a", help="Run Gate A (VLM trap/consistency calibration, C_struct ROC & sigma sweep)")
    pa.add_argument("--manifest", type=Path, required=True)
    pa.add_argument("--cache", type=Path, required=True)
    pa.add_argument("--out", type=Path, default=Path("runs/gate_a"))
    pa.add_argument("--device", type=str, default="cuda")
    pa.add_argument("--crop", type=int, default=256)
    pa.add_argument("--limit", type=int, default=32)
    pa.add_argument("--sigma-scenes", type=int, default=8)
    pa.add_argument("--judge-mode", choices=("packed", "multi"), default="packed")
    pa.add_argument("--vlm", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    pa.add_argument("--mock-judge", action="store_true")
    pa.add_argument("--seed", type=int, default=123)

    # 5. gate-b
    pg = sub.add_parser("gate-b", help="Run Gate B (Reachability H_x, balanced 8-survivor search & unscreened audit)")
    pg.add_argument("--manifest", type=Path, required=True)
    pg.add_argument("--cache", type=Path, required=True)
    pg.add_argument("--out", type=Path, default=Path("runs/gate_b"))
    pg.add_argument("--device", type=str, default="cuda")
    pg.add_argument("--crop", type=int, default=256)
    pg.add_argument("--limit", type=int, default=24)
    pg.add_argument("--candidates", type=int, default=64)
    pg.add_argument("--audit-scenes", type=int, default=4)
    pg.add_argument("--judge-mode", choices=("packed", "multi"), default="packed")
    pg.add_argument("--vlm", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    pg.add_argument("--mock-judge", action="store_true")
    pg.add_argument("--seed", type=int, default=2026)

    for command in (pb, pa, pg):
        command.add_argument("--judge-device")

    models = "topiq_nr,liqe,maniqa-pipal"
    check = sub.add_parser("check-pyiqa-cache")
    check.add_argument("--models", default=models)
    check.add_argument("--device", default="cpu")
    mode = check.add_mutually_exclusive_group(required=True)
    for flag in ("prepare", "offline"):
        mode.add_argument("--" + flag, action="store_true")

    diag = sub.add_parser("diagnostic-v21-b0")
    for flag in ("manifest", "cache"):
        diag.add_argument("--" + flag, type=Path, required=True)
    diag.add_argument("--out", type=Path, default=Path("runs/diagnostic_b0"))
    diag.add_argument("--device", default="cuda")
    diag.add_argument("--pyiqa-models", default=models)
    for flag in ("skip-pyiqa", "mock-iqa", "allow-online-iqa"):
        diag.add_argument("--" + flag, action="store_true")
    for flag, value in zip(("crop", "limit", "n-sobol", "n-structured", "board-scenes", "seed"),
                           (256, 20, 48, 16, 10, 2026)):
        diag.add_argument("--" + flag, type=int, default=value)
    from .train_lora import PREF_LOSSES

    for mode in ("light", "pref"):
        train = sub.add_parser("train-lora-" + mode)
        for flag in ("manifest", "cache", "out"):
            train.add_argument("--" + flag, type=Path, required=True)
        train.add_argument("--device", default="cuda")
        train.add_argument("--use-checkpoint", action="store_true")
        for flag, default in (("crop", 256), ("steps", 300), ("batch-size", 4),
                              ("rank", 8), ("save-every", 100), ("seed", 2026)):
            train.add_argument("--" + flag, type=int, default=default)
        train.add_argument("--alpha", type=float, default=8.)
        train.add_argument("--lr", type=float, default=1e-4)
        train.add_argument("--safe-weight", type=float, default=2.)
        train.add_argument("--ref-weight", type=float, default=.10 if mode == "light" else .05)
        if mode == "light":
            train.add_argument("--lift-weight", type=float, default=.25)
            train.add_argument("--mock-iqa", action="store_true")
            train.add_argument("--allow-online-iqa", action="store_true")
        else:
            train.add_argument("--loss-type", choices=PREF_LOSSES, default="sc_dpo_win")
            train.add_argument("--beta", type=float)
    gate = sub.add_parser("gate-a-7b")
    mine = sub.add_parser("mine-candidates")
    score = sub.add_parser("score-queue-7b")
    for command in (gate, mine, score):
        command.add_argument("--out", type=Path, required=True)
    for command in (gate, mine):
        for name in ("manifest", "cache"):
            command.add_argument("--" + name, type=Path, required=True)
        command.add_argument("--device", default="cuda")
        command.add_argument("--crop", type=int, default=256)
        command.add_argument("--limit", type=int, default=20 if command is gate else 0)
        command.add_argument("--seed", type=int, default=2026)
    for command in (gate, score):
        command.add_argument("--judge-device", default=None if command is gate else "cuda")
        command.add_argument("--mock-7b", action="store_true")
        command.add_argument("--allow-online", action="store_false", dest="offline")
        command.add_argument("--max-new-tokens", type=int, default=512)
    backends = ("q_insight_cmp", "visualquality_r1", "qwen25_vl_7b", "mock")
    gate.add_argument("--backend", choices=backends, default=backends[0])
    gate.add_argument("--model-id")
    gate.add_argument("--subfolder")
    mine.add_argument("--adapters", default="")
    mine.add_argument("--no-prompt-neighbors", dest="include_prompt_neighbors", action="store_false")
    mine.add_argument("--max-prompt-neighbors", type=int, default=2)
    mine.add_argument("--no-tta", dest="include_tta", action="store_false")
    mine.add_argument("--dedup-l1", type=float, default=1.0/255)
    mine.add_argument("--max-unsafe-losers", type=int, default=1)
    score.add_argument("--queue", type=Path, required=True)
    score.add_argument("--stage1-backend", choices=("none", "visualquality_r1", "mock"), default="visualquality_r1")
    score.add_argument("--stage1-model")
    score.add_argument("--stage2-backend", choices=backends, default=backends[0])
    score.add_argument("--stage2-model")
    score.add_argument("--stage2-subfolder")
    score.add_argument("--top-k", type=int, default=3)
    score.add_argument("--max-pairs-per-scene", type=int, default=2)
    score.add_argument("--no-unsafe-losers", dest="include_unsafe_losers", action="store_false")
    score.add_argument("--score-tie-eps", type=float, default=.05)
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd in ("gate-a-7b", "mine-candidates", "score-queue-7b"):
        import math
        from .judge_7b import run_gate_a_7b, score_candidate_queue_7b
        from .mine_pairs import mine_candidates

        options = vars(args).copy()
        cmd = options.pop("cmd")
        for key, value in options.items():
            if type(value) in (float, int):
                positive = key in ("top_k", "max_pairs_per_scene", "max_new_tokens") or (key == "limit" and cmd == "gate-a-7b")
                if not math.isfinite(value) or value < 0 or (positive and value == 0):
                    parser.error("invalid --" + key.replace("_", "-"))
        if cmd == "score-queue-7b":
            result = score_candidate_queue_7b(options.pop("queue"), options.pop("out"), **options)
        else:
            options["crop_size"] = options.pop("crop")
            if cmd == "mine-candidates":
                options["adapters"] = [Path(s.strip()) for s in args.adapters.split(",") if s.strip()]
                result = mine_candidates(**options)
            else:
                result = run_gate_a_7b(**options)
        print(json.dumps(result, indent=2))
        return
    if args.cmd.startswith("train-lora-"):
        import math
        from .train_lora import train_lora_light, train_lora_pref

        options = vars(args).copy()
        command = options.pop("cmd")
        for key in ("steps", "rank", "alpha", "lr", "batch_size", "save_every", "beta"):
            val = options.get(key)
            if val is not None and (not math.isfinite(val) or not val > 0):
                parser.error("--" + key.replace("_", "-") + " must be finite and positive")
        for key in ("crop", "seed", "safe_weight", "ref_weight", "lift_weight"):
            val = options.get(key)
            if val is not None and (not math.isfinite(val) or val < 0):
                parser.error("--" + key.replace("_", "-") + " must be finite and nonnegative")
        trainer = train_lora_light if command == "train-lora-light" else train_lora_pref
        print(json.dumps(trainer(**options), indent=2))
        return
    for name in ("steps", "limit", "candidates", "sigma_scenes", "per_task"):
        if getattr(args, name, 1) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("audit_scenes", "crop", "n_sobol", "n_structured", "board_scenes"):
        if getattr(args, name, 0) < 0:
            parser.error(f"--{name.replace('_', '-')} must be nonnegative")
    if not 0 <= getattr(args, "confirm_ratio", 0) < 1:
        parser.error("--confirm-ratio must be in [0, 1)")
    if args.cmd == "check-pyiqa-cache":
        from .check_pyiqa_cache import check_cache
        print(json.dumps(check_cache(args.models, args.device, args.offline), indent=2))
    elif args.cmd == "diagnostic-v21-b0":
        from .diagnostic_b0 import run_diagnostic_v21_b0
        if args.seed < 0 or args.n_sobol + args.n_structured == 0:
            parser.error("Need nonnegative seed and at least one nonzero probe")
        rep = run_diagnostic_v21_b0(
            args.manifest, args.cache, args.out, device=args.device, crop_size=args.crop,
            limit=args.limit, n_sobol=args.n_sobol, n_structured=args.n_structured,
            board_scenes=args.board_scenes, seed=args.seed, pyiqa_models=args.pyiqa_models,
            skip_pyiqa=args.skip_pyiqa, mock_iqa=args.mock_iqa,
            offline_iqa=not args.allow_online_iqa,
        )
        print(rep["automated_verdict"])
    elif args.cmd == "text":
        dest = build_text_cache(args.cache, encoder=args.encoder, revision=args.revision, seed=args.seed)
        print(f"Saved text cache to {dest}")
    elif args.cmd == "prepare":
        dest, counts = prepare_manifest_from_dir(
            args.root_dir,
            args.dest_csv,
            per_task=args.per_task,
            confirm_ratio=args.confirm_ratio,
            allow_benchmark_names=args.allow_benchmark_names,
        )
        print(json.dumps({"manifest": str(dest), "counts": counts}, indent=2))
    elif args.cmd == "bench":
        rep = run_bench(
            args.manifest,
            args.cache,
            args.out,
            device=args.device,
            crop_size=args.crop,
            steps=args.steps,
            judge_mode=args.judge_mode,
            judge_device=args.judge_device,
            model_id=args.vlm,
            mock_judge=args.mock_judge,
        )
        print(json.dumps(rep, indent=2))
    elif args.cmd == "gate-a":
        rep = run_gate_a(
            args.manifest,
            args.cache,
            args.out,
            device=args.device,
            crop_size=args.crop,
            limit=args.limit,
            sigma_scenes=args.sigma_scenes,
            judge_mode=args.judge_mode,
            judge_device=args.judge_device,
            model_id=args.vlm,
            mock_judge=args.mock_judge,
            seed=args.seed,
        )
        print(json.dumps({"automated_verdict": rep["automated_verdict"], "trap_acc": rep["overall_obvious_trap_accuracy"], "swap_cons": rep["decisive_swap_consistency"], "calls": rep["total_vlm_directional_calls"]}, indent=2))
    elif args.cmd == "gate-b":
        rep = run_gate_b(
            args.manifest,
            args.cache,
            args.out,
            device=args.device,
            crop_size=args.crop,
            limit=args.limit,
            n_candidates=args.candidates,
            audit_scenes=args.audit_scenes,
            judge_mode=args.judge_mode,
            judge_device=args.judge_device,
            model_id=args.vlm,
            mock_judge=args.mock_judge,
            seed=args.seed,
        )
        print(json.dumps({"automated_verdict": rep["automated_verdict"], "matchups": rep["head_to_head_matchups"], "flip_rate": rep["unscreened_audit"]["winner_flip_rate"], "calls": rep["actual_vlm_directional_calls"]}, indent=2))


if __name__ == "__main__":
    main()
