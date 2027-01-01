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

    pt = sub.add_parser("text", help="Encode prompts and compute centered 5-task SVD basis + ICB rank audit")
    pt.add_argument("--cache", type=Path, default=Path("runs/text_v2.pt"))
    pt.add_argument("--encoder", type=str, default="TaylorAI/bge-micro-v2")
    pt.add_argument("--revision", type=str, default=None)
    pt.add_argument("--seed", type=int, default=1337)

    pp = sub.add_parser("prepare", help="Create scene-grouped input-only CSV manifest from image folder")
    pp.add_argument("root_dir", type=Path)
    pp.add_argument("dest_csv", type=Path)
    pp.add_argument("--per-task", type=int, default=32)
    pp.add_argument("--confirm-ratio", type=float, default=0.25)
    pp.add_argument("--allow-benchmark-names", action="store_true")

    pb = sub.add_parser("bench", help="Benchmark implemented forward, policy, and VLM duel latency + VRAM")
    pb.add_argument("--out", type=Path, default=Path("runs/bench"))
    pb.add_argument("--steps", type=int, default=20)

    pa = sub.add_parser("gate-a", help="Run Gate A (VLM trap/consistency calibration, C_struct ROC & sigma sweep)")
    pa.add_argument("--out", type=Path, default=Path("runs/gate_a"))
    pa.add_argument("--limit", type=int, default=32)
    pa.add_argument("--sigma-scenes", type=int, default=8)
    pa.add_argument("--seed", type=int, default=123)

    pg = sub.add_parser("gate-b", help="Run Gate B (Reachability H_x, balanced 8-survivor search & unscreened audit)")
    pg.add_argument("--out", type=Path, default=Path("runs/gate_b"))
    pg.add_argument("--limit", type=int, default=24)
    pg.add_argument("--candidates", type=int, default=64)
    pg.add_argument("--audit-scenes", type=int, default=4)
    pg.add_argument("--seed", type=int, default=2026)

    for command in (pb, pa, pg):
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--cache", type=Path, required=True)
        command.add_argument("--device", type=str, default="cuda")
        command.add_argument("--crop", type=int, default=256)
        command.add_argument("--judge-mode", choices=("packed", "multi"), default="packed")
        command.add_argument("--vlm", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
        command.add_argument("--mock-judge", action="store_true")
        command.add_argument("--judge-device")

    check_models = "liqe,maniqa-pipal,musiq,topiq_nr"
    models = "topiq_nr,liqe,maniqa-pipal"
    check = sub.add_parser("check-pyiqa-cache")
    check.add_argument("--models", default=check_models)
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
    from .losses import LIGHT_OBJECTIVES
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
        train.add_argument("--lr", type=float, default=None if mode == "light" else 1e-4)
        train.add_argument("--safe-weight", type=float, default=None if mode == "light" else 2.)
        train.add_argument("--ref-weight", type=float, default=None if mode == "light" else .05)
        if mode == "light":
            train.add_argument("--cosine-lr", action=argparse.BooleanOptionalAction)
            train.add_argument("--objective", choices=LIGHT_OBJECTIVES, default="liqe")
            train.add_argument("--lift-weight", type=float)
            train.add_argument("--drop-weight", type=float)
            train.add_argument("--drop-deadband", type=float)
            train.add_argument("--mock-iqa", action="store_true")
            train.add_argument("--allow-online-iqa", action="store_true")
        else:
            train.add_argument("--loss-type", choices=PREF_LOSSES, default="sc_dpo_win")
            train.add_argument("--beta", type=float)
            train.add_argument("--exclude-unsafe-pairs", action="store_true")
            train.add_argument("--no-cosine-lr", dest="cosine_lr", action="store_false")
    gate = sub.add_parser("gate-a-7b")
    replay = sub.add_parser("replay-ww-7b")
    mine = sub.add_parser("mine-candidates")
    score = sub.add_parser("score-queue-7b")
    evaluate = sub.add_parser("eval-adapters", help="Compare LoRA outputs with the frozen baseline on held-out splits")
    evaluate.add_argument("--adapters", nargs="+", required=True, help="Comma- or space-separated [name=]path entries")
    evaluate.add_argument("--splits", default="dev,confirm")
    evaluate.add_argument("--pyiqa-models", default="maniqa-pipal,musiq,topiq_nr", help="Optional offline IQA models, empty to disable")
    evaluate.add_argument("--require-all-iqa", action="store_true")
    evaluate.add_argument("--no-blind-audit", dest="blind_audit", action="store_false")
    paired = sub.add_parser("eval-paired", help="Evaluate native-resolution images with optional ground truth")
    paired.add_argument("--adapters", nargs="+", help="Comma- or space-separated [name=]path entries")
    paired.add_argument("--strengths", default="0,0.25,0.5,0.75,1.0")
    paired.add_argument("--psnr-budgets", default="0.25,0.5,1.0")
    paired.add_argument("--tile", type=int, default=0)
    paired.add_argument("--tile-overlap", type=int, default=32)
    paired.add_argument("--fr-iqa", default="")
    paired.add_argument("--nr-iqa", default="")
    paired.add_argument("--save-candidates-dir", type=Path)
    paired.add_argument("--exclude-sources", nargs="+", help="CSV manifests or image dirs whose pixel hashes must not overlap")
    for command in (gate, replay, mine, score, evaluate, paired):
        command.add_argument("--out", type=Path, required=True)
    for command in (gate, mine, evaluate, paired):
        for name in ("manifest", "cache"):
            command.add_argument("--" + name, type=Path, required=True)
        command.add_argument("--device", default="cuda")
    for command in (gate, mine, evaluate):
        command.add_argument("--crop", type=int, default=256)
        command.add_argument("--limit", type=int, default=20 if command is gate else 0)
        command.add_argument("--seed", type=int, default=2026)
    for command in (gate, replay, score):
        command.add_argument("--judge-device", default="cuda" if command is score else None)
        command.add_argument("--mock-7b", action="store_true")
        command.add_argument("--allow-online", action="store_false", dest="offline")
        command.add_argument("--max-new-tokens", type=int, default=1024)
    backends = ("q_insight_cmp", "visualquality_r1", "qwen25_vl_7b", "mock")
    for command in (gate, replay):
        command.add_argument("--backend", choices=backends, default=backends[0])
        command.add_argument("--model-id")
        command.add_argument("--subfolder")
        command.add_argument("--no-ref", dest="use_ref", action="store_false")
        command.add_argument("--allow-tie", action="store_true")
        command.add_argument("--roi-zoom", action="store_true")
    gate.add_argument("--shootout", action="store_true")
    gate.add_argument("--exclude-scenes")
    replay.add_argument("--source-dir", type=Path, required=True)
    replay.add_argument("--device", default="cuda")
    replay.add_argument("--score-tie-eps", type=float, default=.05)
    mine.add_argument("--adapters", default="")
    mine.add_argument("--adapter-mixes", default="", help="Comma-separated name=weight:index+weight:index mixes")
    mine.add_argument("--no-prompt-neighbors", dest="include_prompt_neighbors", action="store_false")
    mine.add_argument("--max-prompt-neighbors", type=int, default=2)
    mine.add_argument("--no-tta", dest="include_tta", action="store_false")
    mine.add_argument("--adapter-hflips", action="store_true")
    mine.add_argument("--dedup-l1", type=float, default=1.0/255)
    mine.add_argument("--max-unsafe-losers", type=int, default=1)
    score.add_argument("--queue", type=Path, required=True)
    score.add_argument("--stage1-backend", choices=("none", "visualquality_r1", "mock"), default="visualquality_r1")
    score.add_argument("--stage1-model")
    score.add_argument("--stage2-backend", choices=backends, default=backends[0])
    score.add_argument("--stage2-model")
    score.add_argument("--stage2-subfolder")
    score.add_argument("--no-stage2-ref", dest="stage2_use_ref", action="store_false")
    score.add_argument("--stage2-allow-tie", action="store_true")
    score.add_argument("--stage2-roi-zoom", action="store_true")
    score.add_argument("--top-k", type=int, default=3)
    score.add_argument("--max-pairs-per-scene", type=int, default=2)
    score.add_argument("--no-unsafe-losers", dest="include_unsafe_losers", action="store_false")
    score.add_argument("--score-tie-eps", type=float, default=.05)

    ra = sub.add_parser("route-audit", help="Audit AIO route manifest for leakage, cluster scenes, and optionally split")
    ra.add_argument("--manifest", type=Path, required=True)
    ra.add_argument("--out", type=Path, required=True)
    ra.add_argument("--exclude-sources", nargs="+")
    ra.add_argument("--no-near-dup-within", dest="near_dup_within", action="store_false")
    ra.add_argument("--split-ratios", type=str, default="")
    ra.add_argument("--seed", type=int, default=2026)
    ra.add_argument("--no-fail-on-overlap", dest="fail_on_overlap", action="store_false")

    rc = sub.add_parser("route-cache", help="Build atomic sharded feature/label cache strictly for train/dev splits")
    rc.add_argument("--manifest", type=Path, required=True)
    rc.add_argument("--cache", type=Path, required=True)
    rc.add_argument("--adapters", nargs="+", required=True)
    rc.add_argument("--out", type=Path, required=True)
    rc.add_argument("--splits", default="train,dev")
    rc.add_argument("--max-side", type=int, default=640)
    rc.add_argument("--shard-size", type=int, default=250)
    rc.add_argument("--lpips-mode", choices=("none", "pyiqa", "lpips"), default="none")
    rc.add_argument("--exclude-sources", nargs="+")
    rc.add_argument("--resume", action="store_true")
    rc.add_argument("--device", default="cuda")

    rt = sub.add_parser("train-router", help="Train 3-seed two-stage risk-aware router on train/dev cache")
    rt.add_argument("--cache-dir", type=Path, required=True)
    rt.add_argument("--out", type=Path, required=True)
    rt.add_argument("--seeds", default="2026,2027,2028")
    rt.add_argument("--pca-dim", type=int, default=32)
    rt.add_argument("--epochs", type=int, default=60)
    rt.add_argument("--batch-size", type=int, default=64)
    rt.add_argument("--lr", type=float, default=1e-3)
    rt.add_argument("--weight-decay", type=float, default=1e-2)
    rt.add_argument("--dropout", type=float, default=0.1)
    rt.add_argument("--device", default="cuda")

    rcal = sub.add_parser("calibrate-router", help="Scene-level split conformal calibration on independent cal split")
    rcal.add_argument("--manifest", type=Path, required=True)
    rcal.add_argument("--cache", type=Path, required=True)
    rcal.add_argument("--router-ckpt", type=Path, required=True)
    rcal.add_argument("--adapters", nargs="+", required=True)
    rcal.add_argument("--out", type=Path, required=True)
    rcal.add_argument("--split", default="cal")
    rcal.add_argument("--profiles", help="Defaults to all profiles supported by the checkpoint")
    rcal.add_argument("--resume", action="store_true")
    rcal.add_argument("--alpha-small", type=float, default=0.10)
    rcal.add_argument("--alpha-cat", type=float, default=0.01)
    rcal.add_argument("--delta-family", type=float, default=0.05)
    rcal.add_argument("--max-side", type=int, default=640)
    rcal.add_argument("--exclude-sources", nargs="+")
    rcal.add_argument("--device", default="cuda")

    rev = sub.add_parser("eval-router", help="Evaluate frozen calibrated router with scene-clustered bootstrap")
    rev.add_argument("--manifest", type=Path, required=True)
    rev.add_argument("--cache", type=Path, required=True)
    rev.add_argument("--router-ckpt", type=Path, required=True)
    rev.add_argument("--calibration", type=Path, required=True)
    rev.add_argument("--adapters", nargs="+", required=True)
    rev.add_argument("--out", type=Path, required=True)
    rev.add_argument("--split", default="")
    rev.add_argument("--resume", action="store_true")
    rev.add_argument("--allow-pooled-fallback", action="store_true")
    rev.add_argument("--allow-non-test", action="store_true")
    rev.add_argument("--profiles", help="Defaults to all profiles calibrated in calibration.json")
    rev.add_argument("--risk-modes", default="balanced,strict")
    rev.add_argument("--max-side", type=int, default=640)
    rev.add_argument("--lpips-mode", choices=("none", "pyiqa", "lpips"), default="none")
    rev.add_argument("--n-boot", type=int, default=2000)
    rev.add_argument("--exclude-sources", nargs="+")
    rev.add_argument("--device", default="cuda")
    return p


def _extract_scene_id(entry: object, path: Path) -> str:
    if isinstance(entry, str):
        return entry.strip()
    if isinstance(entry, dict) and isinstance(entry.get("scene_id"), str):
        return entry["scene_id"].strip()
    raise ValueError(f"Invalid scene entry in {path}: {entry!r}")


def _parse_exclude_scenes(spec: str | None) -> tuple[str, ...]:
    spec = (spec or "").strip()
    if not spec:
        return ()
    path = Path(spec)
    suffix = path.suffix.lower()
    try:
        is_file = path.is_file()
    except OSError:
        is_file = False
    if not is_file:
        if suffix in (".json", ".jsonl", ".txt", ".csv"):
            raise FileNotFoundError(spec)
        return tuple(dict.fromkeys(s.strip() for s in spec.split(",") if s.strip()))

    text = path.read_text(encoding="utf-8-sig").strip()
    if suffix == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            if "scene_ids" in data:
                rows = data["scene_ids"]
            elif "scenes" in data:
                rows = data["scenes"]
            elif "scene_id" in data:
                rows = [data]
            else:
                raise ValueError(f"No scene_ids list in {path}")
        else:
            rows = data
        if not isinstance(rows, list):
            raise ValueError(f"Expected list of scenes in {path}")
        ids = [_extract_scene_id(r, path) for r in rows]
    elif suffix == ".jsonl":
        ids = [_extract_scene_id(json.loads(line), path) for line in text.splitlines() if line.strip()]
    else:
        ids = [tok.strip() for line in text.splitlines() for tok in line.split(",") if tok.strip()]

    result = tuple(dict.fromkeys(s for s in ids if s))
    if not result:
        raise ValueError(f"No scene_ids found in {path}")
    return result


def _validate_numbers(parser, args):
    import math

    if args.cmd in ("route-audit", "route-cache", "train-router", "calibrate-router", "eval-router"):
        from .route_cache import VIS_DIM
        from .route_data import PREF_PROFILES, VALID_ROUTE_SPLITS
        from .router import parse_choices

        positive = ("shard_size", "pca_dim", "epochs", "batch_size", "lr", "n_boot")
        for key in (*positive, "max_side", "weight_decay", "seed"):
            value = getattr(args, key, 1)
            if not math.isfinite(value) or value < 0 or (key in positive and value == 0):
                parser.error(f"invalid --{key.replace('_', '-')}")
        max_side = getattr(args, "max_side", 0)
        if 0 < max_side < 16:
            parser.error("--max-side must be 0 or >= 16")
        if getattr(args, "pca_dim", 1) > VIS_DIM:
            parser.error(f"--pca-dim must be <= {VIS_DIM}")
        if not 0 <= getattr(args, "dropout", 0) < 1:
            parser.error("--dropout must be in [0, 1)")
        for key in ("alpha_small", "alpha_cat", "delta_family"):
            if not 0 < getattr(args, key, 0.5) < 1:
                parser.error(f"--{key.replace('_', '-')} must be in (0, 1)")
        try:
            if getattr(args, "split_ratios", ""):
                ratios = [float(x) for x in args.split_ratios.split(",")]
                if len(ratios) != 4 or not all(0 <= x <= 1 for x in ratios) or abs(sum(ratios) - 1) > 1e-6:
                    parser.error("invalid --split-ratios")
            if hasattr(args, "seeds"):
                seed_vals = [int(x) for x in args.seeds.split(",")]
                if len(set(seed_vals)) != len(seed_vals) or any(not 0 <= s < 2**64 - 1000 for s in seed_vals):
                    parser.error("invalid --seeds")
            for key, allowed in (("profiles", PREF_PROFILES), ("risk_modes", ("balanced", "strict")),
                                 ("splits", VALID_ROUTE_SPLITS)):
                if getattr(args, key, None) is not None:
                    parse_choices(getattr(args, key), allowed, key)
        except ValueError as exc:
            parser.error(str(exc))
        return

    train = args.cmd.startswith("train-lora-")
    if args.cmd in ("gate-a-7b", "replay-ww-7b", "mine-candidates", "score-queue-7b", "eval-adapters"):
        for key, value in vars(args).items():
            if type(value) in (float, int):
                positive = key in ("top_k", "max_pairs_per_scene", "max_new_tokens") or (
                    key == "limit" and args.cmd == "gate-a-7b"
                )
                if not math.isfinite(value) or value < 0 or (positive and value == 0):
                    parser.error("invalid --" + key.replace("_", "-"))
    else:
        if train:
            positive = ("steps", "rank", "alpha", "lr", "batch_size", "save_every", "beta")
            nonnegative = ("crop", "seed", "safe_weight", "ref_weight", "lift_weight", "drop_weight", "drop_deadband")
        else:
            positive = ("steps", "limit", "candidates", "sigma_scenes", "per_task")
            nonnegative = ("audit_scenes", "crop", "seed", "n_sobol", "n_structured", "board_scenes")
        for key in positive + nonnegative:
            value = getattr(args, key, None)
            if value is None:
                continue
            if (train and not math.isfinite(value)) or value < 0 or (key in positive and value == 0):
                rule = "positive" if key in positive else "nonnegative"
                prefix = "finite and " if train else ""
                parser.error(f"--{key.replace('_', '-')} must be {prefix}{rule}")
        if not 0 <= getattr(args, "confirm_ratio", 0) < 1:
            parser.error("--confirm-ratio must be in [0, 1)")
    crop = getattr(args, "crop", None)
    if crop is not None and 0 < crop < 16:
        parser.error("--crop must be 0 or >= 16")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    _validate_numbers(parser, args)
    if args.cmd in ("route-audit", "route-cache", "train-router", "calibrate-router", "eval-router"):
        opts = {k: v for k, v in vars(args).items() if k != "cmd"}
        if args.cmd == "route-audit":
            from .route_data import audit_route_manifest

            ratios = tuple(float(x) for x in opts.pop("split_ratios").split(",") if x.strip()) or None
            res = audit_route_manifest(**opts, split_ratios=ratios)
        elif args.cmd == "route-cache":
            from .route_cache import build_route_cache

            res = build_route_cache(**opts)
        elif args.cmd == "train-router":
            from .router import train_router

            res = train_router(**opts)
        elif args.cmd == "calibrate-router":
            from .router import calibrate_router

            res = calibrate_router(**opts)
        else:
            from .route_eval import eval_router

            res = eval_router(**opts)
        print(json.dumps(res, indent=2, allow_nan=False))
        return
    if args.cmd == "eval-paired":
        from .eval_paired import eval_paired

        print(json.dumps(eval_paired(**{k: v for k, v in vars(args).items() if k != "cmd"}), indent=2))
        return
    if args.cmd in ("gate-a-7b", "replay-ww-7b", "mine-candidates", "score-queue-7b", "eval-adapters"):
        from .judge_7b import replay_winner_duels_7b, run_gate_a_7b, score_candidate_queue_7b
        from .mine_pairs import mine_candidates

        options = vars(args).copy()
        cmd = options.pop("cmd")
        if cmd == "score-queue-7b":
            result = score_candidate_queue_7b(options.pop("queue"), options.pop("out"), **options)
        elif cmd == "replay-ww-7b":
            result = replay_winner_duels_7b(options.pop("source_dir"), options.pop("out"), **options)
        else:
            options["crop_size"] = options.pop("crop")
            if cmd == "mine-candidates":
                options["adapters"] = [Path(s.strip()) for s in args.adapters.split(",") if s.strip()]
                result = mine_candidates(**options)
            elif cmd == "eval-adapters":
                from .eval_adapters import eval_adapters

                result = eval_adapters(**options)
            else:
                options["exclude_scenes"] = _parse_exclude_scenes(options.pop("exclude_scenes", None))
                result = run_gate_a_7b(**options)
        print(json.dumps(result, indent=2))
        return
    if args.cmd.startswith("train-lora-"):
        from .train_lora import train_lora_light, train_lora_pref

        options = vars(args).copy()
        command = options.pop("cmd")
        trainer = train_lora_light if command == "train-lora-light" else train_lora_pref
        print(json.dumps(trainer(**options), indent=2))
        return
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
    else:
        options = vars(args).copy()
        cmd = options.pop("cmd")
        options["crop_size"] = options.pop("crop")
        options["model_id"] = options.pop("vlm")
        if cmd == "gate-b":
            options["n_candidates"] = options.pop("candidates")
        run = {"bench": run_bench, "gate-a": run_gate_a, "gate-b": run_gate_b}[cmd]
        rep = run(options.pop("manifest"), options.pop("cache"), options.pop("out"), **options)
        if cmd == "bench":
            print(json.dumps(rep, indent=2))
        elif cmd == "gate-a":
            print(json.dumps({"automated_verdict": rep["automated_verdict"], "trap_acc": rep["overall_obvious_trap_accuracy"], "swap_cons": rep["decisive_swap_consistency"], "calls": rep["total_vlm_directional_calls"]}, indent=2))
        else:
            print(json.dumps({"automated_verdict": rep["automated_verdict"], "matchups": rep["head_to_head_matchups"], "flip_rate": rep["unscreened_audit"]["winner_flip_rate"], "calls": rep["actual_vlm_directional_calls"]}, indent=2))


if __name__ == "__main__":
    main()
