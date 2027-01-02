from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .backbone import build_text_cache
from .data import prepare_manifest_from_dir

_ROUTE_CMDS = ("route-audit", "route-cache", "train-router", "calibrate-router", "eval-router")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m paretosteer", description="ParetoSteer LoRA Post-Training & Risk-Aware Routing CLI")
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

    check = sub.add_parser("check-pyiqa-cache", help="Prepare or verify offline pyiqa weight cache")
    check.add_argument("--models", default="liqe,maniqa-pipal,musiq,topiq_nr")
    check.add_argument("--device", default="cpu")
    mode = check.add_mutually_exclusive_group(required=True)
    for flag in ("prepare", "offline"):
        mode.add_argument("--" + flag, action="store_true")

    from .losses import LIGHT_OBJECTIVES
    from .train_lora import PREF_LOSSES

    for mode_name in ("light", "pref"):
        train = sub.add_parser("train-lora-" + mode_name)
        for flag in ("manifest", "cache", "out"):
            train.add_argument("--" + flag, type=Path, required=True)
        train.add_argument("--device", default="cuda")
        train.add_argument("--use-checkpoint", action="store_true")
        for flag, default in (("crop", 256), ("steps", 300), ("batch-size", 4),
                              ("rank", 8), ("save-every", 100), ("seed", 2026)):
            train.add_argument("--" + flag, type=int, default=default)
        train.add_argument("--alpha", type=float, default=8.0)
        train.add_argument("--lr", type=float, default=None if mode_name == "light" else 1e-4)
        train.add_argument("--safe-weight", type=float, default=None if mode_name == "light" else 2.0)
        train.add_argument("--ref-weight", type=float, default=None if mode_name == "light" else 0.05)
        if mode_name == "light":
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

    evaluate = sub.add_parser("eval-adapters", help="Compare LoRA outputs with the frozen baseline on held-out splits")
    evaluate.add_argument("--adapters", nargs="+", required=True, help="Comma- or space-separated [name=]path entries")
    evaluate.add_argument("--splits", default="dev,confirm")
    evaluate.add_argument("--pyiqa-models", default="maniqa-pipal,musiq,topiq_nr", help="Optional offline IQA models, empty to disable")
    evaluate.add_argument("--require-all-iqa", action="store_true")
    evaluate.add_argument("--no-blind-audit", dest="blind_audit", action="store_false")
    evaluate.add_argument("--crop", type=int, default=256)
    evaluate.add_argument("--limit", type=int, default=0)
    evaluate.add_argument("--seed", type=int, default=2026)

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

    for command in (evaluate, paired):
        for name in ("manifest", "cache", "out"):
            command.add_argument("--" + name, type=Path, required=True)
        command.add_argument("--device", default="cuda")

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


def _validate_numbers(parser, args):
    if args.cmd in _ROUTE_CMDS:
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
    if args.cmd == "eval-adapters":
        for key, value in vars(args).items():
            if type(value) in (float, int) and (not math.isfinite(value) or value < 0):
                parser.error("invalid --" + key.replace("_", "-"))
    else:
        positive = ("steps", "rank", "alpha", "lr", "batch_size", "save_every", "beta") if train else ("per_task",)
        nonnegative = (
            ("crop", "seed", "safe_weight", "ref_weight", "lift_weight", "drop_weight", "drop_deadband")
            if train
            else ("seed",)
        )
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
    if args.cmd in _ROUTE_CMDS:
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
    elif args.cmd == "eval-paired":
        from .eval_paired import eval_paired

        print(json.dumps(eval_paired(**{k: v for k, v in vars(args).items() if k != "cmd"}), indent=2))
    elif args.cmd == "eval-adapters":
        from .eval_adapters import eval_adapters

        opts = {k: v for k, v in vars(args).items() if k != "cmd"}
        opts["crop_size"] = opts.pop("crop")
        print(json.dumps(eval_adapters(**opts), indent=2))
    elif args.cmd.startswith("train-lora-"):
        from .train_lora import train_lora_light, train_lora_pref

        opts = {k: v for k, v in vars(args).items() if k != "cmd"}
        trainer = train_lora_light if args.cmd == "train-lora-light" else train_lora_pref
        print(json.dumps(trainer(**opts), indent=2))
    elif args.cmd == "check-pyiqa-cache":
        from .check_pyiqa_cache import check_cache

        print(json.dumps(check_cache(args.models, args.device, args.offline), indent=2))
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


if __name__ == "__main__":
    main()
