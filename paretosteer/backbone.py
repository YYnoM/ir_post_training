from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
INSTRUCTIR_ROOT = REPO_ROOT / "InstructIR"

ID_TASKS: Tuple[str, ...] = ("denoising", "deblurring", "deraining", "dehazing", "lol")
ALL_PROMPT_KEYS: Tuple[str, ...] = (*ID_TASKS, "enhancement", "sr", "ambiguous")
D_EXT = 3

UPSTREAM_ASSET_FILES: Tuple[str, ...] = (
    "configs/eval5d.yml",
    "models/im_instructir-7d.pt",
    "models/lm_instructir-7d.pt",
    "text/sample_prompts.json",
    "models/instructir.py",
    "models/nafnet.py",
    "models/nafnet_utils.py",
    "text/models.py",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assets_sha256(root: Path = INSTRUCTIR_ROOT) -> Dict[str, str]:
    return {rel: sha256_file(root / rel) for rel in UPSTREAM_ASSET_FILES}


def _ensure_instructir_path(root: Path = INSTRUCTIR_ROOT) -> None:
    root = Path(root).resolve()
    loaded = sys.modules.get("models")
    if loaded is not None and root / "models" not in map(Path, getattr(loaded, "__path__", ())):
        raise ImportError(f"models already imported from a different root than {root}")
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def load_frozen_instructir(device: Optional[torch.device | str] = None, root: Path = INSTRUCTIR_ROOT) -> nn.Module:
    _ensure_instructir_path(root)
    from models.instructir import create_model

    cfg = yaml.safe_load((root / "configs/eval5d.yml").read_text(encoding="utf8"))["model"]
    net = create_model(
        input_channels=cfg["in_ch"],
        width=cfg["width"],
        enc_blks=cfg["enc_blks"],
        middle_blk_num=cfg["middle_blk_num"],
        dec_blks=cfg["dec_blks"],
        txtdim=cfg["textdim"],
    )
    state = torch.load(root / "models/im_instructir-7d.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    net.float().eval().requires_grad_(False)
    if device is not None:
        net = net.to(device)
    return net


def _canonicalize_basis_signs(V: torch.Tensor) -> torch.Tensor:
    V = V.clone()
    for col in range(V.shape[1]):
        idx = int(V[:, col].abs().argmax().item())
        if V[idx, col].item() < 0:
            V[:, col] = -V[:, col]
    return V


def build_centered_svd_basis(
    prototypes_5: torch.Tensor,
    rank: int = D_EXT,
    seed: int = 1337,
) -> Dict[str, torch.Tensor]:
    if prototypes_5.shape != (5, 256):
        raise ValueError(f"Expected (5, 256) ID task prototypes, got {tuple(prototypes_5.shape)}")
    e5 = F.normalize(prototypes_5.float(), p=2, dim=-1)
    centered = e5 - e5.mean(dim=0, keepdim=True)
    _, S, Vh = torch.linalg.svd(centered, full_matrices=False)
    V_svd = _canonicalize_basis_signs(Vh[:rank].T.contiguous())

    energy = S.square()
    total_energy = energy.sum().clamp_min(1e-12)
    explained_ratio = (energy[:rank] / total_energy).float()

    rng = torch.Generator(device="cpu").manual_seed(seed)
    G = torch.randn((256, rank), generator=rng, dtype=torch.float32)
    Q, R = torch.linalg.qr(G, mode="reduced")
    d_sign = torch.sign(torch.diag(R))
    d_sign = torch.where(d_sign == 0, torch.ones_like(d_sign), d_sign)
    V_rand = _canonicalize_basis_signs((Q * d_sign.unsqueeze(0)).contiguous())

    return {
        "V_svd": V_svd,
        "V_rand": V_rand,
        "singular_values": S.float(),
        "explained_variance_ratio": explained_ratio,
        "explained_variance_cum": explained_ratio.sum(),
    }


@torch.no_grad()
def tangent_diagnostics(
    net: nn.Module,
    prototypes: Dict[str, torch.Tensor],
    V: torch.Tensor,
) -> Dict[str, Dict[str, object]]:
    V_f = V.float().cpu()
    icbs = list(net.enc_cond) + list(net.dec_cond)
    icb_names = [f"enc_cond.{i}" for i in range(len(net.enc_cond))] + [
        f"dec_cond.{i}" for i in range(len(net.dec_cond))
    ]
    report: Dict[str, Dict[str, object]] = {}
    for key, emb in prototypes.items():
        e = F.normalize(emb.float().cpu().reshape(-1), p=2, dim=0)
        proj = V_f - torch.outer(e, e @ V_f)
        s_tan = torch.linalg.svdvals(proj)
        layer_ranks = {}
        for name, icb in zip(icb_names, icbs, strict=True):
            W = icb.fc.weight.detach().float().cpu()
            b = icb.fc.bias.detach().float().cpu()
            sig = torch.sigmoid(W @ e + b)
            sig_prime = sig * (1.0 - sig)
            J = sig_prime.unsqueeze(1) * (W @ proj)
            sv = torch.linalg.svdvals(J)
            p = sv.square()
            p_sum = p.sum().clamp_min(1e-12)
            p_norm = (p / p_sum).clamp_min(1e-12)
            eff_rank = float(torch.exp(-(p_norm * p_norm.log()).sum()).item())
            layer_ranks[name] = {
                "fro_norm": float(sv.square().sum().sqrt().item()),
                "singular_values": [float(v) for v in sv.tolist()],
                "effective_rank": eff_rank,
            }
        report[key] = {
            "tangent_singular_values": [float(v) for v in s_tan.tolist()],
            "tangent_sigma_min": float(s_tan.min().item()),
            "icb_jacobians": layer_ranks,
        }
    return report


@torch.no_grad()
def build_text_cache(
    dest: Path,
    encoder: str = "TaylorAI/bge-micro-v2",
    revision: Optional[str] = None,
    seed: int = 1337,
    root: Path = INSTRUCTIR_ROOT,
) -> Path:
    _ensure_instructir_path(root)
    from text.models import LMHead, mean_pooling
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(encoder, revision=revision)
    lang_model = AutoModel.from_pretrained(encoder, revision=revision).cpu().eval()

    head = LMHead(384, 256, 7)
    lm_state = torch.load(root / "models/lm_instructir-7d.pt", map_location="cpu", weights_only=True)
    head.load_state_dict(lm_state, strict=True)
    head.float().eval().requires_grad_(False)

    prompts = json.loads((root / "text/sample_prompts.json").read_text(encoding="utf8"))
    vectors: Dict[str, torch.Tensor] = {}
    prototypes: Dict[str, torch.Tensor] = {}
    for key in ALL_PROMPT_KEYS:
        inputs = tokenizer(prompts[key], return_tensors="pt", padding=True, truncation=True)
        pooled = mean_pooling(lang_model(**inputs), inputs["attention_mask"])
        embd, _ = head(F.normalize(pooled, p=2, dim=1))
        vectors[key] = embd.float().cpu()
        prototypes[key] = F.normalize(embd.float().cpu().mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)

    e5 = torch.stack([prototypes[k] for k in ID_TASKS], dim=0)
    svd_info = build_centered_svd_basis(e5, rank=D_EXT, seed=seed)

    net = load_frozen_instructir(device="cpu", root=root)
    diag_svd = tangent_diagnostics(net, prototypes, svd_info["V_svd"])
    diag_rand = tangent_diagnostics(net, prototypes, svd_info["V_rand"])

    payload = {
        "prototypes": prototypes,
        "vectors": vectors,
        "id_tasks": list(ID_TASKS),
        "all_keys": list(ALL_PROMPT_KEYS),
        "prompts": prompts,
        **svd_info,
        "explained_variance_cum": float(svd_info["explained_variance_cum"].item()),
        "tangent_diagnostics_svd": diag_svd,
        "tangent_diagnostics_rand": diag_rand,
        "assets": assets_sha256(root),
        "encoder": encoder,
        "revision": getattr(lang_model.config, "_commit_hash", None) or revision,
        "seed": seed,
        "dtype": "float32",
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(dest)
    return dest


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if not torch.cuda.is_available():
            return torch.device("cpu")
        dev = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")
    else:
        if device_str.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        dev = torch.device(device_str)
    if dev.type == "cuda":
        if dev.index is not None and dev.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device_str} out of range (visible={torch.cuda.device_count()})")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return dev


def load_text_cache(cache_path: Path) -> Dict[str, object]:
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    if "V_svd" not in payload or "prototypes" not in payload:
        raise ValueError(f"Invalid text cache (missing V_svd/prototypes): {cache_path}")
    return payload
