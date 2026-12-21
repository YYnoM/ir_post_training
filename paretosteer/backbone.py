"""Frozen InstructIR wrapper (D=11 pure internal steering) and zero-anchored policy.

Strictly read-only with respect to upstream InstructIR/ files. Never mutates or
replaces backbone weights, and never reuses decoder caches across steered actions.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
INSTRUCTIR_ROOT = REPO_ROOT / "InstructIR"

ID_TASKS: Tuple[str, ...] = ("denoising", "deblurring", "deraining", "dehazing", "lol")
ALL_PROMPT_KEYS: Tuple[str, ...] = (*ID_TASKS, "enhancement", "sr", "ambiguous")

D_RES = 4
D_HF = 4
D_SHARED = D_RES + D_HF  # 8 internal controls shared conceptually with U-Net backbones
D_EXT = 3                # 3 InstructIR-only spherical text-tangent controls
D_INTERNAL = D_SHARED + D_EXT  # 11 pure internal controls (zero pixel post-processing)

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


def load_frozen_instructir(
    device: Optional[torch.device | str] = None,
    root: Path = INSTRUCTIR_ROOT,
) -> nn.Module:
    """Strictly load frozen InstructIR-7d in native FP32 eval mode."""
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
    state = torch.load(
        root / "models/im_instructir-7d.pt",
        map_location="cpu",
        weights_only=True,
    )
    net.load_state_dict(state, strict=True)
    net.float().eval().requires_grad_(False)
    if device is not None:
        net = net.to(device)
    return net


def _canonicalize_basis_signs(V: torch.Tensor) -> torch.Tensor:
    """Deterministic sign fix: make largest-magnitude entry of each column positive."""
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
    """Compute centered 5-task SVD top-k orthonormal basis plus Haar random control basis."""
    if prototypes_5.shape != (5, 256):
        raise ValueError(f"Expected (5, 256) ID task prototypes, got {tuple(prototypes_5.shape)}")
    e5 = F.normalize(prototypes_5.float(), p=2, dim=-1)
    centered = e5 - e5.mean(dim=0, keepdim=True)
    _, S, Vh = torch.linalg.svd(centered, full_matrices=False)
    V_svd = _canonicalize_basis_signs(Vh[:rank].T.contiguous())

    # Explained variance over centered 5-task matrix (max rank 4)
    energy = S.square()
    total_energy = energy.sum().clamp_min(1e-12)
    explained_ratio = (energy[:rank] / total_energy).float()

    # Matched Haar random orthonormal basis for mandatory basis ablation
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
    """Measure tangent singular values and sigmoid-saturated ICB Jacobian rank per prompt."""
    V_f = V.float().cpu()
    icbs = list(net.enc_cond) + list(net.dec_cond)
    icb_names = [f"enc_cond.{i}" for i in range(len(net.enc_cond))] + [
        f"dec_cond.{i}" for i in range(len(net.dec_cond))
    ]
    report: Dict[str, Dict[str, object]] = {}
    for key, emb in prototypes.items():
        e = F.normalize(emb.float().cpu().reshape(-1), p=2, dim=0)
        proj = V_f - torch.outer(e, e @ V_f)  # P_e V, shape (256, 3)
        s_tan = torch.linalg.svdvals(proj)
        layer_ranks = {}
        for name, icb in zip(icb_names, icbs, strict=True):
            W = icb.fc.weight.detach().float().cpu()
            b = icb.fc.bias.detach().float().cpu()
            sig = torch.sigmoid(W @ e + b)
            sig_prime = sig * (1.0 - sig)
            J = sig_prime.unsqueeze(1) * (W @ proj)  # diag(sigmoid'(We+b)) W P_e V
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
    """Encode sample prompts on CPU, compute centered 5-task SVD basis, and save cache."""
    _ensure_instructir_path(root)
    from text.models import LMHead, mean_pooling
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(encoder, revision=revision)
    lang_model = AutoModel.from_pretrained(encoder, revision=revision).cpu().eval()

    head = LMHead(384, 256, 7)
    lm_state = torch.load(
        root / "models/lm_instructir-7d.pt",
        map_location="cpu",
        weights_only=True,
    )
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
        "V_svd": svd_info["V_svd"],
        "V_rand": svd_info["V_rand"],
        "singular_values": svd_info["singular_values"],
        "explained_variance_ratio": svd_info["explained_variance_ratio"],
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


def spherical_steer(
    e: torch.Tensor,
    a_txt: torch.Tensor,
    V: torch.Tensor,
    r_max: float = 0.6,
) -> torch.Tensor:
    """Guarded FP32 spherical exponential map on unit sphere S^255.

    Properties:
      - Bit-exact e_new == e when a_txt == 0 (zero normalization drift).
      - Strictly unit norm ||e_new||_2 == 1.
      - Bounded angular displacement r_eff = r_max * tanh(r / r_max) < r_max.
      - Zero division by ||v|| and zero backward NaN at v == 0.
    """
    orig_dtype = e.dtype
    with torch.amp.autocast(device_type=e.device.type, enabled=False):
        e_f = e.float()
        a_f = a_txt.float()
        V_f = V.float().to(device=e.device)

        u_vec = a_f @ V_f.T  # (B, 256)
        v = u_vec - (u_vec * e_f).sum(dim=-1, keepdim=True) * e_f  # exact tangent <v, e> = 0
        r_sq = (v * v).sum(dim=-1, keepdim=True)  # (B, 1)

        small = r_sq < 1e-8
        # Guard BEFORE sqrt so discarded branch never sees 0 in forward or backward
        r_safe = torch.sqrt(torch.where(small, torch.ones_like(r_sq), r_sq))
        scale = torch.where(
            small,
            1.0 - r_sq / (3.0 * r_max * r_max),
            (r_max * torch.tanh(r_safe / r_max)) / r_safe,
        )
        v_scaled = scale * v
        r_eff_sq = (scale * scale) * r_sq
        r_eff_safe = torch.sqrt(torch.where(small, torch.ones_like(r_eff_sq), r_eff_sq))

        c_term = torch.where(
            small,
            1.0 - 0.5 * r_eff_sq + (1.0 / 24.0) * r_eff_sq * r_eff_sq,
            torch.cos(r_eff_safe),
        )
        s_term = torch.where(
            small,
            1.0 - (1.0 / 6.0) * r_eff_sq + (1.0 / 120.0) * r_eff_sq * r_eff_sq,
            torch.sinc(r_eff_safe / math.pi),
        )
        e_steered = c_term * e_f + s_term * v_scaled
    return e_steered.to(orig_dtype)


class SteeredInstructIR(nn.Module):
    """Pure internal feature-steered wrapper over frozen InstructIR (D=11).

    Action vector a in (-1, +1)^11:
      - a[:, 0:4]:  paired scale residual gains on enc_cond[s] & dec_cond[3 - s]
                    out = icb(x, e_new); x = out + (0.5 * a_res) * (out - x)
      - a[:, 4:8]:  high-frequency skip gains via replicate-padded 3x3 binomial filter
                    skip = skip + (0.5 * a_hf) * (skip - low)  (skip_low = 1.0 locked)
      - a[:, 8:11]: spherical tangent text steering on persisted 256x3 basis V
    """

    def __init__(
        self,
        backbone: nn.Module,
        text_basis: torch.Tensor,
        res_scale: float = 0.5,
        hf_scale: float = 0.5,
        r_max: float = 0.6,
    ) -> None:
        super().__init__()
        if text_basis.shape != (256, D_EXT):
            raise ValueError(f"Expected text_basis shape (256, {D_EXT}), got {tuple(text_basis.shape)}")
        self.backbone = backbone.eval().requires_grad_(False)
        self.register_buffer("text_basis", text_basis.float().clone())
        k2d = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ) / 16.0
        self.register_buffer("binomial_kernel", k2d.view(1, 1, 3, 3))
        self.res_scale = float(res_scale)
        self.hf_scale = float(hf_scale)
        self.r_max = float(r_max)

    def _hf_skip(self, skip: torch.Tensor, a_hf_s: torch.Tensor) -> torch.Tensor:
        """Apply locked-low-frequency HF modulation; exact identity when a_hf_s == 0."""
        g = (self.hf_scale * a_hf_s).reshape(-1, 1, 1, 1).to(skip.dtype)
        # Fast exact zero skip when entire batch has zero HF gain at this scale
        if not a_hf_s.requires_grad and bool((a_hf_s == 0).all().item()):
            return skip
        C = skip.shape[1]
        kernel = self.binomial_kernel.to(device=skip.device, dtype=skip.dtype).expand(C, 1, 3, 3)
        pad = F.pad(skip, (1, 1, 1, 1), mode="replicate")
        low = F.conv2d(pad, kernel, groups=C)
        high = skip - low
        return skip + g * high

    def _steered_icb(
        self,
        icb: nn.Module,
        x: torch.Tensor,
        txtembd: torch.Tensor,
        a_res_s: torch.Tensor,
    ) -> torch.Tensor:
        """Scale exact net ICB residual (out - x) without double-adding x."""
        out = icb(x, txtembd)
        if not a_res_s.requires_grad and bool((a_res_s == 0).all().item()):
            return out
        g = (self.res_scale * a_res_s).reshape(-1, 1, 1, 1).to(out.dtype)
        return out + g * (out - x)

    def forward(
        self,
        inp: torch.Tensor,
        txtembd: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if inp.ndim != 4 or inp.shape[1] != 3:
            raise ValueError(f"Expected inp shape (B, 3, H, W), got {tuple(inp.shape)}")
        B, _, H, W = inp.shape

        if txtembd.ndim == 1:
            txtembd = txtembd.unsqueeze(0).expand(B, -1)
        elif txtembd.ndim == 2 and txtembd.shape[0] == 1 and B > 1:
            txtembd = txtembd.expand(B, -1)
        if txtembd.shape != (B, 256):
            raise ValueError(f"Expected txtembd shape ({B}, 256), got {tuple(txtembd.shape)}")

        if action is None:
            return self.backbone(inp, txtembd)
        if action.ndim == 1:
            action = action.unsqueeze(0).expand(B, -1)
        if action.shape != (B, D_INTERNAL):
            raise ValueError(f"Expected action shape ({B}, {D_INTERNAL}), got {tuple(action.shape)}")

        # Explicit exact bypass when entire batch has zero action and no grad needed
        if not action.requires_grad and bool((action == 0).all().item()):
            return self.backbone(inp, txtembd)

        a_res = action[:, 0:4]
        a_hf = action[:, 4:8]
        a_txt = action[:, 8:11]

        e_steered = spherical_steer(txtembd, a_txt, self.text_basis, r_max=self.r_max)

        net = self.backbone
        padded = net.check_image_size(inp)
        x = net.intro(padded)
        encs: List[torch.Tensor] = []

        for s, (encoder, enc_mod, down) in enumerate(
            zip(net.encoders, net.enc_cond, net.downs, strict=True)
        ):
            x = encoder(x)
            x = self._steered_icb(enc_mod, x, e_steered, a_res[:, s])
            encs.append(x)
            x = down(x)

        x = net.middle_blks(x)

        for j, (decoder, up, enc_skip, dec_mod) in enumerate(
            zip(net.decoders, net.ups, reversed(encs), net.dec_cond, strict=True)
        ):
            scale_idx = 3 - j  # dec_cond[0] pairs with enc_cond[3] (256ch) down to dec_cond[3] <-> enc_cond[0] (32ch)
            skip_mod = self._hf_skip(enc_skip, a_hf[:, scale_idx])
            x = up(x)
            x = x + skip_mod
            x = decoder(x)
            x = self._steered_icb(dec_mod, x, e_steered, a_res[:, scale_idx])

        x = net.ending(x)
        x = x + padded
        return x[:, :, :H, :W]


class StandaloneImageEncoder(nn.Module):
    """Deterministic lightweight image encoder Phi_img(x) with zero Dropout/BatchNorm.

    Downsamples input x to a fixed 128x128 spatial grid before feature extraction so
    deployment overhead stays bounded even on high-resolution inputs.
    """

    def __init__(self, out_dim: int = 128, grid_size: int = 128) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        # 64 mean + 64 std + 6 global low-level summary stats = 134 -> out_dim
        self.proj = nn.Sequential(
            nn.Linear(64 * 2 + 6, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_small = F.interpolate(
            x.float(),
            size=(self.grid_size, self.grid_size),
            mode="bilinear",
            align_corners=False,
        )
        feat = self.conv(x_small)
        mu = feat.mean(dim=(-2, -1))
        sd = feat.std(dim=(-2, -1), unbiased=False)

        # Compact global luma / contrast / RGB stats computed at fixed 128x128 grid
        y = 0.2126 * x_small[:, 0] + 0.7152 * x_small[:, 1] + 0.0722 * x_small[:, 2]
        y_mean = y.mean(dim=(-2, -1)).unsqueeze(-1)
        y_std = y.std(dim=(-2, -1), unbiased=False).unsqueeze(-1)
        y = y[:, :y.shape[-2] // 2 * 2, :y.shape[-1] // 2 * 2]
        hh = 0.5 * (y[:, 0::2, 0::2] - y[:, 0::2, 1::2] - y[:, 1::2, 0::2] + y[:, 1::2, 1::2])
        hf_mad = (hh.abs().flatten(1).median(dim=1, keepdim=True).values / 0.6745
                  if hh.numel() else torch.zeros_like(y_mean))
        rgb_mean = x_small.mean(dim=(-2, -1))  # (B, 3)

        vec = torch.cat([mu, sd, y_mean, y_std, hf_mad, rgb_mean], dim=-1)
        return self.proj(vec)


class ZeroAnchoredPolicy(nn.Module):
    """Deterministic zero-anchored preference steering policy.

    z(x, e, u) = g_theta(Phi_img(x), e, u) - g_theta(Phi_img(x), e, 0)
    a(x, e, u) = tanh(z(x, e, u))

    Contains ZERO Dropout and ZERO BatchNorm so u = 0 cancels bit-exact during both
    training and deployment.
    """

    def __init__(
        self,
        action_dim: int = D_INTERNAL,
        text_dim: int = 256,
        img_dim: int = 128,
        hidden_dim: int = 256,
        use_image: bool = True,
        use_text: bool = True,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.use_image = use_image
        self.use_text = use_text
        self.img_encoder = StandaloneImageEncoder(out_dim=img_dim) if use_image else None
        in_dim = 3 + (img_dim if use_image else 0) + (text_dim if use_text else 0)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        # Small near-zero output initialization for smooth early exploration
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.mlp[-1].bias)

    def _raw_logits(
        self,
        s_img: Optional[torch.Tensor],
        txtembd: Optional[torch.Tensor],
        u: torch.Tensor,
    ) -> torch.Tensor:
        parts: List[torch.Tensor] = [u.float()]
        if self.use_image:
            assert s_img is not None
            parts.append(s_img)
        if self.use_text:
            assert txtembd is not None
            parts.append(txtembd.float())
        return self.mlp(torch.cat(parts, dim=-1))

    def logits(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        txtembd: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = x.shape[0]
        if u.ndim == 1:
            u = u.unsqueeze(0).expand(B, -1)
        if txtembd is not None and txtembd.ndim == 1:
            txtembd = txtembd.unsqueeze(0).expand(B, -1)
        s_img = self.img_encoder(x) if self.use_image and self.img_encoder is not None else None
        u_zero = torch.zeros_like(u)
        return self._raw_logits(s_img, txtembd, u) - self._raw_logits(s_img, txtembd, u_zero)

    def forward(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        txtembd: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return torch.tanh(self.logits(x, u, txtembd))
