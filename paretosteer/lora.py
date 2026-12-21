"""Mergeable pointwise adapters for InstructIR."""

import math
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .backbone import assets_sha256

_gate = ContextVar("rank_gate", default=None)
_ROOTS = ("middle_blks", "decoders", "dec_cond")


def _run(module, gate, *args):
    token = _gate.set(gate)
    try:
        return module(*args)
    finally:
        _gate.reset(token)


class _Checkpoint(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        if self.training and torch.is_grad_enabled():
            # Replay the same gate during backward, after the outer context exits.
            return checkpoint(_run, self.block, _gate.get(), x, use_reentrant=False)
        return self.block(x)


class LoRAConv1x1(nn.Module):
    def __init__(self, base, rank=8, alpha=8.0, dropout=0.0):
        super().__init__()
        assert base.kernel_size == (1, 1) and base.groups == 1
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.dropout = nn.Dropout2d(dropout) if dropout else nn.Identity()
        self.lora_a = nn.Conv2d(base.in_channels, rank, 1, bias=False).to(base.weight)
        self.lora_b = nn.Conv2d(
            rank,
            base.out_channels,
            1,
            stride=base.stride,
            padding=base.padding,
            padding_mode=base.padding_mode,
            bias=False,
        ).to(base.weight)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x, gate=None):
        h = self.lora_a(self.dropout(x))
        if gate is None:
            gate = _gate.get()
        if gate is not None:
            h = h * gate.to(h)
        return self.base(x) + self.scale * self.lora_b(h)

    @torch.no_grad()
    def merged_conv(self, gate_1d=None):
        orig_dtype = self.base.weight.dtype
        conv = deepcopy(self.base).float()
        a = self.lora_a.weight.float().flatten(1)
        if gate_1d is not None:
            a = a * gate_1d.to(a).reshape(-1, 1)
        conv.weight.add_(
            (self.lora_b.weight.float().flatten(1) @ a).reshape_as(conv.weight),
            alpha=self.scale,
        )
        return conv.to(dtype=orig_dtype)


class PreferenceLoRAGate(nn.Module):
    def __init__(self, pref_dim, rank=8, hidden_dim=32):
        super().__init__()
        self.pref_dim = pref_dim
        self.net = nn.Sequential(
            nn.Linear(pref_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, rank)
        )

    def forward(self, u):
        u = u.to(self.net[0].weight)
        g = self.net(u)
        g = (
            u + u * (1 - u) * g
            if self.pref_dim == 1
            else g - self.net(torch.zeros_like(u))
        )
        return g[:, :, None, None]


def _unwrap(model):
    for name, m in list(model.named_modules()):
        if isinstance(m, _Checkpoint):
            model.set_submodule(name, m.block)


class LoRAInstructIR(nn.Module):
    def __init__(
        self,
        backbone,
        rank=8,
        alpha=8.0,
        dropout=0.0,
        use_checkpoint=False,
        target_roots=_ROOTS,
        target_modules=("conv1", "conv3", "conv4", "conv5"),
        pref_dim=None,
    ):
        super().__init__()
        self.backbone = deepcopy(backbone).requires_grad_(False)
        self.pref_gate = (
            PreferenceLoRAGate(pref_dim, rank).to(next(backbone.parameters()))
            if pref_dim
            else None
        )
        self.config = dict(
            rank=rank,
            alpha=alpha,
            target_roots=tuple(target_roots),
            target_modules=tuple(target_modules),
            pref_dim=pref_dim,
            assets_sha256=assets_sha256(),
        )
        for name, m in list(self.backbone.named_modules()):
            root = name.split(".")[0]
            if type(m).__name__ != "NAFBlock" or root not in target_roots:
                continue
            for key in target_modules:
                setattr(m, key, LoRAConv1x1(getattr(m, key), rank, alpha, dropout))
            if use_checkpoint:
                self.backbone.set_submodule(name, _Checkpoint(m))

    def forward(self, inp, txtembd, pref_u=None):
        gate = (
            self.pref_gate(pref_u)
            if self.pref_gate is not None and pref_u is not None
            else None
        )
        return _run(self.backbone, gate, inp, txtembd)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def num_trainable_params(self):
        return sum(p.numel() for p in self.trainable_parameters())

    def num_total_params(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def export_merged_backbone(self, pref_u_fixed=None):
        model = deepcopy(self.backbone)
        _unwrap(model)
        gate = None
        if pref_u_fixed is not None:
            gate = self.pref_gate(
                torch.as_tensor(pref_u_fixed).reshape(1, -1)
            ).flatten()
        for name, m in list(model.named_modules()):
            if isinstance(m, LoRAConv1x1):
                model.set_submodule(name, m.merged_conv(gate))
        return model.eval()

    def _adapter(self):
        # Canonical names independent of checkpoint wrappers.
        state = {}

        def visit(module, prefix):
            if isinstance(module, _Checkpoint):
                visit(module.block, prefix)
                return
            if isinstance(module, LoRAConv1x1):
                state[prefix + "lora_a.weight"] = module.lora_a.weight
                state[prefix + "lora_b.weight"] = module.lora_b.weight
                return
            if isinstance(module, PreferenceLoRAGate):
                state.update({prefix + k: p for k, p in module.named_parameters()})
                return
            for name, m in module.named_children():
                visit(m, prefix + name + ".")

        visit(self, "")
        return state

    def save_adapter(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            dict(
                config=self.config,
                state_dict={k: v.detach().cpu() for k, v in self._adapter().items()},
            ),
            tmp,
        )
        tmp.replace(path)

    @torch.no_grad()
    def load_adapter(self, path, map_location="cpu", allow_pref_upgrade=False):
        data = torch.load(path, map_location=map_location, weights_only=True)
        state = self._adapter()
        cfg_in = data["config"]
        sd_in = data["state_dict"]
        if allow_pref_upgrade and cfg_in.get("pref_dim") is None and self.config.get("pref_dim") is not None:
            for k in ("rank", "alpha", "target_roots", "target_modules", "assets_sha256"):
                if cfg_in.get(k) != self.config.get(k):
                    raise ValueError(f"Adapter config mismatch on '{k}'")
            target_keys = {k for k in state if not k.startswith("pref_gate.")}
            if target_keys != sd_in.keys():
                raise ValueError("Adapter LoRA keys mismatch during preference upgrade")
            if any(state[k].shape != sd_in[k].shape for k in target_keys):
                raise ValueError("Adapter tensor shape mismatch during preference upgrade")
            for k in target_keys:
                state[k].copy_(sd_in[k])
            return
        if cfg_in != self.config or state.keys() != sd_in.keys():
            raise ValueError("Adapter configuration or keys mismatch")
        if any(p.shape != sd_in[k].shape for k, p in state.items()):
            raise ValueError("Adapter tensor shape mismatch")
        for k, p in state.items():
            p.copy_(sd_in[k])
