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
_MODULES = ("conv1", "conv3", "conv4", "conv5")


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
            rank, base.out_channels, 1, stride=base.stride,
            padding=base.padding, padding_mode=base.padding_mode, bias=False,
        ).to(base.weight)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x, gate=None):
        h = self.lora_a(self.dropout(x))
        gate = _gate.get() if gate is None else gate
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
        conv.weight.add_((self.lora_b.weight.float().flatten(1) @ a).reshape_as(conv.weight), alpha=self.scale)
        return conv.to(dtype=orig_dtype)


class PreferenceLoRAGate(nn.Module):
    def __init__(self, pref_dim, rank=8, hidden_dim=32):
        super().__init__()
        self.pref_dim = pref_dim
        self.net = nn.Sequential(nn.Linear(pref_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, rank))

    def forward(self, u):
        weight = self.net[0].weight
        u = torch.as_tensor(u, device=weight.device, dtype=weight.dtype)
        if u.ndim < 2:
            u = u.reshape(-1, 1) if self.pref_dim == 1 else u.reshape(1, -1)
        if u.ndim != 2 or u.size(1) != self.pref_dim or not u.numel() or not torch.isfinite(u).all():
            raise ValueError(f"Expected finite preferences with pref_dim={self.pref_dim}")
        g = self.net(u)
        g = u + u * (1 - u) * g if self.pref_dim == 1 else g - self.net(torch.zeros_like(u))
        return g[:, :, None, None]


class LoRAInstructIR(nn.Module):
    def __init__(
        self, backbone, rank=8, alpha=8.0, dropout=0.0, use_checkpoint=False,
        target_roots=_ROOTS, target_modules=_MODULES, pref_dim=None,
    ):
        super().__init__()
        self.backbone = deepcopy(backbone).requires_grad_(False)
        self.pref_gate = PreferenceLoRAGate(pref_dim, rank).to(next(backbone.parameters())) if pref_dim else None
        self.config = dict(
            rank=rank, alpha=alpha, target_roots=tuple(target_roots),
            target_modules=tuple(target_modules), pref_dim=pref_dim, assets_sha256=assets_sha256(),
        )
        for name, m in list(self.backbone.named_modules()):
            if type(m).__name__ != "NAFBlock" or name.partition(".")[0] not in self.config["target_roots"]:
                continue
            for key in self.config["target_modules"]:
                setattr(m, key, LoRAConv1x1(getattr(m, key), rank, alpha, dropout))
            if use_checkpoint:
                self.backbone.set_submodule(name, _Checkpoint(m))

    def forward(self, inp, txtembd, pref_u=None):
        if self.pref_gate is not None and pref_u is None:
            raise ValueError("pref_u is required for a preference-gated adapter")
        if pref_u is not None and self.pref_gate is None:
            raise ValueError("pref_u requires a preference-gated adapter")
        gate = self.pref_gate(pref_u) if self.pref_gate is not None else None
        if gate is not None and gate.size(0) not in (1, inp.size(0)):
            raise ValueError("Preference batch size mismatch")
        return _run(self.backbone, gate, inp, txtembd)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def num_trainable_params(self):
        return sum(p.numel() for p in self.trainable_parameters())

    def num_total_params(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def export_merged_backbone(self, pref_u_fixed=None):
        if self.pref_gate is not None and pref_u_fixed is None:
            raise ValueError("pref_u_fixed is required for a preference-gated adapter")
        if pref_u_fixed is not None and self.pref_gate is None:
            raise ValueError("pref_u_fixed requires a preference-gated adapter")
        model = deepcopy(self.backbone)
        for name, m in list(model.named_modules()):
            if isinstance(m, _Checkpoint):
                model.set_submodule(name, m.block)
        gate = self.pref_gate(torch.as_tensor(pref_u_fixed).reshape(1, -1)).flatten() if pref_u_fixed is not None else None
        for name, m in list(model.named_modules()):
            if isinstance(m, LoRAConv1x1):
                model.set_submodule(name, m.merged_conv(gate))
        return model.eval()

    def _adapter(self):
        state = {}

        def visit(module, prefix):
            if isinstance(module, _Checkpoint):
                visit(module.block, prefix)
            elif isinstance(module, LoRAConv1x1):
                state[prefix + "lora_a.weight"] = module.lora_a.weight
                state[prefix + "lora_b.weight"] = module.lora_b.weight
            elif isinstance(module, PreferenceLoRAGate):
                state.update({prefix + k: p for k, p in module.named_parameters()})
            else:
                for name, m in module.named_children():
                    visit(m, prefix + name + ".")

        visit(self, "")
        return state

    def save_adapter(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(dict(config=self.config, state_dict={k: v.detach().cpu() for k, v in self._adapter().items()}), tmp)
        tmp.replace(path)

    @torch.no_grad()
    def load_adapter(self, path, map_location="cpu", allow_pref_upgrade=False):
        data = torch.load(path, map_location=map_location, weights_only=True)
        state, cfg_in, sd_in = self._adapter(), data["config"], data["state_dict"]
        upgrade = allow_pref_upgrade and cfg_in.get("pref_dim") is None and self.config.get("pref_dim") is not None
        if upgrade:
            if any(cfg_in.get(k) != self.config.get(k) for k in ("rank", "alpha", "target_roots", "target_modules", "assets_sha256")):
                raise ValueError("Adapter config mismatch during preference upgrade")
            keys = {k for k in state if not k.startswith("pref_gate.")}
        else:
            if cfg_in != self.config:
                raise ValueError("Adapter configuration mismatch")
            keys = set(state)
        if keys != sd_in.keys() or any(state[k].shape != sd_in[k].shape for k in keys):
            raise ValueError("Adapter keys or tensor shapes mismatch")
        for k in keys:
            state[k].copy_(sd_in[k])


@torch.no_grad()
def compose_lora_backbone(base, weighted_paths, device=None):
    """Merge ungated explorer deltas, rounding only once to the backbone dtype."""
    weighted_paths = tuple(weighted_paths)
    if not weighted_paths:
        raise ValueError("Expected at least one adapter")
    digest = assets_sha256()
    targets = {
        f"backbone.{name}.{key}": getattr(block, key)
        for name, block in base.named_modules()
        if type(block).__name__ == "NAFBlock" and name.partition(".")[0] in _ROOTS
        for key in _MODULES
    }
    if not targets:
        raise ValueError("No LoRA targets in backbone")
    keys = {f"{name}.lora_{side}.weight" for name in targets for side in ("a", "b")}
    parts = []
    for weight, path in weighted_paths:
        data = torch.load(path, map_location="cpu", weights_only=True)
        cfg, state = data["config"], data["state_dict"]
        rank, alpha = cfg.get("rank"), cfg.get("alpha")
        if (
            cfg.get("assets_sha256") != digest or cfg.get("target_roots") != _ROOTS
            or cfg.get("target_modules") != _MODULES or cfg.get("pref_dim", False) is not None
            or type(rank) is not int or rank <= 0 or not isinstance(alpha, (int, float))
            or not math.isfinite(alpha) or not math.isfinite(weight)
        ):
            raise ValueError(f"Incompatible adapter configuration or weight: {path}")
        if state.keys() != keys:
            raise ValueError(f"Adapter keys mismatch: {path}")
        for name, conv in targets.items():
            a, b = state[f"{name}.lora_a.weight"], state[f"{name}.lora_b.weight"]
            if (
                not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor)
                or a.shape != (rank, conv.in_channels, 1, 1) or b.shape != (conv.out_channels, rank, 1, 1)
            ):
                raise ValueError(f"Adapter tensor shapes mismatch: {path}, {name}")
        parts.append((weight * (alpha / rank), state))

    model = deepcopy(base).to(device)
    for name in targets:
        conv = model.get_submodule(name.removeprefix("backbone."))
        delta = torch.zeros_like(conv.weight, dtype=torch.float32).flatten(1)
        for scale, state in parts:
            a = state[f"{name}.lora_a.weight"].flatten(1).to(delta)
            b = state[f"{name}.lora_b.weight"].flatten(1).to(delta)
            delta.add_(b @ a, alpha=scale)
        conv.weight.copy_(conv.weight.float() + delta.view_as(conv.weight))
    return model.eval()
