# Load NumPy before PyTorch so Windows Conda environments initialize a single OpenMP runtime.
import numpy  # noqa: F401

from .backbone import (
    D_EXT,
    D_INTERNAL,
    D_SHARED,
    SteeredInstructIR,
    ZeroAnchoredPolicy,
    assets_sha256,
    load_frozen_instructir,
    spherical_steer,
)
from .lora import LoRAConv1x1, LoRAInstructIR, PreferenceLoRAGate
from .metrics import safety_penalty, safety_penalty_v2, safety_penalty_v21

__all__ = [
    "D_SHARED",
    "D_EXT",
    "D_INTERNAL",
    "LoRAConv1x1",
    "LoRAInstructIR",
    "PreferenceLoRAGate",
    "SteeredInstructIR",
    "ZeroAnchoredPolicy",
    "assets_sha256",
    "load_frozen_instructir",
    "safety_penalty",
    "safety_penalty_v2",
    "safety_penalty_v21",
    "spherical_steer",
]
