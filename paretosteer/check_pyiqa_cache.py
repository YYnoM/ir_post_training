import os
import socket
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import torch


def model_names(models):
    if isinstance(models, str):
        models = models.split(",")
    names = [name.strip() for name in models if name.strip()]
    if not names:
        raise ValueError("Specify at least one IQA model")
    return names


@contextmanager
def offline_guard():
    def blocked(*args, **kwargs):
        raise RuntimeError("Network disabled during offline IQA verification")

    with patch.dict(
        os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
    ), patch.object(socket.socket, "connect", blocked), patch.object(
        socket.socket, "connect_ex", blocked
    ), patch.object(
        socket, "getaddrinfo", blocked
    ):
        yield


@torch.no_grad()
def check_cache(models, device, offline):
    from contextlib import nullcontext
    from .backbone import _resolve_device

    dev = _resolve_device(device)
    with offline_guard() if offline else nullcontext():
        import pyiqa

        root = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
        hf_home = Path(os.getenv("HF_HOME", root / "huggingface"))
        hub = Path(os.getenv("HF_HUB_CACHE", hf_home / "hub"))
        paths = [Path(torch.hub.get_dir()), hub, root / "clip", root / "pyiqa"]
        scores = {}
        dummy = torch.rand(
            (1, 3, 224, 224), generator=torch.Generator().manual_seed(0)
        ).to(dev)
        for name in model_names(models):
            metric = pyiqa.create_metric(name, device=dev).eval()
            score = metric(dummy, dummy) if getattr(metric, "metric_mode", "NR") == "FR" else metric(dummy)
            score_t = torch.as_tensor(score)
            if not torch.isfinite(score_t).all():
                raise ValueError(f"Nonfinite score: {name}")
            scores[name] = float(score_t.reshape(-1)[0].item())
            del metric
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        return dict(offline=offline, device=str(dev), scores=scores, cache_paths=list(map(str, paths)))
