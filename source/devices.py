"""One place that decides which device to run on: cuda, then xpu, then mps, then cpu."""

import torch

LADDER = ("cuda", "xpu", "mps", "cpu")


def _works(name: str) -> bool:
    if name == "cuda":
        return torch.cuda.is_available()
    if name == "xpu":
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    if name == "mps":
        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    return name == "cpu"


def available() -> list[str]:
    """Every rung of the ladder this machine can actually stand on, best first."""
    present = []
    for name in LADDER:
        try:
            if _works(name):
                present.append(name)
        except RuntimeError:
            continue  # a backend that is installed but broken must not stop the climb
    return present


def preferred() -> str:
    return available()[0]


def resolve(requested: str = "auto") -> torch.device:
    """Turn a name into a device. An explicit name this machine lacks is an error, never a quiet cpu."""
    if requested == "auto":
        return torch.device(preferred())
    if requested not in available():
        raise ValueError(f"device {requested} is not available here; this machine offers {', '.join(available())}")
    return torch.device(requested)
