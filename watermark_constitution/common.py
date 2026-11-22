"""Shared utilities for constitutional watermark runs."""

import math
import random
from typing import Iterable, List


def preview_text(text: str, max_chars: int = 260) -> str:
    normalized = " ".join((text or "").split())
    if len(normalized) > max_chars:
        return normalized[:max_chars] + "..."
    return normalized


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if pct <= 0:
        return ordered[0]
    if pct >= 100:
        return ordered[-1]
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def resolve_torch_dtype(dtype_name: str):
    if not dtype_name:
        return None

    import torch

    name = dtype_name.lower()
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    return None


def set_seed(seed: int) -> None:
    if seed is None:
        return
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)

