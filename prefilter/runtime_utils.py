from __future__ import annotations

from typing import Tuple


def resolve_torch_device(requested: str) -> Tuple[str, str]:
    normalized = (requested or "auto").strip().lower()

    try:
        import torch
    except Exception as e:
        return "cpu", f"torch import failed, fallback to CPU: {e}"

    if normalized == "auto":
        if torch.cuda.is_available():
            return "cuda:0", f"auto-selected CUDA device: {torch.cuda.get_device_name(0)}"
        return "cpu", "CUDA unavailable, fallback to CPU"

    if normalized.startswith("cuda"):
        if torch.cuda.is_available():
            if normalized == "cuda":
                return "cuda:0", f"using requested CUDA device: {torch.cuda.get_device_name(0)}"
            return normalized, f"using requested device: {normalized}"
        return "cpu", f"requested {requested}, but CUDA is unavailable; fallback to CPU"

    return requested, f"using requested device: {requested}"
