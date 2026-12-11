"""Portable capture and restoration of Python, NumPy, and PyTorch RNG streams."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch


def capture_rng_state() -> dict[str, Any]:
    """Capture supported RNG streams using weights-only-safe primitive values."""
    numpy_state = np.random.get_state()
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": int(numpy_state[2]),
            "has_gaussian": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    mps = getattr(torch, "mps", None)
    if mps is not None and hasattr(mps, "get_rng_state"):
        try:
            if torch.backends.mps.is_available():
                state["torch_mps"] = mps.get_rng_state().cpu()
        except (RuntimeError, TypeError, AttributeError):
            pass
    return state


def _is_byte_tensor(value: Any) -> bool:
    return torch.is_tensor(value) and value.dtype == torch.uint8 and value.ndim == 1


def validate_rng_state(state: Any) -> None:
    """Reject malformed RNG metadata before attempting to restore any stream."""
    if not isinstance(state, dict):
        raise ValueError("Checkpoint rng_state must be a mapping")
    python_state = state.get("python")
    if not isinstance(python_state, (tuple, list)) or len(python_state) != 3:
        raise ValueError("Checkpoint Python RNG state is malformed")
    if not isinstance(python_state[1], (tuple, list)) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in python_state[1]
    ):
        raise ValueError("Checkpoint Python RNG state is malformed")
    numpy_state = state.get("numpy")
    if not isinstance(numpy_state, dict) or not isinstance(numpy_state.get("keys"), list):
        raise ValueError("Checkpoint NumPy RNG state is malformed")
    if not all(isinstance(item, int) and not isinstance(item, bool) for item in numpy_state["keys"]):
        raise ValueError("Checkpoint NumPy RNG state is malformed")
    if not _is_byte_tensor(state.get("torch_cpu")):
        raise ValueError("Checkpoint PyTorch CPU RNG state is malformed")
    cuda_states = state.get("torch_cuda", [])
    if not isinstance(cuda_states, list) or not all(_is_byte_tensor(item) for item in cuda_states):
        raise ValueError("Checkpoint CUDA RNG state is malformed")
    if "torch_mps" in state and not _is_byte_tensor(state["torch_mps"]):
        raise ValueError("Checkpoint MPS RNG state is malformed")


def _nested_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_nested_tuple(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_nested_tuple(item) for item in value)
    return value


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore saved streams, skipping accelerator streams unavailable on this host."""
    validate_rng_state(state)
    random.setstate(_nested_tuple(state["python"]))
    numpy_state = state["numpy"]
    np.random.set_state((
        numpy_state["bit_generator"],
        np.asarray(numpy_state["keys"], dtype=np.uint32),
        int(numpy_state["position"]),
        int(numpy_state["has_gaussian"]),
        float(numpy_state["cached_gaussian"]),
    ))
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and state.get("torch_cuda"):
        for index, rng in enumerate(state["torch_cuda"][:torch.cuda.device_count()]):
            try:
                torch.cuda.set_rng_state(rng.cpu(), device=index)
            except (RuntimeError, ValueError, IndexError):
                continue
    mps = getattr(torch, "mps", None)
    if ("torch_mps" in state and mps is not None and hasattr(mps, "set_rng_state")
            and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        try:
            mps.set_rng_state(state["torch_mps"].cpu())
        except (RuntimeError, TypeError, AttributeError):
            pass
