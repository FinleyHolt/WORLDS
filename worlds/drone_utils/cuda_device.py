"""Shared CUDA device selection + fault attribution for in-process GPU work.

The bench process itself is CPU + HTTP on the CityNav path; these
helpers exist so any optional in-process CUDA work picks a device
deliberately on a shared multi-GPU host (instead of defaulting to
``cuda:0`` and OOM-ing against a co-resident LLM server's KV cache),
and so a device fault is reported as an attributed infrastructure
failure instead of being swallowed into a misleading empty result.

``util_cuda_device`` is the single selection point. Resolution order:

1. ``DRONE_UTIL_CUDA_DEVICE`` env (``cuda:3`` / ``3`` / ``cpu``).
2. Shared-host marker match: last CUDA device (see
   ``DRONE_SHARED_GPU_HOST_MARKERS``).
3. Generic CUDA: ``cuda`` (device 0).
4. None (CPU-only / no torch) -> callers run their numpy fallback.
"""

from __future__ import annotations

import os
import socket
from typing import Any

ENV_VAR = "DRONE_UTIL_CUDA_DEVICE"


def _on_shared_gpu_host() -> bool:
    """True when running on a shared multi-GPU host where device 0
    should be avoided.

    Prefer the explicit ``DRONE_SHARED_GPU_HOST`` override when set.
    Otherwise use comma-separated hostname markers from
    ``DRONE_SHARED_GPU_HOST_MARKERS`` (empty default: never matches).
    No torch import so it is cheap to call from a launcher.
    """
    forced = os.environ.get("DRONE_SHARED_GPU_HOST", "").strip().lower()
    if forced in {"1", "true", "yes"}:
        return True
    if forced in {"0", "false", "no"}:
        return False
    raw_markers = os.environ.get("DRONE_SHARED_GPU_HOST_MARKERS", "")
    markers = [m.strip().lower() for m in raw_markers.split(",") if m.strip()]
    if not markers:
        return False
    host = socket.gethostname().lower()
    return any(marker in host for marker in markers)


def util_cuda_device() -> "Any | None":
    """Return the torch device for auxiliary CUDA work, or None for CPU.

    Torch is imported lazily so this module stays importable on
    CPU-only / no-torch boxes.
    """
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return None

    raw = os.environ.get(ENV_VAR, "").strip()
    if raw:
        if raw.lower() == "cpu":
            return None
        spec = raw if raw.startswith("cuda") else f"cuda:{raw}"
        try:
            dev = torch.device(spec)
        except Exception:
            return None
        if dev.type == "cpu" or not torch.cuda.is_available():
            return None
        return dev

    if not torch.cuda.is_available():
        return None
    if _on_shared_gpu_host() and torch.cuda.device_count() > 1:
        return torch.device(f"cuda:{torch.cuda.device_count() - 1}")
    return torch.device("cuda")


def is_cuda_oom(exc: BaseException) -> bool:
    """True when ``exc`` is a CUDA OOM / device fault rather than a
    model or grounding outcome."""
    try:
        import torch  # type: ignore[import-not-found]

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cuda error" in msg
        or "cublas" in msg
        or "device-side assert" in msg
    )


def gpu_mem_snapshot(device: "Any | None" = None) -> dict:
    """Best-effort memory snapshot for the chosen device, for loud
    failure attribution. Never raises."""
    try:
        import torch  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            return {"cuda_available": False}
        dev = device if device is not None else util_cuda_device()
        idx = dev.index if dev is not None and dev.index is not None else 0
        free_b, total_b = torch.cuda.mem_get_info(idx)
        return {
            "device": str(dev) if dev is not None else f"cuda:{idx}",
            "free_mib": round(free_b / 2**20, 1),
            "total_mib": round(total_b / 2**20, 1),
            "this_proc_allocated_mib": round(
                torch.cuda.memory_allocated(idx) / 2**20, 1
            ),
            "this_proc_reserved_mib": round(torch.cuda.memory_reserved(idx) / 2**20, 1),
        }
    except Exception as exc:  # noqa: BLE001
        return {"snapshot_error": repr(exc)}
