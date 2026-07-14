"""CUDA OOM classification for compile fault attribution.

The bench process itself is CPU + HTTP on the CityNav path. ``is_cuda_oom``
lets the compiler distinguish a genuine GPU out-of-memory / device fault
from a normal model or grounding outcome, so a device fault is raised as an
attributed infrastructure failure (``CompileInfraError``) instead of being
swallowed into a misleading empty result.
"""

from __future__ import annotations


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
