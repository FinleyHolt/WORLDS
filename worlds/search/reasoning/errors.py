"""Typed compile failure for infrastructure faults.

When pre-flight tour synthesis fails because of a GPU/device fault (a
CUDA OOM in the voxel pose raycaster, a device error) rather than a
model or grounding outcome, the compiler raises this so the runner
aborts loudly with an attributed cause instead of degrading to a
silent empty tour that reads like "no reasoner produced a plan".
"""

from __future__ import annotations

_CUDA_OOM_MARKERS = (
    "OutOfMemoryError",
    "CUDA out of memory",
    "CUDA error: out of memory",
    "CUDA_ERROR_OUT_OF_MEMORY",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDNN_STATUS_ALLOC_FAILED",
)


def is_cuda_oom(exc: BaseException) -> bool:
    """True when any link in ``exc``'s cause chain is a CUDA/CuPy OOM.

    The mask ops accelerate on cupy when a GPU is present; a device
    out-of-memory there is an infrastructure fault, not a model or
    grounding outcome, so callers raise ``CompileInfraError`` (or abort
    and re-queue the episode) instead of degrading to a misleading empty
    result. Matches by exception type name and message markers so it holds
    whether or not torch/cupy is importable in the process.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        qualname = f"{type(cur).__module__}.{type(cur).__qualname__}"
        if "OutOfMemoryError" in qualname or any(
            m in str(cur) for m in _CUDA_OOM_MARKERS
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


class CompileInfraError(RuntimeError):
    """Pre-flight compile hit an infrastructure fault, not a model miss.

    ``cause_tag`` is a short machine-readable reason (e.g.
    ``pose_resolution_oom``) so the failure is self-describing in the log
    and in ``pre_flight_health.json`` without a traceback hunt.
    """

    def __init__(
        self,
        message: str,
        *,
        cause_tag: str,
    ) -> None:
        super().__init__(message)
        self.cause_tag = cause_tag
