"""Which failures are the infrastructure's, and the typed compile failure.

An episode whose attempt never got a fair run (the serve unreachable, a
segmenter outage, a device out of memory, a block whose bake or raster
cannot load) is re-queued and left out of the
denominator; every other exception the method raises is its own failure and
scores zero. :func:`is_infra_fault` is the one classifier the compiler and
the runner share.

Each predicate walks an exception's explicit cause chain (``raise X from
Y``), never its implicit context: a ``KeyError`` raised while handling a
``ReadTimeout`` is the method's bug, not the serve's weather. A raise that
does mean "this failed because the transport did" says so with ``from``.

When pre-flight compile fails on the infrastructure rather than on a model
or grounding outcome, the compiler raises :class:`CompileInfraError`, so the
runner aborts with an attributed cause instead of degrading to a silent
empty tour that reads like "no reasoner produced a plan".
"""

from __future__ import annotations

from collections.abc import Iterator

from worlds.llm.http import TRANSIENT_CLIENT_STATUSES

_CUDA_OOM_MARKERS = (
    "OutOfMemoryError",
    "CUDA out of memory",
    "CUDA error: out of memory",
    "CUDA_ERROR_OUT_OF_MEMORY",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDNN_STATUS_ALLOC_FAILED",
)

# HTTP-client modules that only talk to the shared inference services (the
# reasoning serve, SAM). An exception whose type lives in one of these is a
# transport fault to a shared server. A bare builtin ``TimeoutError`` /
# ``ConnectionError`` / ``OSError`` is not matched: algorithm or file code
# raises those for its own reasons, and calling one infra would drop a real
# failure from the denominator.
_HTTP_CLIENT_MODULES = ("httpx", "httpcore", "requests", "urllib3", "aiohttp")
_TRANSIENT_INFRA_MARKERS = (
    "Server disconnected",
    "Connection reset by peer",
    "Connection refused",
    "Remote end closed connection",
    "peer closed connection",
    "503 Service Unavailable",
    "502 Bad Gateway",
    "504 Gateway Timeout",
)
#: Exception types a perception client raises when its whole plane is out,
#: named rather than imported so the classifier pulls no perception stack
#: into every module that catches an episode. ``SamServerOutage``: a
#: whole-frame segment call found no replica answering.
_TRANSIENT_INFRA_TYPES = ("SamServerOutage",)


def _cause_chain(exc: BaseException) -> Iterator[BaseException]:
    """``exc``, then each explicit ``__cause__`` below it (cycle-safe)."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__


def is_cuda_oom(exc: BaseException) -> bool:
    """True when a link in ``exc``'s cause chain is a CUDA/CuPy OOM.

    The mask ops accelerate on cupy when a GPU is present; a device
    out-of-memory there is an infrastructure fault, not a model or
    grounding outcome. Matches by exception type name and message markers so
    it holds whether or not torch/cupy is importable in the process.
    """
    for cur in _cause_chain(exc):
        qualname = f"{type(cur).__module__}.{type(cur).__qualname__}"
        if "OutOfMemoryError" in qualname or any(m in str(cur) for m in _CUDA_OOM_MARKERS):
            return True
    return False


def is_transient_infra(exc: BaseException) -> bool:
    """True when a link in ``exc``'s cause chain is a transport fault to a
    shared inference server: its type comes from an HTTP-client module, it is
    a perception client's outage type, or its message is a server-transport
    phrase.

    An HTTP status below 500 is the method's own request refused (an
    oversize prompt, a malformed body), except the serve's weather: 408 and
    429 (``TRANSIENT_CLIENT_STATUSES``, the statuses the transport retries).
    """
    for cur in _cause_chain(exc):
        mod = (type(cur).__module__ or "").split(".", 1)[0]
        status = getattr(getattr(cur, "response", None), "status_code", None)
        if (
            mod in _HTTP_CLIENT_MODULES
            and isinstance(status, int)
            and status < 500
            and status not in TRANSIENT_CLIENT_STATUSES
        ):
            return False
        if (
            mod in _HTTP_CLIENT_MODULES
            or type(cur).__qualname__ in _TRANSIENT_INFRA_TYPES
            or any(m in str(cur) for m in _TRANSIENT_INFRA_MARKERS)
        ):
            return True
    return False


class CompileInfraError(RuntimeError):
    """Pre-flight compile hit an infrastructure fault, not a model miss.

    ``cause_tag`` is a short machine-readable reason (``pose_resolution_oom``,
    ``serve_unreachable``) so the failure is self-describing in the log and
    in ``pre_flight_health.json`` without a traceback hunt.
    """

    def __init__(
        self,
        message: str,
        *,
        cause_tag: str,
    ) -> None:
        super().__init__(message)
        self.cause_tag = cause_tag


class BlockAssetError(RuntimeError):
    """A block's bake or ortho raster is missing or unreadable: the episode
    never got a fair run on it, and is re-queued, not scored."""


def is_infra_fault(exc: BaseException) -> bool:
    """True iff the attempt that raised ``exc`` never got a fair run: a
    compile the infrastructure failed (:class:`CompileInfraError`), a block
    that cannot load (:class:`BlockAssetError`), a CUDA/CuPy OOM, or a
    transient fault of a shared server. Everything else the method raises
    is its own failure, and it scores."""
    return (
        any(isinstance(cur, (CompileInfraError, BlockAssetError)) for cur in _cause_chain(exc))
        or is_cuda_oom(exc)
        or is_transient_infra(exc)
    )
