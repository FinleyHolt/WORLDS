"""Which failures are the infrastructure's, and how a Reasoner stage fails (§III-C, Algorithm 1 lines 1–3).

This module holds the one copy of the infra-versus-scored rule. An attempt
that never got a fair run (the serve unreachable, a segmenter outage, a
device or host out of memory or disk, a block whose bake or raster cannot
load) is re-queued and left out of the denominator; every other exception is
the method's own failure and scores zero. :func:`is_infra_fault` is the one
classifier the compiler and the runner share.

Each predicate walks the explicit cause chain (``raise X from Y``), never
the implicit context: a ``KeyError`` raised while handling a ``ReadTimeout``
is the method's bug.

Inside the compile, one Reasoner's failure is not the episode's: a stage
retries :data:`RETRIABLE_LLM_ERRORS` (:func:`back_off_or_drop`) and gives up
with :class:`ReasonerDropped` (:func:`drops_a_reasoner`); a programming
error or host fault raises out of the compile.
"""

from __future__ import annotations

import errno
import logging
import time
from collections.abc import Iterator

import httpx

from worlds.llm.http import TRANSIENT_CLIENT_STATUSES, CallCancelled

log = logging.getLogger(__name__)

_CUDA_OOM_MARKERS = (
    "OutOfMemoryError",
    "CUDA out of memory",
    "CUDA error: out of memory",
    "CUDA_ERROR_OUT_OF_MEMORY",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUDNN_STATUS_ALLOC_FAILED",
)

# HTTP-client modules that only talk to the shared inference services. A
# bare builtin ``TimeoutError`` / ``ConnectionError`` / ``OSError`` is not
# matched: the method's own code raises those too.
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
#: Perception outage types, named rather than imported to keep the
#: perception stack out of this module.
_TRANSIENT_INFRA_TYPES = ("SamServerOutage",)


#: ``OSError`` numbers that are the host's, not the code's; any other
#: ``OSError`` (a missing file, a permission) stays the method's.
_HOST_FAULT_ERRNOS = frozenset({errno.ENOSPC, errno.ESTALE, errno.EIO, errno.EDQUOT})


def _cause_chain(exc: BaseException) -> Iterator[BaseException]:
    """``exc``, then each explicit ``__cause__`` below it (cycle-safe)."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__


def is_cuda_oom(exc: BaseException) -> bool:
    """True when a link in ``exc``'s cause chain is a CUDA/CuPy OOM,
    matched by type name and message so torch/cupy need not import."""
    for cur in _cause_chain(exc):
        qualname = f"{type(cur).__module__}.{type(cur).__qualname__}"
        if "OutOfMemoryError" in qualname or any(m in str(cur) for m in _CUDA_OOM_MARKERS):
            return True
    return False


def is_transient_infra(exc: BaseException) -> bool:
    """True when a link in ``exc``'s cause chain is a transport fault to a
    shared inference server (HTTP-client type, perception outage type, or a
    server-transport message).

    An HTTP status below 500 is the method's own request refused, except
    ``TRANSIENT_CLIENT_STATUSES`` (408, 429).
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


def is_host_fault(exc: BaseException) -> bool:
    """True when a link in ``exc``'s cause chain is a ``MemoryError`` or an
    ``OSError`` with a host errno."""
    for cur in _cause_chain(exc):
        if isinstance(cur, MemoryError):
            return True
        if isinstance(cur, OSError) and cur.errno in _HOST_FAULT_ERRNOS:
            return True
    return False


class CompileInfraError(RuntimeError):
    """Pre-flight compile hit an infrastructure fault, not a model miss;
    ``cause_tag`` is a short reason such as ``serve_unreachable``."""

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
    """True iff the attempt that raised ``exc`` never got a fair run
    (re-queued); anything else scores."""
    return (
        any(isinstance(cur, (CompileInfraError, BlockAssetError)) for cur in _cause_chain(exc))
        or is_cuda_oom(exc)
        or is_host_fault(exc)
        or is_transient_infra(exc)
    )


#: LLM errors a Reasoner stage retries: a non-2xx status (a grammar 400,
#: 429 backpressure), the transport errors ``worlds.llm.http`` also
#: retries, and ``ValueError`` from ``step_structured`` (empty or non-JSON
#: content, often the serve's reasoning parser mis-splitting the channels;
#: a fresh generation usually parses).
RETRIABLE_LLM_ERRORS: tuple[type[BaseException], ...] = (
    httpx.HTTPStatusError,
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadError,
    httpx.ReadTimeout,
    httpx.WriteError,
    httpx.WriteTimeout,
    httpx.PoolTimeout,
    httpx.RemoteProtocolError,
    ValueError,
)


def summarise_exc(exc: BaseException) -> str:
    """``<type>: <message>``, the form a retry's log line and record carry."""
    return f"{type(exc).__name__}: {exc}"


class ReasonerDropped(Exception):
    """Drops one Reasoner mid-stage; ``reason`` (``<kind>[: <detail>]``)
    lands in its finalized dict as ``dropped_reason``."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def drops_a_reasoner(exc: BaseException) -> bool:
    """True when ``exc``, raised out of one Reasoner's Interpret or Ground and
    Ask, is that Reasoner's failure and not the episode's.

    Model output (``ValueError``, :class:`ReasonerDropped`,
    ``CompactionInfeasible``), the transport (``httpx.HTTPError``) and the
    race's cancel (``CallCancelled``) drop one Reasoner. Anything else
    raises out of the compile, so the runner lands it ``crashed`` or
    ``infra`` rather than as a scored empty tour.
    """
    from worlds.search.llm.compactor import CompactionInfeasible

    if is_host_fault(exc) or is_cuda_oom(exc):
        return False
    return isinstance(
        exc, (ValueError, ReasonerDropped, CompactionInfeasible, httpx.HTTPError, CallCancelled)
    )


def back_off_or_drop(
    exc: BaseException,
    *,
    attempt: int,
    limit: int,
    rid_tag: str,
    stage: str,
    phase: str | None = None,
) -> None:
    """Log one transient error and back off ``min(15, 1 + 2·attempt)`` s,
    or at the ``limit``-th in a row drop the Reasoner, raised from ``exc``.
    The race deadline is the wall-clock bound, so ``limit`` is generous."""
    log.warning(
        "%s %s%s transient LLM error %d/%d: %s",
        rid_tag,
        stage,
        f" ({phase})" if phase else "",
        attempt,
        limit,
        summarise_exc(exc),
    )
    if attempt >= limit:
        raise ReasonerDropped(f"{stage}_transient_failures: {summarise_exc(exc)}") from exc
    time.sleep(min(15.0, 1.0 + 2.0 * attempt))
