"""Which failures are the infrastructure's, and how a Reasoner stage fails (§III-C, Algorithm 1 lines 1–3).

An episode whose attempt never got a fair run (the serve unreachable, a
segmenter outage, a device out of memory, the host out of memory or disk, a
block whose bake or raster cannot load) is re-queued and left out of the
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

Inside the compile (Algorithm 1 lines 1–3), one Reasoner's failure is not
the episode's: a Reasoner stage retries the LLM errors in
:data:`RETRIABLE_LLM_ERRORS` (:func:`back_off_or_drop`) and gives up on the
Reasoner with :class:`ReasonerDropped`, raised from the last transport error
when the transport is why, so the compiler can tell an outage from a
Reasoner that failed on its own output. Only those two failures drop one
Reasoner (:func:`drops_a_reasoner`); a programming error or a host fault
inside a Reasoner's stage is the episode's, and raises out of the compile.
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


#: ``OSError`` numbers that are the host's, not the code's: a full disk, a
#: stale NFS handle, a device I/O error, a quota spent. Any other ``OSError``
#: (a missing file, a permission) is something the code can cause, and stays
#: the method's.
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


def is_host_fault(exc: BaseException) -> bool:
    """True when a link in ``exc``'s cause chain is the host failing under
    the episode: a ``MemoryError``, or an ``OSError`` whose errno is a full
    disk, a stale handle, an I/O error or a spent quota."""
    for cur in _cause_chain(exc):
        if isinstance(cur, MemoryError):
            return True
        if isinstance(cur, OSError) and cur.errno in _HOST_FAULT_ERRNOS:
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
    that cannot load (:class:`BlockAssetError`), a CUDA/CuPy OOM, a host
    fault (:func:`is_host_fault`), or a transient fault of a shared server.
    Everything else the method raises is its own failure, and it scores."""
    return (
        any(isinstance(cur, (CompileInfraError, BlockAssetError)) for cur in _cause_chain(exc))
        or is_cuda_oom(exc)
        or is_host_fault(exc)
        or is_transient_infra(exc)
    )


# ---------------------------------------------------------------------------
# A Reasoner's stage: retry, or drop the Reasoner
# ---------------------------------------------------------------------------

#: Transient LLM-side errors, which a Reasoner stage treats as retry rounds
#: rather than Reasoner kills:
#:   - HTTPStatusError: the serve returned a non-2xx (typically 400 from
#:     the grammar refusing a malformed args envelope, or 429 backpressure).
#:   - the transport errors ``worlds.llm.http.chat_completions_raw``
#:     retries (ConnectError / ConnectTimeout / ReadError / ReadTimeout /
#:     WriteError / WriteTimeout / PoolTimeout / RemoteProtocolError): tunnel
#:     flap, SSH drop, LLM worker restart. Retrying after a short backoff
#:     lets the Reasoner recover instead of marking it unresolved.
#:   - ValueError: ``step_structured`` raising when the response is empty
#:     or non-JSON. Most often this is a grammar / reasoning-parser
#:     interaction on the serve (the parser mis-splits reasoning_content
#:     from content and the visible channel contains fragments of the
#:     model's <think> drafts); a fresh generation usually sticks.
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
    """Raised by the orchestrator to drop a reasoner mid-stage.

    ``reason`` is a structured short string
    (``<failure_kind>:<detail>``) recorded into the run log and
    surfaced into the failed-reasoner dict so the broken filter can
    account for the missing slot.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def drops_a_reasoner(exc: BaseException) -> bool:
    """True when ``exc``, raised out of one Reasoner's Interpret or Ground and
    Ask, is that Reasoner's failure and not the episode's.

    A Reasoner is dropped for its model output (``ValueError``: a reply that
    is empty, not JSON, or off its schema after the repair turns;
    :class:`ReasonerDropped`: a stage gave up on it; ``CompactionInfeasible``:
    its conversation outgrew the window), for the transport (an
    ``httpx.HTTPError`` that outlasted the client's retries, or a request the
    serve refused), and for the race's own cancel (``CallCancelled``).
    Anything else is a programming error or a host fault, raised out of the
    compile so the runner lands it ``crashed`` or ``infra``: caught per
    Reasoner it read as an empty tour and a scored pre-flight abort.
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
    transcript: list[dict],
    phase: str | None = None,
) -> None:
    """One transient error of a Reasoner's Ground or Ask call: log it,
    record it on the transcript, and back off ``min(15, 1 + 2·attempt)``
    seconds, or, at the ``limit``-th consecutive one, drop the Reasoner
    (``<stage>_transient_failures``, raised from ``exc``). The race's
    deadline is the real wall-clock bound; the limit is kept generous so
    a transport flap does not drop a Reasoner early."""
    log.warning(
        "%s %s transient LLM error %d/%d: %s",
        rid_tag,
        stage,
        attempt,
        limit,
        summarise_exc(exc),
    )
    record: dict = {"stage": "tools", "kind": "transient_error"}
    if phase is not None:
        record["phase"] = phase
    record["attempt"] = attempt
    record["error"] = summarise_exc(exc)
    transcript.append(record)
    if attempt >= limit:
        raise ReasonerDropped(f"{stage}_transient_failures: {summarise_exc(exc)}") from exc
    time.sleep(min(15.0, 1.0 + 2.0 * attempt))
