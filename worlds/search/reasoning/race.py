"""The races that launch L Reasoners and keep the first M (§III-C, Algorithm 1 lines 1 and 4).

The compiler launches L Reasoners in parallel, differing only in sampling
seed, and retains the first M whose plans are valid; independent sampling
diversifies the hypotheses, and the race bounds the compile's wall clock.

``wait_all_under_deadline`` fans out N workers and waits for every
one to finish or for the hard deadline to fire (Interpret, and Ground and
Ask when M is not set). Stragglers past the deadline get their per-slot
``cancel_event`` set so the call's cancel watch (``worlds.llm.http``)
aborts their in-flight request.

``wait_first_m_under_deadline`` is the keep-first-M variant (short-m@k,
arXiv 2505.17813: of k samples run in parallel, keep the first m to finish):
same fan out and same cancellation semantics, but returns as soon as ``m``
workers have produced a valid result (per the caller's ``is_valid``
predicate). The remaining ``N - m`` slots get their ``cancel_event`` set
and are recorded via the caller's ``on_cancel`` callback.

Each worker runs on its own daemon thread (``_start_on_daemon_thread``),
so a cancelled straggler never keeps the orchestrator alive past its main
flow and the interpreter's exit join never waits on one. A race that leaves
on an exception (a caller's ``on_worker_error`` re-raising a worker's
defect) sets every slot's cancel event first.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, wait
from typing import Any, Callable

log = logging.getLogger(__name__)


def _start_on_daemon_thread(name: str, fn: Callable[..., Any], *args: Any) -> Future:
    """Run ``fn(*args)`` on a fresh daemon thread; the Future carries its outcome.

    The race abandons a wedged worker once it is cancelled (a remote
    stream may keep flowing server-side, but the local thread is forfeit).
    A ``ThreadPoolExecutor`` worker is non-daemon and joined at interpreter
    exit, so it would block runner exit; a daemon thread outside any
    executor is not. Every worker starts at launch, so ``Future.cancel``
    reaches only a worker whose thread has not yet entered ``fn``.
    """
    fut: Future = Future()

    def _run() -> None:
        if not fut.set_running_or_notify_cancel():
            return
        try:
            result = fn(*args)
        except BaseException as exc:  # noqa: BLE001 - the Future carries it to the orchestrator
            fut.set_exception(exc)
        else:
            fut.set_result(result)

    threading.Thread(target=_run, name=name, daemon=True).start()
    return fut


def _launch(
    label: str, items: list, run: Callable[[int, Any, threading.Event], Any]
) -> tuple[dict[Future, int], dict[int, threading.Event]]:
    """Start ``run(idx, item, cancel_event)`` for every item, each on a
    daemon thread named ``<label>_<idx>`` with its own cancel event."""
    fut_to_idx: dict[Future, int] = {}
    cancel_events: dict[int, threading.Event] = {}
    for idx, item in enumerate(items):
        cancel_events[idx] = threading.Event()
        fut = _start_on_daemon_thread(f"{label}_{idx}", run, idx, item, cancel_events[idx])
        fut_to_idx[fut] = idx
    return fut_to_idx, cancel_events


def _abandon(cancel_events: dict[int, threading.Event]) -> None:
    """Set every slot's cancel event (a finished slot's is harmless): the
    race is leaving on an exception."""
    for event in cancel_events.values():
        event.set()


def _cancel_pending(
    fut_to_idx: dict[Future, int],
    cancel_events: dict[int, threading.Event],
    items: list,
    on_cancel: Callable[[Any, str], Any],
    reason: str,
    results_by_idx: dict[int, Any],
) -> list[int]:
    """Cancel every slot still running and record each through
    ``on_cancel(item, reason)``; returns their indices in launch order."""
    cancelled: list[int] = []
    for fut, idx in list(fut_to_idx.items()):
        # Setting the event before ``fut.cancel()`` matters: ``fut.cancel()``
        # only aborts not-yet-started futures, so the call's cancel watch
        # (``worlds.llm.http``) is the actual teardown mechanism for an
        # in-flight request.
        cancel_events[idx].set()
        fut.cancel()
        cancelled.append(idx)
        results_by_idx[idx] = on_cancel(items[idx], reason)
    return cancelled


def _summary(
    label: str,
    n: int,
    deadline_s: float,
    *,
    durations: list[float],
    finish_order: list[int],
    cancelled_idx: list[int],
    reason: str,
    keep_m: int | None = None,
) -> dict[str, Any]:
    """The race's summary: what it launched, how long each valid finisher
    took (ms from the start), the slots in the order the race took their
    results, which slots it harvested and cancelled, and why it ended."""
    summary: dict[str, Any] = {"label": label, "n_launch": n, "deadline_s": float(deadline_s)}
    if keep_m is not None:
        summary["keep_m"] = keep_m
    summary["valid_durations_ms"] = [round(d * 1000.0, 1) for d in durations]
    summary["finish_order"] = list(finish_order)
    summary["harvested_indices"] = [i for i in range(n) if i not in cancelled_idx]
    summary["cancelled_indices"] = list(cancelled_idx)
    summary["reason"] = reason
    return summary


def _timed(
    run_one: Callable[[Any, threading.Event], Any], finished_at: dict[int, float]
) -> Callable[[int, Any, threading.Event], Any]:
    """``run_one`` as a slot's worker that stamps when the slot finished."""

    def run(idx: int, item: Any, cancel_event: threading.Event) -> Any:
        try:
            return run_one(item, cancel_event)
        finally:
            finished_at[idx] = time.monotonic()

    return run


def wait_all_under_deadline(
    *,
    label: str,
    items: list,
    run_one: Callable[[Any, threading.Event], Any],
    on_cancel: Callable[[Any, str], Any],
    on_worker_error: Callable[[Any, BaseException], Any],
    is_valid: Callable[[Any], bool],
    deadline_s: float,
) -> tuple[dict[int, Any], dict[str, Any]]:
    """Run ``items`` to completion or hard deadline.

    Submits ``run_one(item, cancel_event)`` for every entry, waits for
    every future to finish, and on deadline expiry sets each pending
    slot's ``cancel_event`` (the call's cancel watch in
    ``worlds.llm.http`` shuts its socket down on set, aborting the
    request server-side and freeing the KV slot)
    and then records the slot via ``on_cancel(item, "deadline_reached")``.
    Worker exceptions go through ``on_worker_error(item, exc)`` and do
    not stop the orchestrator, unless it raises: the race then sets every
    slot's cancel event and the exception leaves it.

    Returns ``(results_by_index, summary)`` where ``summary["reason"]``
    is in ``{"all_done", "deadline_reached"}``. Empty ``items`` returns
    an empty mapping and ``reason="empty"``.
    """
    n = len(items)
    if n == 0:
        return {}, _summary(
            label, 0, deadline_s, durations=[], finish_order=[], cancelled_idx=[], reason="empty"
        )

    race_t0 = time.monotonic()
    hard_deadline_at = race_t0 + float(deadline_s)
    results_by_idx: dict[int, Any] = {}
    durations: list[float] = []
    finish_order: list[int] = []
    finished_at: dict[int, float] = {}
    cutoff_reason: str | None = None

    log.info(
        "%s wait_all launching N=%d, deadline=%.0fs",
        label,
        n,
        float(deadline_s),
    )
    fut_to_idx, cancel_events = _launch(label, items, _timed(run_one, finished_at))
    try:
        while fut_to_idx:
            timeout = max(0.0, hard_deadline_at - time.monotonic())
            done, _pending = wait(
                list(fut_to_idx.keys()),
                timeout=timeout,
                return_when=FIRST_COMPLETED,
            )
            if not done:
                cutoff_reason = "deadline_reached"
                log.info(
                    "%s wait_all deadline reached; harvested=%d, cancelling=%d",
                    label,
                    len(durations),
                    len(fut_to_idx),
                )
                break
            batch = sorted((fut_to_idx.pop(fut), fut) for fut in done)
            batch.sort(key=lambda pair: finished_at[pair[0]])
            for idx, fut in batch:
                item = items[idx]
                try:
                    result = fut.result()
                except Exception as e:  # noqa: BLE001 - delegated to caller
                    result = on_worker_error(item, e)
                results_by_idx[idx] = result
                finish_order.append(idx)
                finisher_at = finished_at[idx]
                if is_valid(result):
                    durations.append(finisher_at - race_t0)
                    log.info(
                        "%s wait_all took valid result idx=%d in %.0fms "
                        "(%d valid so far)",
                        label,
                        idx,
                        (finisher_at - race_t0) * 1000.0,
                        len(durations),
                    )
        cancelled_idx = _cancel_pending(
            fut_to_idx, cancel_events, items, on_cancel,
            cutoff_reason or "deadline_reached", results_by_idx,
        )
        if cancelled_idx:
            log.info(
                "%s wait_all cancelling %s; reason=%s",
                label,
                cancelled_idx,
                cutoff_reason or "deadline_reached",
            )
        return results_by_idx, _summary(
            label, n, deadline_s, durations=durations, finish_order=finish_order,
            cancelled_idx=cancelled_idx, reason=cutoff_reason or "all_done",
        )
    except BaseException:
        # Leaving on an exception: no straggler may keep calling the
        # serve for an episode that has already ended.
        _abandon(cancel_events)
        raise


def wait_first_m_under_deadline(
    *,
    label: str,
    items: list,
    run_one: Callable[[Any, threading.Event], Any],
    on_cancel: Callable[[Any, str], Any],
    on_worker_error: Callable[[Any, BaseException], Any],
    is_valid: Callable[[Any], bool],
    deadline_s: float,
    keep_m: int,
) -> tuple[dict[int, Any], dict[str, Any]]:
    """Short-m@k race: return as soon as ``keep_m`` valid workers finish.

    Submits ``run_one(item, cancel_event)`` for every entry. As soon as
    ``keep_m`` results pass the caller's ``is_valid`` predicate, every
    still-pending slot has its ``cancel_event`` set (the call's cancel
    watch aborts the in-flight request) and is recorded via
    ``on_cancel(item, "first_m")``. If the hard deadline fires before
    the quorum is reached, pending slots get ``on_cancel(item,
    "deadline_reached")`` instead. If every worker returns but fewer
    than ``keep_m`` were valid, ``reason="all_done"`` and no slots are
    cancelled.

    Exactly the first ``keep_m`` valid finishers are kept. Workers that
    finish together reach the orchestrator in one ``wait`` batch, so the
    batch is taken in finish order (lowest index on a tie) and a valid
    finisher past the quorum is culled like a pending slot.

    ``keep_m`` is clamped to ``[1, len(items)]``. Caller is responsible
    for routing to ``wait_all_under_deadline`` when the cull is off;
    this primitive does not interpret ``None``.

    Returns ``(results_by_index, summary)`` where ``summary["reason"]``
    is in ``{"first_m", "deadline_reached", "all_done", "empty"}``.
    """
    n = len(items)
    keep_m_clamped = max(1, min(int(keep_m), n)) if n > 0 else 0
    if n == 0:
        return {}, _summary(
            label, 0, deadline_s, durations=[], finish_order=[], cancelled_idx=[],
            reason="empty", keep_m=int(keep_m),
        )

    race_t0 = time.monotonic()
    hard_deadline_at = race_t0 + float(deadline_s)
    results_by_idx: dict[int, Any] = {}
    durations: list[float] = []
    finish_order: list[int] = []
    cancelled_idx: list[int] = []
    finished_at: dict[int, float] = {}
    cutoff_reason: str | None = None

    log.info(
        "%s wait_first_m launching N=%d, keep_m=%d, deadline=%.0fs",
        label,
        n,
        keep_m_clamped,
        float(deadline_s),
    )
    fut_to_idx, cancel_events = _launch(label, items, _timed(run_one, finished_at))
    try:
        while fut_to_idx:
            timeout = max(0.0, hard_deadline_at - time.monotonic())
            done, _pending = wait(
                list(fut_to_idx.keys()),
                timeout=timeout,
                return_when=FIRST_COMPLETED,
            )
            if not done:
                cutoff_reason = "deadline_reached"
                log.info(
                    "%s wait_first_m deadline reached; valid=%d/%d, cancelling=%d",
                    label,
                    len(durations),
                    keep_m_clamped,
                    len(fut_to_idx),
                )
                break
            batch = sorted(
                (fut_to_idx.pop(fut), fut) for fut in done
            )
            batch.sort(key=lambda pair: finished_at[pair[0]])
            for idx, fut in batch:
                item = items[idx]
                try:
                    result = fut.result()
                except Exception as e:  # noqa: BLE001 - delegated to caller
                    result = on_worker_error(item, e)
                finish_order.append(idx)
                if not is_valid(result):
                    results_by_idx[idx] = result
                    continue
                if len(durations) >= keep_m_clamped:
                    cancelled_idx.append(idx)
                    results_by_idx[idx] = on_cancel(item, "first_m")
                    continue
                results_by_idx[idx] = result
                finisher_at = finished_at[idx]
                durations.append(finisher_at - race_t0)
                log.info(
                    "%s wait_first_m took valid result idx=%d in %.0fms "
                    "(%d/%d valid so far)",
                    label,
                    idx,
                    (finisher_at - race_t0) * 1000.0,
                    len(durations),
                    keep_m_clamped,
                )
            if cutoff_reason is None and len(durations) >= keep_m_clamped:
                cutoff_reason = "first_m"
                log.info(
                    "%s wait_first_m quorum reached (%d valid >= keep_m=%d); "
                    "cancelling %d pending",
                    label,
                    len(durations),
                    keep_m_clamped,
                    len(fut_to_idx),
                )
                break
        cancelled_idx += _cancel_pending(
            fut_to_idx, cancel_events, items, on_cancel, cutoff_reason or "first_m", results_by_idx
        )
        if cancelled_idx:
            log.info(
                "%s wait_first_m cancelling %s; reason=%s",
                label,
                cancelled_idx,
                cutoff_reason or "first_m",
            )
        return results_by_idx, _summary(
            label, n, deadline_s, durations=durations, finish_order=finish_order,
            cancelled_idx=cancelled_idx, reason=cutoff_reason or "all_done",
            keep_m=keep_m_clamped,
        )
    except BaseException:
        # Leaving on an exception: no straggler may keep calling the
        # serve for an episode that has already ended.
        _abandon(cancel_events)
        raise
