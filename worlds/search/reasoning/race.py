"""The races that launch L Reasoners and keep the first M (§III-C, Algorithm 1 lines 1 and 4).

L Reasoners differ only in sampling seed; keeping the first M valid ones
(short-m@k, arXiv 2505.17813) diversifies the hypotheses and bounds the
compile's wall clock. Each worker runs on its own daemon thread, so a
cancelled straggler never holds up interpreter exit.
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

    A ``ThreadPoolExecutor`` worker is joined at interpreter exit, so a
    wedged one would block runner exit; a bare daemon thread does not.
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
        # ``fut.cancel()`` reaches only an unstarted worker; the event is
        # what aborts an in-flight request (``worlds.llm.http``).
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
    """The race's summary: launches, valid finishers' times (ms), finish
    order, harvested and cancelled slots, and why it ended."""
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


def wait_first_m_under_deadline(
    *,
    label: str,
    items: list,
    run_one: Callable[[Any, threading.Event], Any],
    on_cancel: Callable[[Any, str], Any],
    is_valid: Callable[[Any], bool],
    deadline_s: float,
    keep_m: int | None,
) -> tuple[dict[int, Any], dict[str, Any]]:
    """Short-m@k race: return as soon as ``keep_m`` valid workers finish.

    Runs ``run_one(item, cancel_event)`` for every item. Once ``keep_m``
    results pass ``is_valid``, every pending slot's ``cancel_event`` is set
    (``worlds.llm.http`` then aborts its request) and it is recorded via
    ``on_cancel(item, "first_m")``; at the deadline, via
    ``on_cancel(item, "deadline_reached")``. Fewer than ``keep_m`` valid
    (always, with ``keep_m=None``) ends with ``"all_done"``. Exactly the
    first ``keep_m`` valid finishers are kept: a ``wait`` batch is taken in
    finish order (lowest index on a tie), and a valid finisher past the
    quorum is culled. A worker's exception cancels every slot and leaves.

    Returns ``(results_by_index, summary)``.
    """
    n = len(items)
    quorum = n + 1 if keep_m is None else keep_m

    race_t0 = time.monotonic()
    hard_deadline_at = race_t0 + float(deadline_s)
    results_by_idx: dict[int, Any] = {}
    durations: list[float] = []
    finish_order: list[int] = []
    cancelled_idx: list[int] = []
    finished_at: dict[int, float] = {}
    cutoff_reason: str | None = None

    log.info("%s race launching N=%d, keep_m=%s, deadline=%.0fs", label, n, keep_m, float(deadline_s))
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
                    "%s race deadline reached; valid=%d, keep_m=%s, cancelling=%d",
                    label, len(durations), keep_m, len(fut_to_idx),
                )
                break
            batch = sorted(
                (fut_to_idx.pop(fut), fut) for fut in done
            )
            batch.sort(key=lambda pair: finished_at[pair[0]])
            for idx, fut in batch:
                result = fut.result()
                finish_order.append(idx)
                if not is_valid(result):
                    results_by_idx[idx] = result
                    continue
                if len(durations) >= quorum:
                    cancelled_idx.append(idx)
                    results_by_idx[idx] = on_cancel(items[idx], "first_m")
                    continue
                results_by_idx[idx] = result
                finisher_at = finished_at[idx]
                durations.append(finisher_at - race_t0)
                log.info(
                    "%s race took valid result idx=%d in %.0fms (%d valid so far, keep_m=%s)",
                    label, idx, (finisher_at - race_t0) * 1000.0, len(durations), keep_m,
                )
            if cutoff_reason is None and len(durations) >= quorum:
                cutoff_reason = "first_m"
                log.info(
                    "%s race quorum reached (%d valid >= keep_m=%d); cancelling %d pending",
                    label, len(durations), quorum, len(fut_to_idx),
                )
                break
        cancelled_idx += _cancel_pending(
            fut_to_idx, cancel_events, items, on_cancel, cutoff_reason or "first_m", results_by_idx
        )
        if cancelled_idx:
            log.info("%s race cancelling %s; reason=%s", label, cancelled_idx, cutoff_reason or "first_m")
        return results_by_idx, _summary(
            label, n, deadline_s, durations=durations, finish_order=finish_order,
            cancelled_idx=cancelled_idx, reason=cutoff_reason or "all_done",
            keep_m=keep_m,
        )
    except BaseException:
        _abandon(cancel_events)
        raise
