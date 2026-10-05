"""Concurrent-reasoner primitives for the compile pipeline.

``wait_all_under_deadline`` fans out N workers and waits for every
one to finish or for the hard deadline to fire. Stragglers past the
deadline get their per-slot ``cancel_event`` set so the HTTP
watchdog tears down their in-flight vLLM stream.

``wait_first_m_under_deadline`` is the short-m@k variant: same fan
out and same cancellation semantics, but returns as soon as ``m``
workers have produced a valid result (per the caller's
``is_valid`` predicate). The remaining ``N - m`` slots get their
``cancel_event`` set and are recorded via the caller's
``on_cancel`` callback.

Worker threads run in ``_DaemonThreadPoolExecutor`` so cancelled
stragglers never keep the orchestrator alive past its main flow.
"""

from __future__ import annotations

import logging
import threading
import time
import weakref
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from concurrent.futures import thread as _futures_thread
from typing import Any, Callable

log = logging.getLogger(__name__)


class _DaemonThreadPoolExecutor(ThreadPoolExecutor):
    """ThreadPoolExecutor whose workers are disposable daemon threads.

    The race calls ``shutdown(wait=False, cancel_futures=True)`` so the
    orchestrator stops awaiting wedged workers (a remote vLLM stream may
    keep flowing server-side, but the local thread is forfeit). Stock
    ``ThreadPoolExecutor`` workers are non-daemon and join at interpreter
    shutdown, blocking runner exit. Daemonic workers, plus skipping the
    atexit-join registry, keep cooperatively-cancelled workers from
    outliving the orchestrator.
    """

    def _adjust_thread_count(self) -> None:
        if self._idle_semaphore.acquire(timeout=0):
            return

        def weakref_cb(_, q=self._work_queue) -> None:
            q.put(None)

        num_threads = len(self._threads)
        if num_threads < self._max_workers:
            thread_name = f"{self._thread_name_prefix or self}_{num_threads}"
            t = threading.Thread(
                name=thread_name,
                target=_futures_thread._worker,
                args=(
                    weakref.ref(self, weakref_cb),
                    self._work_queue,
                    self._initializer,
                    self._initargs,
                ),
                daemon=True,
            )
            t.start()
            self._threads.add(t)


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
    slot's ``cancel_event`` (the LLM HTTP watchdog in
    ``llm_http._start_cancel_watchdog`` closes the in-flight client on
    set, aborting the vLLM request server-side and freeing the KV slot)
    and then records the slot via ``on_cancel(item, "deadline_reached")``.
    Worker exceptions go through ``on_worker_error(item, exc)`` and do
    not stop the orchestrator.

    Returns ``(results_by_index, summary)`` where ``summary["reason"]``
    is in ``{"all_done", "deadline_reached"}``. Empty ``items`` returns
    an empty mapping and ``reason="empty"``.
    """
    n = len(items)
    if n == 0:
        return {}, {
            "label": label,
            "n_launch": 0,
            "deadline_s": float(deadline_s),
            "valid_durations_ms": [],
            "harvested_indices": [],
            "cancelled_indices": [],
            "reason": "empty",
        }

    race_t0 = time.monotonic()
    hard_deadline_at = race_t0 + float(deadline_s)
    results_by_idx: dict[int, Any] = {}
    durations: list[float] = []
    cancelled_idx: list[int] = []
    fut_to_idx: dict[Future, int] = {}
    cancel_events: dict[int, threading.Event] = {}
    cutoff_reason: str | None = None

    log.info(
        "%s wait_all launching N=%d, deadline=%.0fs",
        label,
        n,
        float(deadline_s),
    )

    pool = _DaemonThreadPoolExecutor(max_workers=max(1, n))
    try:
        for idx, item in enumerate(items):
            cancel_events[idx] = threading.Event()
            fut_to_idx[pool.submit(run_one, item, cancel_events[idx])] = idx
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
            for fut in done:
                idx = fut_to_idx.pop(fut)
                item = items[idx]
                try:
                    result = fut.result()
                except Exception as e:  # noqa: BLE001 - delegated to caller
                    result = on_worker_error(item, e)
                results_by_idx[idx] = result
                finisher_at = time.monotonic()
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
        for fut, idx in list(fut_to_idx.items()):
            # Setting the event before ``fut.cancel()`` matters: ``fut.cancel()``
            # only aborts not-yet-started futures, so the watchdog spawned by
            # ``_start_cancel_watchdog`` is the actual teardown mechanism for an
            # in-flight vLLM stream.
            cancel_events[idx].set()
            fut.cancel()
            cancelled_idx.append(idx)
            results_by_idx[idx] = on_cancel(
                items[idx], cutoff_reason or "deadline_reached"
            )
        if cancelled_idx:
            log.info(
                "%s wait_all cancelling %s; reason=%s",
                label,
                cancelled_idx,
                cutoff_reason or "deadline_reached",
            )
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    harvested_idx = [i for i in range(n) if i not in cancelled_idx]
    summary = {
        "label": label,
        "n_launch": n,
        "deadline_s": float(deadline_s),
        "valid_durations_ms": [round(d * 1000.0, 1) for d in durations],
        "harvested_indices": harvested_idx,
        "cancelled_indices": list(cancelled_idx),
        "reason": cutoff_reason or "all_done",
    }
    return results_by_idx, summary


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
    still-pending slot has its ``cancel_event`` set (the LLM HTTP
    watchdog tears down the in-flight client) and is recorded via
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
        return {}, {
            "label": label,
            "n_launch": 0,
            "deadline_s": float(deadline_s),
            "keep_m": int(keep_m),
            "valid_durations_ms": [],
            "harvested_indices": [],
            "cancelled_indices": [],
            "reason": "empty",
        }

    race_t0 = time.monotonic()
    hard_deadline_at = race_t0 + float(deadline_s)
    results_by_idx: dict[int, Any] = {}
    durations: list[float] = []
    cancelled_idx: list[int] = []
    fut_to_idx: dict[Future, int] = {}
    cancel_events: dict[int, threading.Event] = {}
    finished_at: dict[int, float] = {}
    cutoff_reason: str | None = None

    def _timed(idx: int, item: Any, cancel_event: threading.Event) -> Any:
        try:
            return run_one(item, cancel_event)
        finally:
            finished_at[idx] = time.monotonic()

    log.info(
        "%s wait_first_m launching N=%d, keep_m=%d, deadline=%.0fs",
        label,
        n,
        keep_m_clamped,
        float(deadline_s),
    )

    pool = _DaemonThreadPoolExecutor(max_workers=max(1, n))
    try:
        for idx, item in enumerate(items):
            cancel_events[idx] = threading.Event()
            fut_to_idx[pool.submit(_timed, idx, item, cancel_events[idx])] = idx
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
        for fut, idx in list(fut_to_idx.items()):
            # Setting the event before ``fut.cancel()`` matters: ``fut.cancel()``
            # only aborts not-yet-started futures, so the watchdog spawned by
            # ``_start_cancel_watchdog`` is the actual teardown mechanism for an
            # in-flight vLLM stream.
            cancel_events[idx].set()
            fut.cancel()
            cancelled_idx.append(idx)
            results_by_idx[idx] = on_cancel(items[idx], cutoff_reason or "first_m")
        if cancelled_idx:
            log.info(
                "%s wait_first_m cancelling %s; reason=%s",
                label,
                cancelled_idx,
                cutoff_reason or "first_m",
            )
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    harvested_idx = [i for i in range(n) if i not in cancelled_idx]
    summary = {
        "label": label,
        "n_launch": n,
        "deadline_s": float(deadline_s),
        "keep_m": keep_m_clamped,
        "valid_durations_ms": [round(d * 1000.0, 1) for d in durations],
        "harvested_indices": harvested_idx,
        "cancelled_indices": list(cancelled_idx),
        "reason": cutoff_reason or "all_done",
    }
    return results_by_idx, summary
