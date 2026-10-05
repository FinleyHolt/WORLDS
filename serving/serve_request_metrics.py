"""Shared per-request wait-vs-service instrumentation for the serial
GPU server (SAM 3.1).

It runs one GPU forward at a time behind a process-wide lock. The client-side per-call wall the
bench logs (e.g. ``phase_a round=N: pipelined detect wall=``) conflates two
things that imply opposite fixes:

* **wait** — time a request sat QUEUED between arrival (admission, or
  handler entry where there is no admission gate) and acquiring the
  serial lock. Pure contention behind other lanes on a busy shared
  server. A replica on a free GPU drains this.
* **service** — time the lock was held doing the real work. More
  replicas only cut this if you also add GPUs.

This module is the single implementation of that split, used
identically by both servers so the offline serve-metrics parser
and ``report.py`` treat them uniformly. It is pure measurement: it never changes inputs,
outputs, or the lock's acquire/release pairing.

Usage (server side)::

    from serving.serve_request_metrics import (
        RequestMetrics, ReqTimer, register_metrics_route,
    )

    _rm = RequestMetrics("sam", ("segment", "segment_batch", "detect"),
                          max_inflight=_MAX_INFLIGHT)
    register_metrics_route(app, _rm)

    # servers WITH a FastAPI admission dependency: begin in the
    # dependency (so wait captures the admission-semaphore wait too),
    # end in its finally (exception-safe in_server bookkeeping):
    def _admission():
        t = _rm.begin()
        if not _sem.acquire(timeout=...):
            _rm.admission_timeout()
            raise HTTPException(503, ...)
        try:
            yield t
        finally:
            _sem.release()
            _rm.end()

    @app.post("/segment")
    def segment(req, _t: ReqTimer = Depends(_admission)):
        with _rm.section(_t, "segment", _state_lock):
            ... GPU forward ...

    # servers WITHOUT an admission dependency: begin at handler
    # entry, end in a finally:
    @app.post("/op")
    def op(req):
        _t = _rm.begin()
        try:
            with _rm.section(_t, "op", _serial_lock):
                ... GPU work ...
        finally:
            _rm.end()
"""

from __future__ import annotations

import threading
import time
from typing import Any


class ReqTimer:
    """Per-request stopwatch. ``t_arrive`` is stamped at ``begin()``
    (admission entry, or handler entry where there is no admission
    gate); the section stamps the lock-acquired instant."""

    __slots__ = ("t_arrive", "_t_lock")

    def __init__(self) -> None:
        self.t_arrive = time.perf_counter()
        self._t_lock = 0.0


class RequestMetrics:
    """Thread-safe cumulative wait/service counters + live gauges for
    one server. ``waiting`` (queue depth) is derived as
    ``in_server - gpu_inflight`` so it is exception-safe by
    construction and never goes negative."""

    def __init__(
        self, service: str, endpoints: tuple[str, ...], max_inflight: int
    ) -> None:
        self.service = service
        self._max_inflight = int(max_inflight)
        # Boot marker: the cumulative counters reset with the process, and
        # a t0/tN pair spanning a restart otherwise fabricates a verdict —
        # the delta reader refuses pairs whose markers differ.
        self._started_ts = time.time()
        self._lock = threading.Lock()
        self._m: dict[str, Any] = {
            "requests_total": 0,
            "in_server": 0,
            "gpu_inflight": 0,
            "admission_timeouts_total": 0,
            "wait_seconds_sum": 0.0,
            "wait_seconds_max": 0.0,
            "service_seconds_sum": 0.0,
            "service_seconds_max": 0.0,
            "by_endpoint": {
                ep: {"n": 0, "wait_sum": 0.0, "service_sum": 0.0} for ep in endpoints
            },
        }

    # ── request lifecycle ──

    def begin(self) -> ReqTimer:
        t = ReqTimer()
        with self._lock:
            self._m["requests_total"] += 1
            self._m["in_server"] += 1
        return t

    def end(self) -> None:
        """Balance ``begin()``. Call in the admission ``finally`` (gated
        servers) or the handler ``finally`` (ungated). Always runs, so
        ``in_server`` is exception-safe."""
        with self._lock:
            self._m["in_server"] -= 1

    def admission_timeout(self) -> None:
        """The inflight gate timed out: this request never reaches a
        section. Undo ``begin()``'s ``in_server`` and count the 503."""
        with self._lock:
            self._m["in_server"] -= 1
            self._m["admission_timeouts_total"] += 1

    def section(
        self, timer: ReqTimer, endpoint: str, lock: "threading.Lock | Any"
    ) -> "_Section":
        """Context manager wrapping the serial-GPU ``lock`` section.
        Books wait = lock-acquired - arrival, service = release -
        lock-acquired. Acquire/release of ``lock`` is byte-identical to
        a bare ``with lock:``."""
        return _Section(self, timer, endpoint, lock)

    # ── readout ──

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            in_server = int(self._m["in_server"])
            gpu_inflight = int(self._m["gpu_inflight"])
            wait_sum = float(self._m["wait_seconds_sum"])
            service_sum = float(self._m["service_seconds_sum"])
            by_ep = {
                ep: {
                    "n": int(st["n"]),
                    "wait_sum": float(st["wait_sum"]),
                    "service_sum": float(st["service_sum"]),
                }
                for ep, st in self._m["by_endpoint"].items()
            }
            snap: dict[str, Any] = {
                "service": self.service,
                "requests_total": int(self._m["requests_total"]),
                "in_server": in_server,
                "gpu_inflight": gpu_inflight,
                "admission_timeouts_total": int(self._m["admission_timeouts_total"]),
                "wait_seconds_sum": wait_sum,
                "wait_seconds_max": float(self._m["wait_seconds_max"]),
                "service_seconds_sum": service_sum,
                "service_seconds_max": float(self._m["service_seconds_max"]),
                "by_endpoint": by_ep,
            }
        served = sum(s["n"] for s in by_ep.values())
        snap["waiting"] = max(0, in_server - gpu_inflight)
        snap["wait_seconds_avg"] = wait_sum / served if served else 0.0
        snap["service_seconds_avg"] = service_sum / served if served else 0.0
        snap["max_inflight"] = self._max_inflight
        snap["started_ts"] = self._started_ts
        snap["ts"] = time.time()
        return snap


class _Section:
    __slots__ = ("_rm", "_t", "_endpoint", "_lock")

    def __init__(
        self,
        rm: RequestMetrics,
        timer: ReqTimer,
        endpoint: str,
        lock: "threading.Lock | Any",
    ) -> None:
        self._rm = rm
        self._t = timer
        self._endpoint = endpoint
        self._lock = lock

    def __enter__(self) -> "_Section":
        self._lock.acquire()
        now = time.perf_counter()
        self._t._t_lock = now
        wait_s = now - self._t.t_arrive
        m = self._rm._m
        with self._rm._lock:
            m["gpu_inflight"] += 1
            m["wait_seconds_sum"] += wait_s
            if wait_s > m["wait_seconds_max"]:
                m["wait_seconds_max"] = wait_s
            ep = m["by_endpoint"].get(self._endpoint)
            if ep is not None:
                ep["n"] += 1
                ep["wait_sum"] += wait_s
        return self

    def __exit__(self, *exc: Any) -> None:
        # Returns None (falsy) so an exception in the body always
        # propagates — never suppressed — matching a bare ``with lock``.
        try:
            svc = time.perf_counter() - self._t._t_lock
            m = self._rm._m
            with self._rm._lock:
                m["gpu_inflight"] -= 1
                m["service_seconds_sum"] += svc
                if svc > m["service_seconds_max"]:
                    m["service_seconds_max"] = svc
                ep = m["by_endpoint"].get(self._endpoint)
                if ep is not None:
                    ep["service_sum"] += svc
        finally:
            self._lock.release()


def register_metrics_route(app: Any, rm: RequestMetrics) -> None:
    """Add ``GET /metrics`` (JSON snapshot) to a FastAPI app. The bench
    snapshots this t0/tN (like vLLM's ``/metrics``) and diffs it."""

    @app.get("/metrics")
    def _metrics() -> dict[str, Any]:  # noqa: D401  (route fn)
        return rm.snapshot()
