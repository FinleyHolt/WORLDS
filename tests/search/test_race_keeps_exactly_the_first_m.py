"""The keep-first-M race keeps exactly M valid Reasoners, the first to finish.

Workers that finish together reach the orchestrator in one ``wait`` batch;
counting the quorum per batch kept every valid finisher in it, so the
control (launch 5, keep 3) could retain 4 or 5. The batch is forced here by
waiting for every worker before the race looks, and the workers finish in
reverse launch order (each waits for the one before it to end), so the three
kept are the last three launched.
"""

from __future__ import annotations

import concurrent.futures as cf

import worlds.search.reasoning.race as race


def test_a_batch_past_the_quorum_keeps_only_the_first_m(monkeypatch, finish_in_order):
    monkeypatch.setattr(
        race, "wait",
        lambda fs, timeout, return_when: cf.wait(fs, timeout=timeout, return_when=cf.ALL_COMPLETED),
    )

    finish_in = finish_in_order([4, 3, 2, 1, 0])

    def run_one(i, cancel_event):
        finish_in(i)
        return {"idx": i, "valid": True}

    results, summary = race.wait_first_m_under_deadline(
        label="t", items=list(range(5)), run_one=run_one,
        on_cancel=lambda i, reason: {"idx": i, "valid": False, "culled": reason},
        on_worker_error=lambda i, e: {"idx": i, "valid": False},
        is_valid=lambda r: r["valid"], deadline_s=30.0, keep_m=3,
    )
    kept = sorted(i for i, r in results.items() if r["valid"])
    assert kept == [2, 3, 4]
    assert sorted(summary["cancelled_indices"]) == [0, 1]
    assert summary["reason"] == "first_m" and len(summary["valid_durations_ms"]) == 3
    assert all(results[i]["culled"] == "first_m" for i in (0, 1))


def test_workers_are_daemon_threads_outside_the_executor_registry(monkeypatch):
    """A wedged Reasoner never holds the runner open at exit, on any CPython.

    Python 3.14's ``ThreadPoolExecutor`` carries no ``_initializer``; the race
    raised AttributeError there when it reached into the executor's private
    worker spawn. The workers are plain daemon threads, so the interpreter's
    exit join (``concurrent.futures.thread._threads_queues``) never sees them.
    """
    import concurrent.futures.thread as cf_thread
    import threading

    original_init = cf.ThreadPoolExecutor.__init__

    def init_without_initializer(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        del self._initializer

    monkeypatch.setattr(cf.ThreadPoolExecutor, "__init__", init_without_initializer)
    seen: dict[int, tuple[bool, bool]] = {}

    def run_one(i, cancel_event):
        me = threading.current_thread()
        seen[i] = (me.daemon, me in cf_thread._threads_queues)
        if i == 0:
            cancel_event.wait(5.0)
            return {"idx": i, "valid": False}
        return {"idx": i, "valid": True}

    results, summary = race.wait_first_m_under_deadline(
        label="t", items=list(range(3)), run_one=run_one,
        on_cancel=lambda i, reason: {"idx": i, "valid": False, "culled": reason},
        on_worker_error=lambda i, e: {"idx": i, "valid": False},
        is_valid=lambda r: r["valid"], deadline_s=30.0, keep_m=2,
    )
    assert sorted(i for i, r in results.items() if r["valid"]) == [1, 2]
    assert summary["cancelled_indices"] == [0] and results[0]["culled"] == "first_m"
    assert seen and all(daemon and not registered for daemon, registered in seen.values())


def test_a_worker_exception_reaches_the_callback():
    def run_one(i, cancel_event):
        if i == 1:
            raise KeyError("boom")
        return {"idx": i, "valid": True}

    errors = []
    results, summary = race.wait_all_under_deadline(
        label="t", items=list(range(3)), run_one=run_one,
        on_cancel=lambda i, reason: {"idx": i, "valid": False},
        on_worker_error=lambda i, e: errors.append((i, type(e))) or {"idx": i, "valid": False},
        is_valid=lambda r: r["valid"], deadline_s=30.0,
    )
    assert errors == [(1, KeyError)]
    assert summary["reason"] == "all_done"
    assert sorted(i for i, r in results.items() if r["valid"]) == [0, 2]
