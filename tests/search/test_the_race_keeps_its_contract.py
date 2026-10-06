"""The two races the compile runs its Reasoners under keep their whole contract.

``wait_all_under_deadline`` waits for every worker or the hard deadline;
``wait_first_m_under_deadline`` returns once ``keep_m`` valid workers have
finished. Either way a straggler's cancel event is set (the transport's
cancel watch aborts its request on it), the caller's ``on_cancel`` records it
with the reason the race ended, the harvested and cancelled indices
partition the launch, an invalid result never counts toward the quorum, and
the valid durations are milliseconds from the race's start. Workers here are
real threads; one that blocks waits on its own cancel event, so a race that
never set it would hold the test for its full five seconds. Where the order
workers finish in matters, each waits for the one before it to end, not on
a sleep.
"""

from __future__ import annotations

import threading
import time

import pytest

import worlds.search.reasoning.race as race

#: How long a blocking worker waits on its cancel event before giving up.
BLOCK_S = 5.0
#: A deadline a worker that returns at once beats on a loaded machine, and
#: one a blocked worker never does.
DEADLINE_S = 0.5


def _callbacks(seen_cancel: dict):
    return dict(
        on_cancel=lambda i, reason: seen_cancel.setdefault(i, {"idx": i, "valid": False, "culled": reason}),
        on_worker_error=lambda i, e: {"idx": i, "valid": False, "error": type(e).__name__},
        is_valid=lambda r: bool(r and r.get("valid")),
    )


def _worker(plan: dict, events: dict, finish_in=None):
    """``plan[i]``: ("ok", sleep_s) | ("invalid", sleep_s) | ("block",) | ("raise",).
    With ``finish_in`` (the ``finish_in_order`` fixture's), the finishers end
    in its order before they sleep."""

    def run_one(i, cancel_event):
        events[i] = cancel_event
        kind, *arg = plan[i]
        if kind == "block":
            cancel_event.wait(BLOCK_S)
            return {"idx": i, "valid": True, "late": True}
        if kind == "raise":
            raise KeyError(i)
        if finish_in is not None:
            finish_in(i)
        time.sleep(arg[0])
        return {"idx": i, "valid": kind == "ok"}

    return run_one


@pytest.mark.parametrize("wait", ["all", "first_m"])
def test_no_items_is_an_empty_race(wait):
    kw = dict(label="t", items=[], run_one=None, on_cancel=None, on_worker_error=None,
              is_valid=None, deadline_s=7.0)
    if wait == "all":
        results, summary = race.wait_all_under_deadline(**kw)
    else:
        results, summary = race.wait_first_m_under_deadline(**kw, keep_m=3)
        assert summary["keep_m"] == 3
    assert results == {}
    assert (summary["n_launch"], summary["reason"], summary["deadline_s"]) == (0, "empty", 7.0)
    assert summary["harvested_indices"] == summary["cancelled_indices"] == summary["valid_durations_ms"] == []


def test_wait_all_harvests_every_finisher_and_counts_only_the_valid():
    events: dict = {}
    cancelled: dict = {}
    t0 = time.monotonic()
    results, summary = race.wait_all_under_deadline(
        label="t", items=[0, 1, 2, 3],
        run_one=_worker({0: ("ok", 0.05), 1: ("invalid", 0.0), 2: ("raise",), 3: ("ok", 0.1)}, events),
        deadline_s=30.0, **_callbacks(cancelled),
    )
    wall_ms = (time.monotonic() - t0) * 1000.0
    assert summary["reason"] == "all_done" and summary["n_launch"] == 4
    assert summary["harvested_indices"] == [0, 1, 2, 3] and summary["cancelled_indices"] == []
    assert results[2] == {"idx": 2, "valid": False, "error": "KeyError"} and cancelled == {}
    durations = summary["valid_durations_ms"]
    assert len(durations) == 2 and all(40.0 <= d <= wall_ms + 1.0 for d in durations)
    assert not any(e.is_set() for e in events.values())


def test_wait_all_cancels_a_straggler_at_the_deadline():
    events: dict = {}
    cancelled: dict = {}
    t0 = time.monotonic()
    results, summary = race.wait_all_under_deadline(
        label="t", items=[0, 1], run_one=_worker({0: ("ok", 0.0), 1: ("block",)}, events),
        deadline_s=DEADLINE_S, **_callbacks(cancelled),
    )
    assert time.monotonic() - t0 < BLOCK_S  # the deadline, not the straggler, ended it
    assert events[1].is_set() and not events[0].is_set()
    assert summary["reason"] == "deadline_reached"
    assert (summary["harvested_indices"], summary["cancelled_indices"]) == ([0], [1])
    assert results[1] == {"idx": 1, "valid": False, "culled": "deadline_reached"}
    assert results[0]["valid"] and len(summary["valid_durations_ms"]) == 1


@pytest.mark.parametrize("keep_m, kept", [(0, 1), (1, 1), (2, 2), (9, 3)])
def test_keep_m_is_clamped_to_one_and_the_launch(keep_m, kept, finish_in_order):
    events: dict = {}
    results, summary = race.wait_first_m_under_deadline(
        label="t", items=[0, 1, 2],
        run_one=_worker({0: ("ok", 0.0), 1: ("ok", 0.0), 2: ("ok", 0.0)}, events,
                        finish_in_order([0, 1, 2])),
        deadline_s=30.0, keep_m=keep_m, **_callbacks({}),
    )
    assert summary["keep_m"] == kept
    assert sorted(i for i, r in results.items() if r["valid"]) == list(range(kept))
    assert summary["harvested_indices"] == list(range(kept))
    assert summary["cancelled_indices"] == list(range(kept, 3))
    assert summary["reason"] == "first_m"


def test_a_single_launch_is_raced_not_skipped():
    results, summary = race.wait_first_m_under_deadline(
        label="t", items=["only"], run_one=lambda item, ev: {"idx": 0, "valid": True},
        deadline_s=30.0, keep_m=1, **_callbacks({}),
    )
    assert results == {0: {"idx": 0, "valid": True}}
    assert (summary["n_launch"], summary["keep_m"], summary["reason"]) == (1, 1, "first_m")


def test_an_invalid_finisher_never_counts_toward_the_quorum(finish_in_order):
    events: dict = {}
    cancelled: dict = {}
    results, summary = race.wait_first_m_under_deadline(
        label="t", items=[0, 1, 2],
        run_one=_worker({0: ("invalid", 0.0), 1: ("ok", 0.15), 2: ("block",)}, events,
                        finish_in_order([0, 1])),
        deadline_s=30.0, keep_m=1, **_callbacks(cancelled),
    )
    assert results[0] == {"idx": 0, "valid": False}  # kept as returned, not culled
    assert results[1] == {"idx": 1, "valid": True}
    assert (summary["harvested_indices"], summary["cancelled_indices"]) == ([0, 1], [2])
    assert events[2].is_set() and cancelled[2]["culled"] == "first_m"
    (d,) = summary["valid_durations_ms"]
    assert 140.0 <= d < 5000.0


def test_first_m_cancels_its_stragglers_at_the_deadline_with_that_reason():
    events: dict = {}
    cancelled: dict = {}
    t0 = time.monotonic()
    results, summary = race.wait_first_m_under_deadline(
        label="t", items=[0, 1, 2],
        run_one=_worker({0: ("ok", 0.0), 1: ("block",), 2: ("block",)}, events),
        deadline_s=DEADLINE_S, keep_m=2, **_callbacks(cancelled),
    )
    assert time.monotonic() - t0 < BLOCK_S
    assert summary["reason"] == "deadline_reached"
    assert (summary["harvested_indices"], summary["cancelled_indices"]) == ([0], [1, 2])
    assert all(events[i].is_set() for i in (1, 2))
    assert {cancelled[i]["culled"] for i in (1, 2)} == {"deadline_reached"}
    assert results[0]["valid"] and len(summary["valid_durations_ms"]) == 1


def test_every_worker_finishing_short_of_the_quorum_is_all_done():
    results, summary = race.wait_first_m_under_deadline(
        label="t", items=[0, 1],
        run_one=_worker({0: ("ok", 0.0), 1: ("invalid", 0.0)}, {}),
        deadline_s=30.0, keep_m=2, **_callbacks({}),
    )
    assert summary["reason"] == "all_done" and summary["cancelled_indices"] == []
    assert results == {0: {"idx": 0, "valid": True}, 1: {"idx": 1, "valid": False}}


def test_a_straggler_cancelled_after_the_race_returns_is_on_its_own_thread():
    """The race returns at the deadline without joining the straggler; its
    thread ends on its own once the event it waits on is set."""
    events: dict = {}
    race.wait_all_under_deadline(
        label="straggler", items=[0], run_one=_worker({0: ("block",)}, events),
        deadline_s=0.05, **_callbacks({}),
    )
    assert events[0].is_set()
    for t in threading.enumerate():
        if t.name == "straggler_0":
            t.join(2.0)
            assert not t.is_alive()


@pytest.mark.parametrize("wait", ["all", "first_m"])
def test_a_valid_duration_is_milliseconds_from_the_start_to_one_decimal(monkeypatch, wait):
    """On a clock the test owns: the race starts at 100.0 s and its one worker
    finishes at 100.0123456 s, so the duration is 12.3456 ms, kept as 12.3."""
    main = threading.main_thread()
    reads: list[float] = []

    def clock() -> float:
        if threading.current_thread() is not main:
            return 100.0123456  # the worker's finish
        reads.append(0.0)
        return 100.0 if len(reads) <= 2 else 100.0123456  # start, first wait, then the finish

    monkeypatch.setattr(race.time, "monotonic", clock)
    kw = dict(label="t", items=[0], run_one=lambda i, ev: {"idx": i, "valid": True},
              deadline_s=30.0, **_callbacks({}))
    if wait == "all":
        _, summary = race.wait_all_under_deadline(**kw)
    else:
        _, summary = race.wait_first_m_under_deadline(**kw, keep_m=1)
    assert summary["valid_durations_ms"] == [12.3]


@pytest.mark.parametrize("wait", ["all", "first_m"])
def test_an_error_the_caller_raises_cancels_every_slot_first(wait):
    """A worker's failure the caller does not absorb (a defect, not a
    Reasoner's own) leaves the race at once, and every slot still running
    has its cancel event set first: no straggler keeps calling the serve for
    an episode that has already ended."""
    events: dict = {}
    started = threading.Barrier(3, timeout=BLOCK_S)

    def run_one(i, cancel_event):
        events[i] = cancel_event
        started.wait()
        if i == 0:
            raise KeyError("buildings_9")
        cancel_event.wait(BLOCK_S)
        return {"idx": i, "valid": True}

    def reraise(_i, exc):
        raise exc

    kw = dict(label="t", items=[0, 1, 2], run_one=run_one, on_cancel=lambda i, r: None,
              on_worker_error=reraise, is_valid=lambda r: True, deadline_s=30.0)
    t0 = time.monotonic()
    with pytest.raises(KeyError):
        if wait == "all":
            race.wait_all_under_deadline(**kw)
        else:
            race.wait_first_m_under_deadline(**kw, keep_m=2)
    assert time.monotonic() - t0 < BLOCK_S
    assert events[1].is_set() and events[2].is_set()
