"""A worker the campaign loses never hangs the run, and never takes its siblings' rows.

``multiprocessing.Pool.imap_unordered`` waits forever on a task whose worker
was SIGKILLed (a cgroup OOM), and one exception escaping a task makes the
pool terminate every in-flight episode. The campaign runs over a
``ProcessPoolExecutor`` instead (``cli._run_pool``): a dead worker breaks the
pool, which surfaces at once; the episodes in flight then are landed infra
by the parent, put back on the queue while their infra attempts are under
the cap, and a fresh pool flies on. An exception escaping one task (a row
landing that failed past its retries) loses that episode only. Vacuity
floor: the kill and the raise really happened, every item is answered
exactly once, and the siblings landed.
"""

from __future__ import annotations

import time
from collections import deque

from benchmarks.citynav.run import cli
from tests.citynav import pool_tasks


def _run(task, items, marks, *, workers: int, requeue_limit: int = 3):
    results: list[int] = []
    lost: list[tuple[int, str]] = []
    tries: dict[int, int] = {}

    def on_lost(item, exc) -> bool:
        lost.append((item[0], type(exc).__name__))
        tries[item[0]] = tries.get(item[0], 0) + 1
        return type(exc).__name__ == "BrokenProcessPool" and tries[item[0]] < requeue_limit

    t0 = time.monotonic()
    cli._run_pool(
        deque((i, str(marks)) for i in items), workers=workers, task=task,
        on_result=lambda item, result: results.append(result[0]), on_lost=on_lost,
    )
    return results, lost, time.monotonic() - t0


def test_a_worker_killed_mid_task_breaks_the_pool_and_the_run_flies_on(tmp_path):
    results, lost, wall_s = _run(pool_tasks.killed_once, range(6), tmp_path, workers=3)
    assert wall_s < 60.0
    assert (2, "BrokenProcessPool") in lost
    # Every item answered: the killed one and its lost siblings flown again.
    assert sorted(results) == list(range(6))
    assert sorted(p.name for p in tmp_path.glob("done_*")) == [f"done_{i}" for i in range(6)]


def test_an_episode_that_kills_its_worker_every_time_stops_at_the_cap(tmp_path):
    results, lost, wall_s = _run(pool_tasks.always_killed, range(4), tmp_path, workers=1,
                                 requeue_limit=2)
    assert wall_s < 60.0
    assert [item for item, _ in lost].count(2) == 2
    assert 2 not in results and sorted(results) == [0, 1, 3]


def test_an_error_escaping_one_task_loses_that_episode_only(tmp_path):
    results, lost, _ = _run(pool_tasks.stale_write, range(4), tmp_path, workers=4)
    assert lost == [(0, "OSError")]
    assert sorted(results) == [1, 2, 3]
    assert sorted(p.name for p in tmp_path.glob("done_*")) == ["done_1", "done_2", "done_3"]
