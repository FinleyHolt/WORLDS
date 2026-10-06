"""A worker the campaign loses never hangs the run, and never takes its siblings' rows.

``multiprocessing.Pool.imap_unordered`` waits forever on a task whose worker
was SIGKILLed (a cgroup OOM), and one exception escaping a task makes the
pool terminate every in-flight episode. The campaign runs over a
``ProcessPoolExecutor`` instead (``cli._run_pool``): a dead worker breaks the
pool, which surfaces at once; the episodes in flight then are landed infra
by the parent and put back on the queue at random places, and a fresh pool
flies on. The parent cannot tell which of them killed the worker, so a
break is charged to none of them; past ``cli._MAX_POOL_BREAKS`` breaks the
run stops and names the items in flight at every break. An exception
escaping one task (a row landing that failed past its retries) loses that
episode only. Vacuity floor: the kill and the raise really happened, every
item is answered exactly once, and the siblings landed.
"""

from __future__ import annotations

import random
import time
from collections import deque

import pytest

from benchmarks.citynav.run import cli
from tests.citynav import pool_tasks


def _run(task, items, marks, *, workers: int, rng: random.Random | None = None):
    results: list[int] = []
    lost: list[tuple[int, str]] = []

    t0 = time.monotonic()
    cli._run_pool(
        deque((i, str(marks)) for i in items), workers=workers, task=task,
        on_result=lambda item, result: results.append(result[0]),
        on_lost=lambda item, exc: lost.append((item[0], type(exc).__name__)),
        name=lambda item: str(item[0]), rng=rng,
    )
    return results, lost, time.monotonic() - t0


def test_a_worker_killed_mid_task_breaks_the_pool_and_the_run_flies_on(tmp_path):
    results, lost, wall_s = _run(pool_tasks.killed_once, range(6), tmp_path, workers=3)
    assert wall_s < 60.0
    assert (2, "BrokenProcessPool") in lost
    # Every item answered: the killed one and its lost siblings flown again.
    assert sorted(results) == list(range(6))
    assert sorted(p.name for p in tmp_path.glob("done_*")) == [f"done_{i}" for i in range(6)]


def test_a_broken_pools_episodes_go_back_at_random_places_not_together_at_the_tail(tmp_path):
    """Put back together at the tail, an episode that kills its worker every
    time flies again beside the same siblings and breaks the pool under them
    again; scattered, it meets others."""
    results, lost, _ = _run(pool_tasks.killed_once_beside_a_sibling, range(10), tmp_path,
                            workers=2, rng=random.Random(1))  # both go back second in line
    assert sorted(item for item, _ in lost) == [2, 3]
    assert sorted(results) == list(range(10))
    assert {2, 3}.isdisjoint(results[-2:]), results


def test_an_episode_that_kills_its_worker_every_time_stops_the_run_naming_it(tmp_path):
    results: list[int] = []
    with pytest.raises(cli.PoolGaveUp, match=r"in flight at every break: 2\b"):
        cli._run_pool(
            deque((i, str(tmp_path)) for i in range(4)), workers=1, task=pool_tasks.always_killed,
            on_result=lambda item, result: results.append(result[0]),
            on_lost=lambda item, exc: results.append(-1 - item[0]),
            name=lambda item: str(item[0]),
        )
    # Flown once per break the run rode out, and once more for the break it stopped at.
    assert results.count(-3) == cli._MAX_POOL_BREAKS + 1
    assert 2 not in results and {0, 1} <= set(results)


def test_an_error_escaping_one_task_loses_that_episode_only(tmp_path):
    results, lost, _ = _run(pool_tasks.stale_write, range(4), tmp_path, workers=4)
    assert lost == [(0, "OSError")]
    assert sorted(results) == [1, 2, 3]
    assert sorted(p.name for p in tmp_path.glob("done_*")) == ["done_1", "done_2", "done_3"]
