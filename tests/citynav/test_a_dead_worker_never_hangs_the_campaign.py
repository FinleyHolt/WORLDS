"""A worker the campaign loses never hangs the run, and never takes its siblings' rows.

``multiprocessing.Pool.imap_unordered`` waits forever on a task whose worker
was SIGKILLed (a cgroup OOM), and one exception escaping a task makes the
pool terminate every in-flight episode. The campaign runs over a
``ProcessPoolExecutor`` instead (``cli._run_pool``): a dead worker breaks the
pool, which surfaces at once; the episodes in flight then are landed infra
by the parent, uncharged, and each flies again alone, where a death is the
one episode's own and is charged to it. Past ``cli._MAX_POOL_BREAKS``
breaks in a row with no episode finishing the run stops. An exception
escaping one task (a row landing that failed past its retries) loses that
episode only. Vacuity floor: the kill and the raise really happened, every
item is answered exactly once, and the siblings landed.
"""

from __future__ import annotations

import threading
import time
from collections import deque

import pytest

from benchmarks.citynav.run import cli
from tests.citynav import pool_tasks


def _run(task, items, marks, *, workers: int):
    results: list[int] = []
    lost: list[tuple[int, str]] = []

    t0 = time.monotonic()
    cli._run_pool(
        deque((i, str(marks)) for i in items), workers=workers, task=task,
        on_result=lambda item, result: results.append(result[0]),
        on_lost=lambda item, exc: lost.append((item[0], type(exc).__name__)),
    )
    return results, lost, time.monotonic() - t0


def test_a_worker_killed_mid_task_breaks_the_pool_and_the_run_flies_on(tmp_path):
    results, lost, wall_s = _run(pool_tasks.killed_once, range(6), tmp_path, workers=3)
    assert wall_s < 60.0
    assert (2, "BrokenProcessPool") in lost
    # Every item answered: the killed one and its lost siblings flown again.
    assert sorted(results) == list(range(6))
    assert sorted(p.name for p in tmp_path.glob("done_*")) == [f"done_{i}" for i in range(6)]


def test_a_worker_killed_mid_count_never_hangs_the_next_pool(tmp_path):
    """A worker can die at any instant, its pool's bookkeeping included;
    the parent's next pool still starts and every item lands."""
    out: list = []
    runner = threading.Thread(
        target=lambda: out.append(_run(pool_tasks.killed_inside_the_start_count, range(6), tmp_path,
                                       workers=1)),
        daemon=True)
    runner.start()
    runner.join(timeout=60.0)
    assert not runner.is_alive(), "the parent hung on the dead worker's lock"
    results, lost, _ = out[0]
    assert sorted(results) == [0, 1, 3, 4, 5] and lost == [(2, "WorkerDied")]


def test_a_sibling_a_break_took_flies_again_uncharged(tmp_path):
    """Item 2 kills its worker once while item 3 runs beside it: the break
    takes both, neither is charged, and both fly again and land."""
    results, lost, _ = _run(pool_tasks.killed_once_beside_a_sibling, range(10), tmp_path, workers=2)
    assert sorted(lost) == [(2, "BrokenProcessPool"), (3, "BrokenProcessPool")]
    assert sorted(results) == list(range(10))


@pytest.mark.parametrize("workers", [1, 2])
def test_an_episode_that_kills_its_worker_every_time_is_charged_and_its_siblings_land(
        tmp_path, workers):
    """Flown alone, a break is the one episode's own: it lands ``WorkerDied``,
    which counts toward ``--max-infra-attempts``, and is not flown again."""
    results, lost, _ = _run(pool_tasks.always_killed, range(4), tmp_path, workers=workers)
    assert [item for item, error in lost if error == "WorkerDied"] == [2]
    assert {error for item, error in lost if item != 2} <= {"BrokenProcessPool"}
    assert sorted(results) == [0, 1, 3]


def test_workers_that_die_starting_up_stop_the_run_charging_no_episode(tmp_path):
    lost: list[tuple[int, str]] = []
    with pytest.raises(cli.PoolGaveUp) as stopped:
        cli._run_pool(
            deque((i, str(tmp_path)) for i in range(3)), workers=2, task=pool_tasks.killed_once,
            initializer=pool_tasks.dies_starting,
            on_result=lambda item, result: None,
            on_lost=lambda item, exc: lost.append((item[0], type(exc).__name__)),
        )
    assert lost and {error for _, error in lost} == {"BrokenProcessPool"}
    assert "alone" not in str(stopped.value)
    assert str(stopped.value).endswith("fix what the worker log names (a tokenizer, a module, "
                                       "memory), then resume into the same --out-dir")


def test_an_error_escaping_one_task_loses_that_episode_only(tmp_path):
    results, lost, _ = _run(pool_tasks.stale_write, range(4), tmp_path, workers=4)
    assert lost == [(0, "OSError")]
    assert sorted(results) == [1, 2, 3]
    assert sorted(p.name for p in tmp_path.glob("done_*")) == ["done_1", "done_2", "done_3"]


@pytest.mark.parametrize("task", [pool_tasks.four_killers, pool_tasks.four_killed_once])
def test_four_breaks_with_episodes_finishing_between_them_never_stop_the_run(tmp_path, task):
    """Four worker killers in one run, each charged ``WorkerDied`` or flown
    again to a landing: episodes finish between the breaks, so the run
    flies on to the end."""
    results, lost, _ = _run(task, range(14), tmp_path, workers=3)
    charged = sorted(item for item, error in lost if error == "WorkerDied")
    if task is pool_tasks.four_killers:
        assert charged == sorted(pool_tasks.KILLERS)
        assert sorted(results) == sorted(set(range(14)) - pool_tasks.KILLERS)
    else:
        assert charged == []
        assert sorted(results) == list(range(14))


def test_a_worker_dying_idle_charges_no_episode_and_its_sibling_flies_again(tmp_path):
    """A worker dies after its episode landed, while the other worker still
    flies: the death is not the sibling's, which lands ``BrokenProcessPool``
    and flies again."""
    results, lost, _ = _run(pool_tasks.dies_idle_after_landing, range(2), tmp_path, workers=2)
    assert (tmp_path / "killed_0").exists()
    assert lost == [(1, "BrokenProcessPool")]
    assert sorted(results) == [0, 1]


def test_a_late_count_from_a_broken_pool_never_charges_the_next_pools_episode(tmp_path):
    """A broken pool's worker that counts a begun item after the next pool
    opened counts it on its own pool: the next pool's worker dying at
    start-up charges no episode, and the episode flies again and lands."""
    results: list[int] = []
    lost: list[tuple[int, str]] = []
    cli._run_pool(
        deque((i, str(tmp_path)) for i in range(4)), workers=2,
        task=pool_tasks.killed_leaving_a_late_start_count,
        initializer=pool_tasks.dies_starting_once_after_a_kill, initargs=(str(tmp_path),),
        on_result=lambda item, result: results.append(result[0]),
        on_lost=lambda item, exc: lost.append((item[0], type(exc).__name__)),
    )
    assert (tmp_path / "died_starting").exists()
    assert "WorkerDied" not in {error for _, error in lost}
    assert sorted(results) == [0, 1, 2, 3]
