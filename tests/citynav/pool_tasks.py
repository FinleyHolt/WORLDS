"""Tasks the campaign's worker pool runs in the dead-worker tests.

A support module, not a test module: a spawned worker imports it by name to
run a task, so it stays light. Each task takes ``(item, marks_dir)`` and
returns ``(item, None)``, the shape ``cli._attempt`` returns, after leaving
``done_<item>`` in ``marks_dir``.
"""

from __future__ import annotations

import errno
import os
import signal
import threading
import time
from pathlib import Path


def _finish(item: int, marks: str, delay_s: float) -> tuple[int, None]:
    time.sleep(delay_s)
    (Path(marks) / f"done_{item}").write_text("landed")
    return item, None


def killed_once(task: tuple[int, str]) -> tuple[int, None]:
    """Item 2 is SIGKILLed mid-task, as a cgroup OOM kills a worker, the
    first time it runs; flown again, it lands."""
    item, marks = task
    first = Path(marks) / f"killed_{item}"
    if item == 2 and not first.exists():
        first.write_text("")
        os.kill(os.getpid(), signal.SIGKILL)
    return _finish(item, marks, 0.2)


def killed_inside_the_start_count(task: tuple[int, str]) -> tuple[int, None]:
    """Item 2 is SIGKILLed the first time it runs, while it holds whatever
    guards the pool's count of begun items, as an OOM kill landing during
    the count's update would."""
    from benchmarks.citynav.run import cli

    item, marks = task
    first = Path(marks) / f"killed_{item}"
    if item == 2 and not first.exists():
        first.write_text("")
        get_lock = getattr(cli._STARTED, "get_lock", None)
        if get_lock is not None:
            get_lock().acquire()
        os.kill(os.getpid(), signal.SIGKILL)
    return _finish(item, marks, 0.2)


def always_killed(task: tuple[int, str]) -> tuple[int, None]:
    """Item 2 kills its worker every time it runs."""
    item, marks = task
    if item == 2:
        os.kill(os.getpid(), signal.SIGKILL)
    return _finish(item, marks, 0.2)


def killed_once_beside_a_sibling(task: tuple[int, str]) -> tuple[int, None]:
    """Item 2 kills its worker the first time it runs, once item 3 is running
    on the other worker: the break takes both. Items 0 and 1 land first, so
    both workers are up before it (a pool notices a worker's death only once
    it watches that worker)."""
    item, marks = task
    killed, running = Path(marks) / "killed_2", Path(marks) / "running_3"
    if item == 3 and not killed.exists():
        running.write_text("")
        time.sleep(30.0)  # the break ends it
    if item == 2 and not killed.exists():
        deadline = time.monotonic() + 30.0
        while not running.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        killed.write_text("")
        os.kill(os.getpid(), signal.SIGKILL)
    return _finish(item, marks, 0.2)


def no_init(*_args: object) -> None:
    """A worker initializer with nothing to build."""


def killer_attempt(item: tuple) -> tuple[dict, None]:
    """``cli._wtask``'s stand-in: the episode at row ``KILLER_ROW`` kills its
    worker every time it flies, as a deterministic out-of-memory does; the
    rest fly a while and land."""
    orig_idx = item[0]
    if orig_idx == int(os.environ.get("KILLER_ROW", "-1")):
        time.sleep(0.3)
        os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(1.5)
    return {"status": "ok", "SR": 1}, None


def stale_write(task: tuple[int, str]) -> tuple[int, None]:
    """Item 0's row landing fails on a stale NFS handle; its siblings are
    mid-flight and must land."""
    item, marks = task
    if item == 0:
        time.sleep(0.3)
        raise OSError(errno.ESTALE, "Stale file handle")
    return _finish(item, marks, 1.5)


def native_threads(task: object) -> tuple[int, None]:
    """The threads this worker runs once its native libraries have started
    their pools: numpy's BLAS on a product, OpenCV on a resize, after the
    runner's own imports."""
    import cv2
    import numpy as np

    import benchmarks.citynav.run.cli  # noqa: F401  what a worker imports

    a = np.random.default_rng(0).random((400, 400))
    a @ a
    cv2.resize(np.zeros((2000, 2000, 3), np.uint8), (1000, 1000))
    return len(os.listdir("/proc/self/task")), None


def marks_its_pid_then_lands(task: tuple[int, str]) -> tuple[int, None]:
    """Leaves ``pid_<item>`` naming its worker, then lands a few seconds later."""
    item, marks = task
    (Path(marks) / f"pid_{item}").write_text(str(os.getpid()))
    return _finish(item, marks, 3.0)


def dies_starting() -> None:
    """A worker initializer killed as it starts, as an out-of-memory import is."""
    os.kill(os.getpid(), signal.SIGKILL)


def killed_once_attempt(item: tuple) -> tuple[dict, None]:
    """``cli._wtask``'s stand-in: the episode at row ``KILLER_ROW`` kills its
    worker the first time it flies (``KILL_MARK`` remembers), once a
    sibling is flying beside it; every flight after lands."""
    mark = Path(os.environ["KILL_MARK"])
    if item[0] == int(os.environ["KILLER_ROW"]) and not mark.exists():
        deadline = time.monotonic() + 30.0
        while not list(mark.parent.glob("running_*")) and time.monotonic() < deadline:
            time.sleep(0.05)
        mark.write_text("")
        os.kill(os.getpid(), signal.SIGKILL)
    if not mark.exists():
        (mark.parent / f"running_{item[0]}").write_text("")
        deadline = time.monotonic() + 30.0
        while not mark.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(5.0)  # the break ends it
    time.sleep(0.5)
    return {"status": "ok", "SR": 1}, None


#: The items :func:`four_killers` and :func:`four_killed_once` kill.
KILLERS = frozenset({2, 5, 8, 11})


def four_killers(task: tuple[int, str]) -> tuple[int, None]:
    """Each item in :data:`KILLERS` kills its worker every time it runs."""
    item, marks = task
    if item in KILLERS:
        os.kill(os.getpid(), signal.SIGKILL)
    return _finish(item, marks, 0.2)


def four_killed_once(task: tuple[int, str]) -> tuple[int, None]:
    """Each item in :data:`KILLERS` kills its worker the first time it runs;
    flown again, it lands."""
    item, marks = task
    first = Path(marks) / f"killed_{item}"
    if item in KILLERS and not first.exists():
        first.write_text("")
        os.kill(os.getpid(), signal.SIGKILL)
    return _finish(item, marks, 0.2)


def dies_idle_after_landing(task: tuple[int, str]) -> tuple[int, None]:
    """Item 0 lands, then its worker dies idle (once) while item 1 still
    flies on the other worker; item 1 lands after a few seconds."""
    item, marks = task
    first = Path(marks) / "killed_0"
    if item == 0 and not first.exists():
        first.write_text("")
        threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGKILL)).start()
        return item, None
    return _finish(item, marks, 3.0 if item == 1 else 0.2)


def killed_leaving_a_late_start_count(task: tuple[int, str]) -> tuple[int, None]:
    """Item 2 kills its worker the first time it runs, once item 3 runs on the
    other worker, leaving behind a process that adds one to that pool's count
    of begun items two seconds later, as a surviving worker of a broken pool
    can before the pool terminates it. Items 0 and 1 land first, so both
    workers are up before it."""
    from benchmarks.citynav.run import cli

    item, marks = task
    killed, running = Path(marks) / "killed_2", Path(marks) / "running_3"
    if item == 3 and not killed.exists():
        running.write_text("")
        time.sleep(30.0)  # the break ends it
    if item == 2 and not killed.exists():
        deadline = time.monotonic() + 30.0
        while not running.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        if os.fork() == 0:
            os.closerange(3, 1 << 16)  # the pool watches its worker's pipes
            time.sleep(2.0)
            cli._STARTED.value += 1
            os._exit(0)
        killed.write_text("")
        os.kill(os.getpid(), signal.SIGKILL)
    return _finish(item, marks, 0.2)


def dies_starting_once_after_a_kill(marks: str) -> None:
    """A worker initializer that, once item 2 has killed its worker, kills the
    next worker three seconds into its start-up; every other start lives."""
    if (Path(marks) / "killed_2").exists() and not (Path(marks) / "died_starting").exists():
        (Path(marks) / "died_starting").write_text("")
        time.sleep(3.0)
        os.kill(os.getpid(), signal.SIGKILL)
