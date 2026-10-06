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


def always_killed(task: tuple[int, str]) -> tuple[int, None]:
    """Item 2 kills its worker every time it runs."""
    item, marks = task
    if item == 2:
        os.kill(os.getpid(), signal.SIGKILL)
    return _finish(item, marks, 0.2)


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
