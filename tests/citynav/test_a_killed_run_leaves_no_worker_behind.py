"""A run killed outright takes its workers with it.

Spawned workers never see the parent go: each holds the call queue's write
end. A worker that outlives a SIGKILLed ``worlds-bench`` finishes its
episode and lands the row after the run root's lock has lifted, so a resume
started at once flies the same episode beside it, and the pick lets the
later ``ok`` supersede an earlier ``crashed``. Each worker asks the kernel
to kill it when its parent dies (``PR_SET_PDEATHSIG``). Vacuity floor: both
workers were running when the parent died.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from benchmarks.citynav.paths import REPO_ROOT


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state != "Z"


def test_a_sigkilled_run_leaves_no_worker_and_lands_nothing_after_it(tmp_path):
    parent = subprocess.Popen(
        [sys.executable, "-c",
         "from collections import deque\n"
         "from benchmarks.citynav.run import cli\n"
         "from tests.citynav import pool_tasks\n"
         f"cli._run_pool(deque((i, {str(tmp_path)!r}) for i in range(2)), workers=2,\n"
         "              task=pool_tasks.marks_its_pid_then_lands,\n"
         "              on_result=lambda *a: None, on_lost=lambda *a: None)\n"],
        cwd=REPO_ROOT, env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
    )
    try:
        deadline = time.monotonic() + 60.0
        while len(list(tmp_path.glob("pid_*"))) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        pids = [int(p.read_text()) for p in tmp_path.glob("pid_*")]
        assert len(pids) == 2 and all(map(_alive, pids))
        parent.send_signal(signal.SIGKILL)
        parent.wait()
        time.sleep(5.0)  # past the moment each worker's episode would land
        assert not [pid for pid in pids if _alive(pid)]
        assert not list(tmp_path.glob("done_*"))
    finally:
        parent.kill()
        for p in tmp_path.glob("pid_*"):
            try:
                os.kill(int(p.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
