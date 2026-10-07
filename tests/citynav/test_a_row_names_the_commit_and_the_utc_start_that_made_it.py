"""Every row names the code that made it, and every attempt its start in UTC.

The manifest records the commit a run started at, and a resume at another
commit only appends to ``resumes``; a row that names its own commit says
which code scored it. The attempt directory's stamp orders an episode's
attempts and sits beside the manifest's UTC stamps, so it is UTC too.
"""

from __future__ import annotations

import subprocess
import time
from datetime import datetime, timedelta, timezone

from benchmarks.citynav import episodes
from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.paths import REPO_ROOT
from benchmarks.citynav.run import record

#: The checkout's commit, ``None`` outside a git checkout.
HEAD = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                      capture_output=True, text=True).stdout.strip() or None


def test_a_scored_row_and_an_infra_row_carry_the_commit(tmp_path):
    workdir = record.mint_workdir(tmp_path, "ep::1#0")
    scored = record.write_attempt({"episode_id": "ep::1#0", "metrics": {"SR": 1}},
                                  workdir=workdir, out_root=tmp_path, status=episodes.STATUS_OK)
    infra = record.infra_row("ep::2#1", workdir=None, out_root=tmp_path, error="ConnectError")
    assert scored["git_commit"] == HEAD and infra["git_commit"] == HEAD
    ledger, _ = _rows.read_ledger(tmp_path / episodes.EPISODES_JSONL)
    assert [r["git_commit"] for r in ledger] == [HEAD, HEAD]


def test_the_attempt_stamp_is_utc(tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "Pacific/Kiritimati")  # UTC+14: no local clock reads as UTC
    time.tzset()
    try:
        workdir = record.mint_workdir(tmp_path, "ep::1#0")
    finally:
        monkeypatch.undo()
        time.tzset()
    stamp = datetime.strptime(_rows.attempt_stamp({"workdir": str(workdir)}), "%Y%m%d_%H%M%S")
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    assert abs(now - stamp) < timedelta(minutes=1)
