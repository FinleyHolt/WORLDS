"""Two runs never fly into one root, and two attempts never share a directory.

Two ``worlds-bench`` processes into one ``--out-dir`` (a resume launched
while the first run still flies, overlapping shards) fly the same episodes
twice, and the pick lets a later ``ok`` supersede an earlier ``crashed``:
duplicates turn crashes into successes. A run holds an exclusive lock on its
root for its lifetime, and a second is refused, naming the holder. An
attempt directory's stamp is to the second, so two attempts of one episode
minted in one second each get their own, created on minting, and the
readers still read its start stamp (the clock is stopped inside one second,
so both attempts start in it whatever the machine's load). Vacuity floor: the refused run flew
nothing, and the lock lifts with the run that held it.
"""

from __future__ import annotations

import fcntl
from datetime import datetime

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.run import cli, record


class _OneSecond(datetime):
    """A clock stopped inside one second, so both attempts start in it."""

    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 1, 1, 12, 0, 0, 500_000, tzinfo=tz)


def test_two_attempts_minted_in_one_second_get_their_own_directories(tmp_path, monkeypatch):
    monkeypatch.setattr(record, "datetime", _OneSecond)
    a = record.mint_workdir(tmp_path, "birmingham_block_1::7#3")
    b = record.mint_workdir(tmp_path, "birmingham_block_1::7#3")
    assert a != b and a.is_dir() and b.is_dir()
    stamps = {_rows.attempt_stamp({"workdir": p.name}) for p in (a, b)}
    assert stamps == {"20260101_120000"}


def test_a_second_run_into_a_held_root_is_refused(bench, capsys):  # noqa: F811
    bench.out.mkdir(parents=True)
    with open(bench.out / cli.RUN_LOCK_NAME, "a") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)
        assert bench.main() == 1
        out = capsys.readouterr().out
        assert f"another worlds-bench run holds {bench.out}" in out
        assert bench.flown == [] and not (bench.out / "run_manifest.json").exists()
    assert bench.main() == 0 and len(bench.flown) == 3
    # The run's lock lifted with it: the next resume takes it again.
    bench.flown.clear()
    assert bench.main() == 0 and bench.flown == []


def test_a_root_on_a_filesystem_without_flock_is_refused_naming_what_it_needs(bench, monkeypatch, capsys):
    """Lustre mounted ``noflock`` answers ``flock`` with ENOSYS."""
    import errno

    def no_flock(fd, op):
        raise OSError(errno.ENOSYS, "Function not implemented")

    monkeypatch.setattr(fcntl, "flock", no_flock)
    assert bench.main() == 1
    out = capsys.readouterr().out
    assert ("the run root needs flock: local disk, NFS with locking, or Lustre mounted "
            "-o flock/localflock") in out
    assert bench.flown == []
