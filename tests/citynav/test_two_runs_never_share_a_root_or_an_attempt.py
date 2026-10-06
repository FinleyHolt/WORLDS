"""Two runs never fly into one root, and two attempts never share a directory.

Two ``worlds-bench`` processes into one ``--out-dir`` (a resume launched
while the first run still flies, overlapping shards) fly the same episodes
twice, and the pick lets a later ``ok`` supersede an earlier ``crashed``:
duplicates turn crashes into successes. A run holds an exclusive lock on its
root for its lifetime, and a second is refused, naming the holder. Attempt
directories were named to the second, so two attempts of one episode minted
in one second shared one; each is now its own, created on minting, and the
readers still read its start stamp. Vacuity floor: the refused run flew
nothing, and the lock lifts with the run that held it.
"""

from __future__ import annotations

import fcntl

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.run import cli, record
from tests.citynav.test_worlds_bench_main import bench  # noqa: F401 - the fixture


def test_two_attempts_minted_in_one_second_get_their_own_directories(tmp_path):
    a = record.mint_workdir(tmp_path, "birmingham_block_1::7#3")
    b = record.mint_workdir(tmp_path, "birmingham_block_1::7#3")
    assert a != b and a.is_dir() and b.is_dir()
    stamps = {_rows.attempt_stamp({"workdir": p.name}) for p in (a, b)}
    assert len(stamps) == 1 and len(stamps.pop()) == 15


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
