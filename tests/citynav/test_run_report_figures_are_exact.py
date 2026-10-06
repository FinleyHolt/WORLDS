"""Each figure ``run_report.report`` returns is the exact count its key names.

The SR-by-OSR table's four cells, the SPL rounded to three places, and the
crash-before-commit ordering of the outcome counts: each on a run where a
neighbouring definition gives another number.
"""

from __future__ import annotations

import pytest

from benchmarks.citynav.analysis import rows, run_report
from tests.citynav.synthetic_run import episode, finish_run, manifest, write_manifest


def _joint_run(root) -> None:
    episode(root, "ff", sr=1, osr=1, spl=0.12345)
    episode(root, "ff2", sr=1, osr=1, spl=0.0)
    episode(root, "fl1", sr=0, osr=1)
    episode(root, "fl2", sr=0, osr=1)
    for i in range(3):
        episode(root, f"ne{i}", sr=0, osr=0)
    episode(root, "impossible", sr=1, osr=0, spl=0.5)
    finish_run(root)


def test_the_osr_by_sr_cells_and_spl_are_exact(tmp_path):
    _joint_run(tmp_path)
    r = run_report.report(tmp_path)
    assert (r["entered_finished"], r["entered_left"], r["never_entered"], r["sr_without_osr"]) == (2, 2, 3, 1)
    assert (r["SR"], r["OSR"], r["scored"]) == (3, 4, 8)
    assert r["SPL"] == round((0.12345 + 0.5) / 8, 3) == 0.078


def test_a_report_refuses_a_partial_root_unless_told(tmp_path):
    episode(tmp_path, "e0", sr=1)
    write_manifest(tmp_path, manifest(selection={"episodes_n": 2, "episode_ids": ["e0", "e1"]}))
    with pytest.raises(SystemExit, match="scores 1 of the 2"):
        run_report.report(tmp_path)
    assert run_report.report(tmp_path, allow_partial=True)["scored"] == 1


def test_a_crash_is_counted_as_a_crash_and_not_also_as_an_abort(tmp_path):
    episode(tmp_path, "crash", sr=0, status="crashed", commit_path="none", commit_fid=None, steps=0)
    episode(tmp_path, "abort", sr=0, commit_path="none", commit_fid=None, steps=0)
    finish_run(tmp_path)
    counts = run_report.outcome_counts(rows.load_scored(tmp_path).episodes)
    assert counts == {"crashed": 1, "aborted": 1, "no_commit": 1}
