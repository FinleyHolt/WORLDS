"""A reader never shrinks its denominator in silence.

The scored set must be the whole selection: as many episodes as the run's
manifest selected, or every episode ``--episodes-of`` names. An episode whose
only attempts are infrastructure casualties, one whose attempt was killed
before it landed a row, and a ledger line cut short each leave a number over
fewer episodes than the run selected. Every reader refuses such a read and
names the shortfall; ``--allow-partial`` reads it as it stands and prints
selected beside scored.
"""

from __future__ import annotations

import json

import pytest

from benchmarks.citynav.analysis import ab_report, arm_table, rows, run_report
from benchmarks.citynav.tests.synthetic_run import episode, finish_run, manifest, write_manifest


def _two_of_three(root):
    """Two episodes landed; the third's attempt was killed before it landed a row."""
    episode(root, "e0", sr=1)
    episode(root, "e1", sr=0)
    write_manifest(root, manifest(selection={"episodes_n": 3}))
    return root


def test_an_episode_that_never_landed_refuses_every_reader(tmp_path, capsys):
    root = _two_of_three(tmp_path / "run")
    shortfall = ("scores 2 of the 3 episodes its manifest selects: 0 only ever infrastructure "
                 "casualties, 0 landed without an SR, 1 never landed a readable row, "
                 "0 undecodable ledger lines")
    for main in (run_report.main, arm_table.main):
        with pytest.raises(SystemExit, match=shortfall):
            main([str(root)])
    twin = _two_of_three(tmp_path / "twin")
    with pytest.raises(SystemExit, match=shortfall):
        ab_report.main([str(root), str(twin)])

    assert run_report.main([str(root), "--allow-partial"]) == 0
    out = capsys.readouterr().out
    assert "scored=2  selected=3 " in out and "*** PARTIAL (--allow-partial)" in out
    assert "SR = 1/2 (50.0%)" in out
    assert arm_table.main([str(root), "--allow-partial", "--json"]) == 0
    (arm,) = json.loads(capsys.readouterr().out)
    assert (arm["n"], arm["selected"]) == (2, 3) and shortfall in arm["shortfall"]


def test_a_cut_ledger_line_is_counted_and_refuses(tmp_path):
    episode(tmp_path, "e0", sr=1)
    episode(tmp_path, "e1", sr=1)
    # A live run's partial last write: the attempt it held is not in the read.
    with (tmp_path / "episodes.jsonl").open("a") as fh:
        fh.write('{"episode_id": "e0", "status": "ok", "metrics": {"SR"')
    write_manifest(tmp_path, manifest(selection={"episodes_n": 2}))

    _, stats = rows.load_attempts(tmp_path)
    assert (stats.rows, stats.undecodable) == (2, 1)
    # The counts agree, but the lost line may be the attempt the pick would
    # have named, so the read is not whole.
    with pytest.raises(SystemExit, match="scores 2 of the 2 episodes .* 1 undecodable ledger lines"):
        rows.load_scored(tmp_path)
    assert len(rows.load_scored(tmp_path, allow_partial=True).episodes) == 2


def test_a_restriction_the_root_does_not_cover_refuses(tmp_path, capsys):
    arm, control = tmp_path / "arm", tmp_path / "control"
    for eid in ("e0", "e1"):
        episode(arm, eid, sr=1)
    finish_run(arm)
    episode(control, "e0", sr=1)
    episode(control, "e2", sr=0)
    finish_run(control)

    with pytest.raises(SystemExit, match="scores 1 of the 2 episodes --episodes-of names: .* "
                                         "1 never landed a readable row"):
        run_report.main([str(control), "--episodes-of", str(arm)])
    assert run_report.main([str(control), "--episodes-of", str(arm), "--allow-partial"]) == 0
    assert "restricted: 1 scored of the 2 episodes restricted to" in capsys.readouterr().out


def test_a_partial_root_names_no_restriction(tmp_path):
    arm = _two_of_three(tmp_path / "arm")
    control = tmp_path / "control"
    episode(control, "e0", sr=1)
    finish_run(control)
    with pytest.raises(SystemExit, match=f"{arm}: scores 2 of the 3"):
        run_report.main([str(control), "--episodes-of", str(arm)])


def test_a_root_without_a_manifest_refuses_unless_partial(tmp_path, capsys):
    episode(tmp_path, "e0", sr=1)
    with pytest.raises(SystemExit, match="no run_manifest.json records how many the run selected"):
        run_report.main([str(tmp_path)])
    assert run_report.main([str(tmp_path), "--allow-partial"]) == 0
    assert "scored=1  selected=? " in capsys.readouterr().out
