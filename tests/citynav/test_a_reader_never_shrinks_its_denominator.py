"""A reader never shrinks its denominator in silence.

The scored set must be the whole selection, by id: every episode the run's
manifest selected (``selection.episode_ids``), or every episode
``--episodes-of`` names. An episode whose
only attempts are infrastructure casualties, one whose attempt was killed
before it landed a row, and a ledger line cut short each leave a number over
fewer episodes than the run selected. Every reader refuses such a read and
names the shortfall; ``--allow-partial`` reads it as it stands and prints
selected beside scored. An episode the run never selected is no stand-in for
one it did: one missing and one extra refuse the read though the counts
agree.
"""

from __future__ import annotations

import json

import pytest

from benchmarks.citynav.analysis import ab_report, arm_table, rows, run_report
from tests.citynav.synthetic_run import episode, finish_run, manifest, write_manifest


def _two_of_three(root):
    """Two episodes landed; the third's attempt was killed before it landed a row."""
    episode(root, "e0", sr=1)
    episode(root, "e1", sr=0)
    write_manifest(root, manifest(selection={"episodes_n": 3, "episode_ids": ["e0", "e1", "e2"]}))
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


def test_a_cut_ledger_line_is_counted_and_a_whole_selection_still_reads(tmp_path):
    episode(tmp_path, "e0", sr=1)
    episode(tmp_path, "e1", sr=1)
    # A writer killed mid-append leaves a cut line; the resume flies its
    # episode again, so the selection is whole and the root reads.
    with (tmp_path / "episodes.jsonl").open("a") as fh:
        fh.write('{"episode_id": "e0", "status": "ok", "metrics": {"SR"')
    write_manifest(tmp_path, manifest(selection={"episodes_n": 2, "episode_ids": ["e0", "e1"]}))

    _, stats = rows.load_attempts(tmp_path)
    assert (stats.rows, stats.undecodable) == (2, 1)
    read = rows.load_scored(tmp_path)
    assert len(read.episodes) == 2 and read.shortfall is None


def test_a_shortfall_names_its_cut_ledger_lines(tmp_path):
    episode(tmp_path, "e0", sr=1)
    with (tmp_path / "episodes.jsonl").open("a") as fh:
        fh.write('{"episode_id": "e1", "status": "ok", "metrics": {"SR"')
    write_manifest(tmp_path, manifest(selection={"episodes_n": 2, "episode_ids": ["e0", "e1"]}))
    with pytest.raises(SystemExit, match="scores 1 of the 2 episodes .* 1 undecodable ledger lines"):
        rows.load_scored(tmp_path)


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
    with pytest.raises(SystemExit, match="no run_manifest.json records which episodes the run selected"):
        run_report.main([str(tmp_path)])
    assert run_report.main([str(tmp_path), "--allow-partial"]) == 0
    assert "scored=1  selected=? " in capsys.readouterr().out


def test_one_missing_and_one_unselected_episode_refuse_though_the_counts_agree(tmp_path, capsys):
    """Three selected, three scored: e0, e1, and e9, which the run never
    selected, in the place of e2, which never landed."""
    for eid, sr in (("e0", 1), ("e1", 0), ("e9", 1)):
        episode(tmp_path, eid, sr=sr)
    write_manifest(tmp_path, manifest(selection={"episodes_n": 3, "episode_ids": ["e0", "e1", "e2"]}))
    shortfall = ("scores 2 of the 3 episodes its manifest selects: 0 only ever infrastructure "
                 "casualties, 0 landed without an SR, 1 never landed a readable row, 0 undecodable "
                 "ledger lines, and 1 scored episodes it does not select (e9)")
    for main in (run_report.main, arm_table.main):
        with pytest.raises(SystemExit, match=shortfall.replace("(", r"\(").replace(")", r"\)")):
            main([str(tmp_path)])

    read = rows.load_scored(tmp_path, allow_partial=True)
    assert set(read.episodes) == {"e0", "e1"} and read.selected == 3
    assert read.shortfall.endswith(shortfall + ". A number over another set than the run "
                                   "selected is not the run's")
    assert run_report.main([str(tmp_path), "--allow-partial"]) == 0
    out = capsys.readouterr().out
    assert "scored=2  selected=3 " in out and "SR = 1/2 (50.0%)" in out


def test_the_whole_selection_by_id_reads_in_any_order(tmp_path):
    episode(tmp_path, "e0", sr=1)
    episode(tmp_path, "e9", sr=0)
    write_manifest(tmp_path, manifest(selection={"episodes_n": 2, "episode_ids": ["e9", "e0"]}))
    read = rows.load_scored(tmp_path)
    assert read.shortfall is None and set(read.episodes) == {"e0", "e9"}


def test_the_done_set_reads_the_ledger_as_the_readers_do(tmp_path):
    from benchmarks.citynav.run import record
    from benchmarks.citynav.run import cli

    episode(tmp_path, "e0", sr=1)
    episode(tmp_path, "e1", sr=0, status="crashed")
    record.infra_row("e2", workdir=None, out_root=tmp_path, error="ConnectError")
    with (tmp_path / "episodes.jsonl").open("a") as fh:
        fh.write('{"episode_id": "e3", "status": "ok", "metrics": {"SR"')
    assert cli._done_ids(tmp_path) == {"e0", "e1"}
    assert cli._done_ids(tmp_path / "absent") == set()


def test_an_episode_only_ever_infra_names_its_errors(tmp_path, capsys):
    """An episode whose every attempt was the infrastructure's leaves the
    denominator, and the read says which faults kept it out: the run's
    persistent infra, by error."""
    episode(tmp_path, "e0", sr=1)
    with (tmp_path / "episodes.jsonl").open("a") as fh:
        for error in ("CompileInfraError", "SamServerOutage", "CompileInfraError"):
            fh.write(json.dumps({"episode_id": "e1", "status": "infra", "error": error}) + "\n")
    write_manifest(tmp_path, manifest(selection={"episode_ids": ["e0", "e1"], "episodes_n": 2}))
    histogram = "1 only ever infrastructure casualties (CompileInfraError=2, SamServerOutage=1)"
    with pytest.raises(SystemExit, match=histogram.replace("(", r"\(").replace(")", r"\)")):
        run_report.main([str(tmp_path)])
    assert run_report.main([str(tmp_path), "--allow-partial"]) == 0
    out = capsys.readouterr().out
    assert "infra: 3 attempts over 1 episodes (CompileInfraError=2, SamServerOutage=1)" in out
