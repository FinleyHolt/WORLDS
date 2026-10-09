"""vote_override counts the Judge's commits that overrode the Reasoners' plurality, and SR in each stratum.

A Reasoner's vote is its rank-0 candidate. Against the pre-flight rankings
(each retained Reasoner's target binding) and against the latest rankings
(the committing pass's ``alive_reasoner_candidates``), the Judge's commit is
``plurality`` (its fid has the most votes, ties included), ``minority`` (some
votes, fewer than the most) or ``unvoted``; a commit with no ranking on disk to read votes from is ``no
votes``. Only commits the Judge made
itself (``commit_path`` ``judge``) are stratified; the ladder's are counted.
"""

from __future__ import annotations

import pytest

from benchmarks.citynav.analysis import vote_override
from tests.citynav.synthetic_run import episode, finalized, finish_run, judge_pass, manifest


def _judged(root, eid, *, sr, commit, preflight, latest, commit_path="judge"):
    w = episode(root, eid, sr=sr, commit_fid=commit, commit_path=commit_path)
    for rid, fid in enumerate(preflight):
        finalized(w, rid, [fid, "spare_0"])
    judge_pass(w, 0, {rid: [fid] for rid, fid in enumerate(latest)}, {},
               {"terminal": "submit_final_target", "target_fid": commit}, commit=True)


def test_commits_split_by_the_votes_they_overrode(tmp_path, capsys):
    _judged(tmp_path, "plurality", sr=1, commit="a_0", preflight=["a_0", "a_0", "b_0"],
            latest=["a_0", "a_0", "b_0"])
    _judged(tmp_path, "minority", sr=1, commit="b_0", preflight=["a_0", "a_0", "b_0"],
            latest=["b_0", "b_0", "a_0"])
    _judged(tmp_path, "unvoted", sr=0, commit="c_0", preflight=["a_0", "a_0", "b_0"],
            latest=["a_0", "b_0", "b_0"])
    _judged(tmp_path, "ladder", sr=1, commit="a_0", preflight=["a_0"], latest=["a_0"],
            commit_path="judge_invalid:rank0_consensus")
    episode(tmp_path, "aborted", sr=0, commit_path="none", commit_fid=None, steps=0)
    finish_run(tmp_path)

    (r,) = vote_override.read_roots([tmp_path])
    assert r["K"] == "5/3"
    assert (r["judge_commits"], r["ladder_commits"], r["no_commit"]) == (3, 1, 1)
    assert r["preflight"] == {"plurality": {"n": 1, "SR": 1}, "minority": {"n": 1, "SR": 1},
                              "unvoted": {"n": 1, "SR": 0}, "no votes": {"n": 0, "SR": 0}}
    assert r["latest"] == {"plurality": {"n": 2, "SR": 2}, "minority": {"n": 0, "SR": 0},
                           "unvoted": {"n": 1, "SR": 0}, "no votes": {"n": 0, "SR": 0}}

    assert vote_override.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "against the pre-flight votes: overrode the plurality 2/3 (66.7%)" in out
    assert "against the latest votes: overrode the plurality 1/3 (33.3%)" in out


def test_each_arm_is_labelled_by_its_reasoner_count(tmp_path):
    root = tmp_path / "k1"
    _judged(root, "e", sr=1, commit="a_0", preflight=["a_0"], latest=["a_0"])
    finish_run(root, manifest(search_env_flags={"SEARCH_LAUNCH_L": "1", "SEARCH_KEEP_M": "1"}))
    (r,) = vote_override.read_roots([root])
    assert r["K"] == "1/1" and r["preflight"]["plurality"] == {"n": 1, "SR": 1}


def test_a_baseline_root_is_refused(tmp_path):
    """A baseline has no Reasoners to vote and no Judge to override them."""
    episode(tmp_path, "e", sr=0, commit_path="visa:stop")
    finish_run(tmp_path, manifest(method={"policy": "visa"}))
    with pytest.raises(SystemExit, match="policy visa"):
        vote_override.read(tmp_path)
