"""run_report prints the extensions the Judge used and the tier each commit came from, each with SR.

The extensions an episode used are the highest ``extension_<n>.json`` under
``flight/judge/`` (pass 0 is the first, unextended pass); an episode with no
pass is counted apart. The tier is the row's ``commit_path`` after its last
``:`` (``judge``, or the ladder's tier under its reason).
"""

from __future__ import annotations

from benchmarks.citynav.analysis import run_report
from tests.citynav.synthetic_run import episode, finish_run, write_json


def _passes(workdir, n: int) -> None:
    for i in range(n):
        write_json(workdir / "flight" / "judge" / f"extension_{i:02d}.json", {"extension_idx": i})


def test_extensions_and_tiers_carry_their_sr(tmp_path, capsys):
    _passes(episode(tmp_path, "unextended", sr=1), 1)
    _passes(episode(tmp_path, "one", sr=0), 2)
    _passes(episode(tmp_path, "two", sr=1, commit_path="empty_target_fid:rank0_consensus"), 3)
    _passes(episode(tmp_path, "two_again", sr=0, commit_path="judge_invalid:rank0_consensus"), 3)
    episode(tmp_path, "aborted", sr=0, commit_path="none", commit_fid=None, steps=0)
    finish_run(tmp_path)

    r = run_report.report(tmp_path)
    assert r["judge_extensions"] == {
        "0": {"n": 1, "SR": 1}, "1": {"n": 1, "SR": 0}, "2": {"n": 2, "SR": 1},
        "no pass": {"n": 1, "SR": 0},
    }
    assert r["commit_tiers"] == {
        "judge": {"n": 2, "SR": 1}, "rank0_consensus": {"n": 2, "SR": 1}, "none": {"n": 1, "SR": 0},
    }
    run_report.render(r)
    out = capsys.readouterr().out
    assert ("Judge extensions used: 0: SR 1/1 (100.0%)  1: SR 0/1 (0.0%)  2: SR 1/2 (50.0%)  "
            "no pass: SR 0/1 (0.0%)") in out
    assert ("commit tier: judge: SR 1/2 (50.0%)  rank0_consensus: SR 1/2 (50.0%)  "
            "none: SR 0/1 (0.0%)") in out
