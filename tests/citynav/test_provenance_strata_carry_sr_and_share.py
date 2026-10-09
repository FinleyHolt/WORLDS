"""Selected-node provenance prints each stratum's SR and its share of all successes.

The stratum is read off the committed fid: ``detected_<n>`` is a node
perception added, any other fid a prior object, no fid no commit. Each
stratum's SR is over the episodes that selected such a node, and its share is
over every success in the run, so the shares sum to the whole.
"""

from __future__ import annotations

from benchmarks.citynav.analysis import rows, run_report
from tests.citynav.synthetic_run import episode, finish_run, manifest


def test_each_stratum_states_its_rate_and_its_share(tmp_path):
    # detected: 3 selected, 2 succeed; prior: 4 selected, 1 succeeds; none: 1.
    for i, sr in enumerate([1, 1, 0]):
        episode(tmp_path, f"d{i}", sr=sr, commit_fid=f"detected_{i}")
    for i, sr in enumerate([1, 0, 0, 0]):
        episode(tmp_path, f"p{i}", sr=sr, commit_fid=f"buildings_{i}")
    episode(tmp_path, "n0", sr=0, commit_fid=None, commit_path="none", steps=0)
    finish_run(tmp_path)

    lines = run_report.provenance_lines(run_report.provenance(rows.load_scored(tmp_path).episodes))
    assert lines == [
        "provenance detected: selected 3  SR = 2/3 (66.7%)  share of successes = 2/3 (66.7%)",
        "provenance prior: selected 4  SR = 1/4 (25.0%)  share of successes = 1/3 (33.3%)",
        "provenance none: selected 1  SR = 0/1 (0.0%)  share of successes = 0/3 (0.0%)",
    ]


def test_a_baselines_commits_carry_no_provenance(tmp_path, capsys):
    # A baseline commits a label of its own (ViSA's mark, GeoNav's point),
    # not a node of the method's graph.
    episode(tmp_path, "v0", sr=1, commit_fid="mark_1")
    finish_run(tmp_path, manifest(method={"policy": "visa"}))
    r = run_report.report(tmp_path)
    assert r["provenance"] == {}
    run_report.render(r)
    assert "provenance" not in capsys.readouterr().out
