"""run_report prints the cancelled requests, a baseline's call modes, and upstream's NE.

``llm_usage.cancelled`` counts requests the method gave up on (a culled
Reasoner's among them), for which the serve reports no tokens. A baseline
lands each answered call's mode in ``<policy>/calls.json``: ``free`` read out
of the reply, ``free+extract`` reshaped by a grammar call with reasoning off,
``truncated+constrained`` asked again under the grammar after the reasoning
ate the cap. NE is the final pose's distance to the target.
"""

from __future__ import annotations

from benchmarks.citynav.analysis import run_report
from tests.citynav.synthetic_run import episode, finish_run, manifest, write_json


def test_cancelled_requests_and_ne(tmp_path, capsys):
    episode(tmp_path, "a", sr=1, usage={"cancelled": 3}, metrics={"NE": 4.0})
    episode(tmp_path, "b", sr=0, usage={"cancelled": 2}, metrics={"NE": 60.0})
    episode(tmp_path, "c", sr=0, metrics={"NE": 100.0})
    finish_run(tmp_path)
    r = run_report.report(tmp_path)
    assert r["cancelled"] == {"total": 5, "episodes": 2}
    assert r["NE"] == {"mean": 54.67, "median": 60.0, "n": 3}
    assert r["call_modes"] is None
    run_report.render(r)
    out = capsys.readouterr().out
    assert "cancelled requests (no usage reported for them) = 5 over 2 episodes" in out
    assert "NE (final pose to target) mean 54.67 m, median 60.00 m over 3" in out
    assert "call modes" not in out


def test_a_baselines_call_modes(tmp_path, capsys):
    for eid, modes in (("a", ["free", "free", "free+extract"]), ("b", ["free", "truncated+constrained"])):
        workdir = episode(tmp_path, eid, sr=1)
        write_json(workdir / "visa" / "calls.json",
                   [{"site": "visa:x", "mode": m, "finish": "stop"} for m in modes])
    episode(tmp_path, "aborted", sr=0, commit_path="none", commit_fid=None, steps=0)
    finish_run(tmp_path, manifest(method={"policy": "visa"}))
    r = run_report.report(tmp_path)
    assert r["call_modes"] == {"policy": "visa", "episodes": 2, "without": 1,
                               "modes": {"free": 3, "free+extract": 1, "truncated+constrained": 1}}
    run_report.render(r)
    assert ("call modes (visa/calls.json, 5 calls over 2 episodes, 1 episodes without one): "
            "free=3, free+extract=1, truncated+constrained=1") in capsys.readouterr().out
