"""run_report says which pose its ring scores: a bench row's final replay
pose, a flight row's final flown pose (a flight row carries ``ended_by``).
"""

from __future__ import annotations

import pytest

from benchmarks.citynav.analysis import run_report
from tests.citynav.synthetic_run import episode, finish_run


@pytest.mark.parametrize(("metrics", "pose"), [({}, "final replay pose"),
                                               ({"ended_by": "commit"}, "final flown pose")])
def test_the_success_line_names_the_pose_scored(tmp_path, capsys, metrics, pose):
    episode(tmp_path, "m", sr=1, metrics=metrics)
    finish_run(tmp_path)
    assert run_report.main([str(tmp_path)]) == 0
    assert f"success: the 20 m ring on the drone's {pose}\n" in capsys.readouterr().out
