"""run_report splits worker hours into perception and the rest, and counts the SAM frames.

``metrics.perception_s`` is an episode's render, segment and fold wall;
``metrics.sam_frames`` the frames it sent the segmenter. The line is over
the scored episodes whose row carries them, and says how many do.
"""

from __future__ import annotations

from benchmarks.citynav.analysis import run_report
from tests.citynav.synthetic_run import episode, finish_run


def test_perception_hours_and_frames(tmp_path, capsys):
    episode(tmp_path, "a", sr=1, wall_s=7200.0, metrics={"perception_s": 3600.0, "sam_frames": 10})
    episode(tmp_path, "b", sr=0, wall_s=3600.0, metrics={"perception_s": 1800.0, "sam_frames": 4})
    episode(tmp_path, "older", sr=0, wall_s=3600.0)
    finish_run(tmp_path)
    r = run_report.report(tmp_path)
    assert r["perception"] == {"episodes": 2, "perception_h": 1.5, "worker_h": 3.0, "sam_frames_mean": 7.0}
    run_report.render(r)
    assert ("perception (2 of 3 scored episodes carry it): 1.5 of their 3.0 worker h (50.0%); "
            "SAM frames per episode mean 7.0") in capsys.readouterr().out
