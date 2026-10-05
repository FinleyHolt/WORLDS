"""The breadth reader counts requests, places and stops per ensemble width.

Two reasoners nominating the same feature from poses 100 m apart occupy two
places at 60 m and one at 120 m; a root with no compiled turn is an error,
never a table of zeros.
"""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.citynav.analysis import tour_breadth as tb


def _tour(path: Path, plans: list[list[tuple[str, float, float]]], stops: int) -> None:
    """Write a tour whose reasoner i requests ``(fid, x, y)`` triples."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "per_reasoner_plans": [
            {
                "target_noun": f"noun_{i % 2}",
                "questions": [{"id": f"r{i}::q"}] * (i + 1),
                "observations": [
                    {"observation": {"target_fid": fid}, "resolved_pose": {"x": x, "y": y}}
                    for fid, x, y in obs
                ],
            }
            for i, obs in enumerate(plans)
        ],
        "stops": [{"stop_id": f"stop_{n:03d}"} for n in range(stops)],
    }))


def test_two_poses_100_m_apart_are_two_places_at_60_m_and_one_at_120_m(tmp_path):
    _tour(tmp_path / "ep_a" / "compile" / "turn_0000" / "tour.json",
          [[("leisure_4", 0.0, 0.0)], [("leisure_4", 100.0, 0.0)]], stops=1)
    recs = tb.read_root(tmp_path)
    assert len(recs) == 1  # vacuity floor: the turn is read, not skipped
    table = tb.tally(recs)[2]
    assert table["turns"] == 1
    assert table["fids"] == 1.0  # one feature, nominated twice
    assert table["nouns"] == 2.0
    assert table["groups_60m"] == 2.0
    assert table["groups_120m"] == 1.0
    assert table["stops"] == 1.0
    assert table["questions"] == 3.0  # 1 + 2
    assert table["observations"] == 2.0


def test_widths_tally_apart(tmp_path):
    _tour(tmp_path / "ep_a" / "compile" / "turn_0000" / "tour.json",
          [[("a_1", 0.0, 0.0)]], stops=1)
    _tour(tmp_path / "ep_b" / "compile" / "turn_0000" / "tour.json",
          [[("a_1", 0.0, 0.0)], [("b_2", 500.0, 0.0)], [("c_3", 0.0, 500.0)]], stops=2)
    table = tb.tally(tb.read_root(tmp_path))
    assert sorted(table) == [1, 3]
    assert table[1]["fids"] == 1.0 and table[1]["groups_60m"] == 1.0
    assert table[3]["fids"] == 3.0 and table[3]["groups_60m"] == 3.0
    assert table[3]["stops"] == 2.0


def test_a_root_with_no_compiled_turn_is_an_error(tmp_path, capsys):
    (tmp_path / "ep_a" / "compile" / "turn_0000").mkdir(parents=True)
    assert tb.main([str(tmp_path)]) == 1
    assert "nothing to count" in capsys.readouterr().err
