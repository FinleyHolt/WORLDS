"""The red SUV task scores against the car the operator identified.

The field sortie's mission 4 committed ``detected_0``, the red SUV on the
Via Ortega Garage's top deck, at world (805.0, 785.0) (the committed node's
``world_xy`` and the row's ``pred_xy``); the operator, who parked it,
identified it as his. Task 3's target is that position. Vacuity floor: the
set holds the task, and its trajectory ends where its target is.
"""

from __future__ import annotations

import json
import math

from benchmarks.citynav.paths import REPO_ROOT


def test_the_red_suv_target_is_the_committed_car():
    rows = json.loads((REPO_ROOT / "benchmarks" / "stanford" / "paper_flights.json").read_text())
    (suv,) = [r for r in rows if "red SUV" in r["descriptions"][0]]
    (target,) = suv["target_positions"]
    assert math.dist(target[:2], (805.0, 785.0)) < 1e-9
    assert suv["trajectory"][-1] == target
