"""The two budget arms differ by the budget and by nothing else.

The dual-report rule only means something if the 100-step arm is the SAME run
at a shorter budget. A knob that drifts into one file and not the other turns a
one-variable comparison into a two-variable one, silently and with the same
signature -- and the pair would still be quoted as "the budget delta".
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from worlds.bench.run_citynav import _load_config

_REPO_ROOT = Path(__file__).resolve().parents[1]
HEADLINE = _REPO_ROOT / "configs" / "citynav.yaml"
SHORT = _REPO_ROOT / "configs" / "citynav_100.yaml"

#: The ONE key the two arms are allowed to disagree on.
BUDGET_KEY = "max_steps"


def _resolved(path: Path) -> dict:
    return dataclasses.asdict(_load_config(str(path)))


def test_both_arms_load():
    """Vacuity floor: a config that fails to load would make the diff below
    empty for the wrong reason, and an empty diff is what this test passes on."""
    for path in (HEADLINE, SHORT):
        cfg = _resolved(path)
        assert len(cfg) >= 20, f"{path} resolved only {len(cfg)} keys"
        assert cfg["planner"] == "tour"
        assert cfg["success_radius_m"] == 20.0


def test_the_budget_is_the_only_difference():
    a, b = _resolved(HEADLINE), _resolved(SHORT)
    assert set(a) == set(b)
    differing = {k for k in a if a[k] != b[k]}
    assert differing == {BUDGET_KEY}, (
        f"the two budget arms differ on {sorted(differing)}; only "
        f"{BUDGET_KEY!r} may differ, or the dual-report pair is a "
        "two-variable comparison quoted as a one-variable one"
    )


def test_the_budgets_are_the_published_ones():
    """200 is GeoNav's protocol (arXiv 2504.09587 §3); 100 is upstream
    CityNav's own (eval_max_timestep 20 x move_iteration 5)."""
    assert _resolved(HEADLINE)[BUDGET_KEY] == 200
    assert _resolved(SHORT)[BUDGET_KEY] == 100
