"""Every ablation config is the control plus ONE key.

An arm answers a question only if it is a one-variable change. A second knob
that drifts into a `configs/abl/` file turns a paired read into a
two-variable comparison with the same signature -- and the pair still gets
quoted as "the <arm name> delta".

An arm file names ``base: ../citynav.yaml`` and holds only the keys it
changes, so the file's own keys, flattened to dotted paths, ARE its
difference from the control. The knobs these arms move sit inside the
``ensemble:`` block, where a whole-block diff would read as one key however
many changed inside it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from benchmarks.citynav.run.config import resolve_config
from benchmarks.citynav.paths import REPO_ROOT

_REPO_ROOT = REPO_ROOT
CONTROL = _REPO_ROOT / "configs" / "citynav.yaml"
ABL_DIR = _REPO_ROOT / "configs" / "abl"


def _flat(node, prefix: str = "") -> dict[str, object]:
    """YAML to {dotted.key.path: scalar-or-list}."""
    out: dict[str, object] = {}
    for key, value in (node or {}).items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flat(value, f"{path}."))
        else:
            out[path] = value
    return out


def _changes(path: Path) -> dict[str, object]:
    """The arm's own keys: what it changes on its base."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert (path.parent / data.pop("base")).resolve() == CONTROL, path
    return _flat(data)


def abl_configs() -> list[Path]:
    return sorted(ABL_DIR.glob("*.yaml"))


def test_there_is_an_arm_to_check():
    """Vacuity floor: a glob that matched nothing would pass every case below,
    and so would a control config that parsed to nothing."""
    assert abl_configs(), f"no ablation configs under {ABL_DIR}"
    control = _flat(yaml.safe_load(CONTROL.read_text(encoding="utf-8")))
    assert len(control) >= 20, f"{CONTROL} flattened to only {len(control)} key paths"
    assert control["max_steps"] == 200


#: The reasoner sweep's one variable is K, and K reaches the engine through
#: three keys that must move together: launch K, keep K (the race clamps
#: keep to wait-all), count K. Any other combination is a second variable.
SWEEP_KEYS = {"ensemble.n_reasoners", "ensemble.n_launch", "ensemble.stage2_keep_m"}


def sweep_k(path: Path) -> int | None:
    """K for ``reasoners_<K>.yaml``, else None."""
    stem = path.stem
    return int(stem.removeprefix("reasoners_")) if stem.startswith("reasoners_") else None


@pytest.mark.parametrize("path", abl_configs(), ids=lambda p: p.stem)
def test_one_key_path_differs_from_the_control(path: Path):
    arm = _changes(path)
    control = _flat(resolve_config(CONTROL).mapping)
    # Every key the arm names moves a value; a restated control value would
    # read as a change that is none.
    assert all(arm[k] != control[k] for k in arm), path.name
    k = sweep_k(path)
    if k is not None:
        assert set(arm) == SWEEP_KEYS, (
            f"{path.name} changes {sorted(arm)}; a reasoner-sweep arm moves "
            "the three ensemble keys and nothing else"
        )
        assert set(arm.values()) == {k}, f"{path.name} names K={k} but its ensemble keys read {arm}"
        return
    assert len(arm) == 1, (
        f"{path.name} changes {sorted(arm)}; an ablation arm changes exactly "
        "one key path, or its delta answers more than one question"
    )


def test_the_reasoner_sweep_is_the_four_rungs():
    """Vacuity floor for the sweep clause above: the rungs the paper's
    K-curve is drawn from exist, and nothing else wears the sweep's name."""
    ks = sorted(k for k in map(sweep_k, abl_configs()) if k is not None)
    assert ks == [1, 2, 4, 8], f"reasoner sweep rungs present: {ks}"
