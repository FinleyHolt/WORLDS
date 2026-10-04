"""Every ablation config is the headline arm plus ONE key.

An arm answers a question only if it is a one-variable change. A second knob
that drifts into an `configs/abl/` file turns a paired read into a
two-variable comparison with the same signature -- and the pair still gets
quoted as "the <arm name> delta".

The comparison is over the YAML itself, flattened to dotted key paths, not
over the loaded ``RunConfig``: the knobs these arms move are exported to env
vars by ``_export_yaml_env`` and sit inside ``compact:`` / ``ensemble:``
dicts, where a whole-block diff would read as one key however many changed
inside it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
HEADLINE = _REPO_ROOT / "configs" / "citynav.yaml"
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


def _load(path: Path) -> dict[str, object]:
    return _flat(yaml.safe_load(path.read_text(encoding="utf-8")))


def abl_configs() -> list[Path]:
    return sorted(ABL_DIR.glob("*.yaml"))


def test_there_is_an_arm_to_check():
    """Vacuity floor: a glob that matched nothing would pass every case below,
    and so would a headline config that parsed to nothing."""
    assert abl_configs(), f"no ablation configs under {ABL_DIR}"
    base = _load(HEADLINE)
    assert len(base) >= 20, f"{HEADLINE} flattened to only {len(base)} key paths"
    assert base["max_steps"] == 200


#: The reasoner sweep's one variable is K, and K reaches the engine through
#: three keys that must move together: launch K, keep K (the race clamps
#: keep to wait-all), count K. Any other combination is a second variable.
SWEEP_KEYS = {"ensemble.n_reasoners", "ensemble.n_launch", "ensemble.stage2_keep_m"}


def sweep_k(path: Path) -> int | None:
    """K for ``reasoners_<K>.yaml``, else None."""
    stem = path.stem
    return int(stem.removeprefix("reasoners_")) if stem.startswith("reasoners_") else None


@pytest.mark.parametrize("path", abl_configs(), ids=lambda p: p.stem)
def test_one_key_path_differs_from_the_headline(path: Path):
    base, arm = _load(HEADLINE), _load(path)
    differing = {k for k in base.keys() | arm.keys() if base.get(k) != arm.get(k)}
    k = sweep_k(path)
    if k is not None:
        assert differing == SWEEP_KEYS, (
            f"{path.name} differs from configs/citynav.yaml on {sorted(differing)}; "
            "a reasoner-sweep arm moves the three ensemble keys and nothing else"
        )
        assert {arm[key] for key in SWEEP_KEYS} == {k}, (
            f"{path.name} names K={k} but its ensemble keys read "
            f"{ {key: arm[key] for key in sorted(SWEEP_KEYS)} }"
        )
        return
    assert len(differing) == 1, (
        f"{path.name} differs from configs/citynav.yaml on {sorted(differing)}; "
        "an ablation arm changes exactly one key path, or its delta answers "
        "more than one question"
    )


def test_the_reasoner_sweep_is_the_four_rungs():
    """Vacuity floor for the sweep clause above: the rungs the paper's
    K-curve is drawn from exist, and nothing else wears the sweep's name."""
    ks = sorted(k for k in map(sweep_k, abl_configs()) if k is not None)
    assert ks == [1, 2, 4, 8], f"reasoner sweep rungs present: {ks}"


def test_the_compaction_arm_is_the_deterministic_ladder():
    """The one arm whose key is named here, because a derived scan cannot
    notice its disappearance."""
    arm = _load(ABL_DIR / "compact_deterministic.yaml")
    assert arm["compact.mode"] == "deterministic"
    assert _load(HEADLINE).get("compact.mode") is None


def test_the_compaction_arm_can_actually_be_run():
    """A yaml key no exporter carries flies the CONTROL under the arm's name.

    ``compact.mode`` reaches the compactor only through
    ``_COMPACT_YAML_TO_ENV``. Until that table carries it, the config's own
    header must name the env var to export, so nobody launches the arm
    believing the yaml alone is enough -- and once the table carries it, the
    env name it maps to is pinned here.
    """
    from worlds.bench.run_citynav import _COMPACT_YAML_TO_ENV

    header = (ABL_DIR / "compact_deterministic.yaml").read_text(encoding="utf-8")
    if "mode" in _COMPACT_YAML_TO_ENV:
        assert _COMPACT_YAML_TO_ENV["mode"] == "SEARCH_COMPACT_MODE"
    else:
        assert "SEARCH_COMPACT_MODE=deterministic" in header, (
            "compact.mode is exported by nothing and the config does not say "
            "so: a run against this file would fly the summarize control and "
            "report it as the deterministic arm"
        )
