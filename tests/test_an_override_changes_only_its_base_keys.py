"""A config override merges onto its base key by key and adds nothing.

An arm file names ``base:`` and holds only what it changes; a nested block
merges key by key, so naming one ensemble key leaves the block's others at
the base's values. A key the base does not declare is refused, so a misspelt
override is named at load instead of riding along unread. Bases chain,
each resolved against the file that names it. Vacuity floor: the merged
config loads and the untouched keys keep the base's values.
"""

from __future__ import annotations

import os

import pytest

from worlds.bench import run_citynav as rc


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_a_nested_override_merges_key_by_key_through_a_chain(tmp_path):
    control = rc.REPO_ROOT / "configs" / "citynav.yaml"
    _write(tmp_path / "control.yaml", control.read_text())
    _write(tmp_path / "arms" / "k2.yaml", "base: ../control.yaml\nensemble:\n  n_launch: 2\n")
    leaf = _write(tmp_path / "arms" / "k2_slow.yaml", "base: k2.yaml\nexaminer_timeout_s: 900.0\n")

    resolved = rc.resolve_config(leaf)
    assert [p.name for p in resolved.chain] == ["k2_slow.yaml", "k2.yaml", "control.yaml"]
    base = rc.resolve_config(control).mapping
    assert resolved.mapping["ensemble"] == {**base["ensemble"], "n_launch": 2}
    assert resolved.mapping["examiner_timeout_s"] == 900.0
    assert {k: v for k, v in resolved.mapping.items() if k not in ("ensemble", "examiner_timeout_s")} == {
        k: v for k, v in base.items() if k not in ("ensemble", "examiner_timeout_s")
    }
    cfg = rc._load_config(str(leaf))
    assert cfg.ensemble["n_launch"] == 2 and cfg.max_steps == base["max_steps"]


@pytest.mark.parametrize("override", ["examiner_enable: false\n", "ensemble:\n  n_launc: 2\n"])
def test_a_key_the_base_does_not_declare_is_refused(tmp_path, override):
    _write(tmp_path / "control.yaml", (rc.REPO_ROOT / "configs" / "citynav.yaml").read_text())
    arm = _write(tmp_path / "arm.yaml", "base: control.yaml\n" + override)
    with pytest.raises(RuntimeError, match="not in its base config"):
        rc.resolve_config(arm)
