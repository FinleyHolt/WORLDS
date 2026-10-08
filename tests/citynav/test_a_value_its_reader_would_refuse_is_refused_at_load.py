"""A config value its reader would refuse is refused at load, in one line
naming the file and the key, before any episode flies on it: a crashed row,
or a ``success_radius_m`` that lands every row as infra, never gets written.
Vacuity floor: the shipped config loads."""
from __future__ import annotations

import pytest
import yaml

from benchmarks.citynav.paths import REPO_ROOT
from benchmarks.citynav.run import config as run_config


def _write(tmp_path, key, value):
    data = yaml.safe_load((REPO_ROOT / "configs" / "citynav.yaml").read_text())
    block, _, name = key.rpartition(".")
    (data[block] if block else data)[name] = value
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize("key, value", [
    ("max_steps", "x"), ("max_steps", 0), ("max_steps", None),
    ("success_radius_m", "x"), ("success_radius_m", 0), ("success_radius_m", -20.0),
    ("altitude_m", "x"), ("altitude_cap_m", -5),
    ("sam.score_threshold", "x"), ("sam.score_threshold", -1), ("sam.score_threshold", 1.5),
    ("sam.min_area_px", -1), ("sam.min_area_px", "x"), ("sam.max_per_step", 0),
    ("sam.sahi_overlap", 2.0), ("sam.sahi_overlap", 1.0), ("sam.sahi_nms_iou", "x"),
    ("max_steps", 2.7), ("max_steps", True), ("max_steps", "200"),
    ("success_radius_m", "20"), ("success_radius_m", True), ("altitude_m", "120"),
    ("altitude_cap_m", "200"), ("stop_round_deadline_s", "900"),
    ("sam.min_area_px", "32"), ("sam.min_area_px", 32.5), ("sam.max_per_step", "1024"),
    ("sam.score_threshold", "0.3"), ("sam.sahi_nms_iou", False),
    ("max_steps", float("inf")), ("sam.min_area_px", float("inf")),
    ("sam.max_per_step", float("-inf")),
])
def test_a_value_its_reader_would_refuse_is_named(tmp_path, key, value):
    path = _write(tmp_path, key, value)
    with pytest.raises(RuntimeError, match=f"^{path}: {key}=") as exc:
        run_config.load_config(str(path))
    assert "\n" not in str(exc.value)


@pytest.mark.parametrize("block", ["sam", "compact", "ensemble"])
@pytest.mark.parametrize("value", [3, "x", None, [1]])
def test_a_block_that_is_not_a_mapping_is_named(tmp_path, block, value):
    path = _write(tmp_path, block, value)
    with pytest.raises(RuntimeError, match=f"^{path}: {block} must be a mapping") as exc:
        run_config.load_config(str(path))
    assert "\n" not in str(exc.value)


def test_the_shipped_values_load():
    cfg = run_config.load_config(str(REPO_ROOT / "configs" / "citynav.yaml"))
    assert (cfg.max_steps, cfg.success_radius_m, cfg.sam["score_threshold"]) == (200, 20.0, 0.3)


@pytest.mark.parametrize("path", sorted((REPO_ROOT / "configs").rglob("*.yaml")), ids=lambda p: p.name)
def test_every_shipped_config_loads(path):
    run_config.load_config(str(path))
