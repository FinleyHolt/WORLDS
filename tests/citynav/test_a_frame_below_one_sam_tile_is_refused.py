"""The model-input side is at least one SAM tile (1008 px), so every SAHI
tile is fed to SAM 1:1: a config naming a smaller side, or none, is refused
at load, before any episode flies on a frame the tiler cannot cut."""
from __future__ import annotations

import pytest
import yaml

from benchmarks.citynav.paths import REPO_ROOT
from benchmarks.citynav.run import config as run_config


@pytest.mark.parametrize("side", [None, 1007, 512.5, "2016"])
def test_a_side_below_one_tile_is_refused(tmp_path, side):
    data = yaml.safe_load((REPO_ROOT / "configs" / "citynav.yaml").read_text())
    data["rgb_upscale_px"] = side
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(RuntimeError, match="rgb_upscale_px"):
        run_config.load_config(str(path))


def test_the_shipped_side_loads():
    assert run_config.load_config(str(REPO_ROOT / "configs" / "citynav.yaml")).rgb_upscale_px == 2016
