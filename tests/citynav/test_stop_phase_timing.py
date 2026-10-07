"""One log line per stop says where its wall went.

The sweep batches its phases across stops (every render, then every
segment), so a stop's line is five named accumulators.
"""
from __future__ import annotations

import logging
import re

from worlds.search.feature_tour import TourViewpoint

_LINE = re.compile(
    r"stop=(?P<fid>\S+) render=\d+\.\d{2} segment=\d+\.\d{2} "
    r"project=\d+\.\d{2} fold=\d+\.\d{2} examine=\d+\.\d{2}$"
)


def test_each_stop_logs_its_phases(tmp_path, monkeypatch, caplog, sweep):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    caplog.set_level(logging.INFO, logger="benchmarks.citynav.run")

    sweep(sweep.Loop(), [
        TourViewpoint(fid="osm_a", xy=(10.0, 20.0)),
        TourViewpoint(fid="osm_b", xy=(40.0, 50.0)),
    ], map_name="birmingham_block_0", grid_shape=(10, 10))

    lines = [m for m in map(_LINE.search, caplog.messages) if m]
    assert sorted(m.group("fid") for m in lines) == ["osm_a", "osm_b"], caplog.messages
