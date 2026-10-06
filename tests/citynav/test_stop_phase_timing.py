"""One log line per stop says where its wall went, and the row sums them.

The sweep batches its phases across stops (every render, then every
segment), so a stop's line is five named accumulators, and the episode row
carries their sums under ``metrics.phase_s`` for the speed table.
"""
from __future__ import annotations

import logging
import re

from benchmarks.citynav.run import episode as rc
from worlds.search.feature_tour import TourViewpoint

_LINE = re.compile(
    r"stop=(?P<fid>\S+) render=\d+\.\d{2} segment=\d+\.\d{2} "
    r"project=\d+\.\d{2} fold=\d+\.\d{2} examine=\d+\.\d{2}$"
)


def test_each_stop_logs_its_phases_and_the_sweep_returns_the_sums(monkeypatch, caplog, sweep):
    monkeypatch.delenv("SEARCH_COMPILE_WORKDIR", raising=False)
    caplog.set_level(logging.INFO, logger=rc.log.name)

    phase_s, _late = sweep(sweep.Loop(), [
        TourViewpoint(fid="osm_a", xy=(10.0, 20.0), prob=0.5),
        TourViewpoint(fid="osm_b", xy=(40.0, 50.0), prob=0.5),
    ], map_name="birmingham_block_0", grid_shape=(10, 10))

    assert set(phase_s) == set(rc._STOP_PHASES)
    assert all(isinstance(v, float) and v >= 0.0 for v in phase_s.values())
    lines = [m for m in map(_LINE.search, caplog.messages) if m]
    assert sorted(m.group("fid") for m in lines) == ["osm_a", "osm_b"], caplog.messages
