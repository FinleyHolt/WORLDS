"""Past the stop-round deadline, the finalize and the Judge read what had landed.

A Reasoner round still in flight at the deadline can land later, while the
stops are being finalized. The finalize reads the stops and replies that had
landed at the deadline, the round in flight then is discarded when it lands,
and the sweep counts it. Here the round for the second stop is held past the deadline and
released from inside the first stop's finalize, so it lands while the
finalize is still reading. Vacuity floor: both stops are finalized.
"""

from __future__ import annotations

import threading
import time
import types

from worlds.bench import run_citynav as rc
from worlds.bench.feature_tour import TourViewpoint


class _Loop:
    def __init__(self) -> None:
        self.state = types.SimpleNamespace(reasoner_alive_rids={0})
        self.release = threading.Event()
        self.finalized: list[tuple[str, dict]] = []

    def update_perception(self, **_kw) -> list:
        return []

    def snapshot(self):
        return None

    def advance_at_stop_prep(self, *, stop_id, **_kw):
        return types.SimpleNamespace(stop_id=stop_id)

    def advance_at_stop_reasoner_for_rid(self, *, rid, prep_record):
        if prep_record.stop_id == "stop_001":
            self.release.wait(5.0)
        return f"reply@{prep_record.stop_id}", None

    def advance_at_stop_finalize(self, *, prep_record, replies_by_rid, **_kw) -> None:
        self.finalized.append((prep_record.stop_id, dict(replies_by_rid)))
        if prep_record.stop_id == "stop_000":
            self.release.set()
            time.sleep(0.3)

    def close_stop_round(self) -> None:
        return None

    def judge_tour_end(self, **_kw):
        return None


class _Sensor:
    def detect(self, _obs, _pose_xy, instruction_hint=None) -> list:
        return []


def test_a_round_in_flight_at_the_deadline_is_discarded_and_counted(monkeypatch):
    monkeypatch.delenv("SEARCH_COMPILE_WORKDIR", raising=False)
    monkeypatch.setattr(rc, "crop_observation", lambda *_a, **_k: None)
    cfg = rc.RunConfig(
        planner="tour", fov_m=0.0, sensor="nadir_1008_90", tile_scope="per_block",
        compliant_parallel=True, observation_backend="ortho", stop_round_deadline_s=0.2,
    )
    tour = types.SimpleNamespace(
        viewpoints=[
            TourViewpoint(fid="stop_000", xy=(10.0, 20.0), prob=0.5, altitude_m=90.0, heading_deg=0.0),
            TourViewpoint(fid="stop_001", xy=(40.0, 50.0), prob=0.5, altitude_m=90.0, heading_deg=0.0),
        ],
        cursor=0,
    )
    state = types.SimpleNamespace(
        pose_xy=(0.0, 0.0), altitude_m=120.0, heading_deg=0.0, step_idx=0, belief_snapshot=None,
    )
    assets = types.SimpleNamespace(
        raster=None, bounds=types.SimpleNamespace(x_min=0.0, y_min=0.0), cell_size_m=2.0, grid_shape=(10, 10),
    )
    loop = _Loop()
    _phase_s, late = rc._compliant_parallel_sweep(
        cfg=cfg, state=state, assets=assets,
        episode=types.SimpleNamespace(map_name="birmingham_block_1", description="x"),
        tile_frame=None, perception=_Sensor(), search_loop=loop, feature_tour=tour,
    )
    assert loop.finalized == [("stop_000", {0: "reply@stop_000"}), ("stop_001", {})]
    assert late == 1
