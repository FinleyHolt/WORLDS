"""A revision spoken mid-leg reaches the harness from the pose the vehicle had.

The twin is the rehearsal for the aircraft, so its one physical claim is
timing: a leg takes distance over cruise, and a tasking due before the leg
ends interrupts it where the vehicle is. Vacuity floor: the stub harness
records at least four calls and the interrupted pose is strictly inside
the leg.
"""

from __future__ import annotations

from types import SimpleNamespace

from benchmarks.flight.harness import Decision, Stop, Tour
from benchmarks.flight.twin import KinematicVehicle, fly_one


def test_a_leg_is_interrupted_where_the_clock_says():
    veh = KinematicVehicle(xy=(0.0, 0.0), z=86.0, speed_mps=5.0)
    assert veh.fly_to((100.0, 0.0), 86.0, 90.0, until=10.0) is False
    assert veh.xy == (50.0, 0.0) and veh.t == 10.0 and veh.heading_deg == 90.0
    assert veh.fly_to((100.0, 0.0), 86.0, 45.0) is True
    assert veh.xy == (100.0, 0.0) and veh.t == 20.0 and veh.heading_deg == 45.0


class StubHarness:
    def __init__(self) -> None:
        self.calls: list = []
        self.mission = SimpleNamespace(state=SimpleNamespace(altitude_m=86.0))

    def start(self, **kw):
        self.calls.append(("start", kw["start_xy"]))
        return Tour(0, [Stop("stop_000", (100.0, 0.0), 86.0, 90.0)])

    def tasking(self, text, pose):
        self.calls.append(("tasking", text, pose))
        return Tour(1, [Stop("stop_001", (50.0, 50.0), 86.0, 0.0)])

    def at_stop(self, stop_id, pose, frame, frame_corners_xy=None):
        self.calls.append(("at_stop", stop_id, pose, frame))
        return Decision("commit", fid="f", name="n", xy=(50.0, 60.0), commit_path="judge")

    def end(self, reason, pose, transit=None):
        self.calls.append(("end", reason, pose))
        return {"episode_id": "e", "commit_fid": "f"}


def test_the_revision_fires_mid_leg_and_the_commit_is_flown_to():
    stub = StubHarness()
    entry = {"instruction": "go", "map": "m", "start_xy": [0.0, 0.0], "episode_id": "e", "target_xy": None}
    row = fly_one(stub, entry, taskings=[(10.0, "revised")], speed_mps=5.0, hold_s=0.0)
    assert row["commit_fid"] == "f"
    names = [c[0] for c in stub.calls]
    assert names == ["start", "tasking", "at_stop", "end"]
    tasked_pose = stub.calls[1][2]
    assert 0.0 < tasked_pose["x"] < 100.0 and tasked_pose["x"] == 50.0
    assert stub.calls[2][1] == "stop_001" and stub.calls[2][2]["x"] == 50.0 and stub.calls[2][2]["y"] == 50.0
    assert stub.calls[3][2]["x"] == 50.0 and stub.calls[3][2]["y"] == 60.0


class FailingStopHarness(StubHarness):
    """Two stops; the first stop's at_stop fails, consuming it as a station's does."""

    def __init__(self, second_commits: bool) -> None:
        super().__init__()
        self.stops = [Stop("stop_000", (100.0, 0.0), 86.0, 90.0), Stop("stop_001", (100.0, 50.0), 86.0, 0.0)]
        self.cursor = 0
        self.second_commits = second_commits

    def start(self, **kw):
        self.calls.append(("start", kw["start_xy"]))
        return self.remaining()

    def remaining(self):
        return Tour(0, self.stops[self.cursor:])

    def at_stop(self, stop_id, pose, frame, frame_corners_xy=None):
        self.calls.append(("at_stop", stop_id))
        self.cursor += 1
        if stop_id == "stop_000":
            raise RuntimeError("segmenter out")
        if self.second_commits:
            return Decision("commit", fid="f", name="n", xy=(100.0, 60.0), commit_path="judge")
        raise RuntimeError("segmenter out")


def test_a_failed_stop_is_logged_and_the_next_stop_is_flown():
    stub = FailingStopHarness(second_commits=True)
    entry = {"instruction": "go", "map": "m", "start_xy": [0.0, 0.0], "episode_id": "e", "target_xy": None}
    fly_one(stub, entry, taskings=[], speed_mps=5.0, hold_s=0.0)
    assert [c[:2] for c in stub.calls] == [("start", (0.0, 0.0)), ("at_stop", "stop_000"),
                                           ("at_stop", "stop_001"), ("end", "commit")]


def test_a_tour_a_failed_stop_exhausts_goes_to_end():
    stub = FailingStopHarness(second_commits=False)
    entry = {"instruction": "go", "map": "m", "start_xy": [0.0, 0.0], "episode_id": "e", "target_xy": None}
    fly_one(stub, entry, taskings=[], speed_mps=5.0, hold_s=0.0)
    assert [c[:2] for c in stub.calls][-2:] == [("at_stop", "stop_001"), ("end", "commit")]
    assert stub.calls[-1][2] == {"x": 100.0, "y": 50.0, "z": 86.0, "heading_deg": 0.0}
