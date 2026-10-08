"""The twin's last line says how to read what it flew, and a block it
cannot load ends in one line naming where bakes are read and what bakes the
Roble twin.

``run_report`` refuses a root that scores fewer episodes than its manifest
selects unless told ``--allow-partial``, so a sortie of one catalog row is
read with it; an ad-hoc ``--instruction`` has no target, so it is not
scored and the line names its row. The stdio server says the same line in
its ``fatal`` event.
"""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest

from benchmarks.flight import stdio_server, twin
from worlds.search.reasoning.errors import BlockAssetError


def _args(**kw):
    return SimpleNamespace(**{"instruction": None, "mission": None, **kw})


def test_the_read_it_line_fits_what_was_flown(tmp_path):
    whole = twin._read_it(_args(), tmp_path)
    assert whole.endswith(f"run_report {tmp_path}")
    assert twin._read_it(_args(mission="stanford_paper:0"), tmp_path).endswith(f"run_report {tmp_path} --allow-partial")
    adhoc = twin._read_it(_args(instruction="find the van"), tmp_path)
    assert "run_report" not in adhoc and "unscored" in adhoc and str(tmp_path / "episodes.jsonl") in adhoc


class _NoBlock:
    split = "stanford_paper"
    catalog = [{"instruction": "go", "map": "roble_block_0", "start_xy": [0.0, 0.0], "episode_id": "e"}]
    config_path, out_root, spec, mission, on_transcript = "c", "o", SimpleNamespace(model_id="m"), None, None

    def __init__(self, *a, **kw):
        pass

    def start(self, **kw):
        raise BlockAssetError("roble_block_0: Missing tiles/x/roble_block_0_meta.json.")


def _one_line(text: str) -> None:
    assert "\n" not in text.strip()
    for word in ("roble_block_0", "SEARCH_CITYNAV_TILES", "scripts/bake_stanford.sh"):
        assert word in text, word


def test_the_twin_names_a_block_it_cannot_load_in_one_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(twin, "require_checkout", lambda: None)
    monkeypatch.setattr(twin, "load_env", lambda: None)
    monkeypatch.setattr(twin, "FlightHarness", _NoBlock)
    assert twin.main(["--out-root", str(tmp_path)]) == 1
    _one_line(capsys.readouterr().err)


def test_the_station_hears_a_block_it_cannot_load_in_one_line():
    out = io.StringIO()
    stdio_server.serve(_NoBlock(), io.StringIO(json.dumps({"cmd": "start", "instruction": "go", "map": "roble_block_0",
                                                           "start_xy": [0, 0]}) + "\n"), out)
    (fatal,) = [e for e in map(json.loads, out.getvalue().splitlines()) if e["event"] == "fatal"]
    _one_line(fatal["detail"])


def test_a_replay_over_a_missing_bake_is_told_in_one_line(tmp_path, monkeypatch, capsys):
    """``--recording`` reads the block's georef and bounds before it flies;
    a bake that is not there ends in the same one line."""
    monkeypatch.setattr(twin, "require_checkout", lambda: None)
    monkeypatch.setattr(twin, "load_env", lambda: None)
    monkeypatch.setattr(twin, "FlightHarness", _NoBlock)
    monkeypatch.setenv("SEARCH_CITYNAV_TILES", str(tmp_path / "tiles"))
    boresight = tmp_path / "boresight.json"
    boresight.write_text(json.dumps({"sensor": {"hfov_deg": 90.0, "vfov_deg": 73.7}, "nav_chain": {}}))
    assert twin.main(["--out-root", str(tmp_path / "out"), "--recording", str(tmp_path / "sensors.mcap"),
                      "--boresight", str(boresight), "--ortho", str(tmp_path / "ortho.png")]) == 1
    _one_line(capsys.readouterr().err)


def test_a_resume_names_the_one_mission_it_restores(tmp_path, monkeypatch, capsys):
    """``--resume-from`` restores one mission's compile, so over a whole set
    it is refused in one line before any mission flies."""
    monkeypatch.setattr(twin, "require_checkout", lambda: None)
    monkeypatch.setattr(twin, "load_env", lambda: None)
    monkeypatch.setattr(twin, "FlightHarness", _NoBlock)
    with pytest.raises(SystemExit) as exc:
        twin.main(["--out-root", str(tmp_path), "--resume-from", str(tmp_path)])
    assert exc.value.code == 2 and "--resume-from" in capsys.readouterr().err
