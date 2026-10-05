"""The manifest is the run's evidence, so its identity fields must be real.

A resumed run under a different bake, model, config or selection is two runs
wearing one id, which the manifest has to refuse rather than silently absorb.
"""

from __future__ import annotations

import json

import pytest

import benchmarks
from benchmarks.citynav import run_manifest as rm

def test_the_manifest_names_its_run_and_pins_what_it_measured(tmp_path, monkeypatch):
    monkeypatch.setenv("SEARCH_CITYNAV_TILES", str(tmp_path / "tiles"))
    monkeypatch.delenv("CITYNAV_BENCH_RUN_ID", raising=False)
    out = tmp_path / "citynav_test_unseen_2026-09-05_20-00-00"
    out.mkdir()
    cfg_path = tmp_path / "citynav.yaml"
    cfg_path.write_text("max_steps: 200\n")

    rm.build_manifest(
        out_root=out, config_path=cfg_path, split="test_unseen",
        sample_seed=4242, sample_offset=0, limit=500, workers=24,
        episode_ids=["a::1#0", "b::2#1"], log=lambda *_: None,
    )
    m = json.loads((out / rm.MANIFEST_NAME).read_text())

    assert m["split"] == "test_unseen"
    assert m["config_sha256"]
    assert m["selection"] == {
        "sample_seed": 4242, "sample_offset": 0, "limit": 500,
        "workers": 24, "episodes_n": 2,
        "selection_sha": m["selection"]["selection_sha"],
    }
    assert m["prompts"]["prompt_sha256"]
    # The measurement changes this fork makes, each stamped so a number flown
    # under a different one is known not to be comparable.
    assert m["method"] == {
        "replay_walk": "every_stop", "phase_b": "deleted",
        "render_yaw": "north_up", "relations": "baked",
        "target_universe": "runtime_grounded",
        "examiner_view": "marked", "stop_packet": "detections_listed",
        "prior_match": "none", "prior_percept": "projected_footprint",
        # The method behind the row and the thinking dial it sends: the
        # headline arm is the paper's engine riding the server default.
        "policy": "worlds", "reasoning_effort": "server_default",
    }
    # Vacuity floor: the audited-env inventory and the prompt-source list are
    # derived scans, and an emptied one would pass every assertion above.
    assert len(rm.AUDITED_ENV) >= 10
    assert len(rm._PROMPT_SOURCES) >= 3
    assert all(
        (rm.Path(benchmarks._REPO_ROOT) / rel).is_file() for rel in rm._PROMPT_SOURCES
    ), "a prompt source the hash names is not on disk — the freeze claim is empty"
    # No secret ever reaches the record.
    assert not (set(m["env"]) & rm.SECRET_ENV)


def test_a_resumed_run_under_a_different_identity_is_refused(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    a = tmp_path / "a.yaml"
    a.write_text("max_steps: 200\n")
    b = tmp_path / "b.yaml"
    b.write_text("max_steps: 100\n")
    kw = dict(out_root=out, split="test_unseen", sample_seed=1234,
              sample_offset=0, limit=0, workers=1, episode_ids=["x::1#0"],
              log=lambda *_: None)
    rm.build_manifest(config_path=a, **kw)
    # Same out-root, same selection, DIFFERENT config: two runs, one id.
    with pytest.raises(rm.ManifestIdentityError, match="identity drift"):
        rm.build_manifest(config_path=b, **kw)
    # A resume under the same identity is recorded, not refused.
    rm.build_manifest(config_path=a, **kw)
    m = json.loads((out / rm.MANIFEST_NAME).read_text())
    assert len(m["resumes"]) == 1


def test_an_ordinary_run_carries_no_diagnostic_flag(monkeypatch):
    """Set-only: an unset flag stays absent rather than reading as a recorded
    'off', so the flag's presence is the signal."""
    monkeypatch.delenv("BASELINE_START_AGL_M", raising=False)
    assert "BASELINE_START_AGL_M" not in rm.arm_env_stamp()


def test_an_effort_arm_stamps_its_rung(monkeypatch):
    """The reasoning-effort ladder's one variable rides the request as
    ``SEARCH_SAMPLING_REASONING_EFFORT`` (``worlds.llm.sampling``), so the
    arm stamp and the method field carry the rung, for the headline policy
    and for a baseline alike; unset, a run rides the server default and says
    so."""
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.3")
    assert rm.arm_env_stamp().get("SEARCH_SAMPLING_REASONING_EFFORT") == "0.3"
    assert rm._reasoning_effort_of("worlds") == "0.3"
    assert rm._reasoning_effort_of("visa") == "0.3"
    monkeypatch.delenv("SEARCH_SAMPLING_REASONING_EFFORT")
    assert "SEARCH_SAMPLING_REASONING_EFFORT" not in rm.arm_env_stamp()
    assert rm._reasoning_effort_of("worlds") == "server_default"
    assert rm._reasoning_effort_of("visa") == "server_default"
