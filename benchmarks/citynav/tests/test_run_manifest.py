"""The manifest is the run's evidence, so its identity fields must be real.

Two failure modes this pins. A deployed tree carries no ``.git``, so a
git-first provenance read leaves every number on that site unattributable --
which is the same as unquotable. And a resumed run under a different bake,
model, config or selection is two runs wearing one id, which the manifest has
to refuse rather than silently absorb.
"""

from __future__ import annotations

import json

import pytest

import benchmarks
from benchmarks.citynav import run_manifest as rm

STAMP = "ce5bad92a631805e60d718baa2b6abdffbb7d2d2"


@pytest.fixture
def stamped_tree(tmp_path, monkeypatch):
    """A tree shaped like a deploy target: a stamp, and no .git."""
    (tmp_path / ".eval_commit").write_text(STAMP + "\n")
    (tmp_path / ".eval_dirty").write_text("0\n")
    monkeypatch.setattr(benchmarks, "_REPO_ROOT", tmp_path)
    return tmp_path


def test_a_deployed_tree_reports_the_deploy_stamp(stamped_tree):
    """A site carries no ``.git``, so git-first provenance leaves every number
    on it unattributable -- which is the same as unquotable. The deploy stamp
    is what says which code ran there."""
    prov = benchmarks._git_provenance()
    assert prov["git_commit"] == STAMP
    assert prov["git_dirty"] is not None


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


def test_a_gt_diagnostic_run_says_so_in_its_own_receipt(monkeypatch):
    """``perception: gt_perfect`` hands the model every ground-truth footprint,
    so the number is a diagnostic upper bound and never a headline. The config
    refuses to load without the acknowledgement flag; the manifest is where a
    reader finds out afterwards which kind of run produced a number."""
    monkeypatch.setenv("SEARCH_ALLOW_GT_DIAGNOSTIC", "1")
    assert rm.arm_env_stamp().get("SEARCH_ALLOW_GT_DIAGNOSTIC") == "1"
    assert rm._audited_env().get("SEARCH_ALLOW_GT_DIAGNOSTIC") == "1"


def test_an_ordinary_run_carries_no_diagnostic_flag(monkeypatch):
    """Set-only: an unset flag stays absent rather than reading as a recorded
    'off', so the flag's presence is the signal."""
    monkeypatch.delenv("SEARCH_ALLOW_GT_DIAGNOSTIC", raising=False)
    assert "SEARCH_ALLOW_GT_DIAGNOSTIC" not in rm.arm_env_stamp()


def test_an_effort_arm_stamps_its_rung(monkeypatch):
    """The reasoning-effort ladder's one variable rides the request as
    ``SEARCH_SAMPLING_REASONING_EFFORT`` (``worlds.llm.sampling``), so the
    arm stamp and the method field carry the rung, for the headline policy
    and for a baseline alike; unset, a run rides the server default and says
    so, and a baseline with a dial of its own says that dial."""
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.3")
    assert rm.arm_env_stamp().get("SEARCH_SAMPLING_REASONING_EFFORT") == "0.3"
    assert rm._reasoning_effort_of("worlds") == "0.3"
    assert rm._reasoning_effort_of("visa") == "0.3"
    monkeypatch.delenv("SEARCH_SAMPLING_REASONING_EFFORT")
    assert "SEARCH_SAMPLING_REASONING_EFFORT" not in rm.arm_env_stamp()
    assert rm._reasoning_effort_of("worlds") == "server_default"
    assert rm._reasoning_effort_of("visa") == "server_default"
    assert rm._reasoning_effort_of("geonav_released") == "none"
