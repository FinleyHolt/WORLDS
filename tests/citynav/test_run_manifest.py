"""The manifest is the run's evidence, so its identity fields must be real.

A resumed run under a different bake, model, config or selection is two runs
wearing one id, which the manifest has to refuse rather than silently absorb.
"""

from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path

import pytest

import benchmarks
from benchmarks.citynav import run_manifest as rm
from benchmarks.citynav.run import config as run_config
from tests.conftest import write_sha256sums

#: The run config the manifest reads the policy from.
WORLDS = types.SimpleNamespace(policy="worlds")


@pytest.fixture(autouse=True)
def _the_configs_effort(monkeypatch):
    """The effort a loaded run config exports, which every run has."""
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")

def test_the_manifest_names_its_run_and_pins_what_it_measured(tmp_path, monkeypatch):
    monkeypatch.setenv("SEARCH_CITYNAV_TILES", str(tmp_path / "tiles"))
    out = tmp_path / "citynav_test_unseen_2026-09-05_20-00-00"
    out.mkdir()
    cfg_path = tmp_path / "citynav.yaml"
    cfg_path.write_text("max_steps: 200\n")

    rm.build_manifest(
        out_root=out, config_path=cfg_path, split="test_unseen",
        sample_seed=4242, sample_offset=0, limit=500,
        episode_ids=["a::1#0", "b::2#1"], cfg=WORLDS, log=lambda *_: None,
    )
    m = json.loads((out / rm.MANIFEST_NAME).read_text())

    assert m["split"] == "test_unseen"
    # The config is inlined as the settings the run obeys; its sha is over
    # those settings.
    assert m["config_resolved"] == {"max_steps": 200}
    assert m["config_sha256"] == run_config.resolve_config(cfg_path).sha256
    assert m["selection"] == {
        "sample_seed": 4242, "sample_offset": 0, "limit": 500,
        "episodes_n": 2,
        "selection_sha": m["selection"]["selection_sha"],
        "episode_ids": ["a::1#0", "b::2#1"],
    }
    assert m["prompts"]["prompt_sha256"]
    # The method's and the replay's choices, each stamped so a number flown
    # under a different one is known not to be comparable.
    assert m["method"] == {
        # The method behind the row and the reasoning effort it sends: the
        # headline arm is the paper's engine at the config's 0.99.
        "policy": "worlds", "reasoning_effort": "0.99",
    }
    # Vacuity floor: the prompt-source list is a derived scan, and an emptied
    # one would pass every assertion above.
    assert len(rm.prompt_sources("worlds")) >= 3
    assert all(
        (rm.Path(benchmarks._REPO_ROOT) / rel).is_file() for rel in rm.prompt_sources("worlds")
    ), "a prompt source the hash names is not on disk — the freeze claim is empty"
    # The environment is an allowlist, so no credential reaches the record.
    monkeypatch.setenv("LLM_API_KEY", "sk-not-a-real-key")
    assert set(rm._audited_env()) <= set(rm.AUDITED_ENV) and "LLM_API_KEY" not in rm._audited_env()


def test_a_resumed_run_under_a_different_identity_is_refused(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    a = tmp_path / "a.yaml"
    a.write_text("max_steps: 200\n")
    b = tmp_path / "b.yaml"
    b.write_text("max_steps: 100\n")
    kw = dict(out_root=out, split="test_unseen", sample_seed=1234,
              sample_offset=0, limit=0, episode_ids=["birmingham_block_1::1#0"],
              cfg=WORLDS, log=lambda *_: None)
    rm.build_manifest(config_path=a, **kw)
    # Same out-root, same selection, DIFFERENT config: two runs, one id.
    with pytest.raises(rm.ManifestIdentityError, match="identity drift"):
        rm.build_manifest(config_path=b, **kw)
    # A resume under the same identity is recorded, not refused.
    rm.build_manifest(config_path=a, **kw)
    m = json.loads((out / rm.MANIFEST_NAME).read_text())
    assert len(m["resumes"]) == 1


def test_an_effort_arm_stamps_its_rung(monkeypatch):
    """The reasoning-effort ladder's one variable rides the request as
    ``SEARCH_SAMPLING_REASONING_EFFORT`` (``worlds.llm.sampling``), so the
    arm stamp and the method field carry the rung the run sent, for the
    headline policy and for a baseline alike; with none, no call could be
    made, and no manifest is written."""
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.3")
    assert rm.arm_env_stamp().get("SEARCH_SAMPLING_REASONING_EFFORT") == "0.3"
    assert rm._method_section(types.SimpleNamespace(policy="worlds"))["reasoning_effort"] == "0.3"
    assert rm._method_section(types.SimpleNamespace(policy="visa"))["reasoning_effort"] == "0.3"
    monkeypatch.delenv("SEARCH_SAMPLING_REASONING_EFFORT")
    with pytest.raises(rm.ManifestIdentityError, match="reasoning_effort"):
        rm._method_section(types.SimpleNamespace(policy="worlds"))


def test_the_arm_stamp_carries_only_the_flags_a_run_reads(monkeypatch):
    """A name no reader knows (a typo) changes nothing a run does, so it is
    no part of the arm."""
    monkeypatch.setenv("SEARCH_COMPACT_REASONER_BUDGET", "20000")
    monkeypatch.setenv("SEARCH_COMPACT_REASONER_BUDGT", "20000")
    monkeypatch.setenv("PERCEPTION_TYPO", "1")
    stamp = rm.arm_env_stamp()
    assert stamp["SEARCH_COMPACT_REASONER_BUDGET"] == "20000"
    assert "SEARCH_COMPACT_REASONER_BUDGT" not in stamp and "PERCEPTION_TYPO" not in stamp


def test_an_effort_change_is_named_once(tmp_path, monkeypatch):
    """The effort's identity is its flag; the method stamp only records it."""
    kw = _identity_kw(tmp_path)
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.6")
    rm.build_manifest(**kw)
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    with pytest.raises(rm.ManifestIdentityError) as refused:
        rm.build_manifest(**kw)
    named = [line for line in str(refused.value).splitlines() if "manifest=" in line]
    assert [line.strip() for line in named] == [
        "search_env_flags.SEARCH_SAMPLING_REASONING_EFFORT: manifest='0.6' now='0.99'"]


def _identity_kw(tmp_path) -> dict:
    out = tmp_path / "run"
    out.mkdir(exist_ok=True)
    cfg = tmp_path / "citynav.yaml"
    cfg.write_text("max_steps: 200\n")
    return dict(out_root=out, config_path=cfg, split="test_unseen", sample_seed=1234,
                sample_offset=0, limit=0, episode_ids=["birmingham_block_1::1#0"],
                cfg=WORLDS, log=lambda *_: None)


@pytest.mark.parametrize("name, first, then", [
    ("SEARCH_LAUNCH_L", "5", "8"),
    ("SEARCH_EXAMINER", "1", "0"),
    ("SEARCH_SAMPLING_REASONING_EFFORT", "0.99", "0.9"),
    ("SEARCH_JUDGE_MAX_EXTENSIONS", "2", "0"),
    ("SEARCH_EXAMINER_MAX_CONCURRENT", "3", "1"),
])
def test_a_resume_under_a_changed_arm_is_refused(tmp_path, monkeypatch, name, first, then):
    """A shell setting wins over the config it overrides, so the config's
    hash alone cannot see the arm change."""
    kw = _identity_kw(tmp_path)
    monkeypatch.setenv(name, first)
    rm.build_manifest(**kw)
    monkeypatch.setenv(name, then)
    with pytest.raises(rm.ManifestIdentityError, match=name):
        rm.build_manifest(**kw)



def test_a_drifted_flag_is_named_alone_not_its_whole_section(tmp_path, monkeypatch):
    """The refusal names each flag that differs, not both sections whole."""
    kw = _identity_kw(tmp_path)
    monkeypatch.setenv("SEARCH_LAUNCH_L", "5")
    monkeypatch.setenv("SEARCH_KEEP_M", "3")
    rm.build_manifest(**kw)
    monkeypatch.setenv("SEARCH_LAUNCH_L", "8")
    monkeypatch.delenv("SEARCH_KEEP_M")
    with pytest.raises(rm.ManifestIdentityError) as refused:
        rm.build_manifest(**kw)
    lines = [line.strip() for line in str(refused.value).splitlines()]
    assert "search_env_flags.SEARCH_LAUNCH_L: manifest='5' now='8'" in lines
    assert "search_env_flags.SEARCH_KEEP_M: manifest='3' now=unset" in lines
    assert not any("SEARCH_SAMPLING_REASONING_EFFORT" in line for line in lines)


def test_the_reasoner_timeout_is_stamped_as_resolved_so_an_explicit_default_resumes(tmp_path, monkeypatch):
    """The timeout changes what the Reasoners answer on a slow serve whether
    the shell sets it or its default holds; a run that left it unset and a
    resume that names its default are one arm."""
    from worlds.llm.http import REASONER_TIMEOUT_DEFAULT_S

    kw = _identity_kw(tmp_path)
    default, other = f"{REASONER_TIMEOUT_DEFAULT_S:g}", f"{2 * REASONER_TIMEOUT_DEFAULT_S:g}"
    monkeypatch.delenv("SEARCH_REASONER_TIMEOUT_S", raising=False)
    rm.build_manifest(**kw)
    monkeypatch.setenv("SEARCH_REASONER_TIMEOUT_S", default)
    rm.build_manifest(**kw)
    manifest = json.loads((kw["out_root"] / rm.MANIFEST_NAME).read_text())
    assert manifest["search_env_flags"]["SEARCH_REASONER_TIMEOUT_S"] == default
    assert len(manifest["resumes"]) == 1
    monkeypatch.setenv("SEARCH_REASONER_TIMEOUT_S", other)
    with pytest.raises(rm.ManifestIdentityError,
                       match=f"SEARCH_REASONER_TIMEOUT_S: manifest='{default}' now='{other}'"):
        rm.build_manifest(**kw)

def _inputs(tmp_path, monkeypatch):
    """A split and one raster the manifest stamps."""
    from benchmarks.citynav import paths

    split = tmp_path / "citynav_test_unseen.json"
    split.write_text("[]")
    rgbd = tmp_path / "rgbd"
    rgbd.mkdir()
    (rgbd / "birmingham_block_1.png").write_bytes(b"0" * 10)
    monkeypatch.setattr(paths, "split_path", lambda name: split)
    monkeypatch.setattr(paths, "rgbd_dir", lambda: rgbd)
    return split, rgbd


def test_a_resume_over_changed_inputs_is_refused(tmp_path, monkeypatch):
    """The episode split and the ortho rasters score the run as much as the
    bake does; the rasters by the checksums step 1 wrote."""
    split, rgbd = _inputs(tmp_path, monkeypatch)
    write_sha256sums(rgbd)
    kw = _identity_kw(tmp_path)
    rm.build_manifest(**kw)
    split.write_text('[{"a": 1}]')
    with pytest.raises(rm.ManifestIdentityError, match="inputs.split_sha256"):
        rm.build_manifest(**kw)
    split.write_text("[]")
    # A raster repainted at the same size, then re-summed.
    (rgbd / "birmingham_block_1.png").write_bytes(b"1" * 10)
    write_sha256sums(rgbd)
    with pytest.raises(rm.ManifestIdentityError, match="ortho_rasters"):
        rm.build_manifest(**kw)



def test_the_rasters_of_blocks_the_run_never_flies_are_no_input(tmp_path, monkeypatch):
    """A raster beside the selected blocks' (the Stanford block's, which
    ``scripts/bake_stanford.sh`` writes into the same directory) neither
    refuses the run nor, summed in, its resume."""
    _split, rgbd = _inputs(tmp_path, monkeypatch)
    write_sha256sums(rgbd)
    kw = {**_identity_kw(tmp_path), "episode_ids": ["birmingham_block_1::1#0"]}
    rm.build_manifest(**kw)
    (rgbd / "roble_block_0.png").write_bytes(b"r")
    rm.build_manifest(**kw)
    write_sha256sums(rgbd)
    rm.build_manifest(**kw)
    manifest = json.loads((kw["out_root"] / rm.MANIFEST_NAME).read_text())
    assert list(manifest["inputs"]["ortho_rasters"]) == ["birmingham_block_1.png"]


def test_a_resume_over_a_rebaked_tile_set_is_refused(tmp_path, monkeypatch):
    from benchmarks.citynav import paths

    _split, rgbd = _inputs(tmp_path, monkeypatch)
    write_sha256sums(rgbd)
    bake = tmp_path / "bake"
    bake.mkdir()
    (bake / "birmingham_block_1_graph.npz").write_bytes(b"graph-v1")
    monkeypatch.setattr(paths, "tiles_dir", lambda: bake)
    kw = _identity_kw(tmp_path)
    rm.build_manifest(**kw)
    (bake / "birmingham_block_1_graph.npz").write_bytes(b"graph-v2")
    with pytest.raises(rm.ManifestIdentityError, match="bake_sha256"):
        rm.build_manifest(**kw)


def test_a_resume_after_a_prompt_edit_is_refused(tmp_path, monkeypatch):
    kw = _identity_kw(tmp_path)
    rm.build_manifest(**kw)
    monkeypatch.setattr(rm, "prompt_sha256", lambda *a, **k: "0" * 64)
    with pytest.raises(rm.ManifestIdentityError, match="prompt_sha256"):
        rm.build_manifest(**kw)


@pytest.mark.parametrize("change", [
    dict(split="val_seen"), dict(sample_seed=99), dict(sample_offset=5), dict(limit=7),
    dict(episode_ids=["birmingham_block_1::2#0"]),
], ids=["split", "seed", "offset", "limit", "episode_ids"])
def test_a_resume_under_another_selection_is_refused(tmp_path, monkeypatch, change):
    from benchmarks.citynav import paths

    split = tmp_path / "split.json"
    split.write_text("[]")
    monkeypatch.setattr(paths, "split_path", lambda name: split)
    kw = _identity_kw(tmp_path)
    rm.build_manifest(**kw)
    with pytest.raises(rm.ManifestIdentityError):
        rm.build_manifest(**{**kw, **change})


def test_the_rasters_are_named_by_their_checksums(tmp_path, monkeypatch):
    """``scripts/bake_data.sh`` step 1 writes ``SHA256SUMS`` beside the
    rasters; the manifest records those sums and refuses rasters without
    them, or with a raster they do not list."""
    import hashlib

    _split, rgbd = _inputs(tmp_path, monkeypatch)
    kw = _identity_kw(tmp_path)
    with pytest.raises(rm.ManifestIdentityError, match="SHA256SUMS") as refused:
        rm.build_manifest(**kw)
    assert "sha256sum" in str(refused.value) and str(rgbd) in str(refused.value)
    assert not (kw["out_root"] / rm.MANIFEST_NAME).exists()
    write_sha256sums(rgbd)
    (rgbd / "birmingham_block_1.tif").write_bytes(b"1")
    with pytest.raises(rm.ManifestIdentityError, match="birmingham_block_1.tif"):
        rm.build_manifest(**kw)
    (rgbd / "birmingham_block_1.tif").unlink()
    rm.build_manifest(**kw)
    m = json.loads((kw["out_root"] / rm.MANIFEST_NAME).read_text())
    assert m["inputs"]["ortho_rasters"] == {
        "birmingham_block_1.png": hashlib.sha256(b"0" * 10).hexdigest()}


def test_a_resume_under_a_changed_replay_or_scorer_is_refused(tmp_path, monkeypatch):
    """The replay, its flight model and action snap, the rows and the scorer
    decide the score without reaching a model, so the prompt hash cannot see
    them: an arrival tolerance that only a default holds moves the score."""
    import shutil

    from benchmarks.citynav import paths

    copy = tmp_path / "repo"
    for rel in ("benchmarks/citynav/run/replay.py", "benchmarks/citynav/run/flight_model.py",
                "benchmarks/citynav/run/action_snap.py", "benchmarks/citynav/run/finish.py",
                "benchmarks/citynav/scoring.py"):
        (copy / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(paths.REPO_ROOT / rel, copy / rel)
    (copy / "worlds").mkdir()
    monkeypatch.setattr(paths, "REPO_ROOT", copy)
    kw = _identity_kw(tmp_path)
    rm.build_manifest(**kw)
    action_snap = copy / "benchmarks" / "citynav" / "run" / "action_snap.py"
    text = action_snap.read_text()
    assert "ARRIVAL_TOL_M: float = 2.5" in text
    action_snap.write_text(text.replace("ARRIVAL_TOL_M: float = 2.5", "ARRIVAL_TOL_M: float = 5.0"))
    with pytest.raises(rm.ManifestIdentityError, match="scoring_sha256"):
        rm.build_manifest(**kw)


@pytest.fixture
def discovered_run(tmp_path, monkeypatch, served):
    """``manifest()``: one ``worlds-bench`` start against the fake wire, as a
    fresh process makes it (discovery, then the manifest), returning the
    manifest on disk. ``chat`` and ``sam`` are the two endpoints."""
    from tests.wire import ScriptedServe, SegmentServe
    from worlds.llm import endpoint_spec

    chat, sam = ScriptedServe(), SegmentServe()
    for name in ("LLM_MODEL", "LLM_BASE_URL", "SEARCH_ENDPOINT_SPEC_OVERRIDE", "LLM_API_KEY",
                 "PERCEPTION_MIN_VALID_DEPTH_PIXELS"):
        monkeypatch.setenv(name, "")  # restored at teardown, whatever discovery exports
        monkeypatch.delenv(name)
    monkeypatch.setenv("SEARCH_REASONER_URL", chat.url)
    monkeypatch.setenv("SAM_SERVER_URL", f"http://127.0.0.1:{sam.port}")
    kw = _identity_kw(tmp_path)
    served(None)  # the local tokenizer

    def manifest() -> dict:
        monkeypatch.setattr(endpoint_spec, "_SPEC", None)
        endpoint_spec.discover_and_install()
        rm.build_manifest(**kw)
        return json.loads((kw["out_root"] / rm.MANIFEST_NAME).read_text())

    manifest.chat, manifest.sam, manifest.out = chat, sam, kw["out_root"]
    yield manifest
    chat.close()
    sam.close()


def _set_version(monkeypatch, module: str, version: str) -> None:
    import importlib

    monkeypatch.setattr(importlib.import_module(module), "__version__", version)


@pytest.mark.parametrize("change, named", [
    # Every request sent under another id, a served window the Judge's bound
    # and the compaction cap read, another segmenter, a perception threshold.
    (lambda mp, run: mp.setenv("LLM_MODEL", "inkling-small:other-adapter"), "wire_model_id"),
    (lambda mp, run: mp.setattr("tests.wire.MAX_MODEL_LEN", 65_536), "max_model_len"),
    (lambda mp, run: setattr(run.sam, "model_id", "facebook/sam3"), "sam_model_id"),
    (lambda mp, run: mp.setenv("PERCEPTION_MIN_VALID_DEPTH_PIXELS", "100000000"),
     "PERCEPTION_MIN_VALID_DEPTH_PIXELS"),
    # CP-SAT's covers differ between ortools releases, and OpenCV 4's
    # warpAffine differs from 5's on half the pixels of an ortho crop.
    (lambda mp, run: _set_version(mp, "ortools", "0.0.0"), "packages.ortools"),
    (lambda mp, run: _set_version(mp, "cv2", "0.0.0"), "packages.opencv"),
], ids=["wire_model", "window", "sam_model", "perception_env", "ortools", "opencv"])
def test_a_resume_under_a_changed_behaviour_input_is_refused(discovered_run, monkeypatch, change, named):
    first = discovered_run()
    change(monkeypatch, discovered_run)
    with pytest.raises(rm.ManifestIdentityError, match=named):
        discovered_run()
    assert json.loads((discovered_run.out / rm.MANIFEST_NAME).read_text()) == first


def test_every_resume_records_what_it_ran_under(discovered_run, monkeypatch):
    """A resume that keeps the identity can still differ elsewhere (a host's
    URLs, a package outside the identity): each resume entry carries the
    endpoint, env and package sections it ran under."""
    first = discovered_run()
    assert first["endpoints"]["wire_model_id"] == "inkling-small"
    assert first["endpoints"]["sam_model_id"] == "facebook/sam3.1"
    packages = first["packages"]
    assert {"python", "numpy", "opencv", "pillow", "ortools", "scipy", "shapely",
            "transformers", "tokenizers", "httpx"} <= set(packages)
    assert all(packages.values())
    _set_version(monkeypatch, "scipy", "0.0.0")
    (resume,) = discovered_run()["resumes"]
    assert resume["packages"]["scipy"] == "0.0.0"
    assert resume["endpoints"]["wire_model_id"] == "inkling-small"
    assert resume["env"]["SEARCH_REASONER_URL"] == discovered_run.chat.url


def test_the_tokenizer_is_identified_by_its_content_not_its_path(discovered_run, monkeypatch, tmp_path):
    """The tokenizer a host loads sizes every prompt the compaction trims. Its
    path is the host's (``SEARCH_COMPACT_TOKENIZER_NAME``); the
    ``tokenizer.json`` and chat template it loaded are the run's."""
    import os
    import shutil

    first = discovered_run()
    loaded = os.environ["SEARCH_COMPACT_TOKENIZER_NAME"]
    template = json.loads((Path(loaded) / "tokenizer_config.json").read_text())["chat_template"]
    assert first["endpoints"]["tokenizer_sha256"] == hashlib.sha256(
        (Path(loaded) / "tokenizer.json").read_bytes() + json.dumps(template).encode()).hexdigest()
    assert "SEARCH_COMPACT_TOKENIZER_NAME" not in first["search_env_flags"]
    same = tmp_path / "elsewhere" / "tokenizer"
    shutil.copytree(loaded, same)
    monkeypatch.setenv("SEARCH_COMPACT_TOKENIZER_NAME", str(same))
    assert len(discovered_run()["resumes"]) == 1
    other = tmp_path / "other" / "tokenizer"
    shutil.copytree(loaded, other)
    vocab = json.loads((other / "tokenizer.json").read_text())
    vocab["model"]["vocab"]["drone"] = len(vocab["model"]["vocab"])
    (other / "tokenizer.json").write_text(json.dumps(vocab))
    monkeypatch.setenv("SEARCH_COMPACT_TOKENIZER_NAME", str(other))
    with pytest.raises(rm.ManifestIdentityError, match="tokenizer_sha256"):
        discovered_run()


def test_the_manifest_records_each_fact_once(discovered_run):
    """Every field is part of the identity, read by a reader, or the record of
    when, where and under what a run or resume ran; a host's paths are in
    ``env`` alone, and the arm's settings in ``search_env_flags`` alone."""
    m = discovered_run()
    assert set(m) == {
        "schema", "created_ts", "hostname", "git_commit", "git_dirty", "config_sha256",
        "config_resolved", "scoring_sha256", "split", "selection", "endpoints", "perception",
        "inputs", "prompts", "search_env_flags", "method", "env", "packages", "resumes",
    }
    assert set(m["endpoints"]) == {"model_id", "wire_model_id", "max_model_len", "tokenizer",
                                   "tokenizer_sha256", "sam_model_id"}
    assert set(m["perception"]) == {"tiles_dir_resolved", "tile_bake", "bake_sha256"}
    assert set(m["inputs"]) == {"split_sha256", "ortho_rasters"}
    assert set(m["prompts"]) == {"prompt_sha256", "sources_listed_by"}
    assert m["env"]["SEARCH_COMPACT_TOKENIZER_NAME"] and m["env"]["SAM_SERVER_URL"]
    assert not set(m["env"]) & set(m["search_env_flags"])


def test_the_manifest_is_written_through_a_temporary_file_of_its_own(tmp_path):
    """Two shards entering one root together never share a temporary name:
    a stale ``run_manifest.json.tmp`` left in the way is no obstacle."""
    (tmp_path / (rm.MANIFEST_NAME + ".tmp")).mkdir()
    rm.emit_or_verify(tmp_path, {"schema": rm.SCHEMA, "a": 1}, log=lambda _: None)
    assert json.loads((tmp_path / rm.MANIFEST_NAME).read_text()) == {"schema": rm.SCHEMA, "a": 1}


def test_a_manifest_holding_a_non_finite_number_is_refused(tmp_path):
    with pytest.raises(ValueError):
        rm.emit_or_verify(tmp_path, {"schema": rm.SCHEMA, "a": float("nan")}, log=lambda _: None)
    assert not (tmp_path / rm.MANIFEST_NAME).exists()
