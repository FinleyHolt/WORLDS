"""A restart carries every finished episode forward instead of re-flying it.

``--skip-done ROOT...`` on the cli unions those roots' done ids into this
run's skip set, and the manifest records the roots (not as identity).
"""
import json

from benchmarks.citynav import run_manifest as rm
from benchmarks.citynav import episodes as _episodes
from worlds.bench.cli import _done_ids


def _root_with(tmp_path, name, rows):
    root = tmp_path / name
    root.mkdir()
    with (root / _episodes.EPISODES_JSONL).open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return root


def test_done_ids_carry_scored_rows_and_never_infra_ones(tmp_path):
    root = _root_with(tmp_path, "old", [
        {"episode_id": "a::1#0", "status": "ok", "metrics": {"SR": 1}},
        {"episode_id": "b::2#1", "status": "infra", "metrics": {}},
    ])
    assert _done_ids(root) == {"a::1#0"}
    assert _done_ids(tmp_path / "missing") == set()


def test_the_manifest_records_the_carried_roots(tmp_path, monkeypatch):
    monkeypatch.setenv("SEARCH_CITYNAV_TILES", str(tmp_path / "tiles"))
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    monkeypatch.delenv("CITYNAV_BENCH_RUN_ID", raising=False)
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text("max_steps: 200\n")
    out = tmp_path / "run"
    out.mkdir()
    rm.build_manifest(
        out_root=out, config_path=cfg_path, split="test_unseen",
        sample_seed=1234, sample_offset=0, limit=10, workers=1,
        episode_ids=["a::1#0"], skip_done=[str(tmp_path / "old")],
        log=lambda *_: None,
    )
    m = json.loads((out / rm.MANIFEST_NAME).read_text())
    assert m["skip_done"] == [str(tmp_path / "old")]
    assert "skip_done" not in {k[0] for k in rm.IDENTITY_KEYS}
