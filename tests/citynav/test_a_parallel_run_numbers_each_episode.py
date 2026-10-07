"""Under ``--workers K`` each episode flies with its own place in the run.

The episode's progress line (``[i/N] <episode> NE=... SR=...``) reads its
index, its place among the pending episodes.
"""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

from benchmarks.citynav.run import cli


def test_each_pending_episode_flies_with_its_own_index(tmp_path, monkeypatch):
    flown = []

    def attempt(compiler, cfg, out_dir, orig_idx, row, idx, total):
        flown.append((orig_idx, idx, total))
        return {"status": "ok", "metrics": {"SR": 0}}, None

    def run_pool(queue, *, task, on_result, **_):
        for item in queue:
            on_result(item, task(item))

    monkeypatch.setattr(cli, "_attempt", attempt)
    monkeypatch.setattr(cli, "_run_pool", run_pool)
    monkeypatch.setattr(cli, "_W", defaultdict(lambda: None))
    args = SimpleNamespace(workers=2, config="unused.yaml")
    cli._fly_pending(args, tmp_path, [(10, {}), (20, {}), (30, {})], spec=None)
    assert flown == [(10, 0, 3), (20, 1, 3), (30, 2, 3)]


def test_the_run_keeps_each_landed_rows_status_and_sr_only(tmp_path, monkeypatch):
    """A row is tens of kilobytes (its flown track, its spend); the run's
    progress and summary read its status and SR, and a campaign lands tens
    of thousands."""
    def attempt(compiler, cfg, out_dir, orig_idx, row, idx, total):
        return {"status": "crashed" if orig_idx == 20 else "ok", "metrics": {"SR": int(orig_idx == 10)},
                "visited_xy": [[0.0, 0.0]] * 1000, "traceback": "..."}, None

    def run_pool(queue, *, task, on_result, **_):
        for item in queue:
            on_result(item, task(item))

    monkeypatch.setattr(cli, "_attempt", attempt)
    monkeypatch.setattr(cli, "_run_pool", run_pool)
    monkeypatch.setattr(cli, "_W", defaultdict(lambda: None))
    args = SimpleNamespace(workers=1, config="unused.yaml")
    landed, infra = cli._fly_pending(args, tmp_path, [(10, {}), (20, {})], spec=None)
    assert landed == [{"status": "ok", "SR": 1}, {"status": "crashed", "SR": 0}] and infra == []
