"""Under ``--workers K`` each episode flies with its own place in the run.

The episode's progress line (``[i/N] <episode> NE=... SR=...``) reads its
index; every worker task passed 0, so a parallel run logged ``[1/N]`` for
every episode.
"""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

from benchmarks.citynav.run import cli


def test_each_pending_episode_flies_with_its_own_index(tmp_path, monkeypatch):
    flown = []

    def attempt(compiler, objects, cfg, out_dir, orig_idx, row, idx, total):
        flown.append((orig_idx, idx, total))
        return {"status": "ok", "metrics": {"SR": 0}}, None

    def run_pool(queue, *, task, on_result, **_):
        for item in queue:
            on_result(item, task(item))

    monkeypatch.setattr(cli, "_attempt", attempt)
    monkeypatch.setattr(cli, "_run_pool", run_pool)
    monkeypatch.setattr(cli, "_W", defaultdict(lambda: None))
    args = SimpleNamespace(workers=2, config="unused.yaml", max_infra_attempts=3)
    cli._fly_pending(args, tmp_path, [(10, {}), (20, {}), (30, {})], spec=None)
    assert flown == [(10, 0, 3), (20, 1, 3), (30, 2, 3)]
