"""The keep-first-M race keeps exactly M valid Reasoners, the first to finish.

Workers that finish together reach the orchestrator in one ``wait`` batch;
counting the quorum per batch kept every valid finisher in it, so the
control (launch 5, keep 3) could retain 4 or 5. The batch is forced here by
waiting for every worker before the race looks, and the workers finish in
reverse launch order, so the three kept are the last three launched.
"""

from __future__ import annotations

import concurrent.futures as cf
import time

import worlds.search.reasoning.race as race


def test_a_batch_past_the_quorum_keeps_only_the_first_m(monkeypatch):
    monkeypatch.setattr(
        race, "wait",
        lambda fs, timeout, return_when: cf.wait(fs, timeout=timeout, return_when=cf.ALL_COMPLETED),
    )

    def run_one(i, cancel_event):
        time.sleep(0.05 * (4 - i))
        return {"idx": i, "valid": True}

    results, summary = race.wait_first_m_under_deadline(
        label="t", items=list(range(5)), run_one=run_one,
        on_cancel=lambda i, reason: {"idx": i, "valid": False, "culled": reason},
        on_worker_error=lambda i, e: {"idx": i, "valid": False},
        is_valid=lambda r: r["valid"], deadline_s=30.0, keep_m=3,
    )
    kept = sorted(i for i, r in results.items() if r["valid"])
    assert kept == [2, 3, 4]
    assert sorted(summary["cancelled_indices"]) == [0, 1]
    assert summary["reason"] == "first_m" and len(summary["valid_durations_ms"]) == 3
    assert all(results[i]["culled"] == "first_m" for i in (0, 1))
