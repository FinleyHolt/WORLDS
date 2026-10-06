"""``worlds-bench`` (``cli.main``): what it selects, stamps, refuses, resumes and exits with.

The split and the answer key are files under a ``CITYNAV_ROOT`` and the
blocks are the tiny bake, so the selection, the block check, the manifest,
the ledger and the done-set are the CLI's own. Stubbed are the three things
that would reach a model: discovery, the compiler, and the per-episode
flight (``run_episode``), which lands the row a scripted outcome names
through the runner's own ``record``.

Exit codes: 1 when no episode flew to a scored end (every attempt infra, or
every landed row crashed), and when a selected block is incomplete (before
discovery); 0 otherwise, a resume with nothing left to fly included. An
episode whose attempts landed infra ``--max-infra-attempts`` times (3) is
left out of every later pass and reported as persistent infra with its
errors, never re-flown forever; raising the cap flies it again.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.run import record
from benchmarks.citynav.run import cli
from benchmarks.citynav.dataset import parse_episode
from worlds.llm.http import _account_usage

SEED, OFFSET, LIMIT = 1234, 2, 3


def _row(i: int, block: str = "13") -> dict:
    return {"area": "birmingham", "block": block, "descriptions": [f"the building {i}"],
            "ann_ids": [100 + i], "target_positions": [[1230.0, 1230.0, 0.0]],
            "trajectory": [[1210.0, 1210.0, 120.0, math.pi / 2, 0.0]]}


@pytest.fixture
def bench(tmp_path, monkeypatch, on_tiny_bake):
    """A CITYNAV_ROOT of six rows on the tiny bake, and ``main(*argv, outcome=)``:
    ``outcome(episode_id)`` names what the stubbed flight lands, ``ok``,
    ``crashed`` or an infra error string; ``spend`` books that many prompt
    tokens to the attempt's workdir first, as the transport would."""
    root = tmp_path / "citynav"
    (root / "data" / "citynav").mkdir(parents=True)
    (root / "data" / "cityrefer").mkdir(parents=True)
    rows = [_row(i) for i in range(6)]
    (root / "data" / "citynav" / "citynav_test_unseen.json").write_text(json.dumps(rows))
    (root / "data" / "cityrefer" / "objects.json").write_text(json.dumps(
        {"birmingham_block_13": [{"id": 1, "position": [0, 0, 0], "dimension": [1, 1, 1]}]}))
    monkeypatch.setenv("CITYNAV_ROOT", str(root))
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    monkeypatch.setattr(cli, "load_env", lambda: None)
    discovered: list[str] = []
    monkeypatch.setattr(cli, "discover_and_install", lambda: discovered.append("probe") or SimpleNamespace(
        model_id="inkling-small", base_url="http://serve.invalid/v1", max_model_len=262144,
        tokenizer_name="t"))
    monkeypatch.setattr(cli, "build_compiler", lambda cfg: None)
    flown: list[str] = []
    workdirs: list[str] = []
    out = tmp_path / "run"

    def main(*argv: str, outcome=lambda eid: "ok", spend: int = 0) -> int:
        def run_episode(row, cfg, objects_by_map, compiler, out_root, *, orig_idx, idx, total, workdir):
            eid = parse_episode(row, row_index=orig_idx).episode_id
            flown.append(eid)
            workdirs.append(str(workdir))
            if spend:  # the attempt's calls, booked under its workdir by the transport
                _account_usage({"usage": {"prompt_tokens": spend, "completion_tokens": 1}}, str(workdir))
            what = outcome(eid)
            if what not in ("ok", "crashed"):
                return None, what
            rec = {"episode_id": eid, "map_name": "birmingham_block_13",
                   "metrics": {"SR": int(what == "ok"), "OSR": 0, "NE": 5.0, "steps_taken": 3,
                               "compile_s": 1.0},
                   "llm_usage": {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}}
            if what == "crashed":
                rec["traceback"] = "Traceback: KeyError"
            workdir.mkdir(parents=True, exist_ok=True)
            return record.write_attempt(rec, workdir=workdir, out_root=out_root, status=what), None

        monkeypatch.setattr(cli, "run_episode", run_episode)
        return cli.main(["--sample-seed", str(SEED), "--sample-offset", str(OFFSET),
                         "--limit", str(LIMIT), "--out-dir", str(out), *argv])

    selected = [parse_episode(r, row_index=i).episode_id
                for i, r in _episodes.select_shard(list(enumerate(rows)), seed=SEED, offset=OFFSET, limit=LIMIT)]
    return SimpleNamespace(main=main, out=out, flown=flown, discovered=discovered, rows=rows,
                           selected=selected, workdirs=workdirs)


def _statuses(out) -> list[str]:
    rows, _ = _rows.read_ledger(out / _episodes.EPISODES_JSONL)
    return [r["status"] for r in rows]


def test_a_run_where_nothing_flies_exits_1_and_a_resume_reflies_its_infra_rows(bench, capsys):
    assert bench.main(outcome=lambda eid: "ConnectError") == 1
    out = capsys.readouterr().out
    assert "every attempt of the 3 pending landed infra (ConnectError=3)" in out
    assert "crashed row" not in out and "tile archive" not in out
    assert bench.flown == bench.selected and len(bench.flown) == LIMIT
    assert _statuses(bench.out) == ["infra"] * LIMIT
    manifest = json.loads((bench.out / "run_manifest.json").read_text())
    sel = manifest["selection"]
    assert (sel["sample_seed"], sel["sample_offset"], sel["limit"], sel["episodes_n"]) == (SEED, OFFSET, LIMIT, LIMIT)
    assert sel["episode_ids"] == bench.selected

    # The outage over, the same command into the same root flies exactly the
    # episodes that only ever landed infra, and exits 0.
    bench.flown.clear()
    assert bench.main() == 0
    assert bench.flown == bench.selected
    assert _statuses(bench.out) == ["infra"] * LIMIT + ["ok"] * LIMIT
    # Nothing left: a third pass flies nothing and still exits 0.
    bench.flown.clear()
    assert bench.main() == 0 and bench.flown == []
    assert json.loads((bench.out / "run_manifest.json").read_text())["resumes"][-1]["ts"]


def test_a_crashed_row_is_scored_and_never_reflown(bench):
    crash = lambda eid: "crashed" if eid == bench.selected[0] else "ok"  # noqa: E731
    assert bench.main(outcome=crash) == 0
    bench.flown.clear()
    assert bench.main() == 0 and bench.flown == []
    assert sorted(_statuses(bench.out)) == ["crashed", "ok", "ok"]


def test_a_run_whose_every_landed_row_crashed_exits_1(bench, capsys):
    assert bench.main(outcome=lambda eid: "crashed") == 1
    assert "ERROR: all 3 episode(s) failed" in capsys.readouterr().out


def test_an_incomplete_block_is_refused_before_discovery(bench, capsys):
    rows = bench.rows[:5] + [_row(5, block="0")]  # birmingham_block_0 is not in the tiny bake
    split = bench.out.parent / "citynav" / "data" / "citynav" / "citynav_test_unseen.json"
    split.write_text(json.dumps(rows))
    assert bench.main("--limit", "0", "--sample-offset", "0") == 1
    out = capsys.readouterr().out
    assert "refusing to fly: selected blocks are incomplete" in out
    assert "birmingham_block_0: meta/scene/features" in out
    assert bench.discovered == [] and bench.flown == []
    assert not (bench.out / "run_manifest.json").exists()


def test_an_episode_infra_at_every_attempt_is_left_out_and_reported(bench, capsys):
    lost = bench.selected[0]
    outage = lambda eid: "SamServerOutage" if eid == lost else "ok"  # noqa: E731
    assert bench.main(outcome=outage) == 0
    assert bench.main(outcome=outage) == 1  # only the lost one pending, infra again
    assert bench.main(outcome=outage) == 1
    bench.flown.clear()
    capsys.readouterr()
    assert bench.main(outcome=outage) == 0
    out = capsys.readouterr().out
    assert bench.flown == [] and "pending=0" in out and "persistent_infra=1" in out
    assert ("1 episode(s) left as persistent infra after 3 or more infra attempts each "
            "(SamServerOutage=3); --max-infra-attempts above 3 flies them again") in out
    assert lost not in cli._done_ids(bench.out)
    bench.flown.clear()
    assert bench.main("--max-infra-attempts", "4") == 0 and bench.flown == [lost]


def test_an_attempt_lost_landing_its_row_is_infra_and_the_run_flies_on(bench):
    """A row write that fails past its retries (a stale NFS handle) loses
    that attempt only: the loop lands it infra and flies the rest."""
    lost = bench.selected[1]

    def outcome(eid):
        if eid == lost:
            raise OSError(116, "Stale file handle")
        return "ok"

    assert bench.main(outcome=outcome) == 0
    rows, _ = _rows.read_ledger(bench.out / _episodes.EPISODES_JSONL)
    by_status = {(r["episode_id"], r["status"]) for r in rows}
    assert (lost, "infra") in by_status
    assert sum(1 for _, s in by_status if s == "ok") == 2
    assert next(r for r in rows if r["episode_id"] == lost)["error"] == "OSError"


def test_an_infra_attempt_leaves_no_token_record_behind_and_lands_what_it_spent(bench):
    """The transport books every call's tokens under its attempt's workdir;
    a scored row takes (and clears) them, and so does an infra one, so a
    worker flying thousands of episodes keeps no record per lost attempt,
    and the row says what the lost attempt spent."""
    from worlds.llm import http

    assert bench.main(outcome=lambda eid: "ConnectError", spend=7) == 1
    assert len(bench.workdirs) == LIMIT
    assert not any(w in http._USAGE for w in bench.workdirs)
    rows, _ = _rows.read_ledger(bench.out / _episodes.EPISODES_JSONL)
    assert all(r["status"] == "infra" and r["llm_usage"]["prompt_tokens"] == 7 for r in rows)
