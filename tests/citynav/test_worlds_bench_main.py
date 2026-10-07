"""``worlds-bench`` (``cli.main``): what it selects, stamps, refuses, resumes and exits with.

The split is a file under a ``CITYNAV_ROOT`` (no CityRefer ``objects.json``
beside it: the target is the split row's ``target_positions``) and the
blocks are the tiny bake, so the selection, the block check, the manifest,
the ledger and the done-set are the CLI's own. Stubbed are the three things
that would reach a model: discovery, the compiler, and the per-episode
flight (``run_episode``), which lands the row a scripted outcome names
through the runner's own ``record``.

Exit codes: 1 when no episode flew to a scored end (every attempt infra, or
every landed row crashed), when a selected block is incomplete (before
discovery), and when discovery refuses the serve or a resume's identity
differs, each with its message; 0 otherwise, a resume with nothing left to
fly included. An
episode whose attempts landed infra ``--max-infra-attempts`` times (3) is
left out of every later pass and reported as persistent infra with its
errors, never re-flown forever; raising the cap flies it again.
"""

from __future__ import annotations

import json

import pytest

from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.run import cli
from tests.citynav.conftest import SPAWNED_POOL


def _statuses(out) -> list[str]:
    rows, _ = _rows.read_ledger(out / _episodes.EPISODES_JSONL)
    return [r["status"] for r in rows]


def test_a_run_where_nothing_flies_exits_1_and_a_resume_reflies_its_infra_rows(bench, capsys):
    assert bench.main(outcome=lambda eid: "ConnectError") == 1
    out = capsys.readouterr().out
    assert "every attempt of the 3 pending landed infra (ConnectError=3)" in out
    assert "crashed row" not in out and "tile archive" not in out
    assert bench.flown == bench.selected and len(bench.flown) == bench.limit
    assert _statuses(bench.out) == ["infra"] * bench.limit
    manifest = json.loads((bench.out / "run_manifest.json").read_text())
    sel = manifest["selection"]
    assert (sel["sample_seed"], sel["sample_offset"], sel["limit"], sel["episodes_n"]) == (bench.seed, bench.offset, bench.limit, bench.limit)
    assert sel["episode_ids"] == bench.selected

    # The outage over, the same command into the same root flies exactly the
    # episodes that only ever landed infra, and exits 0.
    bench.flown.clear()
    assert bench.main() == 0
    assert bench.flown == bench.selected
    assert _statuses(bench.out) == ["infra"] * bench.limit + ["ok"] * bench.limit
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
    rows = bench.rows[:5] + [bench.row(5, block="0")]  # birmingham_block_0 is not in the tiny bake
    split = bench.out.parent / "citynav" / "data" / "citynav" / "citynav_test_unseen.json"
    split.write_text(json.dumps(rows))
    assert bench.main("--limit", "0", "--sample-offset", "0") == 1
    out = capsys.readouterr().out
    assert "refusing to fly: selected blocks are incomplete" in out
    assert "birmingham_block_0: meta/features" in out
    assert bench.discovered == [] and bench.flown == []
    assert not (bench.out / "run_manifest.json").exists()


def test_an_episode_infra_at_every_attempt_is_left_out_and_reported(bench, capsys):
    lost = bench.selected[0]
    outage = lambda eid: "SamServerOutage" if eid == lost else "ok"  # noqa: E731
    assert bench.main(outcome=outage) == 0
    assert bench.main(outcome=outage) == 1  # only the lost one pending, infra again
    capsys.readouterr()
    assert bench.main(outcome=outage) == 1
    # The attempt that brings it to the cap names the flag a resume needs.
    assert "same --out-dir with --max-infra-attempts above 3" in capsys.readouterr().out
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
    assert len(bench.workdirs) == bench.limit
    assert not any(w in http._USAGE for w in bench.workdirs)
    rows, _ = _rows.read_ledger(bench.out / _episodes.EPISODES_JSONL)
    assert all(r["status"] == "infra" and r["llm_usage"]["prompt_tokens"] == 7 for r in rows)


def test_a_selected_row_that_does_not_parse_stops_the_run_before_any_episode_flies(bench, capsys):
    """The pinned split is checksum-verified, so a row that does not parse is
    a different file: the run refuses it in one line at selection, before
    discovery."""
    rows = [dict(r) for r in bench.rows]
    for r in rows:
        r["trajectory"] = [[1210.0, 1210.0, 120.0, 0.0]]  # no start pose upstream reads
    split = bench.out.parent / "citynav" / "data" / "citynav" / "citynav_test_unseen.json"
    split.write_text(json.dumps(rows))
    assert bench.main() == 1
    (line,) = capsys.readouterr().out.strip().splitlines()
    assert line.startswith("refusing to fly: ") and "trajectory" in line, line
    assert bench.discovered == [] and bench.flown == []
    assert not (bench.out / _episodes.EPISODES_JSONL).exists()


#: The native thread pools a worker would start one thread per core for.
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "OPENCV_FOR_THREADS_NUM", "RAYON_NUM_THREADS")


def test_a_parallel_runs_workers_start_with_their_native_thread_pools_capped(bench, monkeypatch):
    """Uncapped, every worker starts BLAS, OpenCV and tokenizer pools of one
    thread per core: ~1,000 threads per worker on a 256-thread host, and a
    thread that fails to start crashes its episode."""
    from collections import deque

    from tests.citynav import pool_tasks

    for name in (*THREAD_ENV, "MALLOC_ARENA_MAX"):
        monkeypatch.delenv(name, raising=False)
    counts: list[int] = []

    def fly_pending(args, out_dir, indexed, spec):
        SPAWNED_POOL(deque([0]), workers=1, task=pool_tasks.native_threads,
                      on_result=lambda item, result: counts.append(result[0]),
                      on_lost=lambda item, exc: False)
        return [{"status": "ok", "metrics": {"SR": 1}}], []

    monkeypatch.setattr(cli, "_fly_pending", fly_pending)
    assert bench.main("--workers", "2") == 0
    assert counts and counts[0] <= 4, counts
    # The run's environment section records what its workers ran under.
    env = json.loads((bench.out / "run_manifest.json").read_text())["env"]
    assert {name: env.get(name) for name in cli.WORKER_THREAD_ENV} == cli.WORKER_THREAD_ENV


def test_a_serve_discovery_refuses_ends_the_run_with_its_message_and_exit_1(bench, monkeypatch, capsys):
    from worlds.llm.endpoint_spec import EndpointDiscoveryError

    def refuse():
        raise EndpointDiscoveryError("endpoint unreachable: GET http://serve.invalid/v1/models failed")

    monkeypatch.setattr(cli, "discover_and_install", refuse)
    assert bench.main() == 1
    out = capsys.readouterr().out
    assert "refusing to fly: endpoint unreachable: GET http://serve.invalid/v1/models" in out
    assert bench.flown == []


def test_a_compaction_budget_past_the_served_input_budget_is_refused(bench, monkeypatch, capsys):
    """A transcript held to a budget the serve cannot take would never compact
    before the serve refuses it; the run and ``--check`` name the flag."""
    monkeypatch.setattr("worlds.perception.sam.detect_client.sam_endpoints", lambda: [])
    monkeypatch.setenv("SEARCH_COMPACT_REASONER_BUDGET", "99999999")
    bench.main("--check")
    (row,) = [ln.strip() for ln in capsys.readouterr().out.splitlines() if " llm " in ln]
    assert row.startswith("FAIL") and "SEARCH_COMPACT_REASONER_BUDGET=99999999" in row, row
    assert bench.main() == 1
    out = capsys.readouterr().out
    assert "refusing to fly" in out and "SEARCH_COMPACT_REASONER_BUDGET=99999999" in out
    assert bench.flown == []


def test_check_fails_the_sam_row_on_a_blank_sam_url(bench, monkeypatch, capsys):
    monkeypatch.setattr("worlds.perception.sam.detect_client.DEFAULT_SAM_SERVER_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("SAM_SERVER_URL", "")
    bench.main("--check")
    (row,) = [ln.strip() for ln in capsys.readouterr().out.splitlines() if " sam " in ln]
    assert row.startswith("FAIL") and "SAM_SERVER_URL is empty" in row, row


@pytest.mark.parametrize("config, flag, refused", [
    ("configs/citynav.yaml", "SEARCH_COMPACT_EXAMINER_BUDGET", True),
    ("configs/abl/no_examiner.yaml", "SEARCH_COMPACT_EXAMINER_BUDGET", False),
    ("configs/abl/no_examiner.yaml", "SEARCH_COMPACT_REASONER_BUDGET", True),
    ("configs/baseline_visa.yaml", "SEARCH_COMPACT_REASONER_BUDGET", False),
    ("configs/baseline_geonav.yaml", "SEARCH_COMPACT_EXAMINER_BUDGET", False),
])
def test_only_a_role_that_runs_has_its_compaction_budget_checked(bench, monkeypatch, capsys, config, flag, refused):
    """A baseline never compacts and the no-Examiner arm runs no Examiner, so
    a budget past the serve's input budget refuses only the roles the arm
    runs: the Reasoner's under WORLDS, the Examiner's when it is enabled."""
    monkeypatch.setenv(flag, "99999999")
    assert (bench.main("--config", config) == 1) is refused
    out = capsys.readouterr().out
    assert (f"{flag}=99999999" in out) is refused, out


def test_a_resume_under_another_identity_ends_with_its_message_and_exit_1(bench, capsys):
    assert bench.main() == 0
    bench.flown.clear()
    capsys.readouterr()
    assert bench.main("--limit", "4") == 1
    out = capsys.readouterr().out
    assert "refusing to fly: run_manifest identity drift" in out
    assert "selection.limit: manifest=3 now=4" in out
    assert bench.flown == []


@pytest.mark.parametrize("left", ["ledger", "attempt_dirs"])
def test_a_root_holding_episodes_but_no_manifest_is_refused_by_the_run_and_check(
        bench, monkeypatch, capsys, left):
    """A lost manifest, or a ledger copied in by hand: the rows already there
    were flown under an identity nothing records, so a resume would stamp
    its own identity over them."""
    monkeypatch.setattr("worlds.perception.sam.detect_client.sam_endpoints", lambda: [])
    assert bench.main() == 0
    (bench.out / "run_manifest.json").unlink()
    if left == "attempt_dirs":
        (bench.out / "episodes.jsonl").unlink()
    bench.flown.clear()
    capsys.readouterr()
    unknown = (f"{bench.out} holds episodes but no run_manifest.json; its identity is unknown, "
               "give the run a new --out-dir")
    bench.main("--check")
    (row,) = [ln.strip() for ln in capsys.readouterr().out.splitlines() if " resume " in ln]
    assert row.startswith("FAIL") and row.endswith(unknown), row
    assert bench.main() == 1
    assert capsys.readouterr().out.strip().splitlines()[-1] == f"refusing to fly: {unknown}"
    assert bench.flown == [] and not (bench.out / "run_manifest.json").exists()


def test_a_corrupt_manifest_is_refused_by_the_run_in_one_line(bench, capsys):
    assert bench.main() == 0
    manifest = bench.out / "run_manifest.json"
    manifest.write_text(manifest.read_text()[:100])
    bench.flown.clear()
    capsys.readouterr()
    assert bench.main() == 1
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith(f"refusing to fly: {manifest}: JSONDecodeError: "), last
    assert bench.flown == []


def test_a_selected_row_without_a_start_heading_is_refused_before_any_episode_flies(
        bench, monkeypatch, capsys):
    """A launch point with no heading (``[x, y, z]``, as a local mission
    set's rows carry) cannot start an episode: ``--check`` fails the
    selection and the run refuses it, rather than landing every attempt infra."""
    from benchmarks.citynav.paths import split_path

    monkeypatch.setattr("worlds.perception.sam.detect_client.sam_endpoints", lambda: [])
    rows = [{**row, "trajectory": [row["trajectory"][0][:3]]} for row in bench.rows]
    split_path("test_unseen").write_text(json.dumps(rows))
    bench.main("--check")
    (row,) = [ln.strip() for ln in capsys.readouterr().out.splitlines() if " selection " in ln]
    assert row.startswith("FAIL") and "carries no start heading" in row, row
    assert bench.main() == 1
    (line,) = capsys.readouterr().out.strip().splitlines()
    assert line.startswith("refusing to fly: ") and "carries no start heading" in line, line
    assert bench.flown == [] and not (bench.out / "run_manifest.json").exists()


@pytest.mark.parametrize("offset", ["10", "4"])
def test_a_selection_short_of_its_limit_is_refused_naming_the_split_size(bench, capsys, offset):
    """Past the split's end the selection holds fewer episodes than
    ``--limit`` (none at all at offset 10 of six rows); a run that flew them
    would exit 0 looking like the slice asked for."""
    assert bench.main("--sample-offset", offset) == 1
    out = capsys.readouterr().out
    assert "refusing to fly" in out and "6 episodes" in out
    assert bench.flown == [] and not (bench.out / "run_manifest.json").exists()


@pytest.mark.parametrize("offset, ok", [("10", False), ("4", False), ("0", True)])
def test_check_applies_the_runs_selection_test(bench, monkeypatch, capsys, offset, ok):
    monkeypatch.setattr("worlds.perception.sam.detect_client.sam_endpoints", lambda: [])
    bench.main("--check", "--sample-offset", offset)
    (row,) = [ln.strip() for ln in capsys.readouterr().out.splitlines() if " selection " in ln]
    assert row.startswith("OK" if ok else "FAIL"), row
    assert ok or "6 episodes" in row


@pytest.mark.parametrize("flag", ["--workers", "--max-infra-attempts"])
@pytest.mark.parametrize("value", ["0", "-2", "x"])
def test_a_worker_or_attempt_count_below_one_is_a_usage_error(flag, value):
    with pytest.raises(SystemExit):
        cli._parser().parse_args([flag, value])
    assert getattr(cli._parser().parse_args([flag, "1"]), flag[2:].replace("-", "_")) == 1


@pytest.mark.parametrize("split", ["val_seen", "stanford_paper"])
def test_an_unknown_split_is_a_usage_error(bench, capsys, split):
    """Only the CityNav splits fly here; the Stanford missions fly under
    benchmarks.flight."""
    with pytest.raises(SystemExit) as exited:
        cli.main(["--check", "--split", split])
    assert exited.value.code == 2 and "test_unseen" in capsys.readouterr().err


def test_check_compares_a_resume_to_the_runs_manifest(bench, monkeypatch, capsys):
    """``--check`` with an ``--out-dir`` that holds a run reports what the
    resume would be refused for, each drifted key named."""
    monkeypatch.setattr("worlds.perception.sam.detect_client.sam_endpoints", lambda: [])
    assert bench.main() == 0
    capsys.readouterr()

    def resume_lines(*argv: str) -> list[str]:
        bench.main("--check", *argv)
        lines = capsys.readouterr().out.splitlines()
        start = next(i for i, ln in enumerate(lines) if " resume " in ln)
        return [lines[start].strip()] + [
            ln.strip() for ln in lines[start + 1:] if ln.startswith(" " * 16)][:5]

    assert resume_lines()[0].startswith("OK")
    monkeypatch.setenv("SEARCH_EXAMINER_MAX_CONCURRENT", "1")
    lines = resume_lines("--limit", "4")
    assert lines[0].startswith("FAIL")
    shown = "\n".join(lines)
    assert "selection.limit: manifest=3 now=4" in shown
    assert "search_env_flags.SEARCH_EXAMINER_MAX_CONCURRENT: manifest='3' now='1'" in shown


def test_check_fails_a_run_root_another_run_holds(bench, monkeypatch, capsys):
    monkeypatch.setattr("worlds.perception.sam.detect_client.sam_endpoints", lambda: [])
    bench.out.mkdir(parents=True)
    held = cli._hold_run_root(bench.out)
    try:
        bench.main("--check")
        (row,) = [ln.strip() for ln in capsys.readouterr().out.splitlines() if " resume " in ln]
        assert row.startswith("FAIL") and "another worlds-bench run holds" in row, row
    finally:
        held.close()
    bench.main("--check")
    assert not [ln for ln in capsys.readouterr().out.splitlines() if " resume " in ln]


def test_an_out_dir_that_is_a_file_fails_check_and_is_refused_in_one_line(bench, monkeypatch, capsys):
    monkeypatch.setattr("worlds.perception.sam.detect_client.sam_endpoints", lambda: [])
    bench.out.write_text("")
    bench.main("--check")
    (row,) = [ln.strip() for ln in capsys.readouterr().out.splitlines() if " out-dir " in ln]
    assert row.startswith("FAIL") and "not a directory" in row, row
    assert bench.main() == 1
    assert capsys.readouterr().out.strip() == (
        f"refusing to fly: --out-dir {bench.out} exists and is not a directory")
    assert bench.flown == []


def test_check_probes_the_lock_opened_for_writing_as_the_run_does(bench, monkeypatch, capsys):
    """NFS emulates ``flock`` as a whole-file write lock, which a file opened
    read-only cannot take: ``--check`` opens the lock as the run does, so a
    root the run can lock passes it."""
    import fcntl
    import os

    real = fcntl.flock

    def nfs_flock(fd, op):
        if fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY:
            raise OSError(9, "Bad file descriptor")
        return real(fd, op)

    monkeypatch.setattr("worlds.perception.sam.detect_client.sam_endpoints", lambda: [])
    monkeypatch.setattr(cli.fcntl, "flock", nfs_flock)
    bench.out.mkdir(parents=True)
    cli._hold_run_root(bench.out).close()
    bench.main("--check")
    assert not [ln for ln in capsys.readouterr().out.splitlines() if " resume " in ln]


@pytest.mark.parametrize("under", ["read_only_dir", "file", "read_only_root", "read_only_lock"])
def test_an_out_dir_the_run_cannot_write_fails_check_and_is_refused_in_one_line(
        bench, monkeypatch, capsys, tmp_path, under):
    """Below a read-only directory or a file, itself read-only, or holding a
    lock file this user cannot write: ``--check`` fails the row naming the
    path in one line, and the run refuses in one line before it flies."""
    monkeypatch.setattr("worlds.perception.sam.detect_client.sam_endpoints", lambda: [])
    parent = tmp_path / under
    if under == "file":
        parent.write_text("")
    else:
        parent.mkdir()
    out = parent / "sub" / "run" if under in ("read_only_dir", "file") else parent
    target = parent
    if under == "read_only_lock":
        cli._hold_run_root(parent).close()
        target = parent / cli.RUN_LOCK_NAME
        target.chmod(0o444)
    elif under != "file":
        parent.chmod(0o555)
    row_name = " resume " if under == "read_only_lock" else " out-dir "
    try:
        bench.main("--check", "--out-dir", str(out))
        (row,) = [ln.strip() for ln in capsys.readouterr().out.splitlines() if row_name in ln]
        assert row.startswith("FAIL") and str(parent) in row, row
        assert bench.main("--out-dir", str(out)) == 1
        (line,) = capsys.readouterr().out.strip().splitlines()
        assert line.startswith(f"refusing to fly: --out-dir {out}: "), line
    finally:
        target.chmod(0o755)
    assert bench.flown == []


def test_a_run_whose_every_attempt_lost_its_worker_is_told_to_give_workers_memory(bench, capsys):
    assert bench.main(outcome=lambda eid: "WorkerDied") == 1
    out = capsys.readouterr().out
    assert "more memory" in out and "endpoints" not in out


@pytest.mark.parametrize("flag, config", [
    (("SEARCH_EXAMINER", "maybe"), None),
    (("SEARCH_REASONER_TIMEOUT_S", "0"), None),
    (None, "configs/nope.yaml"),
])
def test_a_config_the_loader_refuses_ends_the_run_in_one_line(bench, monkeypatch, capsys, flag, config):
    if flag:
        monkeypatch.setenv(*flag)
    assert bench.main(*(["--config", config] if config else [])) == 1
    out = capsys.readouterr().out
    assert out.startswith("refusing to fly: ") and "Traceback" not in out, out
    assert (flag[0] if flag else "nope.yaml") in out
    assert bench.flown == [] and not (bench.out / "run_manifest.json").exists()


@pytest.mark.parametrize("text", ["ensemble: [unclosed\n", "- a\n- b\n", None])
def test_a_config_that_is_no_yaml_mapping_ends_the_run_in_one_line(bench, capsys, tmp_path, text):
    """Malformed YAML, a top-level list, and a directory named as the config."""
    config = tmp_path / ("bad.yaml" if text is not None else "a_dir")
    if text is None:
        config.mkdir()
    else:
        config.write_text(text)
    assert bench.main("--config", str(config)) == 1
    out = capsys.readouterr().out
    assert out.startswith(f"refusing to fly: {config}") and "Traceback" not in out, out
    assert len(out.strip().splitlines()) == 1, out
    assert bench.flown == [] and not (bench.out / "run_manifest.json").exists()


def test_the_persistent_infra_line_counts_only_the_attempts_the_cap_counts():
    persistent = {"e": cli.Counter({"WorkerDied": 3, "BrokenProcessPool": 3})}
    assert "(WorkerDied=3)" in cli._persistent_infra_line(persistent, 3)


def test_the_flight_twins_config_is_refused_by_the_run_and_check(bench, capsys):
    """``configs/stanford.yaml`` is the flight harness's config (its own
    sensor); worlds-bench flies CityNav, under the control's sensor."""
    assert bench.main("--config", "configs/stanford.yaml") == 1
    out = capsys.readouterr().out
    assert out.startswith("refusing to fly: ") and "archer_imx290_nadir" in out, out
    assert len(out.strip().splitlines()) == 1, out
    assert bench.flown == [] and not (bench.out / "run_manifest.json").exists()
    bench.main("--check", "--config", "configs/stanford.yaml")
    (row,) = [ln.strip() for ln in capsys.readouterr().out.splitlines() if " config " in ln]
    assert row.startswith("FAIL") and "archer_imx290_nadir" in row, row
