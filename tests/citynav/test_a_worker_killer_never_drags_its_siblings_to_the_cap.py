"""An episode that kills its worker every time never takes its siblings out of the run.

A dead worker breaks the pool, and every episode in flight lands infra
``BrokenProcessPool``; the parent cannot tell which of them killed it. Were
those rows charged toward ``--max-infra-attempts``, the killer and the
healthy siblings that kept flying beside it would reach the cap together,
and a resume would leave the siblings out of SR's denominator as persistent
infra. A pool break is charged to no episode: past ``cli._MAX_POOL_BREAKS``
breaks the run stops and names the episodes in flight at every break, and a
resume flies every one of them again.
"""

from __future__ import annotations

from benchmarks.citynav.analysis import rows as _rows
from benchmarks.citynav.dataset import parse_episode
from benchmarks.citynav.run import cli, record
from tests.citynav import pool_tasks


def test_a_pool_breaks_rows_never_make_an_episode_persistent_infra(bench, capsys):
    broken = bench.selected[0]
    bench.out.mkdir(parents=True)
    for _ in range(3):
        record.infra_row(broken, workdir=None, out_root=bench.out, error="BrokenProcessPool")
    assert bench.main() == 0
    out = capsys.readouterr().out
    assert "persistent_infra=0" in out and "left as persistent infra" not in out
    assert bench.flown == bench.selected


def test_a_killer_stops_the_run_naming_it_and_a_resume_flies_its_siblings(bench, monkeypatch, capsys):
    killer_row = next(i for i, r in enumerate(bench.rows)
                      if parse_episode(r, row_index=i).episode_id == bench.selected[-1])
    monkeypatch.setenv("KILLER_ROW", str(killer_row))
    monkeypatch.setattr(cli, "_winit", pool_tasks.no_init)
    monkeypatch.setattr(cli, "_wtask", pool_tasks.killer_attempt)
    assert bench.main("--workers", "3") == 1
    out = capsys.readouterr().out
    assert f"the worker pool broke {cli._MAX_POOL_BREAKS + 1} times" in out
    named = out.split("in flight at every break: ", 1)[1].split(";", 1)[0]
    assert bench.selected[-1] in named.split(", ")
    rows, _ = _rows.read_ledger(bench.out / "episodes.jsonl")
    assert {r["error"] for r in rows} == {"BrokenProcessPool"}

    # The killer's memory raised, a resume flies all three: none is left out.
    bench.flown.clear()
    assert bench.main() == 0
    assert "persistent_infra=0" in capsys.readouterr().out
    assert sorted(bench.flown) == sorted(bench.selected)
