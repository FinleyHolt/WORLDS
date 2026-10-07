"""An episode that kills its worker every time never takes its siblings out of the run.

A dead worker breaks the pool, and every episode in flight lands infra
``BrokenProcessPool``; the parent cannot tell which of them killed it. Were
those rows charged toward ``--max-infra-attempts``, the killer and the
healthy siblings that kept flying beside it would reach the cap together,
and a resume would leave the siblings out of SR's denominator as persistent
infra. A break that takes several episodes is charged to none of them: each flies
again alone, and a break then is the one episode's own, landed
``WorkerDied`` and charged.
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


def test_a_killer_is_charged_its_siblings_land_and_resumes_leave_it_out(bench, monkeypatch, capsys):
    killer = bench.selected[-1]
    killer_row = next(i for i, r in enumerate(bench.rows)
                      if parse_episode(r, row_index=i).episode_id == killer)
    monkeypatch.setenv("KILLER_ROW", str(killer_row))
    monkeypatch.setattr(cli, "_winit", pool_tasks.no_init)
    monkeypatch.setattr(cli, "_wtask", pool_tasks.killer_attempt)
    assert bench.main("--workers", "3") == 0
    assert "WORLDS CityNav [test_unseen]  n=2 " in capsys.readouterr().out
    rows, _ = _rows.read_ledger(bench.out / "episodes.jsonl")
    assert [r["error"] for r in rows if r["episode_id"] == killer][-1] == "WorkerDied"

    # Each resume flies the killer alone and charges it, until the cap leaves it out.
    for _ in range(cli._DEFAULT_MAX_INFRA_ATTEMPTS - 1):
        bench.main("--workers", "3")
    capsys.readouterr()
    assert bench.main("--workers", "3") == 0
    assert "persistent_infra=1" in capsys.readouterr().out
