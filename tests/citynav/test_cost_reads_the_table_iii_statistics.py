"""The cost block reports Table III's statistics: means, medians and sums over every scored episode.

Input and generated tokens are per-episode MEANS over every scored episode;
requests (and tokens) also print as MEDIANS over those same episodes, the true
median at an even count; worker hours are the SUM of every scored episode's
wall clock. The runner lands ``llm_usage`` on every row it scores, aborts and
crashes included, and an episode that sent no request carries the zero record:
it spends zero and counts. A scored row with no record was not written by this
runner, and the read refuses rather than average over fewer episodes than it
scores.
"""

from __future__ import annotations

import pytest

from benchmarks.citynav.analysis import rows, run_report
from tests.citynav.synthetic_run import episode, finish_run


def _usage(prompt: int, completion: int, requests: int) -> dict:
    return {"prompt_tokens": prompt, "completion_tokens": completion, "requests": requests}


def test_means_medians_and_sums_are_over_every_scored_episode(tmp_path, capsys):
    episode(tmp_path, "e0", sr=1, usage=_usage(100_000, 10_000, 1), wall_s=3600.0)
    episode(tmp_path, "e1", sr=0, usage=_usage(200_000, 20_000, 2), wall_s=1800.0)
    episode(tmp_path, "e2", sr=1, usage=_usage(900_000, 90_000, 10), wall_s=1800.0)
    episode(tmp_path, "e3", sr=0, usage=_usage(400_000, 40_000, 11), wall_s=3600.0)
    # A pre-takeoff abort that sent no request: the runner's zero record.
    episode(tmp_path, "e4", sr=0, commit_path="none", commit_fid=None, steps=0, wall_s=3600.0)
    finish_run(tmp_path)

    c = run_report.cost(rows.load_scored(tmp_path).episodes)
    assert c.scored == 5
    # Mean over all five, the abort's zero included.
    assert c.prompt_mean == pytest.approx(320_000)
    assert c.completion_mean == pytest.approx(32_000)
    # True medians over five: the middle value.
    assert c.prompt_median == pytest.approx(200_000)
    assert c.requests_median == pytest.approx(2.0)
    assert c.worker_h == pytest.approx(4.0)
    assert (c.prompt_total, c.requests_total) == (1_600_000, 24)

    run_report.main([str(tmp_path)])
    out = capsys.readouterr().out
    assert ("cost per episode (over all 5 scored): mean input=320.0k generated=32.0k  "
            "median input=200,000 generated=20,000 requests=2") in out
    assert "cost totals: worker h=4" in out


def test_an_even_count_takes_the_true_median(tmp_path):
    for i, (prompt, req) in enumerate(((100, 1), (200, 2), (400, 11), (900, 10))):
        episode(tmp_path, f"e{i}", sr=0, usage=_usage(prompt, prompt // 10, req))
    finish_run(tmp_path)
    c = run_report.cost(rows.load_scored(tmp_path).episodes)
    assert (c.prompt_median, c.requests_median) == (300.0, 6.0)


@pytest.mark.parametrize(("row", "metrics", "named"), [
    ({"llm_usage": None}, None, "llm_usage"),
    (None, {"wall_s": None}, "wall_s"),
])
def test_a_scored_row_without_a_cost_record_refuses(tmp_path, row, metrics, named):
    episode(tmp_path, "e0", sr=1, usage=_usage(100, 10, 1))
    episode(tmp_path, "e1", sr=0, row=row, metrics=metrics)
    finish_run(tmp_path)
    with pytest.raises(SystemExit, match=f"1 of 2 scored episodes carry no .*{named}"):
        run_report.cost(rows.load_scored(tmp_path).episodes)


def test_a_restriction_reads_cost_over_the_restricted_episodes(tmp_path):
    episode(tmp_path, "e0", sr=1, usage=_usage(100, 10, 1), wall_s=3600.0)
    episode(tmp_path, "e1", sr=1, usage=_usage(900, 90, 9), wall_s=7200.0)
    finish_run(tmp_path)
    c = run_report.cost(rows.load_scored(tmp_path, {"e1"}).episodes)
    assert (c.scored, c.prompt_mean, c.requests_median, c.worker_h) == (1, 900, 9, 2.0)


def test_the_prefix_cache_hit_rate_is_cached_input_over_input(tmp_path, capsys):
    """``llm_usage.cached_tokens`` is the input the serve's prefix cache
    answered; the rate is its sum over the input's, over the episodes that
    carry the count, and ``n/a`` when none does."""
    episode(tmp_path, "e0", sr=1, usage={**_usage(100_000, 1, 1), "cached_tokens": 80_000})
    episode(tmp_path, "e1", sr=0, usage={**_usage(300_000, 1, 1), "cached_tokens": 250_000})
    episode(tmp_path, "e2", sr=0, usage=_usage(500_000, 1, 1))  # no count: left out
    finish_run(tmp_path)
    assert run_report.cost(rows.load_scored(tmp_path).episodes).cache_hit_rate == pytest.approx(0.825)
    run_report.main([str(tmp_path)])
    assert "prefix cache hit rate=82.5% (cached input over input, 2 episodes)" in capsys.readouterr().out


def test_a_run_whose_rows_carry_no_cache_count_reads_n_a(tmp_path, capsys):
    episode(tmp_path, "e0", sr=1, usage=_usage(100_000, 1, 1))
    finish_run(tmp_path)
    run_report.main([str(tmp_path)])
    assert "prefix cache hit rate=n/a" in capsys.readouterr().out
