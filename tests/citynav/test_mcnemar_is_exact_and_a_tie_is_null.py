"""The paired test reports McNemar's exact binomial p and never reads a tie as evidence.

``b`` counts the pairs only A succeeds on and ``c`` the pairs only B does. The p is
``2 * P(X <= min(b, c))`` for ``X ~ Binomial(b + c, 1/2)``, capped at 1, at
every count. The continuity-corrected chi-square beside it clamps
``|b - c| - 1`` at zero, so a tie scores 0 rather than a positive statistic.
"""

from __future__ import annotations

import math

import pytest

from benchmarks.citynav.analysis.ab_report import _mcnemar, ab_stats


def _pairs(b: int, c: int, both: int = 0, neither: int = 0) -> list[tuple[int, int]]:
    return [(1, 0)] * b + [(0, 1)] * c + [(1, 1)] * both + [(0, 0)] * neither


@pytest.mark.parametrize("k", [1, 5, 40])
def test_a_tie_is_the_null_under_both_statistics(k):
    mc = _mcnemar(_pairs(k, k, both=10))
    assert mc["p_value"] == 1.0
    assert mc["chi2_cc"] == 0.0 and mc["chi2_cc_p"] == 1.0
    assert mc["method"] == "exact_binomial"


def test_one_apart_is_clamped_to_zero_not_squared():
    # |b - c| - 1 = 0 here, and -1 at a tie: both must read as no evidence.
    mc = _mcnemar(_pairs(6, 5))
    assert mc["chi2_cc"] == 0.0


@pytest.mark.parametrize(
    ("b", "c", "p"),
    [
        (0, 1, 1.0),  # 2 * 1/2
        (0, 5, 2 / 32),  # 2 * C(5,0)/2^5
        (1, 6, 2 * (1 + 7) / 128),  # 2 * (C(7,0)+C(7,1))/2^7
    ],
)
def test_small_counts_take_the_exact_binomial_tail(b, c, p):
    mc = _mcnemar(_pairs(b, c, both=3, neither=2))
    assert mc["p_value"] == pytest.approx(p, rel=1e-12)
    assert (mc["b"], mc["c"]) == (b, c)


def test_the_papers_examiner_counts():
    # 149 control-only successes against 90 no-examiner-only: the paper's
    # "McNemar exact p 0.0002".
    mc = _mcnemar(_pairs(149, 90, both=351))
    tail = sum(math.comb(239, i) for i in range(91)) / 2 ** 239
    assert mc["p_value"] == pytest.approx(2 * tail, rel=1e-9)
    assert round(mc["p_value"], 4) == 0.0002
    assert mc["chi2_cc"] == pytest.approx((149 - 90 - 1) ** 2 / 239, abs=1e-3)


def test_no_discordant_pair_is_no_test():
    mc = _mcnemar(_pairs(0, 0, both=4, neither=4))
    assert mc["method"] == "none" and mc["p_value"] == 1.0


def test_ab_stats_names_each_cell_by_the_arm_that_succeeds():
    st = ab_stats(_pairs(149, 90, both=351, neither=410), a="full", b="no_examiner")
    assert (st["n"], st["A"], st["B"]) == (1000, "full", "no_examiner")
    assert st["only_a_succeeds"] == 149 and st["only_b_succeeds"] == 90
    assert st["both_succeed"] == 351 and st["neither_succeeds"] == 410
    assert st["SR_a"] == 0.5 and st["SR_b"] == 0.441
    assert st["delta"] == pytest.approx(-0.059)
    assert st["significant_95"] is True
