"""The bench's run summary, over rows the runner scored.

The metric math lives in :mod:`worlds.bench.eval` -- upstream CityNav's
``eval_goal_predictor``, reproduced key for key -- and every scored row goes
through it. ``SR`` is the verdict: there is no second success key and no
per-row flag to reconcile. The ledger stamps the criterion as
``success_criterion`` and the point it was measured from as
``scoring_basis``, so a stored row says which mask produced it.
"""

from __future__ import annotations

from worlds.bench.eval import aggregate  # noqa: F401  (re-export: one definition)
