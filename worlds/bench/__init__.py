"""CityNav benchmark harness: episode loop, discrete flight, scoring, CLI.

Two runner modules, distinct roles: ``cli.py`` is the ``worlds-bench`` CLI (the
split loop + aggregation you invoke; ``run.py`` is a thin back-compat alias for
it), and ``run_citynav.py`` is the per-episode engine it drives (compile the
referring expression, sweep the tour, replay a
compliant flight). Open those two first, then ``eval.py`` (NE / SR / OSR +
Anderson SPL under ``spl_pos``, plus the car-vs-building referent-subset
ablation) and ``flight_model.py`` (the 6-action ``DiscreteFlightSimulator``).
This is the harness that produces the 45.28% SR.
"""
