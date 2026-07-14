"""CityNav benchmark harness: episode loop, discrete flight, scoring, CLI.

Open first: ``run_citynav.py`` (the per-episode pipeline — compile, sweep,
compliant replay), ``eval.py`` (NE / SR / OSR + Anderson SPL under ``spl_pos``),
``flight_model.py`` (the 6-action ``DiscreteFlightSimulator``). ``run.py`` is the
``worlds-bench`` CLI entry point. This is the harness that produces the 45.28% SR.
"""
