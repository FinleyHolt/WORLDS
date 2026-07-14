"""WORLDS: Structured World-State Reasoning for Agentic Robotic Search (CoRL 2026).

Four subpackages: ``sws`` (the Structured World State graph), ``perception``
(SAM 3 runtime detection + crop), ``search`` (K Reasoners, Examiner, Judge, tour
synthesis), and ``bench`` (the CityNav episode loop + ``worlds-bench`` CLI).
Start at ``worlds.bench.run_citynav`` for the per-episode pipeline; see
``docs/ARCHITECTURE.md`` for the full paper-concept → code map.
"""
