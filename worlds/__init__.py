"""WORLDS: Structured World-State Reasoning for Agentic Robotic Search (arXiv:2609.23841).

The method, in four subpackages, each with its own README: ``sws`` (the
Structured World State graph), ``perception`` (SAM 3.1 runtime detection +
crop), ``search`` (the Reasoners, Examiner, Judge, tour synthesis), and ``llm``
(the chat-completions client). Nothing here imports the harnesses: the CityNav
runner and the ``worlds-bench`` CLI live in ``benchmarks.citynav.run``, which
drives this package once per episode. ``worlds/README.md`` is the full
architecture reference and paper-concept → code map.
"""
