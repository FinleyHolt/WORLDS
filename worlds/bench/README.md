# `worlds/bench` — CityNav evaluation harness

Our evaluation harness that runs the WORLDS agent over the **CityNav**
aerial-referring-expression benchmark and reports the paper's headline
**SR = 45.28%** (NE / SR / OSR + Anderson SPL).

**Why it exists (and the upstream submodule can't replace it):** the pinned
`third_party/citynav` submodule ships CityNav's *dataset, renderer, and ground
tables* plus its own `gsamllavanav` baseline agent — a different method entirely.
`bench` is the harness that drives *our* agent (SWS graph + K Reasoners +
Examiner/Judge sensing tour) over that same data and scores it the byte-faithful
CityNav way. We reuse upstream's data and ortho renderer; the agent and scoring
are ours.

**Open first:**
- `cli.py` — the `worlds-bench` CLI: split loop, worker fan-out, aggregation.
  (`run.py` is a thin back-compat re-export of this module's `main`.)
- `run_citynav.py` — the per-episode engine `cli.py` drives (compile → tour
  sweep → compliant 6-action flight → commit). This is the pipeline, not the CLI.
- `eval.py` — NE / SR / OSR / SPL scoring and the car-vs-building referent ablation.

**Paper anchor:** one episode = one *sensing tour* over the Structured World
State graph, ending in a Judge commit whose predicted goal is scored against the
CityNav 20 m success radius.
