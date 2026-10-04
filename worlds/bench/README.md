# `worlds/bench`: CityNav evaluation harness

The evaluation harness that runs the WORLDS agent over the **CityNav**
aerial-referring-expression benchmark (NE / SR / OSR + Anderson SPL). It drives
our agent over the upstream data and ortho renderer and scores it the
byte-faithful CityNav way; the pinned `third_party/citynav` submodule supplies
the dataset, renderer, and ground tables (plus its own `gsamllavanav` baseline,
which this harness does not use).

**Open first:**
- `cli.py`: the `worlds-bench` CLI: split loop, worker fan-out, aggregation.
- `run_citynav.py`: the per-episode engine `cli.py` drives (compile → tour
  sweep → compliant 6-action flight → commit). This is the pipeline that the CLI drives.
- `eval.py`: NE / SR / OSR / SPL scoring and the car-vs-building referent ablation.
- `perception_adapter.py`: CityRefer objects to `GTObject` seeds for the `gt_perfect` diagnostic tier; `build_gt_color_table.py` bakes the offline GT colour table it reads.

**Paper anchor:** one episode = one *sensing tour* over the Structured World
State graph, ending in a Judge commit whose predicted goal is scored against the
CityNav 20 m success radius.
