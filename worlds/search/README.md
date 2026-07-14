# worlds.search — the WORLDS reasoning engine

This package turns operator natural language plus a Structured World State
(SWS) graph into an ordered sensing tour over candidate observation points,
then adjudicates a final target. It is the paper's contribution: the
Interpret-Ground-Ask loop, the K Reasoners, the Find/Inspect tools, the
Pass/Fail/Unknown Examiner, and the tour-end Judge. Neither project config
nor the upstream CityNav submodule provides any of this — CityNav supplies
the benchmark scenes and metrics; everything that reads them and produces
belief-driven waypoints lives here.

Open first:
- `search_loop.py` — `SearchLoop`, the per-episode belief state machine
  (graph upsert, target lock, per-turn compile, Judge extension).
- `reasoning/compiler.py` — `WorldsCompiler.compile`, pre-flight grounding
  that fans out the K Reasoners.
- `reasoning/stage_prompts.py` — the frozen prompt surface (do not edit).
- `protocol.py` — `CompilerInput`, the runtime→compiler contract, plus its
  `RobotPose` and `EvidenceItem` value objects.

Paper anchor: CityNav SR 45.28%. Vocabulary term to hold onto: the SWS graph
carries `provenance` (prior / prior-confirmed / runtime) on every node.
