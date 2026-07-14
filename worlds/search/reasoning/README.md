# worlds/search/reasoning — the pre-flight reasoning engine

The pre-flight reasoning engine — the paper's contribution.
`WorldsCompiler.compile` (`compiler.py`) fans out the K Reasoners, then tour
synthesis merges the accepted plans into a sensing tour; the Examiner and Judge
run at tour time.

Open first:
- `compiler.py` — `WorldsCompiler.compile`, the pre-flight orchestrator.
- `reasoner_loop.py` + `reasoner_agent.py` — the Reasoner's Interpret-Ground-Ask
  loop and its per-call LLM message history.
- `stage_prompts.py` — the frozen Stage 1 / 2 / 2b prompt surface (do not edit).
- `tour_synth.py` — question forest → sensing tour: set-cover selection, TSP
  ordering, per-stop pose resolution.
- `examiner_agent.py` — the multimodal Examiner: per-leaf (object, predicate)
  Pass / Fail / Unknown checks at tour time.
- `judge.py` — the end-of-tour Judge that commits the target.

Supporting modules: `grader_agent.py` is the shared LLM tool-loop transport (the
per-Reasoner plan-quality grade; the Examiner reuses the `GraderAgent` class as
its transport). `validators.py` / `receipt_to_plan.py` / `compiler.py` police and
compile the question forest; `concept_union.py` unions the Reasoners' SAM
concepts; `cross_pollinate.py` reuses evidence across Reasoners; `catalogue.py`,
`race.py`, `workdir.py`, `errors.py`, `repair.py`, `candidate_aggregator.py` are
the plumbing the loop calls into.

Frozen (prompt bytes never change): `stage_prompts.py`, `examiner_agent.py`,
`reasoner_agent.py`, `grader_agent.py`, `judge.py`, `repair.py`.

Paper anchor: the Interpret-Ground-Ask loop, K Reasoners, the Examiner, and the
Judge.
