# worlds/search/reasoning: the Reasoners, the tour, the Examiner, the Judge

The paper's contribution. `WorldsCompiler.compile` (`compiler.py`) launches
the Reasoners pre-flight, then tour synthesis merges the kept plans into one
sensing tour; the Examiner and the Judge run at tour time.

Open first:
- `compiler.py`: `WorldsCompiler.compile`, the pre-flight orchestrator.
- `reasoner_loop.py` + `reasoner_agent.py`: the Reasoner's Interpret-Ground-Ask
  loop and its per-call LLM message history.
- `packets.py`: the Interpret, Ground and Ask prompt packets (they still
  head their turns "Stage 1" and "Stage 2", the wording the paper's runs
  were served), the stop packet, and their schemas.
- `race.py`: launch L Reasoners, keep the first M valid finishers in finish
  order (`wait_first_m_under_deadline`), cancel the rest on the wire.
- `tour_synth.py`: question forest → sensing tour: drops a plan that reaches
  no grounded question (`is_reasoner_plan_broken`), set-cover selection, TSP
  ordering, per-stop pose resolution.
- `examiner_agent.py`: the multimodal Examiner: one call per observation at
  a stop (an object and its questions), Pass / Fail / Unknown per question
  over the stop's marked views, each on a fresh `ExaminerAgent` (its
  message history and tool loop).
- `judge.py`: the end-of-tour Judge, its forced-commit schemas, and the
  rank-0 consensus fallback; `SearchLoop.judge_tour_end` runs the rest of the
  ladder (`worlds/README.md` §4).

Supporting modules: `receipt_to_plan.py` turns a Reasoner's submitted
tour plan into a `ReasonerPlan`, and `repair.py` sends a [Repair] turn for a
reply that misses the wire protocol. `concept_union.py` unions the Reasoners'
SAM concepts; `cross_pollinate.py` reuses evidence across Reasoners without a
model call; `candidate_aggregator.py` renders the Judge's neighbours block;
`catalogue.py` and `workdir.py` are the plumbing the loop calls into, and
`errors.py` holds `is_infra_fault`, the one test of whether a failure was the
infrastructure's (re-queued) or the method's (scored), which the compiler and
the runner share.

Every module whose text reaches the model is a prompt source the run manifest
hashes (`worlds/search/README.md`).

Paper anchor: the Interpret-Ground-Ask loop, the parallel Reasoners, tour
synthesis, the Examiner, and the Judge.
