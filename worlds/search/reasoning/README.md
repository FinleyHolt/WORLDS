# worlds/search/reasoning: the Reasoners, the tour, the Examiner, the Judge

The paper's contribution. `WorldsCompiler.compile` (`compiler.py`) launches
the Reasoners pre-flight, then tour synthesis merges the kept plans into one
sensing tour; the Examiner and the Judge run at tour time.

Open first (paper §III-C, Algorithm 1):
- `compiler.py`: `WorldsCompiler.compile`, the pre-flight orchestrator (lines
  1–5), one method per stage: the Interpret race, the concept union, the
  Ground/Ask race keeping the first M, the broken-plan filter, tour synthesis.
- `reasoner_loop.py`: one Reasoner through its stages, and the names the
  compiler and the search loop import. One module per stage:
  `interpret.py` (Interpret, line 2), `ground.py` (Ground's Find/Inspect loop
  to `done_querying`, line 2), `ask.py` (Ask's tour-plan commit and its
  receipt, line 3), `worlds/search/reasoning/stop_round.py` (a Reasoner's round at a
  stop, line 10).
- `question_tree.py`: the validators Ask's plan passes through, the question
  forest as a rule table (`QUESTION_TREE_RULES`) and the observations.
- `reasoner_agent.py` + `chat_agent.py`: the Reasoner's persistent message
  history, and the chat turn (`step_tools`, `step_structured`) it shares
  with the Examiner.
- `packets.py`: the Interpret, Ground and Ask prompt packets (each headed
  with its stage, "Stage 1 of 3: INTERPRET" through "Stage 3 of 3: ASK"),
  the stop packet, and their schemas.
- `race.py`: launch L Reasoners, keep the first M valid finishers in finish
  order (`wait_first_m_under_deadline`), cancel the rest on the wire.
- `tour_synth.py`: question forest → sensing tour: drops a plan that reaches
  no grounded question (`is_reasoner_plan_broken`), set-cover selection over
  nadir views of each leaf's object, then the shortest open path.
- `examiner_agent.py`: the multimodal Examiner: one call per observation at
  a stop (an object and its questions), Pass / Fail / Unknown per question
  over the stop's marked views, each on a fresh `ExaminerAgent` through one
  grading loop (`_grade`).
- `judge.py`: the end-of-tour Judge, its forced-commit schemas, and the
  rank-0 consensus fallback; `SearchLoop.judge_tour_end` runs the rest of the
  ladder (`worlds/README.md` §4).

Supporting modules: `tool_dispatch.py` dispatches one tool turn's Find and
Inspect calls (repeats answered from a cache, the grounded set kept);
`receipt_to_plan.py` turns a Reasoner's submitted tour plan into a
`ReasonerPlan`; `repair_turns.py` builds every [Repair] turn a Reasoner is
sent for a reply that misses the wire protocol, which `repair.py` renders.
`concept_union.py` unions the Reasoners' SAM concepts; `cross_pollinate.py`
is the graph's deterministic checks of each Reasoner's spatial and class
questions, without a model call;
`candidate_aggregator.py` renders the Judge's neighbours block;
`workdir.py` writes a compile turn's records, and
`errors.py` holds `is_infra_fault`, the one test of whether a failure was the
infrastructure's (re-queued) or the method's (scored), which the compiler and
the runner share, and `ReasonerDropped`, a Reasoner a stage gave up on.

Every module whose text reaches the model is a prompt source the run manifest
hashes (`worlds/search/README.md`).

Paper anchor: the Interpret-Ground-Ask loop, the parallel Reasoners, tour
synthesis, the Examiner, and the Judge.
