# worlds.search: the WORLDS reasoning engine

This package turns an operator's instruction plus a Structured World State
(SWS) graph into an ordered sensing tour, then commits a final target. This is
the paper's contribution: the Interpret-Ground-Ask loop, the parallel
Reasoners, the Find/Inspect tools, the Examiner, and the Judge.

Open first:
- `search_loop.py`: `SearchLoop`, the per-episode state machine and the
  entry point for each stage, whose docstring maps every stage of the
  paper's Algorithm 1 to the module that holds it:
  - `compile_turn.py`: the pre-flight compile from the loop's side
    (`update_compile`): the compiler's input and the Reasoners it arms;
    `resume.py` arms them from a recorded compile instead;
  - `perception_fold.py`: a stop's detections into the graph
    (`update_perception`);
  - `examination.py` and `examiner_marks.py`: a stop's grading, the
    Examiner on its marked views and the graph's deterministic checks
    (`advance_at_stop_prep`);
  - `worlds/search/stop_round.py`: each Reasoner's round at a stop and the stop's
    records (`advance_at_stop_reasoner_for_rid` /
    `advance_at_stop_finalize`);
  - `adjudication.py`: the Judge with its fallback tiers
    (`judge_tour_end`);
  - `loop_state.py`: the state they share.
- `reasoning/compiler.py`: `WorldsCompiler.compile`, pre-flight grounding
  that launches the Reasoners.
- `commit_decision.py`: the commit on disk (`flight/commit_decision.json`)
  and the `commit_path` every row carries.
- `protocol.py`: `CompilerInput`, the runtime→compiler contract, plus its
  `RobotPose` and `EvidenceItem` value objects.

Every file whose text reaches the model (the stage prompts, the Examiner's
and the Judge's, the tool schemas, the compaction prompt) is hashed into the
run manifest's `prompts.prompt_sha256`
(`benchmarks/citynav/run_manifest.py::prompt_sources`: every file git tracks
under `worlds/`, and the harness modules that decide the model's inputs), so an
edit to one makes a run that does not match the paper's prompts and a resume
that is refused.

Vocabulary term to hold onto: every SWS graph node carries a `provenance`
field, `prebaked` (an OSM prior row) or `detected` (a SAM detection), and
`worlds/sws/graph/provenance.py` derives three states from it at read time:
prior (a map feature not yet looked at), prior-confirmed (one a percept has
landed on, `observation_count > 0`), and runtime (a detected node).
