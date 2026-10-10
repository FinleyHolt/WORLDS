# worlds/search/llm: LLM-facing primitives

The library the reasoning engine calls into. It holds the read-only Find /
Inspect tools the Reasoners and the Examiner query the graph with, and the
transcript compactor that keeps prompts under their token budgets.

Open first:
- `tools/`: the Find / Inspect tool surface (`search_features` /
  `get_feature_context`) over the tile's prior and the one graph, runtime
  detections included. Its `__init__` maps the paper's two tools onto the
  modules and lists them in reading order: the tool context, Find's text
  index and fuzzy fallback, Find's anchored filter, Find,
  Inspect, the served schemas and the dispatcher. The tool names and result
  keys are what the prompts teach, so every module is one of the manifest's
  prompt sources.
- `compactor.py`: compaction for a call whose prompt exceeds its call site's
  budget: one summary call over the middle of the transcript, with thinking
  off (the served model's card's thinking-off fields, and `enable_thinking:
  false`), assembled as
  `[head, summary, tail]`. When the summary comes back empty, a deterministic
  ladder compacts that transcript instead: fold repeated tool results, truncate
  older ones to their first rows, drop the oldest pairs whole. A call under
  budget passes through unchanged, which keeps the Reasoners' shared prompt
  prefix byte-identical. The Reasoner compacts at `compact.reasoner_budget`,
  the Examiner at `compact.examiner_budget`.

Consumed by `worlds/search/reasoning/`.
