# worlds/search/llm: LLM-facing primitives

The library the reasoning engine calls into. It holds the read-only Find /
Inspect tools the Reasoner queries the tile with, and the transcript compactor
that keeps prompts under their token budgets.

Open first:
- `tools.py`: the Find / Inspect tool surface (`search_features` /
  `get_feature_context`) over the tile's scene and spatial index. **Frozen**:
  the LLM-facing tool names and tool-result JSON keys never change.
- `compactor.py`: context compaction under per-stage input-token budgets;
  calls under budget pass through identity in every mode, which is what keeps
  the K Reasoners' shared prompt prefix byte-identical. `SEARCH_COMPACT_MODE`
  picks the ladder: `summarize` (the release's, one LLM-summary call over the
  middle) or `deterministic` (fold repeated results, truncate older ones to
  their first rows, drop the oldest pairs whole; no LLM call).
  `configs/abl/compact_deterministic.yaml` is the arm. **Frozen**.

Consumed by `worlds/search/reasoning/`.
