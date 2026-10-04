# worlds/llm: LLM transport layer

The OpenAI-compatible transport every reasoning call (Reasoner, Examiner,
Judge) goes through to reach the served model.

Open first:
- `http.py`: the `/chat/completions` client (retries, replica fan-out, the
  `_Raw*` response wrappers exposing `message.{content,reasoning,tool_calls}`),
  and the flight log: every call appends its request and response to
  `<workdir>/flight/llm/transcript.jsonl`, the exact-I/O record the reviewer
  dashboard composes a transcript from. `SEARCH_COMPILE_WORKDIR` names the
  workdir; no switch turns the recording off.
- `sampling.py`: the thinking-mode sampling envelope every call shares,
  flat on the wire, drawn from the served model's card in `model_cards.py`
  (keyed off the discovered `EndpointSpec.model_id`).
- `vendor/qwen3coder_tool_parser.py`: Apache-2.0 parser (vendored from vLLM)
  that recovers tool-call envelopes the model emits inside `<think>`, which the
  server-side parser never sees. Keep the attribution intact.

Also here: `vlm.py` (vision content-parts for the multimodal Examiner) and
`tokenizer.py` (optional HF tokenizer feeding transcript compaction only).

Paper anchor: the Find/Inspect tool calls this layer marshals are how each of
the K Reasoners acts on the Structured World State.
