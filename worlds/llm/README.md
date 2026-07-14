# worlds/llm — LLM transport layer

The OpenAI-compatible transport every reasoning call (Reasoner, Examiner,
Judge) goes through to reach the Qwen3.6 endpoint.

Open first:
- `http.py` — the `/chat/completions` client (retries, replica fan-out, the
  `_Raw*` response wrappers exposing `message.{content,reasoning,tool_calls}`).
- `sampling.py` — the Qwen3.6 thinking-mode sampling kwargs (min_p, top_k,
  presence_penalty) shared by every call.
- `vendor/qwen3coder_tool_parser.py` — Apache-2.0 parser (vendored from vLLM)
  that recovers tool-call envelopes the model emits inside `<think>`, which the
  server-side parser never sees. Keep the attribution intact.

Also here: `vlm.py` (vision content-parts for the multimodal Examiner) and
`tokenizer.py` (optional HF tokenizer feeding transcript compaction only).

Paper anchor: the Find/Inspect tool calls this layer marshals are how each of
the K Reasoners acts on the Structured World State.
