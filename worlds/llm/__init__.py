"""OpenAI-compatible transport for the reasoning engine.

Submodules:
  - ``http``       the chat-completions client (reasoner / Examiner / Judge).
  - ``vlm``        OpenAI-vision content helpers for the multimodal Examiner.
  - ``endpoint_spec`` discovery of the served model, its window and the SAM
                   model, once per process.
  - ``sampling``   thinking-mode sampling kwargs (envelope in ``model_card``).
  - ``tokenizer``  the served model's HF tokenizer, for the compaction sizer.
  - ``structured_json`` the JSON object a structured step's content holds.
  - ``vendor``     Apache-2.0 qwen3_coder tool-call parser (vendored from vLLM),
                   used to recover tool-call envelopes emitted inside ``<think>``.

Import from the submodules directly (e.g. ``from worlds.llm.http import
chat_completions_raw``) so importing the package never pulls ``transformers``.
"""
