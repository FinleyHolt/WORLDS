"""OpenAI-compatible transport for the reasoning engine.

Submodules:
  - ``http``       the chat-completions client (reasoner / Examiner / Judge).
  - ``vlm``        OpenAI-vision content helpers for the multimodal Examiner.
  - ``sampling``   thinking-mode sampling kwargs from the model card.
  - ``tokenizer``  optional HF tokenizer for the autocompact prompt sizer.
  - ``vendor``     Apache-2.0 qwen3_coder tool-call parser (vendored from vLLM),
                   used to recover tool-call envelopes emitted inside ``<think>``.

Import from the submodules directly (e.g. ``from worlds.llm.http import
_chat_completions_raw``) so importing the package never pulls ``transformers``.
"""
