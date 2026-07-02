"""OpenAI-compatible transport for the reasoning engine.

Submodules:
  - ``http``       the chat-completions client (reasoner / Examiner / Judge).
  - ``vlm``        OpenAI-vision content helpers for the multimodal Examiner.
  - ``sampling``   Qwen3.6 thinking-mode sampling kwargs.
  - ``tokenizer``  optional HF tokenizer for the autocompact prompt sizer.

Import from the submodules directly (e.g. ``from worlds.llm.http import
_chat_completions_raw``) so importing the package never pulls ``transformers``.
"""
