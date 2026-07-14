# worlds/llm/vendor — vendored third-party transport

Vendored third-party code kept in-tree so the environment stays slim (installing
the full upstream package would upgrade torch / transformers and regress the
perception stack).

- `qwen3coder_tool_parser.py` — the non-streaming Qwen3-Coder tool-call parser,
  trimmed from vLLM. Re-parses a model-output string against OpenAI-format
  `tools` dicts to recover tool calls the server did not return structured. See
  the file header for provenance and the exact trimming.
