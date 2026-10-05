# worlds/llm/vendor: vendored third-party transport

Third-party code kept in-tree so the environment does not carry the package
it comes from.

- `qwen3coder_tool_parser.py`: the non-streaming Qwen3-Coder tool-call parser,
  trimmed from vLLM (Apache-2.0). Re-parses a model-output string against
  OpenAI-format `tools` dicts to recover tool calls the server did not return
  structured; the Reasoner and `ExaminerAgent` loops call it. See the file
  header for provenance and the exact trimming, and keep the attribution
  intact.
