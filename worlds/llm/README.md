# worlds/llm: the reasoning endpoint's client

The OpenAI-compatible transport every model call (Reasoner, Examiner, Judge,
compaction) goes through to reach the served model.

Open first:
- `endpoint_spec.py`: discovery, once per process at startup. `GET
  /v1/models` names the served model and its window (`max_model_len`), and
  every SAM replica must answer `GET /health`; anything amiss aborts the run
  naming the URL. `SEARCH_REASONER_URL` is one URL, with or without its `/v1`
  root (the spec stores it with, and every chat call posts under it): the
  serve balances its own replicas behind it.
- `http.py`: the `/chat/completions` client. It retries a transport error, a
  5xx, a 408 or a 429 after 1, 2, 4, 8, 16 and 32 s, which rides out a serve
  restart (a timed-out attempt at most twice), aborts a call on the wire or in
  its backoff when its cancel event fires, books token
  usage to the workdir the call started in (`episode_usage`), and keeps the
  flight log: every call appends its request and response to
  `<workdir>/flight/llm/transcript.jsonl`. `SEARCH_COMPILE_WORKDIR` names the
  workdir; no switch turns the recording off.
- `model_card.py`: Inkling's tokenizer repo and sampling envelope. Every call
  samples under that envelope, whatever alias the endpoint serves.
- `sampling.py`: the thinking-mode fields every call shares, flat at the top
  level of the request: temperature, the card's envelope,
  `chat_template_kwargs.enable_thinking`, and `reasoning_effort`: the call's
  own, else the arm's (`SEARCH_SAMPLING_REASONING_EFFORT`, which the run
  config sets). A call with neither raises.
- `tokenizer.py`: the served model's HF tokenizer: Inkling's repo for its
  alias, else the served id, unless `SEARCH_COMPACT_TOKENIZER_NAME` names one. Compaction sizes prompts with it, so
  discovery aborts when it cannot load.

Also here: `structured_json.py` (reads the JSON object a structured step asked
for out of content that opens with a think block), `vlm.py` (image content
parts for the multimodal Examiner), and `vendor/` (a tool-call parser vendored
from vLLM).

## What the endpoint must accept

Any OpenAI-compatible server whose `/v1/models` lists exactly one model with
its `max_model_len`. An endpoint that serves several models, or states no
window, is pinned with `SEARCH_ENDPOINT_SPEC_OVERRIDE=<model_id>:<max_model_len>`,
which discovery still checks against the served ids. Requests carry `tools`
with `tool_choice: "auto"`, `response_format` JSON schemas with `strict: true`,
`top_k`, `chat_template_kwargs`, and the string `reasoning_effort`, all at the
top level. Replies are read from `message.content`, `message.tool_calls`,
`message.reasoning` (or `reasoning_content`), and `usage`.

Paper anchor: every agent role in the paper is a call through this layer.
