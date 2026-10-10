# worlds/llm: the reasoning endpoint's client

The OpenAI-compatible transport every model call (Reasoner, Examiner, Judge,
compaction) goes through to reach the served model.

Open first:
- `endpoint_spec.py`: discovery, once per process at startup. `GET
  /v1/models` names the served model and its window (`max_model_len`), every
  SAM replica the segmenter posts to (`SAM_SERVER_URL`, else its default)
  must answer `GET /health` naming one model, the tokenizer must
  load and render its chat template, the served id must have a card in
  `model_card.py` that takes the arm's effort, and one strict `json_schema`
  request must come back with its reasoning and the schema's object, with
  none with thinking off, and be accepted at the arm's own effort; anything amiss aborts the run naming the URL. Each GET is tried three times, and the probe rides the
  transport's retries.
  `SEARCH_REASONER_URL` is one URL, with or without its `/v1` root (the spec
  stores it with, and every chat call posts under it): the serve balances its
  own replicas behind it.
- `http.py`: the `/chat/completions` client. It retries a transport error, a
  5xx, a 408 or a 429 after 1, 2, 4, 8, 16 and 32 s, which rides out a serve
  restart (a timed-out attempt at most twice), aborts a call on the wire or in
  its backoff when its cancel event fires, books token
  usage (the prompt tokens the serve read from its prefix cache among them,
  `cached_tokens`) to the workdir the call started in (`episode_usage`), and keeps the
  flight log: every call appends its request and response to
  `<workdir>/flight/llm/transcript.jsonl`. `SEARCH_COMPILE_WORKDIR` names the
  workdir; no switch turns the recording off.
- `model_card.py`: one card per served id, which every call samples under.
  The release has three:

  | Served id | Tokenizer | Envelope | Efforts, thinking on | Thinking off |
  | --- | --- | --- | --- | --- |
  | `inkling-small` | `thinkingmachines/Inkling-Small-NVFP4` | top-p 0.95, top-k 64 | any the serve parses (a number in [0, 0.99] or a named rung) | `reasoning_effort: "none"` |
  | `qwen38-flash-next-nvfp4` | `RadixArk/Qwen3.8-Flash-Next-NVFP4` | top-p 0.95, top-k 20 (`generation_config.json`) | `low`, `medium`, `xhigh` | `chat_template_kwargs.enable_thinking: false`, no effort |
  | `gemma4-26b-a4b-nvfp4` | `nvidia/Gemma-4-26B-A4B-NVFP4` | top-p 0.95, top-k 64 (`generation_config.json`), presence penalty 0.5 | `high` | `chat_template_kwargs.enable_thinking: false`, no effort |

  Gemma 4's template reads `enable_thinking` and no effort, so its card
  takes the one effort `high`; its presence penalty, the best success rate
  of a sweep over 0.25-1.5 on CityNav `train_seen`, about halves the
  repetition loops it falls into there. A served id with
  no card is refused at discovery, and an effort the card does not take is
  refused at discovery and on every call.
- `sampling.py`: the thinking-mode fields every call shares, flat at the top
  level of the request: temperature, the served card's envelope,
  `chat_template_kwargs.enable_thinking`, and `reasoning_effort`: the call's
  own, else the arm's (`SEARCH_SAMPLING_REASONING_EFFORT`, which the run
  config sets); at `none`, the card's thinking-off fields. A call with
  neither raises.
- `tokenizer.py`: the served model's HF tokenizer: its card's repo, else
  the served id, unless `SEARCH_COMPACT_TOKENIZER_NAME` names
  one. Compaction sizes prompts with it, so discovery aborts when it cannot
  load or render its chat template, and a worker whose load fails refuses
  to start.

Also here: `structured_json.py` (reads the JSON object a structured step asked
for out of content that opens with a think block or, at effort `none`, with
the model's draft object ahead of the grammar-held one), `vlm.py` (image content
parts for the multimodal Examiner), and `vendor/` (a tool-call parser vendored
from vLLM).

## What the endpoint must accept

Any OpenAI-compatible server with these fields; the paper's runs used SGLang
(the repository README lists its settings).

- **Requests.** Every request carries `top_k`, `chat_template_kwargs`
  (`enable_thinking`) and `reasoning_effort`, as a string, at the top level
  (`sampling.py`); a Qwen3.8-Flash-Next or Gemma 4 request with thinking
  off carries no `reasoning_effort`, and a Gemma 4 request carries
  `presence_penalty`. Reasoner and Examiner tool turns send `tools` with
  `tool_choice: "auto"`; structured steps send a `response_format` JSON
  schema with `strict: true`.
- **Replies.** Read from `message.content`, `message.tool_calls`,
  `message.reasoning` (or `reasoning_content`) and `usage`. A reply to a
  strict `json_schema` request must carry its reasoning: discovery sends one
  at the card's top effort (0.99 for Inkling, `xhigh` for
  Qwen3.8-Flash-Next, `high` for Gemma 4), whatever the arm's (the probe tests the serve), and refuses a serve
  whose reply carries no reasoning (`reasoning_content`, or a think block
  leading the content) (its grammar applies from the
  first token, so the structured calls would not reason) or whose content,
  past a leading think block, does not open with the schema's object. `usage.reasoning_tokens` cannot show this; SGLang counts
  every token up to the first end-of-message. Discovery then sends the same
  request with the card's thinking-off fields and refuses a serve whose
  answer still reasons: it does not pass the request's switch to the model,
  and the effort sweep and compaction set it per request. Last, at the arm's own effort when
  it is neither, it refuses a serve that answers 4xx, which would refuse every
  call of the arm.
- **Discovery.** `GET /v1/models` must list exactly one model with its
  context window (`max_model_len`). An endpoint that lists several, or
  reports no window, is pinned with
  `SEARCH_ENDPOINT_SPEC_OVERRIDE=<model_id>:<max_model_len>` (for example
  `inkling-small:262144`): the id must be one the endpoint serves, and a
  window it does report must equal the pin. `LLM_MODEL`
  overrides the id requests are sent under.
- **Tokenizer.** Discovery loads the served model's tokenizer from Hugging
  Face to size prompts: its card's repo. When that is not loadable (an
  offline host), set
  `SEARCH_COMPACT_TOKENIZER_NAME` to the repo or local directory that
  carries it and its chat template. The run manifest names the tokenizer by
  the sha256 of the `tokenizer.json` and chat template it loaded, so where a
  host keeps it does not matter.

Paper anchor: every agent role in the paper is a call through this layer.
