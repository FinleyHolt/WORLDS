# Serving

WORLDS calls two HTTP services. Neither runs inside the benchmark process, so
the benchmark host needs no GPU.

| Service | What | Default |
| --- | --- | --- |
| Perception | SAM 3.1 image segmentation (`serving/sam_server.py`) | `SAM_SERVER_URL=http://127.0.0.1:8772` |
| Reasoning | Any OpenAI-compatible endpoint with vision, tool calling, and JSON-schema output | `SEARCH_REASONER_URL=http://127.0.0.1:8001/v1` |

## SAM 3.1

The `facebook/sam3.1` weights are gated: request access on the Hugging Face Hub
and run `hf auth login` (or export `HF_TOKEN`) before the first start.

```bash
micromamba create -y -f serving/environment.yml        # torch 2.10 (cu128) + sam3, pinned
micromamba run -n sam3_1 python -m serving.serve sam --port 8772 --cuda 0
```

The server is a thin FastAPI wrapper over
`worlds/perception/sam/engine.py`, so the daemon and the in-process engine
cannot drift. Run one replica per GPU and list them all in `SAM_SERVER_URL`
(comma-separated); the client fans tiles out across replicas.

| Route | Purpose |
| --- | --- |
| `POST /segment` | One image, the episode's concept list; returns boxes and bit-packed masks |
| `GET /health` | Served identity and VRAM; 503 when free VRAM drops below `SAM_HEALTH_MIN_FREE_GB` |
| `GET /metrics` | Time queued on the GPU lock versus time computing, per route |

A 200 from `/health` proves the port is bound and the model loaded; it does
not prove CUDA still computes. Smoke a new replica with one real `/segment`.

## The reasoning model

The paper's Reasoners, Examiner, and Judge all run
[Inkling-Small-NVFP4](https://huggingface.co/thinkingmachines/Inkling-Small-NVFP4)
(276B total, 12B active parameters), served with SGLang
(`lmsysorg/sglang:v0.5.18-cu130`) at reasoning effort 0.99, one replica per
B300 GPU:

```bash
export SGLANG_ENABLE_UNIFIED_RADIX_TREE=1
export SGLANG_INKLING_DEFAULT_REASONING_EFFORT=0.99
python -m sglang.launch_server \
  --model-path thinkingmachines/Inkling-Small-NVFP4 \
  --served-model-name inkling-small \
  --reasoning-parser inkling --tool-call-parser inkling \
  --tp-size 1 --context-length 262144 --mem-fraction-static 0.85 \
  --quantization modelopt_fp4 --attention-backend fa4 --page-size 128 \
  --fp4-gemm-backend flashinfer_trtllm --moe-runner-backend flashinfer_trtllm_routed \
  --mamba-radix-cache-strategy extra_buffer --swa-full-tokens-ratio 0.1 \
  --mamba-full-memory-ratio 0.1 --enable-multimodal --enable-cache-report \
  --trust-remote-code --host 0.0.0.0 --port 8001
```

Three notes, each learned the hard way:

- **The serve sets the default effort.** SGLang applies
  `SGLANG_INKLING_DEFAULT_REASONING_EFFORT` (0.0 to 0.99, not 1.0) to every
  request that carries no effort of its own. An arm overrides it per request
  with `SEARCH_SAMPLING_REASONING_EFFORT`, which is how the paper's effort
  sweep ran against the 0.99 serve; transcript-compaction summaries request
  `none`.
- **Name both FP4 backends.** Left at `auto`, `--fp4-gemm-backend` and
  `--moe-runner-backend` choose kernels that prepare the weights for a
  different path. The server starts, benchmarks fast, and emits fluent
  nonsense. Ask it a question with a known answer before measuring anything.
- **`--enable-cache-report`** is what populates
  `usage.prompt_tokens_details.cached_tokens`; without it every run reads 0%
  prefix reuse.

The served model is discovered from `/v1/models` at startup
(`worlds/llm/endpoint_spec.py`), which must report `max_model_len` (SGLang and
vLLM do); for an endpoint that does not, set
`SEARCH_ENDPOINT_SPEC_OVERRIDE='<model_id>:<max_model_len>'`. Discovery also
loads the model's tokenizer, named by its card in `worlds/llm/model_cards.py`
or by `SEARCH_COMPACT_TOKENIZER_NAME`. Another model works if it supports
vision, tool calling, and structured output; its numbers will differ from the
paper's.
