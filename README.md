# llm-endpoint-benchmark

A 3-phase throughput / latency / cost benchmark for self-hosted, OpenAI-compatible LLM endpoints.

It answers one question with measured numbers instead of pricing-page math: **is paying for a dedicated GPU by the hour cheaper than paying a per-token API — for *your* workload?**

Built and tested against a [Modal Auto Endpoint](https://modal.com/docs/guide/endpoints) (SGLang, Gemma 4 E2B-it, 1×A100), but it works against any endpoint that serves the OpenAI Chat Completions API.

## What it measures

One benchmark run spends exactly one hour of endpoint time, split into three phases:

| Phase | Concurrency | Duration | What it tells you |
|---|---|---|---|
| `latency` | 1 | 5 min | What a single user feels (p50/p95/p99 latency) |
| `moderate` | 16 | 15 min | Realistic pipeline load |
| `saturation` | 48 | 40 min | Max throughput — the number that decides the economics |

Plus, measured across the run:

- **Cold-start time** — the first poll wakes the endpoint; time-to-first-200 is recorded
- **Structured-output reliability** — every request uses a strict JSON schema; violations are counted
- **Classification accuracy** — every generated text carries a known sentiment label
- **Token accounting** — prompt/completion tokens per request, from the API's own `usage` field
- **Derived economics** — your effective $/1M tokens and $/1k requests, compared against a configurable table of per-token API prices, including the **break-even utilization**: the fraction of every hour your GPU must stay saturated for the dedicated-GPU option to match the API

## Why there are two scripts

This is the part most benchmarks get wrong.

Modern inference engines (SGLang, vLLM) use **radix prefix caching**: if a prompt shares a token prefix with a recent one, the shared prefill is served from cache instead of recomputed. A benchmark that cycles a fixed corpus therefore measures cached throughput — a number a real pipeline with unique documents will never see.

So the repo ships both bounds:

- **`benchmark.py`** — fixed corpus of 48 texts, cycled for the hour. After the first pass, nearly all prompt tokens are cache hits. This is the **upper bound**, and it is a *real* number for repeated-prompt workloads: shared system prompts, template-heavy extraction, RAG over a stable document set.
- **`benchmark_unique.py`** — every request carries a unique text (unique preamble + shuffled body), so the prefix cache diverges at the first document token and every prefill is computed. This is the **lower bound** for unique-document pipelines. It also records the measured `cached_tokens` per request (requires the engine's cache reporting, e.g. SGLang `--enable-cache-report`) so the cache hit rate is proven, not assumed.

Every real workload lives between the two numbers. Run both.

## Quick start

```bash
git clone <this-repo>
cd llm-endpoint-benchmark
pip install -r requirements.txt   # openai, requests, python-dotenv
```

Create a `.env` file (for Modal endpoints, a [proxy token pair](https://modal.com/docs/guide/endpoints)):

```
MODAL_PROXY_TOKEN_ID=wk-...
MODAL_PROXY_TOKEN_SECRET=ws-...
```

Set your endpoint in `.env` (see `.env.example`):

```
ENDPOINT_BASE_URL=https://<your-endpoint>/v1
```

Then edit the configuration block at the top of the script:

```python
MODEL_NAME = "<served model name>"
GPU_USD_PER_HOUR = 2.50   # your hourly rate; replace with the real invoice after the run
API_REFERENCE = { ... }    # the per-token API prices you want to compare against
```

Then:

```bash
python benchmark.py          # run 1: fixed corpus (upper bound)
python benchmark_unique.py   # run 2: unique texts (lower bound)
```

Each run prints a JSON summary and writes full per-request data to `benchmark_results*.json`.

## Before you run — read this

- **Cap your endpoint at 1 container** (`max_containers=1` or equivalent). Otherwise the autoscaler adds replicas under load and both your throughput and your bill stop corresponding to one GPU.
- **Let the endpoint scale to zero before starting** if you want the cold-start measurement. The script's first poll is the wake-up call.
- **This costs real money.** One run ≈ one GPU-hour plus the boot time plus your scaledown window. On an A100 that was ~$3 per run in our tests (GPU + CPU + memory). Set a workspace budget cap first.
- **Non-OpenAI auth**: the scripts pass Modal's `Modal-Key`/`Modal-Secret` headers. For other providers, adjust `AUTH_HEADERS`.
- After the run, replace `GPU_USD_PER_HOUR` with the real blended cost from your invoice (CPU and memory added ~15% on top of the GPU in our runs) — the economics block is only as honest as that number.

## Reading the results

The economics section of the summary looks like this:

```json
"modal_effective_usd_per_1m_tokens": 0.0358,
"api_comparisons": {
  "Fireworks Gemma 4 E4B": {
    "api_cost_for_same_hourly_volume_usd": 13.95,
    "breakeven_utilization": 0.179
  }
}
```

`breakeven_utilization` is the key number: the fraction of every hour your GPU must run at saturation for the dedicated GPU to match that API's price. **0.18** means 18% utilization breaks even. **> 1.0** means the API is cheaper even at 100% utilization. Remember that cold starts and idle scaledown windows all count as paid, unsaturated time — your real utilization is lower than you think.

## What this benchmark is not

- **Not a model quality eval.** The sentiment corpus is synthetic and easy; 100% accuracy demonstrates that the structured-output pipeline holds up under load, not that the model is a perfect classifier.
- **Not a universal cost verdict.** The result depends on your model size, GPU, prompt/output mix, and traffic shape. That's the point: run it on *your* configuration.
- **Not affiliated with Modal** or any inference provider.

## Adapting it to your workload

The corpus generator is intentionally simple to replace. To benchmark your real pipeline, swap `build_corpus()` / `make_unique_item()` for a loader over your own documents and change `RESPONSE_FORMAT` and `SYSTEM_PROMPT` to your task. Keep the phase structure and token accounting — they're the measurement.

## Data

The `data/` folder contains the full per-request results from the runs behind our July 2026 field report (Gemma 4 E2B on 1xA100, GPT-OSS-120B on 1xB200, plus the 4-way latency comparison via OpenRouter), scrubbed of workspace identifiers with `scrub_results.py`.

## License

MIT
