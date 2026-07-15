"""
1-hour, 3-phase benchmark for a Modal Auto Endpoint (SGLang, Gemma 4 E2B-it).

Goal: answer "is paying ~$2.50/hr for a dedicated A100 on Modal better than
paying a per-token API?" with measured numbers, in a single paid GPU-hour.

Phases (all within RUN_DURATION_S):
  1. LATENCY     concurrency=1,  5 min  -> per-request UX (what one user feels)
  2. MODERATE    concurrency=16, 15 min -> realistic pipeline load
  3. SATURATION  concurrency=48, 40 min -> max throughput = the economics number

Also measured: cold-start time, structured-output validity, classification
accuracy (every text has a known sentiment label), token totals per phase.

Final report compares your effective $/1M tokens against per-token API prices
(editable table below) and computes the utilization you'd need for the
dedicated GPU to break even.

Setup:
  pip install openai requests python-dotenv
  .env:
      MODAL_PROXY_TOKEN_ID=wk-...
      MODAL_PROXY_TOKEN_SECRET=ws-...

Pre-flight: max_containers=1 on the endpoint (you did), container fully
scaled down before launch (so cold start is measured).
"""

import json
import os
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv

load_dotenv()
from openai import OpenAI

# ----------------------------- Configuration -----------------------------

BASE_URL = os.environ["ENDPOINT_BASE_URL"]  # set in .env, e.g. https://<ws>--<ep>.modal.direct/v1
MODEL_NAME = "google/gemma-4-E2B-it"

RUN_DURATION_S = 3600
PHASES = [
    {"name": "latency",    "concurrency": 1,  "duration_s": 300},
    {"name": "moderate",   "concurrency": 16, "duration_s": 900},
    {"name": "saturation", "concurrency": 48, "duration_s": 2400},
]
assert sum(p["duration_s"] for p in PHASES) == RUN_DURATION_S

POLL_INTERVAL_S = 10
POLL_TIMEOUT_S = 900
MAX_COMPLETION_TOKENS = 64
REQUEST_TIMEOUT_S = 180
RESULTS_FILE = "benchmark_results.json"
RANDOM_SEED = 42

# GPU price used for derived economics. Replace with the real invoice
# amount after the run (Modal dashboard -> Usage & Billing).
GPU_USD_PER_HOUR = 2.50

# Per-token API reference prices, USD per 1M tokens (input, output).
# Sourced mid-2026; edit to whatever providers you actually consider.
API_REFERENCE = {
    "Fireworks Gemma 4 E4B":        (0.20, 0.20),
    "OpenRouter Gemma 4 26B A4B":   (0.06, 0.30),
    "Generic small-model API":      (0.15, 0.60),
}

# ------------------------- Auth / client setup ---------------------------

AUTH_HEADERS = {
    "Modal-Key": os.environ["MODAL_PROXY_TOKEN_ID"],
    "Modal-Secret": os.environ["MODAL_PROXY_TOKEN_SECRET"],
}

client = OpenAI(
    base_url=BASE_URL,
    api_key="unused",
    default_headers=AUTH_HEADERS,
    timeout=REQUEST_TIMEOUT_S,
    max_retries=0,
)

# --------------------- Test-corpus generation (48 texts) ------------------

SENTIMENTS = ["positive", "negative", "neutral"]

OPENERS = {
    "positive": [
        "I have to say the experience with the new deployment platform exceeded every expectation we had going in.",
        "The support team resolved our issue in under an hour and followed up twice to make sure everything worked.",
        "After migrating our inference workloads, latency dropped noticeably and the team is genuinely delighted.",
        "The onboarding was the smoothest we've had with any infrastructure vendor this year.",
    ],
    "negative": [
        "The rollout was a mess from day one, with cryptic errors and documentation that contradicted itself.",
        "We waited three days for a response from support and the answer we finally got solved nothing.",
        "Costs ballooned far past the estimate and nobody could explain where the multipliers came from.",
        "The dashboard kept timing out during the incident, exactly when we needed observability the most.",
    ],
    "neutral": [
        "The platform bills compute per second and offers three subscription tiers with different concurrency limits.",
        "The migration involved moving forty services over six weeks according to the published schedule.",
        "The endpoint exposes an OpenAI-compatible API served under the /v1 path with token authentication.",
        "The quarterly report lists infrastructure spend across regions without commentary on the figures.",
    ],
}

FILLER = {
    "positive": [
        "Every interaction reinforced the impression that the product team actually listens to feedback.",
        "Cold starts that used to interrupt our demos are now short enough that nobody notices them.",
        "The metrics dashboard surfaced exactly the numbers we needed and saved us hours of debugging.",
        "Our engineers keep finding small thoughtful touches in the CLI that make daily work pleasant.",
        "Autoscaling handled our traffic spike gracefully and the on-call engineer slept through the night.",
        "The pricing turned out lower than projected once we tuned the idle windows properly.",
    ],
    "negative": [
        "Every attempt to tune the configuration uncovered another undocumented flag with surprising defaults.",
        "The billing page contradicted the invoice and reconciling the two consumed an entire afternoon.",
        "Random container restarts kept wiping our warm state and nobody could tell us why.",
        "The promised regional availability turned out to apply only to the most expensive tier.",
        "Error messages pointed to internal stack traces that meant nothing to anyone outside the vendor.",
        "We ended up building workarounds for features the sales deck claimed worked out of the box.",
    ],
    "neutral": [
        "Requests are routed through a regional proxy before reaching the serving containers.",
        "The configuration file defines GPU type, region, and autoscaling parameters in a single block.",
        "Weights are cached in a shared volume and loaded at container start.",
        "The system captures CUDA graphs for a fixed list of batch sizes during initialization.",
        "Logs are retained for one day on the entry-level plan and longer on paid tiers.",
        "The API returns usage statistics including prompt and completion token counts per request.",
    ],
}


def _make_text(sentiment, target_words, rng):
    parts = [rng.choice(OPENERS[sentiment])]
    while sum(len(p.split()) for p in parts) < target_words:
        parts.append(rng.choice(FILLER[sentiment]))
    return " ".join(parts)


def build_corpus():
    rng = random.Random(RANDOM_SEED)
    corpus = []
    size_targets = [("small", 100)] * 16 + [("medium", 300)] * 16 + [("large", 700)] * 16
    for i, (size, words) in enumerate(size_targets):
        sentiment = SENTIMENTS[i % 3]
        corpus.append({"id": i, "size": size, "expected": sentiment,
                       "text": _make_text(sentiment, words, rng)})
    rng.shuffle(corpus)
    return corpus


# --------------------------- Startup polling -----------------------------

def wait_until_ready():
    url = f"{BASE_URL}/models"
    t0 = time.monotonic()
    print(f"[{datetime.now(timezone.utc).isoformat()}] Wake-up poll: {url}")
    while time.monotonic() - t0 < POLL_TIMEOUT_S:
        try:
            r = requests.get(url, headers=AUTH_HEADERS, timeout=15)
            elapsed = time.monotonic() - t0
            if r.status_code == 200:
                print(f"  -> 200 OK after {elapsed:.1f}s. Endpoint ready.")
                return elapsed
            print(f"  -> {r.status_code} at {elapsed:.1f}s, retry in {POLL_INTERVAL_S}s")
        except requests.RequestException as e:
            print(f"  -> {type(e).__name__} at {time.monotonic() - t0:.1f}s, "
                  f"retry in {POLL_INTERVAL_S}s")
        time.sleep(POLL_INTERVAL_S)
    raise TimeoutError(f"Endpoint not ready after {POLL_TIMEOUT_S}s")


# ------------------------- Classification request -------------------------

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "sentiment_classification",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"sentiment": {"type": "string", "enum": SENTIMENTS}},
            "required": ["sentiment"],
            "additionalProperties": False,
        },
    },
}

SYSTEM_PROMPT = (
    "You are a sentiment classification engine. Classify the overall sentiment "
    "of the user's text as exactly one of: positive, negative, neutral."
)


def classify(item, phase_name):
    t0 = time.monotonic()
    res = {"phase": phase_name, "item_id": item["id"], "size": item["size"],
           "expected": item["expected"], "ok": False, "predicted": None,
           "latency_s": None, "prompt_tokens": 0, "completion_tokens": 0,
           "error": None}
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": item["text"]}],
            temperature=0.0,
            max_tokens=MAX_COMPLETION_TOKENS,
            stream=False,
            response_format=RESPONSE_FORMAT,
            extra_body={"reasoning_effort": "none"},
        )
        res["latency_s"] = time.monotonic() - t0
        if completion.usage:
            res["prompt_tokens"] = completion.usage.prompt_tokens or 0
            res["completion_tokens"] = completion.usage.completion_tokens or 0
        payload = json.loads(completion.choices[0].message.content)
        res["predicted"] = payload.get("sentiment")
        res["ok"] = res["predicted"] in SENTIMENTS
    except Exception as e:  # noqa: BLE001
        res["latency_s"] = time.monotonic() - t0
        res["error"] = f"{type(e).__name__}: {e}"
    return res


# ------------------------------ Phase runner ------------------------------

def run_phase(phase, corpus):
    name, conc, dur = phase["name"], phase["concurrency"], phase["duration_s"]
    print(f"\n--- Phase '{name}': concurrency={conc}, {dur}s ---")
    start = time.monotonic()
    deadline = start + dur
    results, lock = [], threading.Lock()
    counter = {"n": 0}

    def next_item():
        with lock:
            idx = counter["n"]
            counter["n"] += 1
        return corpus[idx % len(corpus)]

    def worker():
        while time.monotonic() < deadline:
            r = classify(next_item(), name)
            with lock:
                results.append(r)
                n = len(results)
            if n % 100 == 0:
                el = time.monotonic() - start
                print(f"  [{name}] {n} done | {el:.0f}s | "
                      f"pace {n / el * 3600:,.0f} req/h")

    with ThreadPoolExecutor(max_workers=conc) as pool:
        futs = [pool.submit(worker) for _ in range(conc)]
        for f in as_completed(futs):
            f.result()

    wall = time.monotonic() - start
    return results, wall


def phase_stats(results, wall_s):
    ok = [r for r in results if r["ok"]]
    lats = sorted(r["latency_s"] for r in ok if r["latency_s"])
    pt = sum(r["prompt_tokens"] for r in results)
    ct = sum(r["completion_tokens"] for r in results)
    correct = sum(1 for r in ok if r["predicted"] == r["expected"])

    def pct(p):
        return round(lats[min(int(len(lats) * p), len(lats) - 1)], 2) if lats else None

    return {
        "wall_s": round(wall_s, 1),
        "requests": len(results),
        "ok": len(ok),
        "failed": len(results) - len(ok),
        "req_per_s": round(len(results) / wall_s, 2) if wall_s else None,
        "accuracy_on_ok": round(correct / len(ok), 4) if ok else None,
        "latency_p50": pct(0.50), "latency_p95": pct(0.95), "latency_p99": pct(0.99),
        "prompt_tokens": pt, "completion_tokens": ct,
        "tokens_per_s": round((pt + ct) / wall_s, 1) if wall_s else None,
    }


# ------------------------------ Economics --------------------------------

def economics(stats_by_phase, startup_s, total_wall_s):
    sat = stats_by_phase.get("saturation")
    if not sat or not sat["requests"]:
        return {"note": "no saturation data"}

    run_cost = GPU_USD_PER_HOUR * (startup_s + total_wall_s) / 3600
    tokens_h = (sat["prompt_tokens"] + sat["completion_tokens"]) / sat["wall_s"] * 3600
    req_h = sat["requests"] / sat["wall_s"] * 3600
    modal_per_1m = GPU_USD_PER_HOUR / (tokens_h / 1e6) if tokens_h else None
    modal_per_1k_req = GPU_USD_PER_HOUR / (req_h / 1000) if req_h else None

    # Input/output mix from the measured saturation phase
    in_frac = sat["prompt_tokens"] / (sat["prompt_tokens"] + sat["completion_tokens"])

    comparisons = {}
    for provider, (p_in, p_out) in API_REFERENCE.items():
        # API cost for one hour of saturation-level token volume
        api_hourly = (tokens_h * in_frac * p_in + tokens_h * (1 - in_frac) * p_out) / 1e6
        comparisons[provider] = {
            "api_usd_per_1m_in_out": [p_in, p_out],
            "api_cost_for_same_hourly_volume_usd": round(api_hourly, 4),
            "modal_wins_at_full_saturation": api_hourly > GPU_USD_PER_HOUR,
            # Fraction of the hour you must keep the GPU saturated for
            # dedicated-GPU cost to equal API cost (>1.0 = API always cheaper)
            "breakeven_utilization": round(GPU_USD_PER_HOUR / api_hourly, 3)
            if api_hourly else None,
        }

    return {
        "assumed_gpu_usd_per_hour": GPU_USD_PER_HOUR,
        "measured_run_cost_estimate_usd": round(run_cost, 2),
        "saturation_throughput": {
            "requests_per_hour": round(req_h),
            "tokens_per_hour": round(tokens_h),
            "input_token_fraction": round(in_frac, 3),
        },
        "modal_effective_usd_per_1m_tokens": round(modal_per_1m, 4) if modal_per_1m else None,
        "modal_effective_usd_per_1k_requests": round(modal_per_1k_req, 4) if modal_per_1k_req else None,
        "api_comparisons": comparisons,
        "how_to_read": (
            "breakeven_utilization = fraction of every hour the GPU must run at "
            "saturation for Modal to match the API price. >1.0 means the API is "
            "cheaper even at 100% utilization. Remember cold starts and idle "
            "windows all count as paid, unsaturated time."
        ),
    }


# -------------------------------- Main ------------------------------------

def main():
    corpus = build_corpus()
    startup_s = wait_until_ready()

    all_results, stats_by_phase = [], {}
    total_wall = 0.0
    for phase in PHASES:
        results, wall = run_phase(phase, corpus)
        all_results.extend(results)
        total_wall += wall
        stats_by_phase[phase["name"]] = phase_stats(results, wall)

    summary = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "startup_time_s": round(startup_s, 1),
        "total_wall_s": round(total_wall, 1),
        "total_requests": len(all_results),
        "phases": stats_by_phase,
        "economics": economics(stats_by_phase, startup_s, total_wall),
        "sample_errors": [r["error"] for r in all_results if r["error"]][:5],
    }

    print("\n" + "=" * 60)
    print(json.dumps(summary, indent=2))
    with open(RESULTS_FILE, "w") as f:
        json.dump({"summary": summary, "results": all_results}, f, indent=2)
    print(f"\nFull per-request data -> {RESULTS_FILE}")


if __name__ == "__main__":
    main()
