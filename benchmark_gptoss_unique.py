"""
Run 3: GPT-OSS-120B on Modal (1x B200) — unique-texts benchmark.
Same 3-phase protocol as the Gemma runs for direct comparability.

Differences vs benchmark_unique.py:
  - BASE_URL / model for the gpt-oss-120b endpoint (model auto-detected)
  - reasoning_effort: "low" (gpt-oss accepts low/medium/high, NOT "none")
  - PREFLIGHT: one verification request before the paid hour starts; prints
    usage + output so you can Ctrl+C if reasoning tokens are leaking
  - GPU_USD_PER_HOUR default set for B200 (verify on modal.com/pricing,
    replace with real invoice after the run)
  - API_REFERENCE: gpt-oss-120b provider prices (mid-2026 listings)
  - Longer poll timeout (60GB of weights -> longer cold start)

Output: benchmark_results_gptoss.json
"""

import json
import os
import random
import string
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
MODEL_NAME = ""  # leave empty to auto-detect from /v1/models

RUN_DURATION_S = 3600
PHASES = [
    {"name": "latency",    "concurrency": 1,  "duration_s": 300},
    {"name": "moderate",   "concurrency": 16, "duration_s": 900},
    {"name": "saturation", "concurrency": 48, "duration_s": 2400},
]
assert sum(p["duration_s"] for p in PHASES) == RUN_DURATION_S

POLL_INTERVAL_S = 10
POLL_TIMEOUT_S = 1200          # 120B weights -> allow up to 20 min cold start
MAX_COMPLETION_TOKENS = 128    # headroom in case a little reasoning leaks
REQUEST_TIMEOUT_S = 180
RESULTS_FILE = "benchmark_results_gptoss.json"

GPU_USD_PER_HOUR = 6.25        # B200 estimate — VERIFY on modal.com/pricing,
                               # replace with real invoice after the run

# gpt-oss-120b per-token API prices, USD per 1M (input, output), mid-2026.
# The provider spread on this model is ~8x — that's part of the finding.
API_REFERENCE = {
    "DeepInfra gpt-oss-120b (cheap tier)":  (0.04, 0.17),
    "CoreWeave gpt-oss-120b":               (0.04, 0.14),
    "OpenRouter gpt-oss-120b (blended)":    (0.036, 0.18),
    "Groq gpt-oss-120b (fast tier)":        (0.15, 0.75),
}

# ------------------------- Auth / client setup ---------------------------

AUTH_HEADERS = {
    "Modal-Key": os.environ["MODAL_PROXY_TOKEN_ID"],
    "Modal-Secret": os.environ["MODAL_PROXY_TOKEN_SECRET"],
}
client = OpenAI(base_url=BASE_URL, api_key="unused",
                default_headers=AUTH_HEADERS,
                timeout=REQUEST_TIMEOUT_S, max_retries=0)

# ------------------- Unique per-request text generation -------------------

SENTIMENTS = ["positive", "negative", "neutral"]

SENTENCE_BANK = {
    "positive": [
        "The experience with the new deployment platform exceeded every expectation we had going in.",
        "The support team resolved our issue in under an hour and followed up twice to confirm.",
        "After migrating our inference workloads, latency dropped noticeably and the team is delighted.",
        "Every interaction reinforced the impression that the product team actually listens to feedback.",
        "Cold starts that used to interrupt our demos are now short enough that nobody notices them.",
        "The metrics dashboard surfaced exactly the numbers we needed and saved hours of debugging.",
        "Our engineers keep finding thoughtful touches in the CLI that make daily work pleasant.",
        "Autoscaling handled our traffic spike gracefully and the on-call engineer slept all night.",
        "The pricing turned out lower than projected once we tuned the idle windows properly.",
        "Onboarding was the smoothest we have had with any infrastructure vendor this year.",
    ],
    "negative": [
        "The rollout was a mess from day one, with cryptic errors and contradictory documentation.",
        "We waited three days for a support response and the answer we got solved nothing.",
        "Costs ballooned far past the estimate and nobody could explain the multipliers.",
        "The dashboard kept timing out during the incident, exactly when we needed it most.",
        "Every configuration attempt uncovered another undocumented flag with surprising defaults.",
        "The billing page contradicted the invoice and reconciling them consumed an afternoon.",
        "Random container restarts kept wiping our warm state and nobody could tell us why.",
        "The promised regional availability applied only to the most expensive tier.",
        "Error messages pointed to internal stack traces that meant nothing to anyone outside the vendor.",
        "We built workarounds for features the sales deck claimed worked out of the box.",
    ],
    "neutral": [
        "The platform bills compute per second across three subscription tiers with concurrency limits.",
        "The migration involved moving forty services over six weeks per the published schedule.",
        "The endpoint exposes an OpenAI-compatible API under the /v1 path with token authentication.",
        "Requests are routed through a regional proxy before reaching the serving containers.",
        "The configuration file defines GPU type, region, and autoscaling in a single block.",
        "Weights are cached in a shared volume and loaded at container start.",
        "The system captures CUDA graphs for a fixed list of batch sizes during initialization.",
        "Logs are retained for one day on the entry-level plan and longer on paid tiers.",
        "The API returns usage statistics including prompt and completion token counts per request.",
        "The quarterly report lists infrastructure spend across regions without commentary.",
    ],
}

FIRST_NAMES = ["Dana", "Youssef", "Ines", "Marco", "Aiko", "Lena", "Tariq",
               "Priya", "Jonas", "Zoe", "Karim", "Elif", "Mateo", "Nadia"]
SIZE_WORDS = {"small": 100, "medium": 300, "large": 700}


def make_unique_item(rng: random.Random) -> dict:
    sentiment = rng.choice(SENTIMENTS)
    size = rng.choice(list(SIZE_WORDS))
    uid = "".join(rng.choices(string.ascii_lowercase + string.digits, k=10))
    preamble = (
        f"Ticket {uid} filed on 2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d} "
        f"by {rng.choice(FIRST_NAMES)} (ref {rng.randint(10000, 99999)}). Feedback follows: "
    )
    sentences = []
    bank = SENTENCE_BANK[sentiment][:]
    while sum(len(s.split()) for s in sentences) < SIZE_WORDS[size]:
        rng.shuffle(bank)
        sentences.extend(bank[: rng.randint(2, 4)])
    return {"expected": sentiment, "size": size, "text": preamble + " ".join(sentences)}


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
                print(f"  -> 200 OK after {elapsed:.1f}s.")
                return elapsed, r.json()
            print(f"  -> {r.status_code} at {elapsed:.1f}s")
        except requests.RequestException as e:
            print(f"  -> {type(e).__name__} at {time.monotonic() - t0:.1f}s")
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


def classify(item, phase_name, model_name):
    t0 = time.monotonic()
    res = {"phase": phase_name, "size": item["size"], "expected": item["expected"],
           "ok": False, "predicted": None, "latency_s": None,
           "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
           "error": None}
    try:
        c = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": item["text"]}],
            temperature=0.0, max_tokens=MAX_COMPLETION_TOKENS, stream=False,
            response_format=RESPONSE_FORMAT,
            extra_body={"reasoning_effort": "low"},   # gpt-oss: low/medium/high
        )
        res["latency_s"] = time.monotonic() - t0
        if c.usage:
            res["prompt_tokens"] = c.usage.prompt_tokens or 0
            res["completion_tokens"] = c.usage.completion_tokens or 0
            det = getattr(c.usage, "prompt_tokens_details", None)
            if det is not None:
                res["cached_tokens"] = getattr(det, "cached_tokens", 0) or 0
        payload = json.loads(c.choices[0].message.content)
        res["predicted"] = payload.get("sentiment")
        res["ok"] = res["predicted"] in SENTIMENTS
    except Exception as e:  # noqa: BLE001
        res["latency_s"] = time.monotonic() - t0
        res["error"] = f"{type(e).__name__}: {e}"
    return res


def preflight(model_name):
    """One verification request BEFORE the paid hour. Aborts on bad signs."""
    print("\n--- Preflight request ---")
    rng = random.Random("preflight")
    r = classify(make_unique_item(rng), "preflight", model_name)
    print(json.dumps(r, indent=2))
    if r["error"]:
        raise SystemExit(f"Preflight failed: {r['error']} — fix before burning the hour.")
    if not r["ok"]:
        raise SystemExit("Preflight produced invalid structured output — aborting.")
    if r["completion_tokens"] > 60:
        print(f"WARNING: {r['completion_tokens']} completion tokens for a one-field "
              f"classification — reasoning tokens may be leaking despite "
              f"reasoning_effort=low. Consider aborting (Ctrl+C within 15s).")
        time.sleep(15)
    print("Preflight OK.\n")


# ------------------------------ Phase runner ------------------------------

def run_phase(phase, model_name):
    name, conc, dur = phase["name"], phase["concurrency"], phase["duration_s"]
    print(f"\n--- Phase '{name}': concurrency={conc}, {dur}s ---")
    start = time.monotonic()
    deadline = start + dur
    results, lock = [], threading.Lock()

    def worker(worker_id):
        rng = random.Random(f"{name}-{worker_id}-{time.time_ns()}")
        while time.monotonic() < deadline:
            r = classify(make_unique_item(rng), name, model_name)
            with lock:
                results.append(r)
                n = len(results)
            if n % 100 == 0:
                el = time.monotonic() - start
                print(f"  [{name}] {n} done | {el:.0f}s | "
                      f"pace {n / el * 3600:,.0f} req/h")

    with ThreadPoolExecutor(max_workers=conc) as pool:
        futs = [pool.submit(worker, i) for i in range(conc)]
        for f in as_completed(futs):
            f.result()
    return results, time.monotonic() - start


def phase_stats(results, wall_s):
    ok = [r for r in results if r["ok"]]
    lats = sorted(r["latency_s"] for r in ok if r["latency_s"])
    pt = sum(r["prompt_tokens"] for r in results)
    ct = sum(r["completion_tokens"] for r in results)
    cached = sum(r["cached_tokens"] for r in results)
    correct = sum(1 for r in ok if r["predicted"] == r["expected"])

    def pct(p):
        return round(lats[min(int(len(lats) * p), len(lats) - 1)], 2) if lats else None

    return {
        "wall_s": round(wall_s, 1), "requests": len(results),
        "ok": len(ok), "failed": len(results) - len(ok),
        "req_per_s": round(len(results) / wall_s, 2) if wall_s else None,
        "accuracy_on_ok": round(correct / len(ok), 4) if ok else None,
        "latency_p50": pct(0.50), "latency_p95": pct(0.95), "latency_p99": pct(0.99),
        "prompt_tokens": pt, "completion_tokens": ct,
        "cached_tokens": cached,
        "cache_hit_rate_on_prompt": round(cached / pt, 4) if pt else None,
        "tokens_per_s": round((pt + ct) / wall_s, 1) if wall_s else None,
    }


def economics(stats_by_phase, startup_s, total_wall_s):
    sat = stats_by_phase.get("saturation")
    if not sat or not sat["requests"]:
        return {"note": "no saturation data"}
    run_cost = GPU_USD_PER_HOUR * (startup_s + total_wall_s) / 3600
    tokens_h = (sat["prompt_tokens"] + sat["completion_tokens"]) / sat["wall_s"] * 3600
    req_h = sat["requests"] / sat["wall_s"] * 3600
    in_frac = sat["prompt_tokens"] / (sat["prompt_tokens"] + sat["completion_tokens"])
    comparisons = {}
    for provider, (p_in, p_out) in API_REFERENCE.items():
        api_hourly = (tokens_h * in_frac * p_in + tokens_h * (1 - in_frac) * p_out) / 1e6
        comparisons[provider] = {
            "api_usd_per_1m_in_out": [p_in, p_out],
            "api_cost_for_same_hourly_volume_usd": round(api_hourly, 4),
            "modal_wins_at_full_saturation": api_hourly > GPU_USD_PER_HOUR,
            "breakeven_utilization": round(GPU_USD_PER_HOUR / api_hourly, 3) if api_hourly else None,
        }
    return {
        "assumed_gpu_usd_per_hour": GPU_USD_PER_HOUR,
        "measured_run_cost_estimate_usd": round(run_cost, 2),
        "saturation_throughput": {
            "requests_per_hour": round(req_h),
            "tokens_per_hour": round(tokens_h),
            "input_token_fraction": round(in_frac, 3),
            "cache_hit_rate_on_prompt": sat["cache_hit_rate_on_prompt"],
        },
        "modal_effective_usd_per_1m_tokens": round(GPU_USD_PER_HOUR / (tokens_h / 1e6), 4),
        "modal_effective_usd_per_1k_requests": round(GPU_USD_PER_HOUR / (req_h / 1000), 4),
        "api_comparisons": comparisons,
    }


def main():
    startup_s, models_payload = wait_until_ready()
    model_name = MODEL_NAME
    if not model_name:
        model_name = models_payload["data"][0]["id"]
        print(f"Auto-detected model: {model_name}")

    preflight(model_name)

    all_results, stats_by_phase, total_wall = [], {}, 0.0
    for phase in PHASES:
        results, wall = run_phase(phase, model_name)
        all_results.extend(results)
        total_wall += wall
        stats_by_phase[phase["name"]] = phase_stats(results, wall)

    summary = {
        "run": "gpt-oss-120b unique-texts (B200)",
        "model": model_name,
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
