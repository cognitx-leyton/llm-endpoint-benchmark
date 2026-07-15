"""
Side-by-side latency comparison, one run: self-hosted Modal endpoint vs API
providers via OpenRouter. Same task, same schema, same client machine, c=1.

Flow:
  1. Poll the Modal endpoint until it returns 200 (cold start excluded from stats).
  2. Run every target sequentially: 10 warmups (excluded) + 300 measured requests.
  3. Print a final side-by-side comparison table and write full data to JSON.

.env:
    OPENROUTER_API_KEY=sk-or-...
    MODAL_PROXY_TOKEN_ID=wk-...
    MODAL_PROXY_TOKEN_SECRET=ws-...

Cost: ~0.7M tokens across OpenRouter targets (well under $1) + ~15 min of B200
time (~$2.25). Reduce N_REQUESTS to 150 to halve it.
Output: latency_comparison.json
"""

import json
import os
import random
import statistics
import string
import time
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ----------------------------- Configuration -----------------------------

N_REQUESTS = 300          # measured requests per target
WARMUP_REQUESTS = 10      # excluded from stats (TLS, routing, JIT warm paths)
REQUEST_TIMEOUT_S = 60
POLL_INTERVAL_S = 10
POLL_TIMEOUT_S = 1200     # cold start of 120B weights can take ~6+ min
RESULTS_FILE = "latency_comparison.json"

TARGETS = [
    {
        "name": "modal-self-hosted-b200",
        "base_url": os.environ["ENDPOINT_BASE_URL"],
        "api_key": "unused",
        "headers": {
            "Modal-Key": os.environ["MODAL_PROXY_TOKEN_ID"],
            "Modal-Secret": os.environ["MODAL_PROXY_TOKEN_SECRET"],
        },
        "model": "openai/gpt-oss-120b",
        "extra_body": {"reasoning_effort": "low"},
        "poll_ready": True,   # scale-to-zero: wait for 200 before measuring
    },
    {
        "name": "openrouter-auto",   # router's choice = 'the API' as users get it
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": os.environ["OPENROUTER_API_KEY"],
        "headers": {},
        "model": "openai/gpt-oss-120b",
        "extra_body": {"reasoning": {"effort": "low"}},
        "poll_ready": False,
    },
    {
        "name": "openrouter-deepinfra",   # cheap hyperscale tier
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": os.environ["OPENROUTER_API_KEY"],
        "headers": {},
        "model": "openai/gpt-oss-120b",
        "extra_body": {"reasoning": {"effort": "low"},
                       "provider": {"only": ["deepinfra"]}},
        "poll_ready": False,
    },
    {
        "name": "openrouter-groq",   # premium fast tier
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": os.environ["OPENROUTER_API_KEY"],
        "headers": {},
        "model": "openai/gpt-oss-120b",
        "extra_body": {"reasoning": {"effort": "low"},
                       "provider": {"only": ["groq"]}},
        "poll_ready": False,
    },
]

# --------------------- Same payload as the benchmark ----------------------

SENTIMENTS = ["positive", "negative", "neutral"]
SENTENCE_BANK = {
    "positive": [
        "The experience with the new deployment platform exceeded every expectation we had going in.",
        "The support team resolved our issue in under an hour and followed up twice to confirm.",
        "After migrating our inference workloads, latency dropped noticeably and the team is delighted.",
        "The metrics dashboard surfaced exactly the numbers we needed and saved hours of debugging.",
        "Autoscaling handled our traffic spike gracefully and the on-call engineer slept all night.",
    ],
    "negative": [
        "The rollout was a mess from day one, with cryptic errors and contradictory documentation.",
        "We waited three days for a support response and the answer we got solved nothing.",
        "Costs ballooned far past the estimate and nobody could explain the multipliers.",
        "The dashboard kept timing out during the incident, exactly when we needed it most.",
        "Random container restarts kept wiping our warm state and nobody could tell us why.",
    ],
    "neutral": [
        "The platform bills compute per second across three subscription tiers with concurrency limits.",
        "The endpoint exposes an OpenAI-compatible API under the /v1 path with token authentication.",
        "Weights are cached in a shared volume and loaded at container start.",
        "Logs are retained for one day on the entry-level plan and longer on paid tiers.",
        "The API returns usage statistics including prompt and completion token counts per request.",
    ],
}
FIRST_NAMES = ["Dana", "Youssef", "Ines", "Marco", "Aiko", "Lena", "Tariq", "Priya"]
SIZE_WORDS = {"small": 100, "medium": 300, "large": 700}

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


def make_unique_item(rng):
    sentiment = rng.choice(SENTIMENTS)
    size = rng.choice(list(SIZE_WORDS))
    uid = "".join(rng.choices(string.ascii_lowercase + string.digits, k=10))
    pre = (f"Ticket {uid} filed on 2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d} "
           f"by {rng.choice(FIRST_NAMES)} (ref {rng.randint(10000, 99999)}). Feedback follows: ")
    sentences, bank = [], []
    while sum(len(s.split()) for s in sentences) < SIZE_WORDS[size]:
        if not bank:
            bank = SENTENCE_BANK[sentiment][:]
            rng.shuffle(bank)
        sentences.append(bank.pop())
    return {"expected": sentiment, "size": size, "text": pre + " ".join(sentences)}


# ------------------------------- Runner -----------------------------------

def wait_until_ready(target):
    """Poll {base_url}/models until 200 — keeps cold start out of the stats."""
    url = f"{target['base_url']}/models"
    headers = dict(target["headers"])
    if target["api_key"] and target["api_key"] != "unused":
        headers["Authorization"] = f"Bearer {target['api_key']}"
    t0 = time.monotonic()
    print(f"  waiting for readiness: {url}")
    while time.monotonic() - t0 < POLL_TIMEOUT_S:
        try:
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code == 200:
                print(f"  ready after {time.monotonic() - t0:.1f}s")
                return round(time.monotonic() - t0, 1)
            print(f"  -> {r.status_code} at {time.monotonic() - t0:.1f}s")
        except requests.RequestException as e:
            print(f"  -> {type(e).__name__} at {time.monotonic() - t0:.1f}s")
        time.sleep(POLL_INTERVAL_S)
    raise TimeoutError(f"{target['name']} not ready after {POLL_TIMEOUT_S}s")


def run_target(target, rng):
    print(f"\n=== {target['name']} ({target['model']}) ===")
    startup_s = wait_until_ready(target) if target.get("poll_ready") else None

    client = OpenAI(base_url=target["base_url"], api_key=target["api_key"],
                    default_headers=target["headers"],
                    timeout=REQUEST_TIMEOUT_S, max_retries=0)
    records = []
    for i in range(WARMUP_REQUESTS + N_REQUESTS):
        item = make_unique_item(rng)
        t0 = time.monotonic()
        rec = {"warmup": i < WARMUP_REQUESTS, "size": item["size"],
               "latency_s": None, "ok": False, "provider_reported": None,
               "completion_tokens": 0, "error": None}
        try:
            c = client.chat.completions.create(
                model=target["model"],
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": item["text"]}],
                temperature=0.0, max_tokens=128, stream=False,
                response_format=RESPONSE_FORMAT,
                extra_body=target["extra_body"],
            )
            rec["latency_s"] = time.monotonic() - t0
            if c.usage:
                rec["completion_tokens"] = c.usage.completion_tokens or 0
            rec["provider_reported"] = getattr(c, "provider", None)
            payload = json.loads(c.choices[0].message.content)
            rec["ok"] = payload.get("sentiment") in SENTIMENTS
        except Exception as e:  # noqa: BLE001
            rec["latency_s"] = time.monotonic() - t0
            rec["error"] = f"{type(e).__name__}: {e}"
        records.append(rec)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{WARMUP_REQUESTS + N_REQUESTS} done")
        time.sleep(0.05)  # gentle pacing: latency test, not load test

    return records, startup_s


def stats(records, startup_s):
    measured = [r for r in records if not r["warmup"]]
    ok = [r for r in measured if r["ok"]]
    lats = sorted(r["latency_s"] for r in ok)
    n = len(lats)

    def pct(q):
        return round(lats[min(int(n * q), n - 1)], 3) if n else None

    providers = {}
    for r in measured:
        if r["provider_reported"]:
            providers[r["provider_reported"]] = providers.get(r["provider_reported"], 0) + 1

    return {
        "startup_s": startup_s,
        "requests": len(measured), "ok": len(ok),
        "failed": len(measured) - len(ok),
        "schema_violations": sum(1 for r in measured if not r["ok"] and not r["error"]),
        "p50": pct(0.50), "p90": pct(0.90), "p95": pct(0.95), "p99": pct(0.99),
        "mean": round(statistics.mean(lats), 3) if lats else None,
        "stdev": round(statistics.stdev(lats), 3) if n > 1 else None,
        "avg_completion_tokens": round(
            statistics.mean(r["completion_tokens"] for r in ok), 1) if ok else None,
        "providers_that_served": providers or None,
        "sample_errors": [r["error"] for r in measured if r["error"]][:3],
    }


def print_comparison(results):
    cols = ["p50", "p90", "p95", "p99", "stdev", "ok", "failed", "avg_completion_tokens"]
    name_w = max(len(n) for n in results) + 2
    print("\n" + "=" * 90)
    print("SIDE-BY-SIDE COMPARISON (c=1, seconds)")
    print("=" * 90)
    header = "target".ljust(name_w) + "".join(c.rjust(10) for c in cols)
    print(header)
    print("-" * len(header))
    for name, s in results.items():
        if "fatal" in s:
            print(name.ljust(name_w) + f"  FATAL: {s['fatal']}")
            continue
        row = name.ljust(name_w)
        for c in cols:
            v = s.get(c)
            row += (f"{v}" if v is not None else "-").rjust(10)
        print(row)
    # relative view vs self-hosted
    base = results.get("modal-self-hosted-b200", {})
    if base.get("p50"):
        print("\nRelative p50 vs self-hosted:")
        for name, s in results.items():
            if s.get("p50"):
                print(f"  {name}: {s['p50'] / base['p50']:.2f}x")


def main():
    rng = random.Random(2026)
    out = {"started_utc": datetime.now(timezone.utc).isoformat(),
           "n_per_target": N_REQUESTS, "warmup_excluded": WARMUP_REQUESTS,
           "note": ("c=1, same client machine, same task and schema for all "
                    "targets. Network geography differs per target and is "
                    "included in the numbers."),
           "targets": {}}
    all_records = {}
    for target in TARGETS:
        try:
            records, startup_s = run_target(target, rng)
            out["targets"][target["name"]] = stats(records, startup_s)
            all_records[target["name"]] = records
        except Exception as e:  # keep going if one target is misconfigured
            out["targets"][target["name"]] = {"fatal": f"{type(e).__name__}: {e}"}
        print(json.dumps(out["targets"][target["name"]], indent=2))

    print_comparison(out["targets"])
    with open(RESULTS_FILE, "w") as f:
        json.dump({"summary": out, "records": all_records}, f, indent=2)
    print(f"\nFull data -> {RESULTS_FILE}")


if __name__ == "__main__":
    main()
