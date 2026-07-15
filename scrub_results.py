"""Scrub result JSONs before publishing: removes user IDs and workspace URLs
from error strings. Usage: python scrub_results.py file1.json [file2.json ...]
Writes <name>.public.json next to each input."""
import json, re, sys

PATTERNS = [
    (re.compile(r"user_[A-Za-z0-9]+"), "user_REDACTED"),
    (re.compile(r"https://[a-z0-9-]+--[a-z0-9-]+\.[a-z0-9.-]*modal\.[a-z]+[^\s'\"]*"),
     "https://ENDPOINT_REDACTED"),
]

def scrub(obj):
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub(v) for v in obj]
    if isinstance(obj, str):
        for pat, repl in PATTERNS:
            obj = pat.sub(repl, obj)
        return obj
    return obj

for path in sys.argv[1:]:
    data = json.load(open(path))
    out = path.replace(".json", ".public.json")
    json.dump(scrub(data), open(out, "w"), indent=2)
    print(f"{path} -> {out}")
