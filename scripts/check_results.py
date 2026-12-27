"""Compare result reports while ignoring inherently variable latency metrics."""
import json
from pathlib import Path
import sys

VARIABLE = {"median_ms", "p95_ms"}

def scrub(value):
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items() if k not in VARIABLE}
    if isinstance(value, list):
        return [scrub(item) for item in value]
    return value


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python scripts/check_results.py EXPECTED ACTUAL")
    a, b = [scrub(json.loads(Path(p).read_text())) for p in sys.argv[1:]]
    if a != b:
        raise SystemExit("Non-latency metrics diverged; review and update results intentionally.")
    print("All non-latency metrics match.")
