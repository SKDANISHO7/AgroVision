"""Run paced incremental India weather refreshes and print verified coverage."""
from __future__ import annotations
from backend.weather import refresh_weather, system_status

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=1,
                        help="Number of sequential queue passes (1-6).")
    parser.add_argument("--pause-seconds", type=float, default=15.0,
                        help="Pause between queue passes; provider calls are paced separately.")
    args = parser.parse_args()
    if not 1 <= args.runs <= 6 or args.pause_seconds < 0:
        parser.error("runs must be 1-6 and pause-seconds must be non-negative")
    for index in range(args.runs):
        print(json.dumps(
            {"pass": index + 1, "runs": args.runs, "started": True}), flush=True)
        result = refresh_weather()
        status = system_status()
        print(json.dumps({"pass": index + 1, "result": result,
                          "weather_coverage": status["weather"]}, indent=2), flush=True)
        if status["weather"].get("provider_rate_limited"):
            print(json.dumps(
                {"stopped": True, "reason": "Provider cooldown is active; remaining passes are deferred."}), flush=True)
            break
        if index + 1 < args.runs and args.pause_seconds:
            time.sleep(args.pause_seconds)


if __name__ == "__main__":
    main()
