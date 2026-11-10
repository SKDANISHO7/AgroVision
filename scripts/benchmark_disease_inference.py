"""Measure the cached end-to-end image screening path on held-out photos."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="benchmark")
    parser.add_argument("--thread-counts", default="1,2,4,8,10")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT /
                        "reports" / "disease_inference_benchmark.json")
    args = parser.parse_args()
    counts = sorted({max(1, int(value))
                    for value in args.thread_counts.split(",") if value.strip()})

    metadata_path = ROOT / "models" / "disease_model_metadata.json"
    manifest_path = ROOT / "data" / "processed" / "cleaned_annotations.csv"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    test_ids = set(metadata["split"]["test_image_ids"])
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    chosen = []
    seen = set()
    for row in rows:
        if (row["image_id"] in test_ids and row["canonical_crop"] in metadata["crop_classes"]
                and row["image_id"] not in seen):
            image_path = ROOT / "data" / "plant_disease" / \
                "digigreen" / row["image_path"]
            if image_path.is_file():
                chosen.append((row, image_path.read_bytes()))
                seen.add(row["image_id"])
                if len(chosen) >= max(1, args.samples):
                    break
    if not chosen:
        raise SystemExit(
            "No image-grouped held-out images are available for the benchmark.")

    from backend.disease import disease_status, _predict_image_uncached

    startup_start = time.perf_counter()
    status = disease_status()
    startup_ms = (time.perf_counter() - startup_start) * 1000
    if not status.get("available"):
        raise SystemExit(f"Disease model did not load: {status.get('reason')}")

    measurements = []
    for thread_count in counts:
        torch.set_num_threads(thread_count)
        warm_row, warm_bytes = chosen[0]
        _predict_image_uncached("warmup.jpg", "image/jpeg",
                                warm_bytes, warm_row["canonical_crop"])
        samples_ms = []
        emitted_predictions = 0
        for _ in range(max(1, args.repeats)):
            for row, body in chosen:
                start = time.perf_counter()
                result = _predict_image_uncached(
                    "held-out.jpg", "image/jpeg", body, row["canonical_crop"])
                samples_ms.append((time.perf_counter() - start) * 1000)
                emitted_predictions += int(result.get("diagnosis")
                                           not in (None, "Unknown / uncertain"))
        ordered = sorted(samples_ms)
        p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
        measurements.append({
            "torch_threads": thread_count,
            "requests": len(samples_ms),
            "median_ms": round(statistics.median(samples_ms), 2),
            "p95_ms": round(ordered[p95_index], 2),
            "mean_ms": round(statistics.mean(samples_ms), 2),
            "emitted_diagnoses": emitted_predictions,
        })

    payload = {
        "label": args.label,
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "model_version": metadata["model_version"],
        "architecture": metadata["architecture"],
        "device": status.get("device", "cpu"),
        "image_size": metadata["image_size"],
        "test_image_count": len(chosen),
        "model_startup_load_ms": round(startup_ms, 2),
        "benchmark_definition": "uncached in-process validation, image-quality check, preprocessing and model inference; held-out DigiGreen photos; not calibrated diagnosis accuracy",
        "cache_bypassed": True,
        "measurements": measurements,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
