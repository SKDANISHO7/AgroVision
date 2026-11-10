"""Rebuild the human-auditable evaluation report from saved model metadata."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path,
                        default=ROOT / "models" / "disease_model_metadata.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports" / "disease_model_evaluation.json")
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    selection = metadata.get("selection") or {}
    split = metadata.get("split") or {}
    report = {
        "model_version": metadata.get("model_version"),
        "architecture": metadata.get("architecture"),
        "dataset_provenance": metadata.get("dataset_provenance"),
        "split": {key: value for key, value in split.items()
                  if key != "test_image_ids"},
        "supported_crop_count": len(metadata.get("crop_classes") or []),
        "supported_diagnosis_count": len(metadata.get("disease_classes") or []),
        "selection_criterion": selection.get("criterion"),
        "architecture_comparison": [
            {"architecture": item.get("architecture"),
             "validation_selection_score": item.get("validation_selection_score"),
             "best_epoch": item.get("best_epoch"),
             "validation_history": item.get("history", [])}
            for item in selection.get("candidates", [])],
        "held_out_test_metrics": metadata.get("evaluation"),
        "caveats": metadata.get("caveats", []),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    print(json.dumps({"output": str(args.output),
                      "architecture": report["architecture"],
                      "architecture_candidates": len(report["architecture_comparison"]),
                      "supported_crops": report["supported_crop_count"],
                      "supported_diagnoses": report["supported_diagnosis_count"]},
                     indent=2))


if __name__ == "__main__":
    main()
