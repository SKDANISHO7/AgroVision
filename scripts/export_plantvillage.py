"""Download PlantVillage through its Hugging Face dataset card into ImageFolder splits."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET_URL = "https://huggingface.co/datasets/mohanty/PlantVillage"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT /
                        "data" / "plant_disease" / "plantvillage")
    args = parser.parse_args()
    target = args.output.resolve()
    if target.exists() and any(target.rglob("*.jpg")):
        parser.error(f"Refusing to overwrite existing image files in {target}")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        parser.error(
            "Install the optional exporter dependency first: python -m pip install -r requirements-plantvillage.txt")

    dataset = load_dataset("mohanty/PlantVillage", "color")
    if not {"train", "test"}.issubset(dataset):
        parser.error(
            "PlantVillage source did not provide the expected author-defined train and test splits.")
    target.mkdir(parents=True, exist_ok=True)
    counts = {}
    labels = dataset["train"].features["label"].names
    for split in ("train", "test"):
        counts[split] = 0
        for index, row in enumerate(dataset[split]):
            label = row["label"]
            class_name = labels[label] if isinstance(
                label, int) else str(label)
            safe_class = re.sub(r"[^A-Za-z0-9_. -]+",
                                "_", class_name).strip(" .")
            if not safe_class:
                raise ValueError(
                    f"PlantVillage returned an invalid class label at {split} row {index}.")
            image = row["image"]
            if image is None:
                continue
            path = target / split / safe_class / f"{index:06d}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            image.convert("RGB").save(path, format="JPEG", quality=95)
            counts[split] += 1

    if not counts["train"] or not counts["test"]:
        parser.error(
            "The exported PlantVillage splits are empty; no model training data was prepared.")
    provenance = {
        "dataset": "PlantVillage",
        "source_url": DATASET_URL,
        "license": "CC BY-SA 3.0 (as declared by the dataset card; verify upstream image and share-alike obligations)",
        "configuration": "color",
        "split_note": "Preserved author-provided train/test split; do not mix physical-leaf groups across splits.",
        "image_counts": counts,
        "class_names": labels,
        "limitations": "Controlled leaf imagery does not by itself validate performance on field photos. Review source licensing and share-alike obligations before commercial use.",
    }
    (target / "dataset-provenance.json").write_text(json.dumps(provenance,
                                                               indent=2), encoding="utf-8")
    print(json.dumps({"output": str(target), **provenance}, indent=2))


if __name__ == "__main__":
    main()
