"""Acquire DigiGreen's official repository and build image-grouped metadata.

Every original photograph appears once in the training manifest, even where
multiple experts annotated it. Conflicting crop annotations are preserved in
the conflict report and excluded from crop-head training rather than guessed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from PIL import Image, UnidentifiedImageError
import pyarrow.parquet as parquet

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "DigiGreen/Crop_Disease_Images"
SOURCE_URL = f"https://huggingface.co/datasets/{REPOSITORY}"
DATA_ROOT = ROOT / "data" / "plant_disease" / "digigreen"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
FIELDS = ["image_id", "image_path", "canonical_crop", "original_crops_json",
          "diagnoses_json", "expert_notes_json", "annotation_count", "annotation_conflict",
          "crop_conflict", "duplicate_image_hash", "image_valid"]


def norm_label(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def labels(value: object) -> list[str]:
    result: dict[str, str] = {}
    for item in str(value or "").split(";"):
        item = re.sub(r"\s+", " ", item.strip())
        if item and norm_label(item) not in {"unknown", "n/a", "na", "none", "null", "-"}:
            result.setdefault(norm_label(item), item)
    return list(result.values())


def acquire(destination: Path) -> tuple[Path, dict]:
    destination.mkdir(parents=True, exist_ok=True)
    # Re-running preparation should work offline once the source is present.
    # Contact Hugging Face only when there is no local Parquet snapshot.
    local_root = destination
    table_path = local_root / "annotations.parquet"
    provenance_path = local_root / "agrovision-download-provenance.json"
    provenance = {}
    if table_path.is_file():
        if provenance_path.is_file():
            try:
                provenance = json.loads(
                    provenance_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                provenance = {}
        revision = provenance.get("revision", "local-snapshot")
    else:
        revision = HfApi().dataset_info(REPOSITORY).sha
        local_root = Path(snapshot_download(repo_id=REPOSITORY, repo_type="dataset",
                                            revision=revision, local_dir=destination))
        table_path = local_root / "annotations.parquet"
    if not table_path.is_file():
        raise FileNotFoundError(
            f"Official annotations.parquet is missing from {local_root}")
    # Read the exact revision-pinned Parquet directly. This avoids a global
    # Hugging Face Datasets cache lock and makes offline re-preparation safe.
    records = parquet.read_table(table_path).to_pylist()
    provenance = {
        "dataset_id": REPOSITORY,
        "source_url": SOURCE_URL,
        "revision": revision,
        "license": "CC-BY-4.0",
        "attribution": "Digital Green, Crop Disease Expert Annotations (2026)",
        "downloaded_at_utc": provenance.get("downloaded_at_utc", datetime.now(timezone.utc).isoformat()),
        "download_method": provenance.get("download_method", "huggingface_hub.snapshot_download + pyarrow.parquet"),
        "annotation_rows": len(records),
        "image_directory": "images/",
        "annotation_file": "annotations.parquet",
        "citation": "https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images",
    }
    (local_root / "agrovision-download-provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8")
    return local_root, {"records": records, "provenance": provenance}


def prepare(local_root: Path, records, provenance: dict, output_root: Path = ROOT) -> dict:
    image_dir = local_root / "images"
    groups: dict[str, list[dict]] = defaultdict(list)
    missing_reference_rows = []
    exact_annotation_rows = set()
    exact_duplicate_rows = 0
    raw_diagnosis_values = set()
    for row_index, raw in enumerate(records):
        row = dict(raw)
        raw_diagnosis_values.add(
            re.sub(r"\s+", " ", str(row.get("diagnosis") or "").strip()))
        relative = str(row.get("image_file") or "").replace(
            "\\", "/").lstrip("/")
        path = (local_root / relative).resolve()
        if not relative.startswith("images/") or not path.is_relative_to(local_root.resolve()):
            missing_reference_rows.append(
                {"row": row_index, "image_file": relative, "reason": "unsafe_or_missing_path"})
            continue
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            missing_reference_rows.append(
                {"row": row_index, "image_file": relative, "reason": "missing_or_unsupported_file"})
            continue
        identity = (relative, norm_label(row.get("crop")), tuple(norm_label(x) for x in labels(row.get("diagnosis"))),
                    str(row.get("details") or "").strip())
        if identity in exact_annotation_rows:
            exact_duplicate_rows += 1
        exact_annotation_rows.add(identity)
        groups[relative].append({"row": row_index, "crop": str(row.get("crop") or "").strip(),
                                 "diagnoses": labels(row.get("diagnosis")),
                                 "details": str(row.get("details") or "").strip(),
                                 "country": str(row.get("country") or "").strip(),
                                 "state": str(row.get("state") or "").strip()})

    # Canonicalize case/spacing consistently across all records, while retaining
    # the raw source values in original_crops_json and expert_notes_json.
    crop_display: dict[str, str] = {}
    disease_display: dict[str, str] = {}
    for annotations in groups.values():
        for annotation in annotations:
            if annotation["crop"]:
                crop_display.setdefault(norm_label(
                    annotation["crop"]), annotation["crop"])
            for diagnosis in annotation["diagnoses"]:
                disease_display.setdefault(norm_label(diagnosis), diagnosis)

    photo_groups: dict[str, dict] = {}
    hash_to_id: dict[str, str] = {}
    hash_duplicate_ids = set()
    corrupt_images = []
    for relative, annotations in groups.items():
        image_path = local_root / relative
        try:
            with Image.open(image_path) as image:
                image.verify()
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            corrupt_images.append(
                {"image_file": relative, "error": str(exc)[:300]})
            continue
        image_id = digest
        if digest in hash_to_id:
            hash_duplicate_ids.add(image_id)
            photo_groups[image_id]["source_paths"].append(relative)
            photo_groups[image_id]["annotations"].extend(annotations)
        else:
            hash_to_id[digest] = relative
            photo_groups[image_id] = {"source_paths": [
                relative], "annotations": list(annotations)}

    rows = []
    conflicts = []
    crop_distribution = Counter()
    diagnosis_distribution = Counter()
    annotation_rows_total = sum(len(v) for v in groups.values())
    missing_labels = 0
    ambiguous_images = 0
    multi_diagnosis_images = 0
    all_crops = set()
    all_diagnoses = set()
    for image_id, group in photo_groups.items():
        annotations = group["annotations"]
        crops_by_norm: dict[str, str] = {}
        diagnosis_set: dict[str, str] = {}
        for annotation in annotations:
            if annotation["crop"]:
                crops_by_norm.setdefault(norm_label(
                    annotation["crop"]), crop_display[norm_label(annotation["crop"])])
            for diagnosis in annotation["diagnoses"]:
                diagnosis_set.setdefault(norm_label(
                    diagnosis), disease_display[norm_label(diagnosis)])
        crop_values = list(crops_by_norm.values())
        disease_values = sorted(diagnosis_set.values(), key=str.casefold)
        crop_conflict = len(crop_values) != 1
        annotation_label_sets = {tuple(sorted(norm_label(x) for x in annotation["diagnoses"]))
                                 for annotation in annotations}
        diagnosis_conflict = len(annotation_label_sets) > 1
        annotation_conflict = crop_conflict or diagnosis_conflict
        if annotation_conflict:
            ambiguous_images += 1
            conflicts.append({"image_id": image_id, "source_paths_json": json.dumps(group["source_paths"]),
                              "annotation_count": len(annotations), "crop_values_json": json.dumps(crop_values),
                              "diagnosis_union_json": json.dumps(disease_values),
                              "crop_conflict": crop_conflict, "diagnosis_conflict": diagnosis_conflict,
                              "review": "No annotation was discarded; inspect expert disagreement before resolving."})
        if not disease_values:
            missing_labels += 1
        if len(disease_values) > 1:
            multi_diagnosis_images += 1
        crop = crop_values[0] if len(crop_values) == 1 else ""
        if crop:
            crop_distribution[crop] += 1
            all_crops.add(crop)
        for diagnosis in disease_values:
            diagnosis_distribution[diagnosis] += 1
            all_diagnoses.add(diagnosis)
        # When duplicate byte-identical files exist, prefer the lexically first repo path.
        preferred_path = sorted(group["source_paths"])[0]
        rows.append({"image_id": image_id, "image_path": preferred_path,
                     "canonical_crop": crop, "original_crops_json": json.dumps(crop_values, ensure_ascii=False),
                     "diagnoses_json": json.dumps(disease_values, ensure_ascii=False),
                     "expert_notes_json": json.dumps([{"diagnoses": item["diagnoses"], "details": item["details"],
                                                       "country": item["country"], "state": item["state"]}
                                                      for item in annotations], ensure_ascii=False),
                     "annotation_count": len(annotations), "annotation_conflict": bool(annotation_conflict),
                     "crop_conflict": bool(crop_conflict), "duplicate_image_hash": image_id in hash_duplicate_ids,
                     "image_valid": True})
    rows.sort(key=lambda row: row["image_id"])

    processed = output_root / "data" / "processed"
    reports = output_root / "reports"
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    manifest_path = processed / "cleaned_annotations.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    conflicts_path = reports / "annotation_conflicts.csv"
    with conflicts_path.open("w", newline="", encoding="utf-8-sig") as handle:
        cols = ["image_id", "source_paths_json", "annotation_count", "crop_values_json",
                "diagnosis_union_json", "crop_conflict", "diagnosis_conflict", "review"]
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        writer.writerows(conflicts)
    class_path = reports / "class_distribution.csv"
    with class_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
                                "task", "label", "unique_image_count", "supported_for_training"])
        writer.writeheader()
        for task, counter in (("crop", crop_distribution), ("diagnosis", diagnosis_distribution)):
            writer.writerows({"task": task, "label": label, "unique_image_count": count,
                              "supported_for_training": count >= 8} for label, count in sorted(counter.items()))
    report = {
        "dataset": REPOSITORY, "source_url": SOURCE_URL, "license": provenance.get("license"),
        "revision": provenance.get("revision"), "downloaded_at_utc": provenance.get("downloaded_at_utc"),
        "annotation_rows_received": len(records), "annotation_rows_with_valid_files": annotation_rows_total,
        "unique_raw_diagnosis_field_values": len(raw_diagnosis_values),
        "unique_referenced_files": len(groups), "unique_photo_content_hashes": len(rows),
        "exact_duplicate_annotation_rows": exact_duplicate_rows,
        "duplicate_content_file_groups": len(hash_duplicate_ids),
        "valid_images": len(rows), "corrupt_images": len(corrupt_images),
        "missing_or_invalid_image_references": len(missing_reference_rows),
        "images_with_missing_diagnosis": missing_labels,
        "images_with_multiple_diagnoses_preserved": multi_diagnosis_images,
        "images_with_expert_conflicts": ambiguous_images,
        "crop_label_conflicts": sum(bool(c["crop_conflict"]) for c in conflicts),
        "diagnosis_annotation_conflicts": sum(bool(c["diagnosis_conflict"]) for c in conflicts),
        "unique_supported_crop_labels": sum(count >= 8 for count in crop_distribution.values()),
        "unique_unsupported_rare_crop_labels": sum(count < 8 for count in crop_distribution.values()),
        "unique_supported_diagnosis_labels": sum(count >= 8 for count in diagnosis_distribution.values()),
        "unique_unsupported_rare_diagnosis_labels": sum(count < 8 for count in diagnosis_distribution.values()),
        "unique_crop_names": len(all_crops), "unique_diagnosis_names": len(all_diagnoses),
        "image_split_unit": "sha256 image content; annotations from the same image are grouped before splitting",
        "augmentation_policy": "training split only; stochastic on-the-fly views; source images are never modified",
        "missing_references": missing_reference_rows[:100], "corrupt_image_files": corrupt_images[:100],
        "outputs": {"cleaned_annotations": str(manifest_path.relative_to(output_root)),
                    "class_distribution": str(class_path.relative_to(output_root)),
                    "annotation_conflicts": str(conflicts_path.relative_to(output_root))},
        "limitations": ["A class is considered trainable only with at least 8 distinct original images.",
                        "Conflicting crop annotations are preserved and not used for crop-head supervision.",
                        "This dataset is small and imbalanced; external field evaluation remains required."]
    }
    (reports / "dataset_quality_report.json").write_text(json.dumps(report,
                                                                    indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATA_ROOT)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    local_root, payload = acquire(args.dataset_dir)
    report = prepare(
        local_root, payload["records"], payload["provenance"], args.project_root)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
