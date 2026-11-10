"""Build an attributed disease-note registry from cleaned DigiGreen annotations.

This script preserves source wording. Section extraction is only a convenience:
all extracted material remains explicitly marked as unverified annotation text.
It never converts annotation notes into verified treatment recommendations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = "https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images"
SECTION_HEADERS = {
    "symptoms": {"symptom", "symptoms", "sign", "signs", "visible signs", "visible symptoms"},
    "affected_plant_parts": {"affected part", "affected parts", "affected plant parts", "plant parts"},
    "possible_causes": {"cause", "causes", "possible cause", "possible causes", "etiology"},
    "prevention": {"prevention", "preventive", "preventive measures", "prevention measures"},
    "treatment_references": {"treatment", "treatments", "control", "control measure", "control measures", "management", "management measures"},
}
HEADER_LOOKUP = {re.sub(r"\s+", " ", header).casefold(): field
                 for field, headers in SECTION_HEADERS.items() for header in headers}


def extract_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {field: [] for field in SECTION_HEADERS}
    inline_headers = sorted(HEADER_LOOKUP, key=len, reverse=True)
    inline_pattern = re.compile(r"(?i)(?<![\w])(" + "|".join(re.escape(header) for header in inline_headers) +
                                r")(?:\s+include)?\s*:")
    inline_matches = [match for match in inline_pattern.finditer(str(text or ""))
                      if not (match.group(1).casefold() == "treatment" and
                              re.search(r"\bseed\s+$", text[:match.start()], re.IGNORECASE))]
    for index, match in enumerate(inline_matches):
        field = HEADER_LOOKUP[re.sub(r"\s+", " ", match.group(1)).casefold()]
        end = inline_matches[index + 1].start() if index + 1 < len(inline_matches) else len(text)
        excerpt = re.sub(r"\s+", " ", text[match.end():end]).strip(" \t\r\n:;-*•")
        if excerpt and excerpt not in sections[field]:
            sections[field].append(excerpt)
    current: str | None = None
    chunks: list[str] = []

    def flush() -> None:
        value = " ".join(part.strip(" \t-*•") for part in chunks if part.strip(" \t-*•"))
        if current and value and value not in sections[current]:
            sections[current].append(value)

    for line in str(text or "").replace("\r", "").split("\n"):
        stripped = line.strip()
        if inline_pattern.search(stripped):
            flush()
            current, chunks = None, []
            continue
        match = re.match(r"^([A-Za-z][A-Za-z /()-]{1,44})\s*:?\s*(.*)$", stripped)
        header = re.sub(r"\s+", " ", match.group(1).strip(" :.-")).casefold() if match else ""
        next_field = HEADER_LOOKUP.get(header)
        if next_field:
            flush()
            current, chunks = next_field, []
            if match.group(2).strip():
                chunks.append(match.group(2).strip())
        elif stripped and current:
            chunks.append(stripped)
    flush()
    return {field: values for field, values in sections.items() if values}


def build_registry(manifest: Path, provenance_path: Path) -> dict:
    pairs: dict[tuple[str, str], dict] = defaultdict(lambda: {"image_ids": set(), "annotations": {}})
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        crop = re.sub(r"\s+", " ", str(row.get("canonical_crop") or "").strip())
        if not crop:
            continue
        try:
            diagnoses = json.loads(row.get("diagnoses_json") or "[]")
            annotations = json.loads(row.get("expert_notes_json") or "[]")
        except (TypeError, json.JSONDecodeError):
            continue
        for annotation in annotations:
            details = re.sub(r"\s+", " ", str(annotation.get("details") or "").strip())
            if not details:
                continue
            note_labels = {str(label).casefold() for label in annotation.get("diagnoses", [])}
            for disease in diagnoses:
                disease = re.sub(r"\s+", " ", str(disease).strip())
                if not disease or (note_labels and disease.casefold() not in note_labels):
                    continue
                pair = pairs[(crop, disease)]
                pair["image_ids"].add(row["image_id"])
                digest = hashlib.sha256(details.encode("utf-8")).hexdigest()
                pair["annotations"].setdefault(digest, {
                    "text": details,
                    "extracted_sections": extract_sections(details),
                    "verification_status": "unverified_expert_annotation",
                })

    disease_entries: dict[str, dict] = {}
    for (crop, disease), value in pairs.items():
        entry = disease_entries.setdefault(disease, {"name": disease, "diagnosis_category": "dataset_label",
            "verification_status": "unverified_expert_annotation",
            "source": {"name": "Digital Green - Crop Disease Expert Annotations",
                       "url": SOURCE_URL, "license": "CC-BY-4.0"},
            "crop_records": {}, "verified_recommendations": {"prevention": [], "treatment": []}})
        record = {"crop": crop, "unique_image_count": len(value["image_ids"]),
                  "annotations": list(value["annotations"].values())}
        field_values: dict[str, list[str]] = {field: [] for field in SECTION_HEADERS}
        for annotation in record["annotations"]:
            for field, excerpts in annotation["extracted_sections"].items():
                for excerpt in excerpts:
                    if excerpt not in field_values[field]:
                        field_values[field].append(excerpt)
        record["structured_annotation_excerpts"] = field_values
        entry["crop_records"][crop] = record

    entries = []
    for entry in disease_entries.values():
        crop_records = entry.pop("crop_records")
        entry["crops"] = sorted(crop_records, key=str.casefold)
        entry["crop_records"] = [crop_records[crop] for crop in entry["crops"]]
        # Keep only a small collection in lookup responses; all notes remain in
        # the registry for retrieval and auditability.
        entry["evidence_count"] = sum(record["unique_image_count"] for record in entry["crop_records"])
        entries.append(entry)
    entries.sort(key=lambda row: row["name"].casefold())
    provenance = {}
    if provenance_path.is_file():
        try:
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            provenance = {}
    return {"schema_version": 1, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": {"dataset": "DigiGreen/Crop_Disease_Images", "url": SOURCE_URL,
                       "license": provenance.get("license", "CC-BY-4.0"),
                       "attribution": provenance.get("attribution", "Digital Green"),
                       "revision": provenance.get("revision"),
                       "verification_status": "unverified_expert_annotation"},
            "policy": "Source notes are preserved as unverified annotations. No treatment or prevention recommendation is independently verified by this registry.",
            "entry_count": len(entries), "annotation_image_pairs": sum(entry["evidence_count"] for entry in entries),
            "entries": entries}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "processed" / "cleaned_annotations.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed" / "disease_knowledge.json")
    parser.add_argument("--provenance", type=Path, default=ROOT / "data" / "plant_disease" / "digigreen" / "agrovision-download-provenance.json")
    args = parser.parse_args()
    if not args.manifest.is_file():
        raise SystemExit(f"Cleaned annotation manifest is missing: {args.manifest}")
    registry = build_registry(args.manifest, args.provenance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "diseases": registry["entry_count"],
                      "annotation_image_pairs": registry["annotation_image_pairs"],
                      "source_revision": registry["source"]["revision"]}, indent=2))


if __name__ == "__main__":
    main()
