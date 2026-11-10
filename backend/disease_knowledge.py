"""Shared, source-attributed disease notes and conservative symptom retrieval.

All DigiGreen content is annotation evidence only. This module does not turn
those notes into verified diagnostic or treatment guidance.
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MIN_SIMILARITY = 0.12
_lock = threading.RLock()
_signature: tuple[str, int, int] | None = None
_registry: dict[str, Any] | None = None
_documents: list[dict[str, str]] = []
_word_vectorizer = None
_word_matrix = None
_char_vectorizer = None
_char_matrix = None
_load_error: str | None = None


def _path() -> Path:
    return Path(os.getenv("DISEASE_KNOWLEDGE_PATH", str(ROOT / "data" / "processed" / "disease_knowledge.json")))


def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def _ensure_loaded() -> dict[str, Any]:
    global _signature, _registry, _documents, _word_vectorizer, _word_matrix
    global _char_vectorizer, _char_matrix, _load_error
    path = _path()
    if not path.is_file():
        _load_error = f"Disease annotation knowledge registry is missing: {path.name}"
        raise FileNotFoundError(_load_error)
    signature = (str(path.resolve()),
                 path.stat().st_mtime_ns, path.stat().st_size)
    with _lock:
        if _registry is not None and signature == _signature:
            return _registry
        registry = json.loads(path.read_text(encoding="utf-8"))
        if registry.get("schema_version") != 1 or not isinstance(registry.get("entries"), list):
            raise ValueError(
                "Disease knowledge registry has an unsupported schema.")
        docs = []
        for entry in registry["entries"]:
            label = str(entry.get("name") or "").strip()
            for crop_record in entry.get("crop_records", []):
                crop = str(crop_record.get("crop") or "").strip()
                for annotation in crop_record.get("annotations", []):
                    note = re.sub(
                        r"\s+", " ", str(annotation.get("text") or "")).strip()
                    if len(re.findall(r"\w+", note)) >= 3:
                        symptom_sections = annotation.get(
                            "extracted_sections", {}).get("symptoms", [])
                        search_text = " ".join(
                            symptom_sections).strip() if symptom_sections else note
                        docs.append({"crop": crop, "disease": label, "text": search_text,
                                     "source_text": note,
                                     "matched_field": "symptom_excerpt" if symptom_sections else "full_annotation_note",
                                     "verification_status": "unverified_expert_annotation"})
        _registry = registry
        _documents = docs
        _word_vectorizer = _word_matrix = _char_vectorizer = _char_matrix = None
        _signature = signature
        _load_error = None
        return registry


def status() -> dict[str, Any]:
    try:
        registry = _ensure_loaded()
        return {"available": True, "entry_count": len(registry["entries"]),
                "source": registry.get("source"), "verification_status": "unverified_expert_annotation",
                "reason": None}
    except Exception as exc:
        return {"available": False, "entry_count": 0, "source": None,
                "verification_status": None, "reason": str(exc)}


def _make_index() -> None:
    global _word_vectorizer, _word_matrix, _char_vectorizer, _char_matrix
    if _word_matrix is not None and _char_matrix is not None:
        return
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [doc["text"] for doc in _documents]
    if not texts:
        raise ValueError(
            "The disease knowledge registry contains no annotation text to search.")
    _word_vectorizer = TfidfVectorizer(lowercase=True, strip_accents="unicode",
                                       ngram_range=(1, 2), stop_words="english",
                                       sublinear_tf=True, max_features=50000)
    _char_vectorizer = TfidfVectorizer(analyzer="char_wb", lowercase=True,
                                       ngram_range=(3, 5), sublinear_tf=True,
                                       max_features=60000)
    _word_matrix = _word_vectorizer.fit_transform(texts)
    _char_matrix = _char_vectorizer.fit_transform(texts)


def _entry(crop: str, disease: str, allowed_labels: set[str] | None = None) -> tuple[dict, dict] | None:
    registry = _ensure_loaded()
    if allowed_labels is not None and _norm(disease) not in allowed_labels:
        return None
    for item in registry["entries"]:
        if _norm(item.get("name", "")) != _norm(disease):
            continue
        crop_record = next((record for record in item.get("crop_records", [])
                            if _norm(record.get("crop", "")) == _norm(crop)), None)
        if crop_record:
            return item, crop_record
    return None


def shared_record(crop: str, disease: str, allowed_labels: set[str] | None = None) -> dict[str, Any] | None:
    match = _entry(crop, disease, allowed_labels)
    if not match:
        return None
    entry, crop_record = match
    fields = crop_record.get("structured_annotation_excerpts", {})
    return {"crop": crop_record["crop"], "disease": entry["name"],
            "diagnosis_category": entry.get("diagnosis_category", "dataset_label"),
            "evidence_count": crop_record.get("unique_image_count", 0),
            "symptoms": fields.get("symptoms", []),
            "affected_plant_parts": fields.get("affected_plant_parts", []),
            "possible_causes": fields.get("possible_causes", []),
            "prevention_annotation_excerpts": fields.get("prevention", []),
            "treatment_annotation_excerpts": fields.get("treatment_references", []),
            "verified_recommendations": {"prevention": [], "treatment": []},
            "annotations": crop_record.get("annotations", [])[:4],
            "source": entry.get("source"),
            "verification_status": "unverified_expert_annotation"}


def references(crop: str, supported_labels: list[str]) -> list[dict[str, Any]]:
    labels = {_norm(label) for label in supported_labels}
    registry = _ensure_loaded()
    result = []
    for entry in registry["entries"]:
        if _norm(entry.get("name", "")) not in labels:
            continue
        record = shared_record(crop, entry["name"], labels)
        if record:
            record["annotations"] = record["annotations"][:3]
            result.append(record)
    return sorted(result, key=lambda row: row["disease"].casefold())


def retrieve(crop: str, description: str, supported_labels: list[str],
             limit: int = 3) -> list[dict[str, Any]]:
    query = re.sub(r"\s+", " ", str(description or "")).strip()
    if len(re.findall(r"\w+", query)) < 3:
        return []
    _ensure_loaded()
    allowed = {_norm(label) for label in supported_labels}
    candidate_indices = [index for index, doc in enumerate(_documents)
                         if _norm(doc["crop"]) == _norm(crop) and _norm(doc["disease"]) in allowed]
    if not candidate_indices:
        return []
    with _lock:
        _make_index()
        word_query = _word_vectorizer.transform([query])
        char_query = _char_vectorizer.transform([query])
        word_scores = (_word_matrix[candidate_indices]
                       @ word_query.T).toarray().ravel()
        char_scores = (_char_matrix[candidate_indices]
                       @ char_query.T).toarray().ravel()
    best: dict[str, tuple[float, dict]] = {}
    for local_index, doc_index in enumerate(candidate_indices):
        doc = _documents[doc_index]
        key = _norm(doc["disease"])
        similarity = float(
            0.65 * word_scores[local_index] + 0.35 * char_scores[local_index])
        previous = best.get(key)
        if previous is None or similarity > previous[0]:
            record = shared_record(crop, doc["disease"], allowed)
            best[key] = (similarity, {"class": doc["disease"], "similarity_score": round(similarity, 6),
                                      "score_type": "tfidf_cosine_similarity_not_probability",
                                      "evidence": [{"text": doc["source_text"], "matched_field": doc["matched_field"],
                                                    "source": record.get("source") if record else None}],
                                      "knowledge": record,
                                      "verification_status": "unverified_expert_annotation"})
    ranked = [value[1] for value in sorted(
        best.values(), key=lambda value: value[0], reverse=True)]
    return ranked[:max(1, limit)]
