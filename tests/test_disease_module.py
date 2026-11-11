"""Regression coverage for the trained disease module and description retrieval."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]


def _metadata_and_rows():
    metadata = json.loads((ROOT / "models" / "disease_model_metadata.json").read_text(encoding="utf-8"))
    with (ROOT / "data" / "processed" / "cleaned_annotations.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return metadata, rows


def _heldout(metadata, rows, crop=None):
    test_ids = set(metadata["split"]["test_image_ids"])
    for row in rows:
        if row["image_id"] in test_ids and row["canonical_crop"] in metadata["crop_classes"]:
            if crop is None or row["canonical_crop"].casefold() == crop.casefold():
                path = ROOT / "data" / "plant_disease" / "digigreen" / row["image_path"]
                if path.is_file():
                    return row, path
    return None, None


def test_disease_status_and_crop_registry_match_the_loaded_model():
    from backend import app as api

    status = api.disease_model_status()
    crops = api.disease_crops()
    metadata, _ = _metadata_and_rows()
    names = [item["name"] for item in crops["crops"]]
    assert status["available"] is True
    assert status["ready_for_inference"] is True
    assert status["architecture"] == metadata["architecture"] == "efficientnet_b0"
    assert status["device"] in {"cpu", "cuda"}
    assert status["description_available"] is True
    assert len(names) == len(set(name.casefold() for name in names)) == 74
    trained = {item["name"].casefold() for item in crops["crops"] if item["disease_model_available"]}
    assert trained == {name.casefold() for name in metadata["crop_classes"]}
    assert crops["disease_model_crop_count"] == 26
    assert len(status["supported_diseases"]) == 28


def test_shared_knowledge_is_attributed_and_not_the_synthetic_disease_table():
    from backend import app as api

    references = api.disease_supported_labels("Tomato")
    assert references["available"] is True
    early_blight = next(row for row in references["records"] if row["disease"] == "Early Blight")
    assert early_blight["source"]["url"].startswith("https://huggingface.co/datasets/")
    assert early_blight["verification_status"] == "unverified_expert_annotation"
    assert early_blight["symptoms"]
    assert early_blight["verified_recommendations"] == {"prevention": [], "treatment": []}
    assert all(row.get("verification_status") != "synthetic" for row in api.disease_info("Tomato"))


def test_description_retrieval_ranks_crop_specific_evidence_and_rejects_irrelevant_text():
    from backend.disease import predict_description

    examples = [
        ("Tomato", "Dark brown spots with concentric rings and a yellow margin are appearing on lower leaves.", "Early Blight"),
        ("Potato", "Water-soaked spots spread across potato leaves and turn dark brown.", "Late Blight"),
        ("Chilli", "Upward leaf curling and puckering, small thick leaves, swollen veins and stunted plants.", "Leaf Curl Virus"),
    ]
    for crop, description, expected in examples:
        result = predict_description(crop, description)
        assert result["available"] is True
        assert result["status"] == "evidence_match"
        assert result["diagnosis"] == expected
        assert result["predictions"]
        assert result["predictions"][0]["score_type"] == "tfidf_cosine_similarity_not_probability"
        assert result["predictions"][0]["evidence"][0]["text"]
        assert result["predictions"][0]["knowledge"]["source"]["license"] == "CC-BY-4.0"
        assert result["retrieval"]["score_is_probability"] is False

    irrelevant = predict_description("Tomato", "I enjoy blue oceans and old cars.")
    assert irrelevant["status"] == "inconclusive"
    assert irrelevant["reason"] == "insufficient_evidence"
    assert irrelevant["predictions"] == []


def test_description_validation_and_unsupported_crop():
    from backend.disease import predict_description

    with pytest.raises(HTTPException) as exc:
        predict_description("Tomato", "")
    assert exc.value.status_code == 422
    unsupported = predict_description("Dragon fruit", "Leaves have several large dark spots and are drying.")
    assert unsupported["reason"] == "unsupported_crop"


def test_real_heldout_image_handler_core_and_duplicate_inference_cache(monkeypatch):
    from backend import app as api
    from backend import disease

    metadata, rows = _metadata_and_rows()
    row, path = _heldout(metadata, rows)
    assert row and path
    body = path.read_bytes()
    calls = []
    original = disease._predict_image_uncached

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    with disease._image_cache_lock:
        disease._image_cache.clear()
    monkeypatch.setattr(disease, "_predict_image_uncached", counted)

    # Exercise the synchronous inference service used by the multipart route.
    # The managed Windows sandbox blocks asyncio's loopback self-pipe, so an
    # in-process ASGI request cannot be started here; route registration is
    # checked independently below.
    first = api.image_upload_result(path.name, "image/jpeg", body,
                                    row["canonical_crop"])
    second = api.image_upload_result(path.name, "image/jpeg", body,
                                     row["canonical_crop"])
    assert first["synthetic"] is False
    assert first["selected_crop"] == row["canonical_crop"]
    assert first.get("reason") in {None, "crop_uncertain", "crop_mismatch", "disease_uncertain"}
    assert second == first
    assert len(calls) == 1


def test_image_mismatch_uses_a_real_heldout_photo():
    from backend.disease import predict_image

    metadata, rows = _metadata_and_rows()
    confident = None
    threshold = float(metadata["crop_confidence_threshold"])
    for row in rows:
        if row["image_id"] not in set(metadata["split"]["test_image_ids"]):
            continue
        if row["canonical_crop"] not in metadata["crop_classes"]:
            continue
        path = ROOT / "data" / "plant_disease" / "digigreen" / row["image_path"]
        result = predict_image(path.name, "image/jpeg", path.read_bytes(), row["canonical_crop"])
        if result.get("detected_crop") == row["canonical_crop"] and result.get("crop_confidence", 0) >= threshold:
            confident = (row, path)
            break
    if not confident:
        pytest.skip("No high-confidence correctly crop-gated held-out photo was found in this run.")
    row, path = confident
    wrong_crop = next(name for name in metadata["crop_classes"] if name.casefold() != row["canonical_crop"].casefold())
    result = predict_image(path.name, "image/jpeg", path.read_bytes(), wrong_crop)
    assert result["selected_crop"] == wrong_crop
    assert result["crop_mismatch_warning"]
    assert result["disease_model_available"] is True


def test_rare_crop_returns_insufficient_training_instead_of_prediction():
    from backend.disease import dataset_crop_catalog, predict_image
    metadata, rows = _metadata_and_rows()
    _, path = _heldout(metadata, rows)
    rare = next(item for item in dataset_crop_catalog() if not item["disease_model_available"])
    result = predict_image(path.name, "image/jpeg", path.read_bytes(), rare["name"])
    assert result["reason"] == "insufficient_training_data"
    assert result["disease_model_available"] is False
    assert result["diagnosis"] is None and result["predictions"] == []


def test_trained_mobile_crop_recognizer_covers_74_dataset_labels():
    from PIL import Image
    from backend.crop_recognition import recognize_crop

    metadata, rows = _metadata_and_rows()
    row, path = _heldout(metadata, rows)
    recognizer_metadata = json.loads((ROOT / "models" / "crop_recognition_74_metadata.json").read_text(encoding="utf-8"))
    assert len(recognizer_metadata["classes"]) == 74
    with Image.open(path) as image:
        result = recognize_crop(image)
    assert result["available"] is True
    assert result["recognizer"] == "digigreen_74_class_mobilenet_v3_small"
    assert all(item["crop"] in recognizer_metadata["classes"] for item in result["predictions"])
    assert all(0 <= item["confidence"] <= 1 for item in result["predictions"])


def test_disease_api_routes_and_frontend_share_the_new_contract():
    from backend import app as api

    route_paths = {route.path for route in api.app.routes}
    expected = {
        "/api/disease/status", "/api/disease/crops", "/api/disease/supported-labels",
        "/api/disease/predict", "/api/disease/predict-image", "/api/disease/predict-description",
        "/api/disease/recognize-crop",
    }
    assert expected <= route_paths
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    for token in ("/disease/crops", "/disease/predict-image", "/disease/predict-description",
                  "/disease/supported-labels", "diseaseCropSearch", "data-disease-mode"):
        assert token in html
    assert "data_type" not in html[html.find("'Disease Detection'"):html.find("'Weather & Climate'")]
