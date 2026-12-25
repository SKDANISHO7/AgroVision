"""Crop-gated, multi-task plant image screening backed by trained weights.

Disease labels are multi-label because a photograph may have more than one
expert diagnosis. Unavailable model states never fall back to sample results.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import HTTPException
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 10_000_000
MAX_PIXELS = 25_000_000
MIME_FORMATS = {"image/jpeg": {"JPEG"}, "image/jpg": {"JPEG"},
                "image/png": {"PNG"}, "image/webp": {"WEBP"}}
_model: Any = None
_metadata: dict[str, Any] | None = None
_model_error: str | None = None
_loaded_signature: tuple | None = None
_device: Any = None
_load_seconds: float | None = None
_model_lock = threading.RLock()
_registry_lock = threading.RLock()
_registry_cache: dict[str, tuple[tuple, dict[str, Any]]] = {}
_transform_cache: dict[tuple, Any] = {}
_image_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
_image_cache_lock = threading.RLock()
_image_inflight: dict[str, threading.Event] = {}
_image_cache_limit = 64
_DISEASE_MIN_VALIDATION_POSITIVES = 5
_DISEASE_MIN_VALIDATION_F1 = 0.20


def _paths() -> tuple[Path, Path]:
    model_path = Path(os.getenv("DISEASE_MODEL_PATH", str(
        ROOT / "models" / "disease_classifier.pt")))
    metadata_path = Path(os.getenv("DISEASE_MODEL_METADATA_PATH",
                                   str(ROOT / "models" / "disease_model_metadata.json")))
    return model_path, metadata_path


def _artifact_signature() -> tuple:
    model_path, metadata_path = _paths()
    signature: list[Any] = []
    for path in (model_path, metadata_path, _support_path("crops"), _support_path("diseases")):
        signature.extend([str(path.resolve()), path.stat().st_mtime_ns if path.is_file() else None,
                          path.stat().st_size if path.is_file() else None])
    return tuple(signature)


def _support_path(kind: str) -> Path:
    env = f"DISEASE_SUPPORTED_{kind.upper()}_PATH"
    return Path(os.getenv(env, str(ROOT / "models" / f"supported_{kind}.json")))


def _inference_thread_count() -> int:
    try:
        return max(1, min(32, int(os.getenv("DISEASE_INFERENCE_THREADS", "4"))))
    except (TypeError, ValueError):
        return 4


def _registry_names(kind: str) -> list[str]:
    data = _registry_data(kind)
    if not data:
        return []
    names = []
    seen = set()
    for item in data.get("items", []):
        name = item.get("name") if isinstance(item, dict) else item
        if isinstance(name, str) and name.strip() and _normalized(name) not in seen:
            name = " ".join(name.split())
            names.append(name)
            seen.add(_normalized(name))
    return names


def _registry_data(kind: str) -> dict[str, Any]:
    path = _support_path(kind)
    if not path.is_file():
        return {}
    signature = (str(path.resolve()),
                 path.stat().st_mtime_ns, path.stat().st_size)
    with _registry_lock:
        cached = _registry_cache.get(kind)
        if cached and cached[0] == signature:
            return cached[1]
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data.get("items"), list):
            raise ValueError(
                f"Supported {kind} registry must contain an items array.")
        _registry_cache[kind] = (signature, data)
        return data


def _decode_image(filename: str | None, content_type: str | None, body: bytes):
    if not body:
        raise HTTPException(400, "The uploaded image is empty.")
    if len(body) > MAX_BYTES:
        raise HTTPException(413, "Image must be no larger than 10 MB.")
    mime = (content_type or "").split(";")[0].strip().lower()
    if mime not in MIME_FORMATS:
        raise HTTPException(415, "Upload a JPG, JPEG, PNG, or WebP image.")
    suffix = Path(filename or "").suffix.lower()
    expected_suffix = {".jpg": "JPEG", ".jpeg": "JPEG",
                       ".png": "PNG", ".webp": "WEBP"}
    if suffix and suffix not in expected_suffix:
        raise HTTPException(
            415, "The file extension must match a supported image format.")
    try:
        with Image.open(io.BytesIO(body)) as source:
            image_format = source.format
            width, height = source.size
        if image_format not in MIME_FORMATS[mime] or (suffix and expected_suffix[suffix] != image_format):
            raise HTTPException(
                415, "Image content does not match its file type.")
        if width < 128 or height < 128:
            raise HTTPException(
                422, "Image resolution is too small; use an image at least 128 × 128 pixels.")
        if width * height > MAX_PIXELS:
            raise HTTPException(
                413, "Image resolution exceeds the 25 megapixel limit.")
        with Image.open(io.BytesIO(body)) as source:
            source.load()
            decoded = ImageOps.exif_transpose(source).convert("RGB")
            decoded.load()
        return {"format": image_format, "width": width, "height": height}, decoded
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            422, "The uploaded file is not a valid, readable image.") from exc


def validate_image(filename: str | None, content_type: str | None, body: bytes) -> dict[str, Any]:
    image_info, _ = _decode_image(filename, content_type, body)
    return image_info


def _image_quality_for_image(decoded: Image.Image) -> dict[str, Any]:
    """Conservative technical checks; plant/leaf validity is model-gated."""
    image = np.asarray(decoded.resize((224, 224)), dtype=np.float32)
    luma = image[..., 0] * .2126 + \
        image[..., 1] * .7152 + image[..., 2] * .0722
    laplacian = (np.roll(luma, 1, axis=0) + np.roll(luma, -1, axis=0) +
                 np.roll(luma, 1, axis=1) + np.roll(luma, -1, axis=1) - 4 * luma)
    blur_score = float(laplacian.var())
    mean_luma = float(luma.mean())
    clipped_pct = float(np.mean((luma <= 3) | (luma >= 252)) * 100)
    warnings = []
    if blur_score < 2.0:
        warnings.append(
            "The image appears severely out of focus. Retake it with the leaf in focus.")
    if mean_luma < 18:
        warnings.append(
            "The image is very dark. Retake it in brighter, even light.")
    elif mean_luma > 242:
        warnings.append(
            "The image is strongly overexposed. Avoid direct glare and retake it.")
    if clipped_pct > 70:
        warnings.append(
            "Most image pixels are clipped to black or white; retake with better exposure.")
    return {"blur_score": round(blur_score, 2), "mean_luminance": round(mean_luma, 2),
            "clipped_pixels_percent": round(clipped_pct, 2), "warnings": warnings,
            "plant_presence_check": "crop_model_proxy_no_dedicated_non_plant_detector"}


def image_quality(body: bytes) -> dict[str, Any]:
    with Image.open(io.BytesIO(body)) as source:
        source.load()
        decoded = ImageOps.exif_transpose(source).convert("RGB")
    return _image_quality_for_image(decoded)


def _build_model(architecture: str, crop_count: int, disease_count: int):
    import torch  # noqa: F401
    from torch import nn
    from torchvision import models

    if architecture == "mobilenet_v3_small":
        backbone = models.mobilenet_v3_small(weights=None)
        features, pool, embedding_size = backbone.features, nn.AdaptiveAvgPool2d(
            (1, 1)), backbone.classifier[0].in_features
    elif architecture == "efficientnet_b0":
        backbone = models.efficientnet_b0(weights=None)
        features, pool, embedding_size = backbone.features, backbone.avgpool, backbone.classifier[-1].in_features
    elif architecture == "resnet50":
        backbone = models.resnet50(weights=None)
        features, pool, embedding_size = nn.Sequential(
            *list(backbone.children())[:-2]), nn.AdaptiveAvgPool2d((1, 1)), backbone.fc.in_features
    else:
        raise ValueError(
            f"Unsupported disease model architecture: {architecture}")

    class MultiTaskModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.features, self.pool = features, pool
            self.crop_head = nn.Linear(embedding_size, crop_count)
            self.disease_head = nn.Linear(embedding_size, disease_count)

        def forward(self, images):
            hidden = self.pool(self.features(images)).flatten(1)
            return self.crop_head(hidden), self.disease_head(hidden)

    return MultiTaskModel()


def _load_model() -> tuple[Any, dict[str, Any]]:
    with _model_lock:
        return _load_model_once()


def _load_model_once() -> tuple[Any, dict[str, Any]]:
    global _model, _metadata, _model_error, _loaded_signature, _device, _load_seconds
    started = time.perf_counter()
    model_path, metadata_path = _paths()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained disease model weights are missing: {model_path.name}")
    if not metadata_path.is_file():
        legacy = model_path.with_suffix(".json")
        if legacy.is_file():
            raise ValueError(
                "The configured weights are a legacy single-label model. Retrain the DigiGreen crop-and-disease model before predictions can be enabled.")
        raise FileNotFoundError(
            f"Disease model metadata is missing: {metadata_path.name}")
    signature = _artifact_signature()
    if _model is not None and _metadata is not None and signature == _loaded_signature:
        return _model, _metadata
    # A replacement/deployment may fix a previously failed load without restarting the worker.
    _model, _metadata, _model_error, _loaded_signature, _device, _load_seconds = None, None, None, None, None, None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    crop_classes, disease_classes = metadata.get(
        "crop_classes"), metadata.get("disease_classes")
    provenance = metadata.get("dataset_provenance") or {}
    evaluation = metadata.get("evaluation") or {}
    split = metadata.get("split") or {}
    if metadata.get("model_type") != "multitask_crop_and_multilabel_disease":
        raise ValueError(
            "Model metadata is not for the crop-gated multi-label disease pipeline.")
    if not isinstance(crop_classes, list) or len(crop_classes) < 2 or not isinstance(disease_classes, list) or len(disease_classes) < 2:
        raise ValueError(
            "Model metadata must contain at least two supported crop and disease labels.")
    if not provenance.get("source") or not provenance.get("license") or int(split.get("test", 0)) < 1:
        raise ValueError(
            "Model metadata must include dataset provenance and an image-level held-out test split.")
    if not isinstance(evaluation.get("crop"), dict) or not isinstance(evaluation.get("disease"), dict):
        raise ValueError(
            "Model metadata is missing separate crop and multi-label disease evaluation metrics.")
    for kind, labels in (("crops", crop_classes), ("diseases", disease_classes)):
        registry_labels = _registry_names(kind)
        if registry_labels and [_normalized(name) for name in registry_labels] != [_normalized(name) for name in labels]:
            raise ValueError(
                f"models/supported_{kind}.json does not match the model metadata registry.")
    architecture = metadata.get("architecture")
    model = _build_model(architecture, len(crop_classes), len(disease_classes))
    import torch
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    configured_threads = _inference_thread_count()
    torch.set_num_threads(configured_threads)
    target_device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = model.to(target_device)
    except (RuntimeError, MemoryError):
        if target_device.type != "cuda":
            raise
        target_device = torch.device("cpu")
        model = model.to(target_device)
    with _image_cache_lock:
        if _loaded_signature != signature:
            _image_cache.clear()
    _model, _metadata, _loaded_signature = model, metadata, signature
    _device = target_device
    _load_seconds = time.perf_counter() - started
    return model, metadata


def _dependency_status() -> dict[str, Any]:
    try:
        import torch
        import torchvision
        try:
            import cv2
            cv_version = cv2.__version__
        except Exception:
            # Optional: image quality checks use Pillow and NumPy.
            cv_version = None
        return {"torch_installed": True, "torch_version": torch.__version__,
                "torchvision_installed": True, "torchvision_version": torchvision.__version__,
                "pillow_installed": True, "numpy_installed": True,
                "opencv_installed": cv_version is not None, "opencv_version": cv_version,
                "import_error": None}
    except Exception as exc:
        return {"torch_installed": False, "torch_version": None,
                "torchvision_installed": False, "torchvision_version": None,
                "pillow_installed": True, "numpy_installed": True,
                "opencv_installed": False, "opencv_version": None,
                "import_error": str(exc)}


def supported_crop_catalog() -> list[dict[str, Any]]:
    payload = _registry_data("crops")
    if payload:
        items = payload.get("items", [])
        names: dict[str, dict[str, Any]] = {}
        for item in items:
            raw_name = item.get("name") if isinstance(item, dict) else item
            if not isinstance(raw_name, str) or not raw_name.strip():
                continue
            name = " ".join(raw_name.split())
            key = _normalized(name)
            names.setdefault(key, {"name": name, "unique_image_count": item.get("unique_image_count", 0)
                                   if isinstance(item, dict) else 0})
        return sorted(names.values(), key=lambda item: item["name"].casefold())
    try:
        _, metadata = _load_model()
        return [{"name": name, "unique_image_count": 0} for name in metadata.get("crop_classes", [])]
    except Exception:
        return []


def dataset_crop_catalog() -> list[dict[str, Any]]:
    """All observed DigiGreen crops, clearly separated from disease support."""
    path = ROOT / "reports" / "digigreen_full_class_audit.json"
    try:
        audit = json.loads(path.read_text(encoding="utf-8"))
        _, metadata = _load_model()
        trained = {_normalized(name)
                   for name in metadata.get("crop_classes", [])}
        return [{"name": row["canonical_name"],
                 "unique_image_count": row["unique_images"],
                 "disease_model_available": _normalized(row["canonical_name"]) in trained,
                 "support_status": "trained" if _normalized(row["canonical_name"]) in trained else "insufficient_images"}
                for row in audit.get("crop_classes", [])]
    except Exception:
        return [{**item, "disease_model_available": True, "support_status": "trained"}
                for item in supported_crop_catalog()]


def supported_disease_catalog() -> list[dict[str, Any]]:
    payload = _registry_data("diseases")
    if payload:
        items = payload.get("items", [])
        names: dict[str, dict[str, Any]] = {}
        for item in items:
            raw_name = item.get("name") if isinstance(item, dict) else item
            if not isinstance(raw_name, str) or not raw_name.strip():
                continue
            name = " ".join(raw_name.split())
            names.setdefault(_normalized(name), item if isinstance(
                item, dict) else {"name": name})
        return sorted(names.values(), key=lambda item: item["name"].casefold())
    try:
        _, metadata = _load_model()
        return [{"name": name} for name in metadata.get("disease_classes", [])]
    except Exception:
        return []


def disease_status() -> dict[str, Any]:
    global _model, _metadata, _model_error, _loaded_signature, _device
    model_path, metadata_path = _paths()
    weights_available, metadata_available = model_path.is_file(), metadata_path.is_file()
    legacy_metadata = model_path.with_suffix(".json").is_file()
    loaded = False
    if weights_available and metadata_available:
        try:
            _load_model()
            loaded = True
        except Exception as exc:
            _model_error = str(exc)
    else:
        _model, _metadata, _loaded_signature, _model_error, _device = None, None, None, None, None
    reason = None
    if not weights_available:
        reason = "Trained model weights are missing."
    elif not metadata_available:
        reason = "The DigiGreen crop-gated model metadata is missing." if legacy_metadata else "Trained model metadata is missing."
    elif not loaded:
        reason = _model_error or "The configured model did not load."
    metadata = _metadata or {}
    crops = supported_crop_catalog()
    labels = supported_disease_catalog()
    try:
        from .disease_knowledge import status as knowledge_status
        knowledge = knowledge_status()
    except Exception as exc:
        knowledge = {"available": False, "reason": str(exc), "entry_count": 0}
    crop_recognition = {"available": False, "classes": 0, "test_accuracy": None,
                        "test_images": 0, "held_out_classes": 0}
    crop_recognition_path = ROOT / "models" / "crop_recognition_74_metadata.json"
    if crop_recognition_path.is_file():
        try:
            crop_meta = json.loads(crop_recognition_path.read_text(encoding="utf-8"))
            crop_eval = crop_meta.get("evaluation") or {}
            crop_recognition = {"available": True, "model": crop_meta.get("model"),
                                "model_version": crop_meta.get("model_version"),
                                "classes": len(crop_meta.get("classes", [])),
                                "test_accuracy": crop_eval.get("accuracy"),
                                "test_images": crop_eval.get("test_images", 0),
                                "held_out_classes": sum(item.get("status") == "held_out"
                                                         for item in crop_eval.get("per_crop", {}).values())}
        except (OSError, ValueError, TypeError):
            pass
    return {"domain": "plant_disease", "available": loaded, "ready_for_inference": loaded,
            "description_available": bool(knowledge.get("available") and labels and crops),
            "dependencies": _dependency_status(), "configured": weights_available and metadata_available,
            "weights_available": weights_available, "metadata_available": metadata_available,
            "model_loaded": _model is not None, "model_path": str(model_path),
            "metadata_path": str(metadata_path), "model_version": metadata.get("model_version"),
            "architecture": metadata.get("architecture"),
            "supported_crops": [item["name"] for item in crops],
            "supported_diseases": [item["name"] for item in labels],
            "device": str(_device) if _device is not None else None,
            "inference_threads": _inference_thread_count(),
            "model_load_seconds": round(_load_seconds, 3) if _load_seconds is not None else None,
            "disease_knowledge": knowledge,
            "crop_recognition": crop_recognition,
            "evaluation": metadata.get("evaluation"), "split": metadata.get("split"),
            "reason": reason, "last_load_error": _model_error,
            "dataset_provenance": metadata.get("dataset_provenance")}


def _normalized(value: str) -> str:
    return " ".join(value.casefold().strip().split())


def _cached_transform(metadata: dict[str, Any]):
    from torchvision import transforms
    size = int(metadata.get("image_size", 224))
    normal = metadata.get("normalization", {})
    mean = tuple(normal.get("mean", [.485, .456, .406]))
    std = tuple(normal.get("std", [.229, .224, .225]))
    key = (size, mean, std)
    if key not in _transform_cache:
        _transform_cache[key] = transforms.Compose([
            transforms.Resize((size, size)), transforms.ToTensor(),
            transforms.Normalize(mean, std)])
    return _transform_cache[key]


def _predict_image_uncached(filename: str | None, content_type: str | None, body: bytes,
                            selected_crop: str | None = None) -> dict[str, Any]:
    image_info, decoded_image = _decode_image(filename, content_type, body)
    quality = _image_quality_for_image(decoded_image)
    base = {"available": False, "filename": filename, "bytes_received": len(body),
            "image": image_info, "image_quality": quality, "domain": "plant_disease",
            "diagnosis": None, "predictions": [], "synthetic": False}
    if not selected_crop or not selected_crop.strip():
        raise HTTPException(
            422, "Select the crop shown in the photograph before analysis.")
    try:
        model, metadata = _load_model()
    except Exception as exc:
        global _model_error
        _model_error = str(exc)
        return base | {"selected_crop": selected_crop,
                       "message": "Disease inference is unavailable until a trained DigiGreen crop-and-disease model loads.",
                       "reason": "model_not_ready", "detail": str(exc)}

    crop_names = metadata["crop_classes"]
    disease_names = metadata["disease_classes"]
    crop_index = {_normalized(name): index for index,
                  name in enumerate(crop_names)}
    selected_key = _normalized(selected_crop)
    if selected_key not in crop_index:
        count = next((item["unique_image_count"] for item in dataset_crop_catalog()
                      if _normalized(item["name"]) == selected_key), 0)
        return base | {"selected_crop": selected_crop, "detected_crop": None,
                       "crop_confidence": None, "disease_model_available": False,
                       "diagnosis": None, "predictions": [], "candidate_predictions": [],
                       "result_status": "unsupported_crop",
                       "unique_training_images": count,
                       "message": f"Disease model not sufficiently trained for {selected_crop}.",
                       "reason": "insufficient_training_data"}
    if quality["warnings"]:
        return base | {"selected_crop": selected_crop, "message": quality["warnings"][0],
                       "reason": "image_quality_rejected"}
    try:
        import torch
        preprocess = _cached_transform(metadata)
        tensor = preprocess(decoded_image).unsqueeze(0)
        tensor = tensor.to(_device if _device is not None else "cpu")
        with torch.inference_mode():
            crop_logits, disease_logits = model(tensor)
            crop_scores = torch.softmax(crop_logits[0], dim=0).cpu().tolist()
            disease_scores = torch.sigmoid(disease_logits[0]).cpu().tolist()
        detected_index = int(np.argmax(crop_scores))
        detected_crop = crop_names[detected_index]
        crop_score = float(crop_scores[detected_index])
        score_type = "uncalibrated_softmax_model_score"
        crop_threshold = float(metadata.get("crop_confidence_threshold", .65))
        mismatch = _normalized(detected_crop) != selected_key
        crop_disease_map = metadata.get("disease_crop_map") or {}
        compatible = {_normalized(value)
                      for value in crop_disease_map.get(selected_crop, [])}
        compatible &= {_normalized(name) for name in disease_names}
        if not compatible:
            return base | {"selected_crop": selected_crop, "detected_crop": None,
                           "crop_confidence": None, "disease_model_available": False,
                           "diagnosis": None, "predictions": [], "candidate_predictions": [],
                           "result_status": "unsupported_crop_disease_labels",
                           "message": f"Disease labels are not sufficiently supported for {selected_crop}.",
                           "reason": "unsupported_crop_disease_labels",
                           "model_version": metadata.get("model_version")}
        thresholds = metadata.get(
            "disease_thresholds") or [.5] * len(disease_names)
        validation_details = metadata.get("disease_threshold_validation") or {}
        scored = []
        for index, disease in enumerate(disease_names):
            if compatible and _normalized(disease) not in compatible:
                continue
            score = float(disease_scores[index])
            cutoff = float(thresholds[index]) if index < len(
                thresholds) else .5
            validation = validation_details.get(disease, {})
            validation_positives = int(validation.get("validation_positive_count", 0))
            validation_f1 = validation.get("validation_f1")
            validation_supported = (
                validation_positives >= _DISEASE_MIN_VALIDATION_POSITIVES
                and validation_f1 is not None
                and float(validation_f1) >= _DISEASE_MIN_VALIDATION_F1)
            score_passed = score >= cutoff
            accepted_label = score_passed and validation_supported
            if not score_passed:
                rejection_reason = "below_existing_validation_selected_threshold"
            elif not validation_supported:
                rejection_reason = "insufficient_validation_evidence"
            else:
                rejection_reason = None
            scored.append({"class": disease, "confidence": round(score, 6),
                           "threshold": round(cutoff, 6), "accepted": accepted_label,
                           "rejection_reason": rejection_reason,
                           "validation_positive_count": validation_positives,
                           "validation_f1": (round(float(validation_f1), 6)
                                             if validation_f1 is not None else None),
                           "score_type": "sigmoid_multilabel_model_score",
                           "score_is_probability": False,
                           "threshold_source": "existing_validation_selected_per_label_threshold_plus_minimum_validation_evidence"})
        scored.sort(key=lambda item: item["confidence"], reverse=True)
        accepted = [item for item in scored if item["accepted"]]
        accepted.sort(key=lambda item: item["confidence"], reverse=True)
        predictions = accepted[:3]
        candidates = [item for item in scored if not item["accepted"]][:3]
        try:
            from .disease_knowledge import shared_record
            for item in predictions + candidates:
                item["knowledge"] = shared_record(selected_crop, item["class"],
                                                  {_normalized(name) for name in disease_names})
        except Exception:
            # Inference remains available if the optional annotation registry
            # is missing; status and description APIs report that separately.
            pass
        details = metadata.get("disease_annotation_context") or {}
        selected_details = {item["class"]: details.get(item["class"]) for item in predictions
                            if item["class"] in details}
        mismatch_warning = (f"The disease model's crop head detected {detected_crop} ({crop_score:.1%}), while you selected {selected_crop}. Results below are routed using your selected crop."
                            if mismatch else None)
        if not accepted:
            return base | {"available": True, "selected_crop": selected_crop,
                           "detected_crop": detected_crop, "crop_confidence": round(crop_score, 6),
                           "crop_score_type": score_type, "diagnosis": "Unknown / uncertain",
                           "predictions": [], "candidate_predictions": candidates,
                           "result_status": "uncertain", "reason": "disease_uncertain",
                           "message": mismatch_warning or "No crop-specific disease label met its existing validation-selected acceptance threshold. This result is uncertain; the displayed candidates are not diagnoses.",
                           "crop_mismatch_warning": mismatch_warning,
                           "disease_model_available": True,
                           "model_version": metadata.get("model_version"),
                           "disease_annotation_context": selected_details,
                           "uncertainty_note": "Candidate scores are sigmoid model outputs, not calibrated probabilities. A candidate is not a diagnosis unless it clears its unchanged validation-selected score threshold and has at least 5 validation positives with validation F1 of at least 0.20."}
        accepted_names = {_normalized(item["class"]) for item in accepted}
        has_healthy = _normalized("Healthy") in accepted_names
        has_disease = any(name != _normalized("Healthy") for name in accepted_names)
        mixed_evidence = has_healthy and has_disease
        result_status = ("mixed_evidence_uncertain" if mixed_evidence else
                         "healthy" if has_healthy else "disease_detected")
        diagnosis = "Unknown / uncertain" if mixed_evidence else predictions[0]["class"]
        return base | {"available": True, "selected_crop": selected_crop,
                       "detected_crop": detected_crop, "crop_confidence": round(crop_score, 6),
                       "crop_score_type": score_type,
                       "diagnosis": diagnosis, "predictions": predictions,
                       "candidate_predictions": candidates,
                       "result_status": result_status,
                       "additional_diagnoses": [item["class"] for item in accepted[3:]],
                       "disease_annotation_context": selected_details,
                       "model_version": metadata.get("model_version"),
                       "evaluation": metadata.get("evaluation"),
                       "message": mismatch_warning or "Image screening result based on multiple expert-annotated examples. Confirm with a qualified agronomist.",
                       "crop_mismatch_warning": mismatch_warning,
                       "disease_model_available": True,
                       "guidance_note": "Training-set annotation examples are not treatment instructions. Verified treatment and prevention guidance is only shown when separately cited.",
                       "uncertainty_note": ("Healthy and disease labels both exceeded their thresholds; treat this as conflicting evidence, not a diagnosis." if mixed_evidence else "Scores are model outputs, not calibrated probabilities; unsupported photographs may still receive a high score.")}
    except Exception as exc:
        return base | {"selected_crop": selected_crop, "message": "Plant image inference failed.",
                       "reason": "inference_failed", "detail": str(exc)}


def predict_image(filename: str | None, content_type: str | None, body: bytes,
                  selected_crop: str | None = None) -> dict[str, Any]:
    """Run cached inference and coalesce simultaneous identical uploads."""
    if not selected_crop or not selected_crop.strip():
        return _predict_image_uncached(filename, content_type, body, selected_crop)
    suffix = Path(filename or "").suffix.casefold()
    key = hashlib.sha256(body).hexdigest() + "|" + _normalized(selected_crop) + "|" + \
        (content_type or "").casefold() + "|" + \
        suffix + "|" + repr(_artifact_signature())
    with _image_cache_lock:
        cached = _image_cache.get(key)
        if cached is not None:
            _image_cache.move_to_end(key)
            result = json.loads(json.dumps(cached))
            result["filename"] = filename
            return result
        event = _image_inflight.get(key)
        owner = event is None
        if owner:
            event = threading.Event()
            _image_inflight[key] = event
    if not owner:
        event.wait(timeout=90)
        with _image_cache_lock:
            cached = _image_cache.get(key)
            if cached is not None:
                _image_cache.move_to_end(key)
                result = json.loads(json.dumps(cached))
                result["filename"] = filename
                return result
    try:
        result = _predict_image_uncached(
            filename, content_type, body, selected_crop)
        if result.get("available") and result.get("reason") not in {"inference_failed", "model_not_ready"}:
            with _image_cache_lock:
                _image_cache[key] = result
                _image_cache.move_to_end(key)
                while len(_image_cache) > _image_cache_limit:
                    _image_cache.popitem(last=False)
        return result
    finally:
        if owner:
            with _image_cache_lock:
                _image_inflight.pop(key, None)
                event.set()


def predict_description(crop: str, description: str) -> dict[str, Any]:
    """Rank source-note matches for user-entered symptoms, without diagnosis claims."""
    from . import disease_knowledge

    crop = " ".join(str(crop or "").split())
    description = " ".join(str(description or "").split())
    base = {"available": False, "mode": "description", "selected_crop": crop,
            "diagnosis": None, "predictions": [], "synthetic": False,
            "verification_status": "unverified_expert_annotation"}
    if not crop:
        raise HTTPException(422, "Select a supported crop first.")
    if len(description) < 10 or len(re.findall(r"\w+", description)) < 3:
        raise HTTPException(
            422, "Describe at least three symptom words in 10 or more characters.")
    crops = supported_crop_catalog()
    matched_crop = next((item["name"] for item in crops if _normalized(
        item["name"]) == _normalized(crop)), None)
    if not matched_crop:
        return base | {"reason": "unsupported_crop", "supported_crops": [item["name"] for item in crops],
                       "message": f"{crop} is not in the supported crop registry."}
    labels = [item["name"] for item in supported_disease_catalog()]
    kb_status = disease_knowledge.status()
    if not kb_status.get("available"):
        return base | {"reason": "knowledge_unavailable", "message": kb_status.get("reason"),
                       "uncertainty_note": "No symptom matches are generated without the attributed annotation registry."}
    try:
        matches = disease_knowledge.retrieve(
            matched_crop, description, labels, limit=3)
    except Exception as exc:
        return base | {"reason": "retrieval_failed", "message": "Disease-note retrieval is unavailable.",
                       "detail": str(exc)}
    if not matches:
        return base | {"available": True, "reason": "no_crop_evidence",
                       "message": f"No supported disease annotations are available for {matched_crop}.",
                       "uncertainty_note": "This is not a diagnosis; the registry has no crop-specific evidence for this request."}
    best = float(matches[0]["similarity_score"])
    if best < disease_knowledge.MIN_SIMILARITY:
        return base | {"available": True, "reason": "insufficient_evidence", "status": "inconclusive",
                       "maximum_similarity": round(best, 6), "predictions": [],
                       "message": "No sufficiently close crop-specific annotation was found. Add visible symptoms or consult an agricultural expert.",
                       "retrieval": {"method": "TF-IDF word and character n-gram cosine similarity",
                                     "minimum_similarity": disease_knowledge.MIN_SIMILARITY,
                                     "score_is_probability": False},
                       "source": kb_status.get("source"),
                       "uncertainty_note": "Text similarity is a ranking score, not a calibrated probability or confirmed diagnosis."}
    returned = [item for item in matches if item["similarity_score"]
                >= disease_knowledge.MIN_SIMILARITY]
    return base | {"available": True, "status": "evidence_match", "reason": None,
                   "diagnosis": returned[0]["class"], "predictions": returned,
                   "message": "These are the closest crop-specific expert annotation notes, not a diagnosis.",
                   "retrieval": {"method": "TF-IDF word and character n-gram cosine similarity",
                                 "minimum_similarity": disease_knowledge.MIN_SIMILARITY,
                                 "score_is_probability": False},
                   "source": kb_status.get("source"),
                   "uncertainty_note": "Similarity scores are not probabilities. DigiGreen notes are unverified references; confirm findings with an agricultural expert."}
