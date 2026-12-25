"""DigiGreen crop suggestions, with a conservative cached ImageNet fallback."""
from __future__ import annotations
import re
from functools import lru_cache
from pathlib import Path
from PIL import Image
import torch
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
# These are conservative display heuristics, not calibrated confidence cutoffs.
# Even a prediction above both heuristics remains an unverified suggestion.
WEAK_SCORE_FLOOR = 0.50
WEAK_MARGIN_FLOOR = 0.15
# Only exact names and conservative, explicit synonyms are permitted.
ALIASES = {"head cabbage": "Cabbage", "bell pepper": "Capsicum",
           "pepper": "Capsicum", "mashed potato": "Potato",
           "acorn squash": "Squash", "spaghetti squash": "Squash",
           "butternut squash": "Squash"}
def norm(value): return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()

@lru_cache(maxsize=1)
def load_recognizer():
    trained_path = ROOT / "models" / "crop_recognition_74.pt"
    metadata_path = ROOT / "models" / "crop_recognition_74_metadata.json"
    if trained_path.is_file() and metadata_path.is_file():
        metadata = __import__("json").loads(metadata_path.read_text(encoding="utf-8"))
        names = metadata["classes"]
        model = mobilenet_v3_small(weights=None)
        model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(names))
        model.load_state_dict(torch.load(trained_path, map_location="cpu", weights_only=True), strict=True)
        model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try: model = model.to(device)
        except (RuntimeError, MemoryError): device = torch.device("cpu"); model = model.to(device)
        mean, std = metadata["normalization"]["mean"], metadata["normalization"]["std"]
        transform = transforms.Compose([transforms.Resize((metadata["image_size"], metadata["image_size"])), transforms.ToTensor(), transforms.Normalize(mean, std)])
        return model, transform, names, device, "digigreen_74_class_mobilenet_v3_small"
    weights = MobileNet_V3_Small_Weights.DEFAULT
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    if not checkpoint.is_file():
        raise FileNotFoundError("Cached MobileNetV3 Small weights are unavailable; no download was attempted.")
    model = mobilenet_v3_small(weights=weights).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try: model = model.to(device)
    except (RuntimeError, MemoryError): device=torch.device("cpu"); model=model.to(device)
    return model, weights.transforms(), weights.meta["categories"], device, "imagenet_mobilenet_v3_small"

def recognize_crop(image: Image.Image) -> dict:
    model, transform, categories, device, version = load_recognizer()
    if version == "digigreen_74_class_mobilenet_v3_small":
        x = transform(image.convert("RGB")).unsqueeze(0).to(device)
        with torch.inference_mode(): probs = torch.softmax(model(x)[0], dim=0)
        ranked=[{"crop":categories[i],"score":round(float(probs[i]),6),
                 "confidence":round(float(probs[i]),6),
                 "score_type":"uncalibrated_crop_model_softmax_score"}
                for i in torch.topk(probs,min(3,len(categories))).indices.tolist()]
        top=ranked[0]
        margin = top["score"] - (ranked[1]["score"] if len(ranked) > 1 else 0.0)
        reasons = []
        if top["score"] < WEAK_SCORE_FLOOR:
            reasons.append("top_score_below_conservative_display_heuristic")
        if margin < WEAK_MARGIN_FLOOR:
            reasons.append("top_two_scores_too_close_for_clear_separation")
        uncertain = bool(reasons)
        return {"available":True,"predicted_crop":top["crop"],
                # Compatibility field: a model candidate only, never a verified crop.
                "detected_crop":top["crop"],"recognition_confidence":top["score"],
                "score_type":"uncalibrated_crop_model_softmax_score",
                "score_is_probability":False,"predictions":ranked,
                "prediction_status":"uncertain" if uncertain else "candidate_requires_manual_confirmation",
                "verification_status":"not_verified_manual_confirmation_required",
                "verified":False,"uncertainty_reasons":reasons,
                "top_two_score_margin":round(margin,6),
                "display_heuristics":{"weak_score_below":WEAK_SCORE_FLOOR,
                                      "weak_margin_below":WEAK_MARGIN_FLOOR},
                "device":str(device),"recognizer":version}
    crops = {norm(row["canonical_name"]): row["canonical_name"] for row in
             __import__("json").loads((ROOT/"reports"/"digigreen_full_class_audit.json").read_text(encoding="utf-8"))["crop_classes"]}
    x = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode(): probs = torch.softmax(model(x)[0], dim=0)
    mapped = {}
    for idx, label in enumerate(categories):
        crop = crops.get(norm(label)) or crops.get(norm(ALIASES.get(label.casefold(), "")))
        if crop and (crop not in mapped or float(probs[idx]) > mapped[crop]["confidence"]):
            mapped[crop] = {"crop": crop, "confidence": float(probs[idx]), "imagenet_label": label}
    ranked=sorted(mapped.values(),key=lambda x:x["confidence"],reverse=True)[:3]
    top=ranked[0] if ranked and ranked[0]["confidence"]>=.12 else None
    margin = (ranked[0]["confidence"] - ranked[1]["confidence"]
              if len(ranked) > 1 else (ranked[0]["confidence"] if ranked else 0.0))
    uncertain = not top or top["confidence"] < WEAK_SCORE_FLOOR or margin < WEAK_MARGIN_FLOOR
    return {"available": True, "predicted_crop": ranked[0]["crop"] if ranked else None,
            "detected_crop": top["crop"] if top else None,
            "recognition_confidence": round(top["confidence"],6) if top else None,
            "score_type":"imagenet_softmax_score_not_probability", "predictions":ranked,
            "score_is_probability":False,
            "prediction_status":"uncertain" if uncertain else "candidate_requires_manual_confirmation",
            "verification_status":"not_verified_manual_confirmation_required",
            "verified":False,"uncertainty_reasons":["weak_or_unmapped_prediction"] if uncertain else [],
            "top_two_score_margin":round(margin,6),
            "device":str(device),"recognizer":"MobileNetV3 Small ImageNet; exact/explicit crop mapping only"}
