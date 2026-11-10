"""Optional offline ImageNet crop proposals using cached MobileNetV3 Small."""
from __future__ import annotations
import re
from functools import lru_cache
from pathlib import Path
from PIL import Image
import torch
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

ROOT = Path(__file__).resolve().parents[1]
# Only exact names and conservative, explicit synonyms are permitted.
ALIASES = {"head cabbage": "Cabbage", "bell pepper": "Capsicum",
           "pepper": "Capsicum", "mashed potato": "Potato",
           "acorn squash": "Squash", "spaghetti squash": "Squash",
           "butternut squash": "Squash"}
def norm(value): return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()

@lru_cache(maxsize=1)
def load_recognizer():
    weights = MobileNet_V3_Small_Weights.DEFAULT
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    if not checkpoint.is_file():
        raise FileNotFoundError("Cached MobileNetV3 Small weights are unavailable; no download was attempted.")
    model = mobilenet_v3_small(weights=weights).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try: model = model.to(device)
    except (RuntimeError, MemoryError): device=torch.device("cpu"); model=model.to(device)
    return model, weights.transforms(), weights.meta["categories"], device

def recognize_crop(image: Image.Image) -> dict:
    model, transform, categories, device = load_recognizer()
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
    return {"available": True, "detected_crop": top["crop"] if top else None,
            "recognition_confidence": round(top["confidence"],6) if top else None,
            "score_type":"imagenet_softmax_score_not_probability", "predictions":ranked,
            "device":str(device),"recognizer":"MobileNetV3 Small ImageNet; exact/explicit crop mapping only"}
