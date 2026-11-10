"""Train and compare grouped, multi-task crop/disease models from DigiGreen.

The split unit is a SHA-256 image ID created before any augmentation. Crop
classification and multi-label diagnosis are distinct heads on one backbone.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score)
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "processed" / "cleaned_annotations.csv"


class GaussianNoise:
    def __init__(self, sigma: float = .025):
        self.sigma = sigma

    def __call__(self, tensor):
        if random.random() < .3:
            return (tensor + torch.randn_like(tensor) * self.sigma).clamp(0, 1)
        return tensor


class MultiTaskImages(Dataset):
    def __init__(self, rows, dataset_root: Path, crop_to_idx, disease_to_idx, image_size, training):
        self.rows, self.root = rows, dataset_root
        self.crop_to_idx, self.disease_to_idx = crop_to_idx, disease_to_idx
        normalize = transforms.Normalize(
            [.485, .456, .406], [.229, .224, .225])
        if training:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(
                    .5), transforms.RandomVerticalFlip(.12),
                transforms.RandomRotation(15),
                transforms.ColorJitter(
                    brightness=.18, contrast=.18, saturation=.16, hue=.035),
                transforms.RandomApply(
                    [transforms.GaussianBlur(3, sigma=(.1, 1.0))], p=.12),
                transforms.ToTensor(), GaussianNoise(), normalize])
        else:
            self.transform = transforms.Compose([transforms.Resize((image_size, image_size)),
                                                 transforms.ToTensor(), normalize])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = self.root / row["image_path"]
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image = self.transform(image)
        crop = self.crop_to_idx.get(row["canonical_crop"], -1)
        labels = set(json.loads(row["diagnoses_json"]))
        target = torch.zeros(len(self.disease_to_idx), dtype=torch.float32)
        for label in labels:
            if label in self.disease_to_idx:
                target[self.disease_to_idx[label]] = 1.
        return image, torch.tensor(crop, dtype=torch.long), target, bool(labels)


class MultiTaskModel(nn.Module):
    def __init__(self, architecture, crop_count, disease_count, pretrained=True):
        super().__init__()
        if architecture == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            backbone = models.mobilenet_v3_small(weights=weights)
            self.features = backbone.features
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.embedding_size = backbone.classifier[0].in_features
        elif architecture == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            backbone = models.efficientnet_b0(weights=weights)
            self.features = backbone.features
            self.pool = backbone.avgpool
            self.embedding_size = backbone.classifier[-1].in_features
        elif architecture == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            backbone = models.resnet50(weights=weights)
            self.features = nn.Sequential(*list(backbone.children())[:-2])
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.embedding_size = backbone.fc.in_features
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")
        self.crop_head = nn.Linear(self.embedding_size, crop_count)
        self.disease_head = nn.Linear(self.embedding_size, disease_count)

    def forward(self, images):
        hidden = self.pool(self.features(images)).flatten(1)
        return self.crop_head(hidden), self.disease_head(hidden)


def iterative_split(rows, crop_labels, disease_labels, seed):
    """Deterministic greedy multilabel split over already deduplicated photos."""
    rng = random.Random(seed)
    labels_per_row = []
    frequency = Counter()
    for row in rows:
        label_set = set()
        if row["canonical_crop"] in crop_labels:
            label_set.add("crop:" + row["canonical_crop"])
        for disease in json.loads(row["diagnoses_json"]):
            if disease in disease_labels:
                label_set.add("disease:" + disease)
        labels_per_row.append(label_set)
        frequency.update(label_set)
    remaining = set(range(len(rows)))

    def rarity(i): return min((frequency[label]
                               for label in labels_per_row[i]), default=10**9)
    shuffled = list(remaining)
    rng.shuffle(shuffled)
    tie_order = {idx: position for position, idx in enumerate(shuffled)}
    ordered = sorted(shuffled, key=lambda i: (
        rarity(i), -len(labels_per_row[i]), tie_order[i]))
    ratios = [0.70, 0.15, 0.15]
    capacities = [round(len(rows) * ratios[0]),
                  round(len(rows) * ratios[1]), 0]
    capacities[2] = len(rows) - sum(capacities[:2])
    assigned = [[], [], []]
    counts = [Counter(), Counter(), Counter()]
    targets = {label: [count * ratio for ratio in ratios]
               for label, count in frequency.items()}
    for idx in ordered:
        candidates = [s for s in range(3) if len(assigned[s]) < capacities[s]]
        if not candidates:
            candidates = list(range(3))
        sample_labels = labels_per_row[idx]

        def score(split):
            deficit = sum(max(0., targets[label][split] - counts[split][label]) /
                          max(targets[label][split], 1.) /
                          max(frequency[label] ** .5, 1.)
                          for label in sample_labels)
            size_deficit = (
                capacities[split] - len(assigned[split])) / max(capacities[split], 1)
            return deficit + .25 * size_deficit + rng.random() * 1e-8
        split = max(candidates, key=score)
        assigned[split].append(idx)
        counts[split].update(sample_labels)
    return [[rows[index] for index in part] for part in assigned]


def build_model(architecture, crop_count, disease_count, pretrained):
    return MultiTaskModel(architecture, crop_count, disease_count, pretrained)


def run_epoch(model, loader, optimizer, crop_weights, disease_pos_weight, device, train):
    model.train(train)
    crop_loss_fn = nn.CrossEntropyLoss(weight=crop_weights, ignore_index=-1)
    disease_loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=disease_pos_weight, reduction="none")
    total_loss, seen = 0., 0
    all_crop_y, all_crop_p, all_crop_prob = [], [], []
    all_disease_y, all_disease_p, all_disease_prob = [], [], []
    context = torch.enable_grad() if train else torch.inference_mode()
    with context:
        for images, crop_y, disease_y, disease_known in loader:
            images = images.to(device)
            crop_y = crop_y.to(device)
            disease_y = disease_y.to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            crop_logits, disease_logits = model(images)
            has_crop = crop_y >= 0
            crop_loss = crop_loss_fn(
                crop_logits, crop_y) if has_crop.any() else crop_logits.sum() * 0.
            each_disease_loss = disease_loss_fn(
                disease_logits, disease_y).mean(dim=1)
            known_mask = disease_known.to(device).float()
            disease_loss = (each_disease_loss * known_mask).sum() / \
                known_mask.sum().clamp_min(1.)
            loss = crop_loss + disease_loss
            if train:
                loss.backward()
                optimizer.step()
            batch_size = images.shape[0]
            total_loss += float(loss.detach()) * batch_size
            seen += batch_size
            valid_crop = crop_y >= 0
            if valid_crop.any():
                all_crop_y.extend(crop_y[valid_crop].cpu().tolist())
                all_crop_p.extend(
                    crop_logits[valid_crop].argmax(dim=1).cpu().tolist())
                all_crop_prob.extend(torch.softmax(
                    crop_logits[valid_crop], dim=1).detach().cpu().numpy())
            valid_disease = known_mask.bool()
            if valid_disease.any():
                probs = torch.sigmoid(
                    disease_logits[valid_disease]).detach().cpu().numpy()
                all_disease_y.extend(
                    disease_y[valid_disease].detach().cpu().numpy())
                all_disease_prob.extend(probs)
    return {"loss": total_loss / max(seen, 1), "crop_y": np.asarray(all_crop_y),
            "crop_p": np.asarray(all_crop_p), "crop_prob": np.asarray(all_crop_prob),
            "disease_y": np.asarray(all_disease_y), "disease_prob": np.asarray(all_disease_prob)}


def disease_metrics(actual, probabilities, thresholds=None):
    if len(actual) == 0 or actual.shape[1] == 0:
        return {"micro_f1": 0., "macro_f1": 0., "micro_precision": 0., "micro_recall": 0.,
                "subset_accuracy": 0., "label_count": int(actual.shape[1] if actual.ndim == 2 else 0),
                "sample_count": int(len(actual))}
    if thresholds is None:
        thresholds = np.full(actual.shape[1], .5)
    predicted = probabilities >= np.asarray(thresholds).reshape(1, -1)
    return {"micro_f1": float(f1_score(actual, predicted, average="micro", zero_division=0)),
            "macro_f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
            "micro_precision": float(precision_score(actual, predicted, average="micro", zero_division=0)),
            "micro_recall": float(recall_score(actual, predicted, average="micro", zero_division=0)),
            "subset_accuracy": float(accuracy_score(actual, predicted)),
            "label_count": int(actual.shape[1]), "sample_count": int(len(actual))}


def calibrate_thresholds(actual, probabilities, labels):
    thresholds = []
    details = {}
    for index, label in enumerate(labels):
        y = actual[:, index]
        candidates = np.unique(np.concatenate(
            ([.05, .1, .2, .3, .4, .5, .6, .7, .8, .9], probabilities[:, index])))
        best = (0., .5)
        for threshold in candidates:
            pred = probabilities[:, index] >= threshold
            score = f1_score(y, pred, zero_division=0)
            if score > best[0]:
                best = (float(score), float(threshold))
        thresholds.append(best[1])
        details[label] = {"threshold": best[1], "validation_f1": best[0],
                          "validation_positive_count": int(y.sum())}
    return thresholds, details


def select_crop_threshold(actual, probabilities, target_precision=.70):
    if len(actual) == 0:
        return 1.000001, {"target_precision": target_precision, "accepted_precision": 0., "coverage": 0.}
    scores = np.max(probabilities, axis=1)
    predicted = np.argmax(probabilities, axis=1)
    candidates = sorted(set(float(x) for x in scores))
    for threshold in candidates:
        accepted = np.flatnonzero(scores >= threshold)
        if len(accepted) and float(np.mean(predicted[accepted] == actual[accepted])) >= target_precision:
            return threshold, {"target_precision": target_precision,
                               "accepted_precision": float(np.mean(predicted[accepted] == actual[accepted])),
                               "coverage": float(len(accepted) / len(actual)),
                               "accepted_validation_images": int(len(accepted))}
    return 1.000001, {"target_precision": target_precision, "accepted_precision": 0., "coverage": 0.,
                      "accepted_validation_images": 0,
                      "limitation": "No validation threshold met the requested precision; crop identity will remain uncertain."}


def evaluate_candidate(architecture, splits, dataset_root, crop_names, disease_names,
                       image_size, batch_size, epochs, patience, seed, pretrained):
    train_rows, val_rows, test_rows = splits
    crop_to_idx = {label: index for index, label in enumerate(crop_names)}
    disease_to_idx = {label: index for index,
                      label in enumerate(disease_names)}
    train_data = MultiTaskImages(
        train_rows, dataset_root, crop_to_idx, disease_to_idx, image_size, True)
    eval_train = MultiTaskImages(
        train_rows, dataset_root, crop_to_idx, disease_to_idx, image_size, False)
    val_data = MultiTaskImages(
        val_rows, dataset_root, crop_to_idx, disease_to_idx, image_size, False)
    test_data = MultiTaskImages(
        test_rows, dataset_root, crop_to_idx, disease_to_idx, image_size, False)
    generator = torch.Generator().manual_seed(seed)

    def loader(dataset, shuffle=False):
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                          generator=generator if shuffle else None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(architecture, len(crop_names),
                        len(disease_names), pretrained).to(device)
    crop_counts = Counter(row["canonical_crop"]
                          for row in train_rows if row["canonical_crop"] in crop_to_idx)
    crop_weights = torch.tensor([len(train_rows) / (len(crop_names) * max(crop_counts[name], 1))
                                 for name in crop_names], dtype=torch.float32, device=device)
    disease_counts = Counter(label for row in train_rows for label in set(json.loads(row["diagnoses_json"]))
                             if label in disease_to_idx)
    positive = torch.tensor([disease_counts[name]
                            for name in disease_names], dtype=torch.float32, device=device)
    negative = max(len(train_rows), 1) - positive
    disease_pos_weight = (negative / positive.clamp_min(1.)).clamp(1., 20.)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.4, patience=1)
    best_score, best_state, best_epoch, stale = -1., None, 0, 0
    history = []
    for epoch in range(epochs):
        start = time.monotonic()
        train_result = run_epoch(model, loader(train_data, True), optimizer,
                                 crop_weights, disease_pos_weight, device, True)
        val_result = run_epoch(model, loader(val_data), optimizer,
                               crop_weights, disease_pos_weight, device, False)
        crop_accuracy = float(accuracy_score(
            val_result["crop_y"], val_result["crop_p"])) if len(val_result["crop_y"]) else 0.
        val_disease_metrics = disease_metrics(
            val_result["disease_y"], val_result["disease_prob"])
        score = .5 * crop_accuracy + .5 * val_disease_metrics["macro_f1"]
        scheduler.step(score)
        history.append({"epoch": epoch + 1, "train_loss": train_result["loss"],
                        "validation_loss": val_result["loss"], "crop_accuracy": crop_accuracy,
                        "disease_macro_f1": val_disease_metrics["macro_f1"],
                        "selection_score": score, "seconds": round(time.monotonic() - start, 2)})
        print(f"{architecture} epoch {epoch + 1}/{epochs}: val_crop_acc={crop_accuracy:.4f} "
              f"val_disease_macro_f1={val_disease_metrics['macro_f1']:.4f} selection={score:.4f}", flush=True)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch + 1, 0
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError(
            f"No valid checkpoint was produced for {architecture}.")
    model.load_state_dict(best_state)
    val_result = run_epoch(model, loader(
        val_data), optimizer, crop_weights, disease_pos_weight, device, False)
    thresholds, threshold_details = calibrate_thresholds(
        val_result["disease_y"], val_result["disease_prob"], disease_names)
    crop_threshold, crop_threshold_metrics = select_crop_threshold(
        val_result["crop_y"], val_result["crop_prob"])
    test_result = run_epoch(model, loader(
        test_data), optimizer, crop_weights, disease_pos_weight, device, False)
    crop_accuracy = float(accuracy_score(
        test_result["crop_y"], test_result["crop_p"])) if len(test_result["crop_y"]) else 0.
    crop_report = classification_report(test_result["crop_y"], test_result["crop_p"], labels=list(range(len(crop_names))),
                                        target_names=crop_names, output_dict=True, zero_division=0) if len(test_result["crop_y"]) else {}
    return {"architecture": architecture, "model": model.cpu(), "checkpoint": best_state,
            "validation_selection_score": best_score, "best_epoch": best_epoch, "history": history,
            "validation_metrics": {"crop_accuracy": float(accuracy_score(val_result["crop_y"], val_result["crop_p"])) if len(val_result["crop_y"]) else 0.,
                                   "disease": disease_metrics(val_result["disease_y"], val_result["disease_prob"], thresholds)},
            "evaluation": {"crop": {"accuracy": crop_accuracy, "classification_report": crop_report,
                                    "test_sample_count": int(len(test_result["crop_y"]))},
                           "disease": disease_metrics(test_result["disease_y"], test_result["disease_prob"], thresholds),
                           "test_split_source": "image_sha256_grouped_random_holdout"},
            "disease_thresholds": thresholds, "disease_threshold_validation": threshold_details,
            "crop_confidence_threshold": crop_threshold,
            "crop_threshold_validation": crop_threshold_metrics,
            "test_crop_predictions": test_result["crop_p"], "test_crop_truth": test_result["crop_y"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path,
                        default=ROOT / "data" / "plant_disease" / "digigreen")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=ROOT /
                        "models" / "disease_classifier.pt")
    parser.add_argument("--architecture", choices=[
                        "auto", "mobilenet_v3_small", "efficientnet_b0", "resnet50"], default="auto")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--min-class-images", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-init", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.min_class_images < 3:
        parser.error(
            "epochs and patience must be positive; min-class-images must be at least three")
    if not args.manifest.is_file():
        parser.error(
            "Cleaned manifest is absent; first run scripts/prepare_digigreen_dataset.py")
    rows = list(csv.DictReader(args.manifest.open(
        encoding="utf-8-sig", newline="")))
    rows = [row for row in rows if row.get(
        "image_valid", "").casefold() in {"true", "1"}]
    if len({row["image_id"] for row in rows}) != len(rows):
        parser.error(
            "Manifest must contain one row per distinct image content hash.")
    crop_counts = Counter(row["canonical_crop"] for row in rows if row["canonical_crop"]
                          and row["crop_conflict"].casefold() != "true")
    disease_counts = Counter(label for row in rows for label in set(
        json.loads(row["diagnoses_json"])))
    crop_names = sorted([label for label, count in crop_counts.items(
    ) if count >= args.min_class_images], key=str.casefold)
    disease_names = sorted([label for label, count in disease_counts.items(
    ) if count >= args.min_class_images], key=str.casefold)
    if len(crop_names) < 2 or len(disease_names) < 2:
        parser.error(
            "Need at least two supported crop and disease labels. Lower the threshold only after reviewing the quality report.")
    usable = [row for row in rows if row["canonical_crop"] in crop_names or
              any(label in disease_names for label in json.loads(row["diagnoses_json"]))]
    splits = iterative_split(usable, set(crop_names),
                             set(disease_names), args.seed)
    if min(len(part) for part in splits) < 1:
        parser.error(
            "Image-level split did not produce nonempty train, validation, and test sets.")
    print(json.dumps({"unique_images": len(usable), "train_images": len(splits[0]),
                      "validation_images": len(splits[1]), "test_images": len(splits[2]),
                      "supported_crop_classes": len(crop_names), "supported_disease_labels": len(disease_names),
                      "excluded_rare_crop_labels": sorted(set(crop_counts) - set(crop_names)),
                      "excluded_rare_disease_labels": sorted(set(disease_counts) - set(disease_names))}, indent=2), flush=True)
    architectures = [args.architecture] if args.architecture != "auto" else [
        "mobilenet_v3_small", "efficientnet_b0", "resnet50"]
    candidates = []
    for architecture in architectures:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        candidates.append(evaluate_candidate(architecture, splits, args.dataset_root, crop_names, disease_names,
                                             args.image_size, args.batch_size, args.epochs, args.patience,
                                             args.seed, not args.random_init))
    winner = max(
        candidates, key=lambda result: result["validation_selection_score"])
    evaluation = winner["evaluation"]
    # Keep model artifacts from the prior implementation intact if training fails.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix="disease-", suffix=".pt", dir=args.output.parent, delete=False) as temp:
        temporary_weights = Path(temp.name)
    torch.save(winner["checkpoint"], temporary_weights)
    metadata_path = args.output.parent / "disease_model_metadata.json"
    supported_crops = [
        {"name": name, "unique_image_count": crop_counts[name]} for name in crop_names]
    disease_crop_counts = Counter()
    for row in rows:
        crop = row["canonical_crop"]
        if crop in crop_names and row["crop_conflict"].casefold() != "true":
            for label in set(json.loads(row["diagnoses_json"])):
                if label in disease_names:
                    disease_crop_counts[(label, crop)] += 1
    disease_crop_map = {crop: sorted([disease for disease in disease_names
                                      if disease_crop_counts[(disease, crop)] > 0], key=str.casefold)
                        for crop in crop_names}
    supported_diseases = [{"name": name, "unique_image_count": disease_counts[name],
                           "threshold": winner["disease_thresholds"][index],
                           "crops": sorted([crop for crop in crop_names
                                            if disease_crop_counts[(name, crop)] > 0], key=str.casefold)}
                          for index, name in enumerate(disease_names)]
    notes = Counter()
    for row in rows:
        for label in set(json.loads(row["diagnoses_json"])):
            if label in disease_names:
                notes[label] += 1
    dataset_details = {}
    for label in disease_names:
        examples = []
        notes = []
        for row in rows:
            if label in set(json.loads(row["diagnoses_json"])):
                examples.append(row["image_path"])
                try:
                    for annotation in json.loads(row.get("expert_notes_json", "[]")):
                        if label in annotation.get("diagnoses", []) and annotation.get("details", "").strip():
                            note = annotation["details"].strip()
                            if note not in notes:
                                notes.append(note)
                except (ValueError, TypeError):
                    pass
            if len(examples) >= 3:
                break
        dataset_details[label] = {"evidence_type": "expert_annotation_dataset_label",
                                  "source_url": "https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images",
                                  "image_examples": examples,
                                  "annotation_examples": notes[:3],
                                  "guidance": "This class name comes from expert annotations. Verified disease-specific symptoms and treatment guidance are not included unless separately cited."}
    provenance_path = args.dataset_root / "agrovision-download-provenance.json"
    provenance = json.loads(provenance_path.read_text(
        encoding="utf-8")) if provenance_path.exists() else {}
    metadata = {"model_type": "multitask_crop_and_multilabel_disease", "architecture": winner["architecture"],
                "model_version": f"{winner['architecture']}-digigreen-v1", "crop_classes": crop_names,
                "disease_classes": disease_names, "image_size": args.image_size,
                "normalization": {"mean": [.485, .456, .406], "std": [.229, .224, .225]},
                "disease_thresholds": winner["disease_thresholds"],
                "disease_crop_map": disease_crop_map,
                "crop_confidence_threshold": winner["crop_confidence_threshold"],
                "dataset_provenance": {"source": provenance.get("source_url"), "repository": provenance.get("dataset_id"),
                                       "revision": provenance.get("revision"), "license": provenance.get("license"),
                                       "attribution": provenance.get("attribution")},
                "split": {"train": len(splits[0]), "validation": len(splits[1]), "test": len(splits[2]),
                          "unit": "sha256 image content; expert annotations grouped before split", "seed": args.seed,
                          "test_image_ids": sorted(row["image_id"] for row in splits[2])},
                "selection": {"criterion": "0.5 validation crop accuracy + 0.5 validation macro disease F1",
                              "candidates": [{"architecture": item["architecture"],
                                              "validation_selection_score": item["validation_selection_score"],
                                              "best_epoch": item["best_epoch"], "history": item["history"]}
                                             for item in candidates]},
                "evaluation": evaluation, "validation_threshold_metrics": winner["validation_metrics"],
                "crop_threshold_validation": winner["crop_threshold_validation"],
                "disease_threshold_validation": winner["disease_threshold_validation"],
                "disease_annotation_context": dataset_details,
                "augmentation": {"training_only": True, "saved_synthetic_images": False,
                                 "transforms": ["resize", "horizontal/vertical flip", "rotation", "brightness/contrast/saturation/hue",
                                                "mild Gaussian blur", "low-amplitude sensor noise"]},
                "caveats": ["Evaluation is from a small, source-provided dataset and image-grouped random split.",
                            "Confidence values are sigmoid/softmax model scores, not calibrated probabilities unless validation evidence says otherwise.",
                            "Disease labels are multi-label; merged expert annotations remain multi-label.",
                            "Disease detail text is not used to invent treatment or prevention advice."]}
    crops_path = args.output.parent / "supported_crops.json"
    diseases_path = args.output.parent / "supported_diseases.json"
    evaluation_report_path = ROOT / "reports" / "disease_model_evaluation.json"
    evaluation_report_path.parent.mkdir(parents=True, exist_ok=True)
    evaluation_report = {
        "model_version": metadata["model_version"],
        "architecture": winner["architecture"],
        "dataset_provenance": metadata["dataset_provenance"],
        "split": {key: value for key, value in metadata["split"].items() if key != "test_image_ids"},
        "supported_crop_count": len(crop_names),
        "supported_diagnosis_count": len(disease_names),
        "selection_criterion": metadata["selection"]["criterion"],
        "architecture_comparison": [{"architecture": item["architecture"],
                                     "validation_selection_score": item["validation_selection_score"],
                                     "best_epoch": item["best_epoch"],
                                     "validation_history": item["history"]}
                                    for item in candidates],
        "held_out_test_metrics": evaluation,
        "caveats": metadata["caveats"],
    }
    evaluation_report_path.write_text(json.dumps(
        evaluation_report, indent=2, ensure_ascii=False), encoding="utf-8")
    # Finish metadata writes before replacing the live checkpoint.
    for path, value in ((metadata_path, metadata), (crops_path, {"dataset": "DigiGreen/Crop_Disease_Images", "items": supported_crops}),
                        (diseases_path, {"dataset": "DigiGreen/Crop_Disease_Images", "items": supported_diseases})):
        path.write_text(json.dumps(value, indent=2,
                        ensure_ascii=False), encoding="utf-8")
    os.replace(temporary_weights, args.output)
    print(json.dumps({"selected_architecture": winner["architecture"], "evaluation": evaluation,
                      "weights": str(args.output), "metadata": str(metadata_path),
                      "evaluation_report": str(evaluation_report_path),
                      "supported_crops": len(crop_names), "supported_diseases": len(disease_names)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
