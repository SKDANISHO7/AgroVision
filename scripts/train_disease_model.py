"""Fine-tune and evaluate a plant-disease image classifier on licensed data.

Accepts ImageFolder classes under train/ and test/ (preferred), or classes at
the dataset root (stratified 70/15/15 split). Dataset files stay local.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT /
                        'data' / 'plant_disease' / 'plantdoc')
    parser.add_argument('--output', type=Path, default=ROOT /
                        'models' / 'disease_classifier.pt')
    parser.add_argument('--architecture', choices=('mobilenet_v3_small',
                        'efficientnet_b0'), default='mobilenet_v3_small')
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=0.0005)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument(
        '--license', help='Exact dataset license identifier; otherwise read from dataset-provenance.json')
    parser.add_argument(
        '--source', help='Dataset source URL; otherwise read from dataset-provenance.json')
    parser.add_argument('--random-init', action='store_true',
                        help='Train without ImageNet transfer weights')
    parser.add_argument('--minimum-accepted-precision', type=float, default=.85,
                        help='Validation precision target for choosing the low-score uncertainty threshold.')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('epochs and batch-size must be positive')
    if not 0 < args.minimum_accepted_precision <= 1:
        parser.error(
            'minimum-accepted-precision must be greater than 0 and at most 1')
    provenance_path = args.dataset / 'dataset-provenance.json'
    provenance = json.loads(provenance_path.read_text(
        encoding='utf-8')) if provenance_path.exists() else {}
    license_name = args.license or provenance.get('license')
    source_name = args.source or provenance.get('source_url')
    if not license_name or not source_name:
        parser.error(
            'Dataset license and source are required; use a verified dataset-provenance.json or pass --license and --source.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    eval_transform = transforms.Compose([transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor(),
                                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    train_transform = transforms.Compose([transforms.Resize((args.image_size, args.image_size)), transforms.RandomHorizontalFlip(),
                                          transforms.RandomRotation(12), transforms.ColorJitter(
                                              brightness=.12, contrast=.12, saturation=.12),
                                          transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    has_author_splits = (
        args.dataset / 'train').is_dir() and (args.dataset / 'test').is_dir()
    classes_root = args.dataset / 'train' if has_author_splits else args.dataset
    eval_train_data = datasets.ImageFolder(
        classes_root, transform=eval_transform)
    class_map_path = args.dataset / 'class-map.json'
    class_map = json.loads(class_map_path.read_text(
        encoding='utf-8')) if class_map_path.exists() else {}
    train_data = datasets.ImageFolder(classes_root, transform=train_transform)
    excluded_classes = []
    test_data = None
    if has_author_splits:
        test_data = datasets.ImageFolder(
            args.dataset / 'test', transform=eval_transform)
        train_counts_raw = np.bincount(np.asarray(
            train_data.targets), minlength=len(train_data.classes))
        test_counts_by_directory = {
            name: sum(1 for _, target in test_data.samples
                      if target == test_data.class_to_idx[name])
            if name in test_data.class_to_idx else 0
            for name in train_data.classes
        }
        supported_directories = [name for idx, name in enumerate(train_data.classes)
                                 if train_counts_raw[idx] >= 10 and test_counts_by_directory[name] >= 1]
        excluded_classes = [class_map.get(name, name) for name in train_data.classes
                            if name not in supported_directories]
        if len(supported_directories) < 2:
            parser.error(
                'The author-provided held-out test split must cover at least two classes with ten or more training images each.')
        for dataset in (eval_train_data, train_data, test_data):
            restrict_imagefolder(dataset, supported_directories)
    classes = [class_map.get(name, name) for name in eval_train_data.classes]
    if len(set(classes)) != len(classes):
        parser.error(
            'class-map.json maps multiple image folders to the same displayed class name.')
    train_targets = np.asarray(train_data.targets)
    if len(classes) < 2 or min(np.bincount(train_targets, minlength=len(classes))) < 10:
        parser.error(
            'Need at least two classes and ten training images per class.')
    indices = np.arange(len(train_targets))
    train_idx, val_idx = train_test_split(
        indices, test_size=.15, stratify=train_targets, random_state=args.seed)
    if has_author_splits:
        test_idx = np.arange(len(test_data.targets))
        test_source = 'upstream_held_out_test_split'
    else:
        full_data = datasets.ImageFolder(
            args.dataset, transform=eval_transform)
        full_targets = np.asarray(full_data.targets)
        train_idx, hold_idx = train_test_split(
            indices, test_size=.30, stratify=full_targets, random_state=args.seed)
        val_idx, test_idx = train_test_split(
            hold_idx, test_size=.50, stratify=full_targets[hold_idx], random_state=args.seed)
        eval_train_data = full_data
        test_data = full_data
        test_source = 'stratified_random_holdout'
    test_counts = np.bincount(np.asarray(test_data.targets)[
                              test_idx], minlength=len(classes))
    if len(test_counts) != len(classes) or min(test_counts) < 1:
        parser.error(
            'The held-out test split must contain at least one image for every training class.')

    def loader(ds, ids, shuffle=False):
        return DataLoader(Subset(ds, ids.tolist()), batch_size=args.batch_size, shuffle=shuffle, num_workers=0)
    pretrained = not args.random_init
    if args.architecture == 'mobilenet_v3_small':
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
    else:
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
    final = model.classifier[-1]
    model.classifier[-1] = nn.Linear(final.in_features, len(classes))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    train_counts = np.bincount(
        train_targets[train_idx], minlength=len(classes))
    class_weights = torch.tensor(len(train_idx) / (len(classes) * np.maximum(train_counts, 1)),
                                 dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    best_f1, best_state, best_epoch = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        for images, labels in loader(train_data, train_idx, True):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        val_y, val_pred = evaluate(model, loader(
            eval_train_data, val_idx), device)
        score = f1_score(val_y, val_pred, average='macro', zero_division=0)
        print(
            f'epoch {epoch + 1}/{args.epochs}: validation_macro_f1={score:.4f}')
        if score > best_f1:
            best_f1, best_epoch = score, epoch + 1
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError('Training produced no checkpoint.')
    model.load_state_dict(best_state)
    val_y, val_scores, val_pred = evaluate_max_scores(
        model, loader(eval_train_data, val_idx), device)
    confidence_threshold, threshold_precision, threshold_coverage = select_uncertainty_threshold(
        val_y, val_scores, val_pred, args.minimum_accepted_precision)
    test_y, test_pred = evaluate(model, loader(test_data, test_idx), device)
    metrics = {'accuracy': float(accuracy_score(test_y, test_pred)),
               'precision_macro': float(precision_score(test_y, test_pred, average='macro', zero_division=0)),
               'recall_macro': float(recall_score(test_y, test_pred, average='macro', zero_division=0)),
               'f1_macro': float(f1_score(test_y, test_pred, average='macro', zero_division=0)),
               'classification_report': classification_report(test_y, test_pred, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0),
               'confusion_matrix': confusion_matrix(test_y, test_pred, labels=list(range(len(classes)))).tolist(),
               'test_sample_count': int(len(test_idx)), 'validation_macro_f1_best': float(best_f1), 'best_epoch': best_epoch,
               'uncertainty_threshold_validation': {'minimum_accepted_precision': args.minimum_accepted_precision,
                                                    'threshold': confidence_threshold, 'accepted_precision': threshold_precision,
                                                    'accepted_coverage': threshold_coverage,
                                                    'limitation': 'Validation-set selective accuracy is not an out-of-distribution guarantee.'},
               'test_split_source': test_source}
    details_path = args.dataset / 'disease-details.json'
    supplied_details = json.loads(details_path.read_text(
        encoding='utf-8')) if details_path.exists() else {}
    if not isinstance(supplied_details, dict):
        parser.error(
            'disease-details.json must map exact class names to verified reference details.')
    disease_details = {}
    for label in classes:
        detail = supplied_details.get(label)
        if (isinstance(detail, dict)
                and all(isinstance(detail.get(key), str) and detail[key].strip()
                        for key in ('symptoms', 'causes', 'prevention', 'source_url'))):
            disease_details[label] = {key: detail[key].strip()
                                      for key in ('symptoms', 'causes', 'prevention', 'source_url')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), args.output)
    metadata = {'architecture': args.architecture, 'classes': classes, 'image_size': args.image_size,
                'normalization': {'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]},
                'confidence_threshold': confidence_threshold, 'model_version': f'{args.architecture}-v1',
                'pretrained_weights': ('MobileNet_V3_Small_Weights.DEFAULT (ImageNet-1K V1)'
                                       if pretrained and args.architecture == 'mobilenet_v3_small' else
                                       'EfficientNet_B0_Weights.DEFAULT (ImageNet-1K V1)'
                                       if pretrained else None),
                'dataset_provenance': {'source': source_name, 'license': license_name,
                                       'attribution': provenance.get('attribution')},
                'disease_details': disease_details,
                'evaluation': metrics, 'split': {'train': len(train_idx), 'validation': len(val_idx), 'test': len(test_idx),
                                                 'test_source': test_source},
                'pretrained_initialization': pretrained, 'seed': args.seed}
    metadata['excluded_underrepresented_classes'] = excluded_classes
    args.output.with_suffix('.json').write_text(
        json.dumps(metadata, indent=2), encoding='utf-8')
    print(
        f'Saved weights: {args.output}\nSaved evaluation metadata: {args.output.with_suffix(".json")}')


def evaluate(model, loader, device):
    model.eval()
    actual, predicted = [], []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
            actual.extend(labels.tolist())
    return actual, predicted


def restrict_imagefolder(dataset, selected_directories):
    """Exclude unsupported source classes without deleting any acquired files."""
    old_to_new = {dataset.class_to_idx[name]: index
                  for index, name in enumerate(selected_directories)}
    samples = [(path, old_to_new[target])
               for path, target in dataset.samples if target in old_to_new]
    dataset.classes = list(selected_directories)
    dataset.class_to_idx = {name: index for index,
                            name in enumerate(selected_directories)}
    dataset.samples = samples
    dataset.imgs = samples
    dataset.targets = [target for _, target in samples]


def evaluate_max_scores(model, loader, device):
    model.eval()
    actual, scores, predicted = [], [], []
    with torch.inference_mode():
        for images, labels in loader:
            probabilities = torch.softmax(model(images.to(device)), dim=1)
            scores.extend(probabilities.max(dim=1).values.cpu().tolist())
            predicted.extend(probabilities.argmax(dim=1).cpu().tolist())
            actual.extend(labels.tolist())
    return actual, scores, predicted


def select_uncertainty_threshold(actual, scores, predicted, target_precision):
    """Choose the lowest validation score cutoff meeting the requested precision."""
    candidates = sorted(set(float(score) for score in scores))
    for threshold in candidates:
        accepted = [index for index, score in enumerate(
            scores) if score >= threshold]
        if not accepted:
            continue
        precision = sum(actual[index] == predicted[index]
                        for index in accepted) / len(accepted)
        if precision >= target_precision:
            return threshold, float(precision), len(accepted) / max(len(scores), 1)
    return 1.000001, 0.0, 0.0


if __name__ == '__main__':
    main()
