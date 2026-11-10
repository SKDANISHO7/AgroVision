# Plant disease model data

The primary workflow uses DigiGreen's official Hugging Face dataset. Run this from the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-disease.txt
.\.venv\Scripts\python.exe scripts\prepare_digigreen_dataset.py
.\.venv\Scripts\python.exe scripts\build_disease_knowledge.py
.\.venv\Scripts\python.exe scripts\train_digigreen_disease_model.py --architecture auto --epochs 12 --batch-size 16
```

Acquisition creates a revision-pinned full repository snapshot under `data/plant_disease/digigreen/`. Cleaning reads Parquet with PyArrow and groups expert rows by identical image content, retains all diagnoses and original notes, and reports conflicting crop/diagnosis labels. A local snapshot can be cleaned again without internet access. It creates `data/processed/cleaned_annotations.csv`, `reports/dataset_quality_report.json`, `reports/class_distribution.csv`, and `reports/annotation_conflicts.csv`. Training splits unique image hashes before on-the-fly augmentation, compares MobileNetV3 Small, EfficientNet-B0, and ResNet50, and trains separate crop and multi-label diagnosis heads. It writes `models/disease_classifier.pt`, `models/disease_model_metadata.json`, `models/supported_crops.json`, and `models/supported_diseases.json`. The model loader verifies both heads, provenance, and held-out metrics before marking the classifier ready.

## Dataset and use terms

The [DigiGreen dataset card](https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images) reports 1,026 expert annotation rows across 989 original farmer photographs, multiple diagnoses per image, and CC BY 4.0 terms with attribution to Digital Green. Retain revision and provenance data when distributing trained models.

PlantDoc and PlantVillage remain optional comparison datasets and are not combined silently with DigiGreen. PlantVillage's Hugging Face card declares CC BY-SA 3.0; review that license and its domain shift before commercial deployment.

The current EfficientNet-B0 artifact covers 26 crop classes and 28 diagnosis labels. Its 144-image held-out split scored 46.2% crop accuracy on 132 crop-labeled photos and 17.9% disease macro-F1. These small-data results are an initial baseline, not field validation. See `models/disease_model_metadata.json` for per-class results and candidate comparisons.

`data/processed/disease_knowledge.json` is a shared, source-attributed registry built from the same cleaned annotation rows. `/api/disease/supported-labels?crop=Tomato` returns crop-specific notes, while `/api/disease/predict-description` ranks those notes against a user-entered symptom description using word and character TF-IDF similarity. The ranking is evidence retrieval, not AI diagnosis or a probability; unrelated or weakly matching text returns an inconclusive result. Annotations are unverified field notes, so verified prevention and treatment fields remain empty. Rebuild it after dataset preparation with `scripts/build_disease_knowledge.py`.

To recreate the evaluation report without retraining, run `python scripts/export_disease_model_evaluation.py`; it serializes the saved checkpoint metadata and its existing held-out results to `reports/disease_model_evaluation.json`. The inference benchmark can be rerun after code or environment changes with `python scripts/benchmark_disease_inference.py --label after --thread-counts 4 --samples 8 --repeats 2`.

To acquire the PlantVillage `color` configuration and preserve its author-provided splits:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-plantvillage.txt
$env:HF_HOME = (New-Item -ItemType Directory -Force .cache\huggingface).FullName
.\.venv\Scripts\python.exe scripts\export_plantvillage.py
```

The exporter refuses to overwrite existing JPG files, saves class directories under `train/` and `test/`, and writes license and source provenance. It requires internet access and enough local storage. The older single-head `scripts/train_disease_model.py` remains only for isolated legacy experiments; its output is not compatible with AgroVision's crop-gated DigiGreen inference API and must not overwrite `models/disease_classifier.pt`.

DigiGreen includes expert observations in its annotation records. AgroVision can show these as explicitly attributed annotation examples, not as treatment guidance. Treatment/prevention details remain unavailable until independently verified sources are curated.

Scores are softmax model scores, not calibrated probabilities. The configured low-score threshold can report “Unknown / uncertain,” but it is not a full out-of-distribution detector. A held-out benchmark is not field validation; confirm findings with qualified agricultural extension guidance.
