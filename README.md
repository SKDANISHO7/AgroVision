# AgroVision

AgroVision is a local-first agriculture decision-support demonstration for India. It combines a responsive dashboard, FastAPI service, SQLite initialization, synthetic agricultural reference datasets, and baseline machine-learning evaluations.

## Problem and objectives

Agricultural decisions often require combining crop, soil, weather, irrigation, pest, disease, and market information. AgroVision demonstrates how these inputs can be organized into a single interface and provides explainable reference workflows for exploration, crop suitability, irrigation, and farm economics.

## Features

- Dashboard with dynamically loaded coverage, production, seasonal, market, and weather summaries.
- Interactive all-India district choropleth with region, State/UT and crop filters, backend-connected production summaries, and district popups.
- District popups with crop, season, area, production, yield, top crops, and totals from the 2024-25 APY reports; the supplied Maharashtra report takes precedence for its 34 districts.
- All-India region → State/UT → district → subdistrict/location explorer, backed by administrative parent codes and connected API lookups.
- Crop recommendation ranking and evaluated Random Forest, Decision Tree, and KNN baselines.
- Production estimation baseline and synthetic-data evaluation metrics.
- Weather reference, irrigation guidance, fertilizer and growth-stage lookups, and pest/disease references.
- Validated JPG/JPEG/PNG/WebP crop image uploads, private local preview, and a trained crop-gated, multi-label plant disease model. The selected EfficientNet-B0 artifact reports uncertainty and its held-out evaluation.
- India-wide live model-based weather estimates, 24-hour and 7-day forecasts, district coverage, and four-year ERA5-Land daily history with monthly/yearly analytics.
- A background weather refresh worker with configurable interval, retry handling, SQLite cache, job log, and timestamp-based rolling retention.
- Market reference and editable farm profit calculator.
- CSV export and browser print for reports.
- Reproducible data generation, validation, analysis notebook, SQLite initialization, and automated API/data tests.

## Architecture and stack

```text
Browser (HTML/CSS/JS + Chart.js) → FastAPI → synthetic agriculture CSV services
                                           ├→ SQLite weather cache/history/scheduler log
                                           └→ optional PyTorch plant-disease model
Python data pipeline → CSV datasets → scikit-learn evaluation → models/ and reports/
```

Python 3.11 is recommended. The startup script supports Python 3.10+ if dependencies are available. The target browser dashboard is served from the same process as the API.

## Synthetic data limitations

Agricultural production, synthetic weather reference, soil, economics, prices and recommendation examples carry `data_type=synthetic`. They are simulated and must not be represented as actual government statistics, live forecasts, market quotes, or a field diagnosis. The separate `indian_locations.csv` rows carry `data_type=administrative_reference` and cover the LGD-derived national directory snapshot (36 States/UTs, 784 districts). `indian_administrative_units.csv` also contains 7,092 subdistrict/location rows with official parent codes. The administrative source files and license are preserved in `data/real/india_admin/`; names and relationships come from a public LGD-derived snapshot synced 2026-09-23. Geographic regions are AgroVision's user-interface grouping. Agricultural metrics are district-level only, so selecting a subdistrict does not imply subdistrict-specific measurements. Crop recommendations are similarity/ranking outputs based on generated reference ranges. Do not use this prototype as sole basis for farm decisions.

The all-India district boundary layer is sourced from Survey of India via the Government of India's National Water Data Portal (NWIC). The provided boundary snapshot contains 733 district areas (source updated May 2025); it is independent from the 784-name LGD administrative directory used by the Explorer. District outlines are simplified for web rendering. District popups include 2024-25 crop, season, area, production, and yield details where reported; the supplied Maharashtra report is used for its 34 districts, while the all-India UPAg Final Estimate dataset is used elsewhere. Districts without a matching APY record remain searchable and show an explicit no-data message. The nationwide district APY dataset is mirrored from UPAg under `data/real/upag_district_apy.csv.gz`; values are converted to the report's 00-unit display. Map fill colors remain synthetic reference production. The map's OpenStreetMap basemap and Leaflet library require internet access. Regenerate the nationwide map and APY detail asset with `python scripts/india_crop_map_generator.py`.

## Weather data and operation

The Weather & Climate module uses Open-Meteo's forecast and Historical Weather APIs. Current values are model-based estimates and are explicitly **not** station observations. Historical values use ERA5-Land reanalysis; four years of data are not a long-term climate normal. The application attributes Open-Meteo and retains a four-year rolling window in `data/agrovision.sqlite`. The 784 districts come from the local administrative directory; centroid coordinates are derived from the bundled NWIC boundary geometry where available. Other districts are geocoded lazily and checked against the selected State/UT. Arbitrary locations can be searched by entering a town within the selected district.

The background worker starts with FastAPI and does not run once per page visit. Configure values from `.env.example` in the shell before starting. For example, in PowerShell:

```powershell
$env:WEATHER_AUTO_UPDATE = 'true'
$env:WEATHER_UPDATE_INTERVAL_SECONDS = '21600'
$env:WEATHER_HISTORY_BATCHES_PER_RUN = '4'
$env:WEATHER_GEOCODE_BATCH_PER_RUN = '50'
python run.py
```

`WEATHER_AUTO_UPDATE=false` disables the worker; `WEATHER_UPDATE_INTERVAL_SECONDS` has a 15-minute minimum. It exact-matches unresolved district names and states through Open-Meteo geocoding, refreshes locations with verified coordinates in small paced batches, and incrementally backfills archive history. A district that cannot be matched remains unavailable; it is never assigned another town's weather. The first full four-year district backfill is intentionally spread across scheduled runs. `GET /api/system/status` reports directory, coordinate, current-weather and history coverage, timestamps, provider/license configuration, and disease model readiness. Historical rows are fetched on demand when a district has a date gap; the service preserves cached records and prunes only dates before the rolling cutoff. Weather requires outbound internet access. Public Open-Meteo endpoints are subject to their non-commercial use terms; commercial deployment requires the appropriate paid license, customer endpoint, and API key. See [Open-Meteo pricing and terms](https://open-meteo.com/en/pricing).

Useful endpoints: `GET /api/weather/live?state=…&district=…&location=…`, `GET /api/weather/history?state=…&district=…&from_date=YYYY-MM-DD&to_date=YYYY-MM-DD`, `GET /api/weather/overview?state=…`, and `GET /api/system/status`. `GET /api/weather/{state}/{district}` remains as a backward-compatible **synthetic reference** endpoint and is not used by the live weather page.

## Plant disease model setup

The disease workflow uses the official [DigiGreen Crop Disease Images repository](https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images), declared CC BY 4.0 by Digital Green. It downloads a revision-pinned snapshot with Hugging Face Hub, reads its Parquet annotations with PyArrow, validates image references, groups multiple experts by image content hash, and records annotation disagreements. Once acquired, cleaning can run again offline. Install optional AI dependencies and acquire/clean the data with PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-disease.txt
.\.venv\Scripts\python.exe scripts\prepare_digigreen_dataset.py
.\.venv\Scripts\python.exe scripts\build_disease_knowledge.py
.\.venv\Scripts\python.exe scripts\train_digigreen_disease_model.py --architecture auto --epochs 12 --batch-size 16
.\.venv\Scripts\python.exe scripts\benchmark_disease_inference.py --label after
```

Cleaning creates `data/processed/cleaned_annotations.csv`, `reports/dataset_quality_report.json`, `reports/class_distribution.csv`, and `reports/annotation_conflicts.csv`; original annotations remain in the downloaded source snapshot. `scripts/build_disease_knowledge.py` builds a shared crop-specific registry at `data/processed/disease_knowledge.json`, preserving only attributed annotation text and leaving independently verified recommendation fields empty. Training splits by unique image before training-only augmentation, compares MobileNetV3 Small, EfficientNet-B0, and ResNet50, and trains separate crop-identification and multi-label disease heads. Rare or conflicting labels are reported rather than silently assigned. Successful training writes the model, metadata, supported-label registries, and `reports/disease_model_evaluation.json`. The API exposes `/api/disease/status`, `/api/disease/crops`, `/api/disease/supported-labels`, `/api/disease/predict-image` (plus the legacy `/api/disease/predict` alias), and `/api/disease/predict-description`. Description matches use TF-IDF word and character n-gram retrieval against crop-specific notes; similarity is not a probability or confirmed diagnosis. The image model is loaded once during application startup, uses CUDA when available, and otherwise uses CPU with four PyTorch threads by default (`DISEASE_INFERENCE_THREADS` can override it). Expert notes remain separate from verified treatment advice. Inspect held-out metrics and verify image rights before commercial deployment. The base app can run without these optional model dependencies and reports actual health status.

The current trained EfficientNet-B0 supports 26 crops and 28 diagnosis labels. On a SHA256 image-grouped 144-image test split (seed 42), crop accuracy was 46.2% (132 crop-labeled photos) and disease macro-F1 was 17.9%. This is an initial baseline, not field validation; labels with fewer than eight unique photos are excluded. Full class metrics and architecture comparisons are stored in `reports/disease_model_evaluation.json` and `models/disease_model_metadata.json`.

Crop recognition is a separate MobileNetV3 Small model initialized from the locally cached TorchVision ImageNet checkpoint and fine-tuned on all 74 DigiGreen crop labels. Run `python scripts/train_crop_recognizer_74.py --epochs 12 --batch-size 32` after dataset preparation. Training uses class-balanced sampling and random transforms online on training images only; no synthetic files are written and SHA-256 image IDs remain disjoint across train, validation and test splits. The last run trained on 724 images, validated on 95 and tested on 146: 27.4% best validation accuracy and 23.3% held-out accuracy. Only 44 crop classes have held-out samples; the per-crop report marks the others unevaluated. This model proposes crop names only; the existing disease model remains limited to its 26 trained crops. See `reports/crop_recognition_74_evaluation.json`.

## Data generation and validation

```powershell
python scripts/generate_datasets.py
python scripts/validate_datasets.py
python scripts/data_summary.py
python scripts/generate_figures.py
```

The fixed seed is `20261108`. CSVs are placed in `data/synthetic/`. Validation results are written to `reports/dataset_validation_report.txt`. The Jupyter notebook at `notebooks/AgroVision_Data_Analysis.ipynb` covers loading, inspection, statistics, missing values, duplicates, EDA, plots, correlation, and ML split preparation.

## Machine-learning workflow

Run `python scripts/train_models.py` to train and compare crop classification models on an 80/20 stratified holdout and a production regression model on synthetic rows. Artifacts are stored under `models/`, with accuracy, weighted precision/recall/F1, confusion matrix, MAE, RMSE, and R² in `reports/model_evaluation/evaluation.json`. These are synthetic-data metrics, not evidence of real-world performance. The production records are constructed from area × sampled yield, so regression scores reflect that synthetic design.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and API documentation at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Startup checks dependencies, creates folders, generates missing data, validates datasets, initializes SQLite, and serves the frontend and API. Run `python -m pytest` for the automated checks.

The dashboard stores the selected workspace in the URL hash, so reloading the browser keeps you on that workspace. Filter selections and the last successful backend query are restored for the current tab and refreshed from the API. Browsers do not retain a local image upload after a full page reload; select the image again to run a new diagnosis.

If you choose to serve `frontend/index.html` separately with VS Code Live Server (often port 5500), keep `python run.py` running too. The frontend detects that separate port and sends API requests to the local backend on port 8000.

## API

The endpoints are available under `/api`: dashboard, regions, states, districts, locations, map boundaries and production summaries, crops, production, soil, crop recommendation, production estimate, irrigation recommendation, disease upload and information, pests, live weather, forecast/history/overview, system status, fertilizers, growth stages, market prices, and profit calculator. `/api/health` reports service status. Interactive OpenAPI docs are at `/docs`.

## Reports and project status

See `reports/dataset_validation_report.txt`, `reports/model_evaluation/`, and `reports/PROJECT_COMPLETION_REPORT.md` after running the scripts. Generated figures are saved in `reports/figures/`. No screenshot is included because this repository is a source deliverable and the dashboard can be launched locally.

## Future scope

Replace representative synthetic geography and simulated data with licensed, verified sources; add field-validated agronomy rules, image datasets with verified labels, calibrated models, role-based access, geospatial boundaries, and deployment monitoring.
