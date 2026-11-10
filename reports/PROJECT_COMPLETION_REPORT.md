# AgroVision project completion report

**Build date:** 2026-11-08
**Data provenance:** Synthetic, fixed seed 20261108.

## Implementation status

This report is updated by the project build. It records implemented capabilities and verification results without claiming unavailable image classification or real-world model validity.

- [x] Reproducible synthetic datasets, schemas, IDs, and explicit data labels.
- [x] Dataset validation script and report.
- [x] Analysis notebook, data summary, and figures pipeline.
- [x] Crop classification model comparison and synthetic production regression evaluation.
- [x] FastAPI endpoints, input validation, error responses, logging, and SQLite initialization.
- [x] Responsive frontend with dynamic data, explorer, forms, charts, exports, and transparent limitations.
- [x] One-command Windows-compatible startup.
- [x] Automated test suite.
- [x] Image upload validation; classifier unavailable because there is no validated image training set/model.

## Verification results

Dataset validation: **PASS** across all 13 datasets; record-count minimums, missing values, duplicate rows, synthetic labels, finite numeric fields, crop/location foreign keys, production arithmetic, profit arithmetic, and expense totals were checked. Automated suite: **7 passed**. Python bytecode compilation, notebook JSON parsing, and inline JavaScript syntax check completed successfully. Local HTTP smoke checks returned 200 for the home page, docs, health, dashboard, states, and map endpoints.

The supplied Maharashtra APY map and source files are integrated as a separate real-data feature. The map page and static asset route both returned HTTP 200.

Synthetic holdout model evaluation (80/20; seed 42): crop recommendation Random Forest accuracy **0.2117**, weighted precision **0.2016**, weighted recall **0.2117**, weighted F1 **0.1992**; Decision Tree accuracy **0.1950**; KNN accuracy **0.1413**. Random Forest selected by weighted F1. Production regression MAE **650.22 t**, RMSE **1,429.72 t**, R² **0.9445**. Models were retrained using the project `.venv` package versions. These scores describe this synthetic dataset only and are not real-world performance estimates. The classifier is weak and must be interpreted accordingly.

## Known limitations

District list is representative. Weather and market data are not live. The frontend uses Chart.js from a public CDN. Disease information is educational synthetic reference text. Production predictions use a synthetic-data baseline. Image diagnosis is unavailable.
