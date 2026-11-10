"""Evaluate transparent baseline models on the synthetic reference data."""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
import joblib
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'/'synthetic'
MODELS = ROOT/'models'
REPORT = ROOT/'reports'/'model_evaluation'


def main():
    MODELS.mkdir(exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    rec = pd.read_csv(DATA/'crop_recommendation.csv')
    features = ['N', 'P', 'K', 'temperature_c',
                'humidity_pct', 'ph', 'rainfall_mm']
    X = rec[features]
    y = rec.crop
    Xa, Xb, ya, yb = train_test_split(
        X, y, test_size=.2, random_state=42, stratify=y)
    candidates = {'random_forest': RandomForestClassifier(n_estimators=120, min_samples_leaf=2, class_weight='balanced', random_state=42, n_jobs=-1), 'decision_tree': DecisionTreeClassifier(
        min_samples_leaf=2, class_weight='balanced', random_state=42), 'knn': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))}
    evaluations = {}
    for name, model in candidates.items():
        model.fit(Xa, ya)
        pred = model.predict(Xb)
        pr, re, f1, _ = precision_recall_fscore_support(
            yb, pred, average='weighted', zero_division=0)
        evaluations[name] = {'accuracy': accuracy_score(
            yb, pred), 'precision_weighted': pr, 'recall_weighted': re, 'f1_weighted': f1}
    best = max(candidates, key=lambda n: evaluations[n]['f1_weighted'])
    joblib.dump(candidates[best], MODELS/'crop_recommendation.joblib')
    evaluations['selected_model'] = best
    evaluations['confusion_matrix_labels'] = sorted(y.unique().tolist())
    evaluations['confusion_matrix'] = confusion_matrix(yb, candidates[best].predict(
        Xb), labels=evaluations['confusion_matrix_labels']).tolist()
    # Evaluate a fitted median-yield baseline regression because row-level synthetic inputs do not encode all causal determinants.
    p = pd.read_csv(DATA/'crop_production.csv')
    x = pd.get_dummies(p[['crop', 'season', 'area_ha', 'year']], columns=[
                       'crop', 'season'])
    target = p.production_t
    xr, xt, yr, yt = train_test_split(x, target, test_size=.2, random_state=42)
    reg = RandomForestRegressor(
        n_estimators=100, min_samples_leaf=3, random_state=42, n_jobs=-1).fit(xr, yr)
    yp = reg.predict(xt)
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    evaluations['production_regression'] = {'model': 'RandomForestRegressor', 'mae': mean_absolute_error(
        yt, yp), 'rmse': rmse, 'r2': r2_score(yt, yp), 'note': 'Synthetic-data performance; production is constructed as area × sampled yield.'}
    joblib.dump({'model': reg, 'columns': x.columns.tolist()},
                MODELS/'production_regression.joblib')
    (REPORT/'evaluation.json').write_text(json.dumps({'data_type': 'synthetic',
                                                      'split': '80/20 random, seed=42', 'crop_recommendation': evaluations}, indent=2), encoding='utf-8')
    print(json.dumps(evaluations, indent=2))


if __name__ == '__main__':
    main()
