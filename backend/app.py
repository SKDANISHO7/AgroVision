from pathlib import Path
from datetime import date
from contextlib import asynccontextmanager
import logging
import sqlite3
import sys
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'/'synthetic'
FRONT = ROOT/'frontend'
DB = ROOT/'data'/'agrovision.sqlite'
(ROOT/'logs').mkdir(exist_ok=True)
logging.basicConfig(filename=ROOT/'logs'/'app.log', level=logging.INFO,
                    format='%(asctime)s %(levelname)s %(message)s')


@asynccontextmanager
async def lifespan(_app):
    startup()
    try:
        yield
    finally:
        try:
            from .weather import stop_weather_scheduler
            stop_weather_scheduler()
        except Exception:
            logging.exception(
                'Could not stop weather background service cleanly')


app = FastAPI(title='AgroVision API', version='1.0.0',
              lifespan=lifespan,
              description='Agriculture decision support with labeled reference datasets, Open-Meteo weather services, and optional validated plant-disease inference.')
MODEL_DIR = ROOT/'models'
ML_MODELS = {}
app.add_middleware(CORSMiddleware, allow_origins=[
                   '*'], allow_methods=['*'], allow_headers=['*'])


def df(name):
    p = DATA/name
    if not p.exists():
        raise HTTPException(503, f'Dataset is missing: {name}')
    return pd.read_csv(p)


def admin_df():
    p = DATA/'indian_administrative_units.csv'
    if not p.exists():
        raise HTTPException(
            503, 'Administrative location directory is missing; regenerate datasets.')
    return pd.read_csv(p, keep_default_na=False)


def records(frame): return frame.replace({np.nan: None}).to_dict('records')


class Recommendation(BaseModel):
    N: float = Field(ge=0, le=400)
    P: float = Field(ge=0, le=200)
    K: float = Field(ge=0, le=500)
    temperature: float = Field(ge=-5, le=55)
    humidity: float = Field(ge=0, le=100)
    ph: float = Field(ge=0, le=14)
    rainfall: float = Field(ge=0, le=5000)


class Irrigation(BaseModel):
    crop: str
    growth_stage: str
    temperature: float = 25
    humidity: float = 60
    rainfall: float = 0
    soil_moisture: float = 25


class Profit(BaseModel):
    crop: str
    area_ha: float = Field(gt=0, le=100000)
    price_per_quintal: float = Field(gt=0)
    yield_t_ha: float = Field(gt=0)
    seed_expenses: float = 0
    fertilizer_expenses: float = 0
    irrigation_expenses: float = 0
    labour_expenses: float = 0
    other_expenses: float = 0


class DiseaseDescription(BaseModel):
    crop: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=10, max_length=1200)


def startup():
    (ROOT/'logs').mkdir(exist_ok=True)
    (ROOT/'uploads').mkdir(exist_ok=True)
    with sqlite3.connect(DB) as con:
        con.execute(
            'CREATE TABLE IF NOT EXISTS activity (id INTEGER PRIMARY KEY, action TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP)')
    for name in ('crop_recommendation', 'production_regression'):
        path = MODEL_DIR/f'{name}.joblib'
        if path.exists():
            try:
                ML_MODELS[name] = joblib.load(path)
            except Exception:
                logging.exception(
                    'Could not load model artifact %s', path.name)
    try:
        from .disease import disease_status
        from .disease_knowledge import status as knowledge_status
        disease_state = disease_status()
        knowledge_state = knowledge_status()
        logging.info('Disease service startup: model_ready=%s device=%s knowledge_ready=%s',
                     disease_state.get(
                         'available'), disease_state.get('device'),
                     knowledge_state.get('available'))
    except Exception:
        logging.exception('Could not initialize disease inference service')
    try:
        from .weather import start_weather_scheduler
        start_weather_scheduler()
    except Exception:
        logging.exception('Could not initialize weather background service')


@app.get('/api/dashboard')
def dashboard():
    l = df('indian_locations.csv')
    units = admin_df()
    p = df('crop_production.csv')
    w = df('weather_data.csv')
    m = df('market_prices.csv')
    c = df('crop_information.csv')
    return {'synthetic': True, 'states': int((units.unit_type == 'state').sum()), 'districts': int((units.unit_type == 'district').sum()), 'locations': int((units.unit_type == 'location').sum()), 'regions': int(units.region.nunique()), 'crops': int(c.crop_name.nunique()), 'production_records': len(p), 'production_by_crop': records(p.groupby('crop', as_index=False).production_t.sum().sort_values('production_t', ascending=False).head(10)), 'seasonal_production': records(p.groupby('season', as_index=False).production_t.sum()), 'monthly_prices': records(m.groupby('month', as_index=False).price_per_quintal_inr.mean()), 'weather': records(w.tail(1)), 'district_coverage': len(l)}


@app.get('/api/states')
def states(region: str | None = None):
    d = admin_df()
    d = d[d.unit_type == 'state']
    if region:
        d = d[d.region.str.casefold() == region.casefold()]
    return sorted(d.state.tolist())


@app.get('/api/regions')
def regions():
    d = admin_df()
    x = d[d.unit_type == 'state'].groupby(
        'region').state.nunique().sort_index()
    return [{'region': str(name), 'states': int(count)} for name, count in x.items()]


@app.get('/api/districts/{state}')
def districts(state: str):
    d = df('indian_locations.csv')
    x = d[d.state.str.casefold() == state.casefold()]
    if x.empty:
        raise HTTPException(404, 'State or Union Territory not found')
    return x[['district', 'district_id', 'region']].to_dict('records')


@app.get('/api/locations/{state}/{district}')
def locations(state: str, district: str):
    d = admin_df()
    x = d[(d.unit_type == 'location') & (d.state.str.casefold() ==
                                         state.casefold()) & (d.district.str.casefold() == district.casefold())]
    if x.empty:
        valid = ((d.unit_type == 'district') & (d.state.str.casefold() == state.casefold()) & (
            d.district.str.casefold() == district.casefold())).any()
        if not valid:
            raise HTTPException(
                404, 'District not found for the selected State or UT')
    return x[['location', 'location_code', 'district_code', 'region']].to_dict('records')


@app.get('/api/map/production')
def map_production(crop: str = 'Rice'):
    d = df('crop_production.csv')
    d = d[d.crop.str.casefold() == crop.casefold()]
    if d.empty:
        raise HTTPException(
            404, 'No production reference records for this crop')
    out = d.groupby(['state', 'district'], as_index=False).agg(
        production_t=('production_t', 'sum'), area_ha=('area_ha', 'sum'))
    out['productivity_t_ha'] = out.production_t / out.area_ha
    out['data_type'] = 'synthetic'
    return records(out)


@app.get('/api/map/boundaries')
def map_boundaries():
    path = FRONT / 'india_district_boundaries.geojson.gz'
    if not path.exists():
        raise HTTPException(
            503, 'India district boundary layer is missing; regenerate the map.')
    return FileResponse(path, media_type='application/geo+json', headers={
        'Content-Encoding': 'gzip', 'Vary': 'Accept-Encoding'})


@app.get('/api/crops')
def crops(): return records(df('crop_information.csv'))


@app.get('/api/production')
def production(state: str | None = None, district: str | None = None, crop: str | None = None, season: str | None = None, year: int | None = None, limit: int = 500):
    d = df('crop_production.csv')
    for col, val in [('state', state), ('district', district), ('crop', crop), ('season', season), ('year', year)]:
        if val is not None:
            d = d[d[col].astype(str).str.casefold() == str(val).casefold()]
    return records(d.head(min(limit, 5000)))


@app.get('/api/soil')
def soil(state: str | None = None, district: str | None = None):
    d = df('soil_information.csv')
    if state:
        d = d[d.state.str.casefold() == state.casefold()]
    if district:
        d = d[d.district.str.casefold() == district.casefold()]
    return records(d.head(100))


@app.post('/api/recommend-crop')
def recommend(q: Recommendation):
    crops = df('crop_information.csv')
    ref = df('crop_recommendation.csv')
    x = q.model_dump()
    out = []
    for _, c in crops.iterrows():
        subset = ref[ref.crop == c.crop_name]
        scores = []
        if not subset.empty:
            for feat, val, scale in [('N', x['N'], 90), ('P', x['P'], 35), ('K', x['K'], 100), ('temperature_c', x['temperature'], 8), ('humidity_pct', x['humidity'], 25), ('ph', x['ph'], 1.5), ('rainfall_mm', x['rainfall'], max(200, c.water_requirement_mm*.35))]:
                scores.append(
                    float(np.exp(-abs(val-subset[feat].median())/scale)))
        scores += [float(np.clip(1-abs(x['temperature']-(c.temp_min_c+c.temp_max_c)/2)/20, 0, 1)), float(
            np.clip(1-abs(x['rainfall']-c.water_requirement_mm)/max(c.water_requirement_mm, 1), 0, 1))]
        out.append({'crop': c.crop_name, 'suitability_score': round(float(np.mean(scores))*100, 1),
                   'explanation': 'Indicative similarity to synthetic crop and environment reference ranges.'})
    out.sort(key=lambda z: z['suitability_score'], reverse=True)
    model_estimate = None
    model = ML_MODELS.get('crop_recommendation')
    if model is not None:
        features = {'N': x['N'], 'P': x['P'], 'K': x['K'], 'temperature_c': x['temperature'],
                    'humidity_pct': x['humidity'], 'ph': x['ph'], 'rainfall_mm': x['rainfall']}
        row = pd.DataFrame([features], columns=[
                           'N', 'P', 'K', 'temperature_c', 'humidity_pct', 'ph', 'rainfall_mm'])
        model_estimate = {'crop': str(model.predict(row)[0]), 'confidence': round(float(np.max(model.predict_proba(
            row)))*100, 1), 'data_type': 'synthetic', 'caveat': 'Low holdout accuracy; model estimate is experimental.'}
    return {'recommended_crop': out[0]['crop'], 'suitability_score': out[0]['suitability_score'], 'alternatives': out[1:4], 'similarity_method': 'Synthetic reference range similarity', 'model_estimate': model_estimate, 'synthetic': True}


@app.post('/api/predict-production')
def predict_prod(state: str, crop: str, area_ha: float, season: str = 'Kharif'):
    d = df('crop_production.csv')
    rows = d[d.crop.str.casefold() == crop.casefold()]
    if rows.empty:
        raise HTTPException(404, 'Crop not found')
    return {'crop': crop, 'area_ha': area_ha, 'indicative_yield_t_ha': round(float(rows.productivity_t_ha.median()), 3), 'predicted_production_t': round(float(area_ha*rows.productivity_t_ha.median()), 3), 'season': season, 'synthetic': True, 'method': 'Median synthetic productivity baseline'}


@app.post('/api/irrigation/recommend')
def irrigation(q: Irrigation):
    d = df('irrigation_data.csv')
    x = d[(d.crop.str.casefold() == q.crop.casefold()) & (
        d.growth_stage.str.casefold() == q.growth_stage.casefold())]
    if x.empty:
        raise HTTPException(404, 'Crop and growth stage combination not found')
    r = x.iloc[0].to_dict()
    deficit = max(0, float(r['water_requirement_mm'])-q.rainfall)
    adjust = float(np.clip((30-q.soil_moisture)/30, .15, 1.5))
    water = round(deficit*adjust, 1)
    return {'water_requirement_mm': water, 'irrigation_interval_days': int(r['irrigation_interval_days']), 'recommendation': 'Irrigate soon' if water > 10 else 'Monitor soil moisture; recent rainfall may be sufficient', 'explanation': 'Indicative rule using stage demand, rainfall and reported soil moisture.', 'synthetic': True}


@app.post('/api/disease/predict')
@app.post('/api/disease/predict-image')
async def disease_predict(image: UploadFile = File(...), selected_crop: str = Form(...)):
    body = await image.read(10_000_001)
    return await run_in_threadpool(image_upload_result, image.filename, image.content_type,
                                   body, selected_crop)


@app.get('/api/disease/status')
def disease_model_status():
    from .disease import disease_status
    return disease_status()


@app.get('/api/disease/crops')
def disease_crops():
    from .disease import dataset_crop_catalog
    crops = dataset_crop_catalog()
    return {'available': bool(crops), 'source': 'reports/digigreen_full_class_audit.json', 'crops': crops,
            'disease_model_crop_count': sum(bool(item['disease_model_available']) for item in crops)}


@app.post('/api/disease/recognize-crop')
async def recognize_crop_endpoint(image: UploadFile = File(...)):
    from .disease import _decode_image
    from .crop_recognition import recognize_crop
    body = await image.read(10_000_001)
    _, decoded = _decode_image(image.filename, image.content_type, body)
    result = await run_in_threadpool(recognize_crop, decoded)
    crop = result.get('detected_crop')
    registry = {item['name'].casefold(): item for item in __import__(
        'backend.disease', fromlist=['dataset_crop_catalog']).dataset_crop_catalog()}
    item = registry.get((crop or '').casefold(), {})
    return result | {'disease_model_available': bool(item.get('disease_model_available')),
                     'selected_crop': None, 'manual_confirmation_required': True}


@app.get('/api/disease/supported-labels')
def disease_supported_labels(crop: str | None = None):
    from .disease import supported_crop_catalog, supported_disease_catalog
    from .disease_knowledge import references, status as knowledge_status
    labels = supported_disease_catalog()
    knowledge = knowledge_status()
    crop_names = [item['name'] for item in supported_crop_catalog()]
    if crop and not any(value.casefold() == crop.strip().casefold() for value in crop_names):
        raise HTTPException(
            422, 'Select a crop from the supported crop registry.')
    records_out = references(crop.strip(), [
                             item['name'] for item in labels]) if crop and knowledge.get('available') else []
    return {'available': bool(knowledge.get('available') and labels), 'crop': crop,
            'supported_crops': crop_names, 'labels': labels, 'records': records_out,
            'knowledge': knowledge}


@app.post('/api/disease/predict-description')
def disease_description_prediction(request: DiseaseDescription):
    from .disease import predict_description
    return predict_description(request.crop, request.description)


def image_upload_result(filename, content_type, body, selected_crop=None):
    from .disease import predict_image
    return predict_image(filename, content_type, body, selected_crop)


@app.get('/api/disease/information')
def disease_info(crop: str | None = None):
    from .disease import supported_crop_catalog, supported_disease_catalog
    from .disease_knowledge import references
    crop_names = [item['name'] for item in supported_crop_catalog()]
    if crop and not any(value.casefold() == crop.strip().casefold() for value in crop_names):
        return []
    labels = [item['name'] for item in supported_disease_catalog()]
    if crop:
        return references(crop.strip(), labels)
    return [record for crop_name in crop_names for record in references(crop_name, labels)]


@app.get('/api/pests')
def pests(crop: str | None = None):
    d = df('pest_information.csv')
    if crop:
        d = d[d.crop.str.casefold() == crop.casefold()]
    return records(d.head(200))


@app.get('/api/weather/{state}/{district}')
def weather(state: str, district: str):
    d = df('weather_data.csv')
    x = d[(d.state.str.casefold() == state.casefold()) & (
        d.district.str.casefold() == district.casefold())]
    if x.empty:
        raise HTTPException(404, 'Weather records not found')
    return {'synthetic': True, 'live': False, 'records': records(x.tail(36))}


@app.get('/api/weather/live')
def live_weather(state: str, district: str, location: str | None = None, refresh: bool = False):
    from .weather import live_weather as fetch_live_weather
    return fetch_live_weather(state, district, location, refresh)


@app.get('/api/weather/history')
def weather_history(state: str, district: str, from_date: date | None = None,
                    to_date: date | None = None, location: str | None = None):
    from .weather import historical_weather
    return historical_weather(state, district, from_date, to_date, location)


@app.get('/api/weather/overview')
def live_weather_overview(state: str | None = None):
    from .weather import weather_overview
    return weather_overview(state)


@app.get('/api/system/status')
def system_status():
    from .weather import system_status as read_system_status
    return read_system_status()


@app.get('/api/fertilizers')
def fertilizers(crop: str | None = None):
    d = df('fertilizer_data.csv')
    if crop:
        d = d[d.crop.str.casefold() == crop.casefold()]
    return records(d)


@app.get('/api/growth-stages')
def growth(crop: str | None = None):
    d = df('growth_stages.csv')
    if crop:
        d = d[d.crop.str.casefold() == crop.casefold()]
    return records(d)


@app.get('/api/market-prices')
def market(state: str | None = None, district: str | None = None, crop: str | None = None):
    d = df('market_prices.csv')
    for col, val in [('state', state), ('district', district), ('crop', crop)]:
        if val:
            d = d[d[col].str.casefold() == val.casefold()]
    return records(d.head(1000))


@app.post('/api/profit-calculator')
def profit(q: Profit):
    revenue = q.area_ha*q.yield_t_ha*10*q.price_per_quintal
    expenses = q.seed_expenses+q.fertilizer_expenses + \
        q.irrigation_expenses+q.labour_expenses+q.other_expenses
    return {'crop': q.crop, 'production_t': round(q.area_ha*q.yield_t_ha, 3), 'revenue_inr': round(revenue, 2), 'total_expenses_inr': round(expenses, 2), 'profit_loss_inr': round(revenue-expenses, 2), 'synthetic_estimate': True}


@app.get('/api/health')
def health():
    from .disease import disease_status
    disease = disease_status()
    return {'status': 'ok', 'agricultural_reference_data': 'synthetic',
            'disease_model_loaded': disease.get('available', False),
            'disease_device': disease.get('device'),
            'description_retrieval_available': disease.get('description_available', False)}


@app.get('/')
def index(): return FileResponse(FRONT/'index.html')


app.mount('/static', StaticFiles(directory=FRONT), name='static')
