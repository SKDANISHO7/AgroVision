from scripts.validate_datasets import validate
from backend import app as api
from fastapi import HTTPException
import sys
import io
import os
from pathlib import Path
import pandas as pd
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('WEATHER_AUTO_UPDATE', 'false')


def test_datasets_have_expected_scale():
    assert len(pd.read_csv(ROOT/'data/synthetic/crop_production.csv')) >= 50000
    assert len(pd.read_csv(ROOT/'data/synthetic/weather_data.csv')) >= 20000


def test_dataset_validation_passes(capsys):
    assert validate()
    capsys.readouterr()


def test_dashboard_and_reference_lookups():
    d = api.dashboard()
    assert d['synthetic'] and d['states'] == 36 and d['crops'] >= 30
    try:
        api.districts('Invalid')
        assert False
    except HTTPException as exc:
        assert exc.status_code == 404
    assert api.districts('Tamil Nadu')
    assert api.fertilizers('Rice')
    assert api.disease_info('Rice')
    assert api.pests('Rice') and api.growth('Rice')
    assert api.production(state='Tamil Nadu', crop='Rice')
    assert api.market(state='Tamil Nadu', crop='Rice')
    assert api.weather('Tamil Nadu', 'Coimbatore')['records']


def test_national_region_state_district_location_hierarchy():
    d = api.dashboard()
    assert (d['states'], d['districts'], d['locations']) == (36, 784, 7092)
    regions = api.regions()
    assert {x['region'] for x in regions} == {'North', 'South',
                                              'East', 'West', 'Central', 'Northeast', 'Islands'}
    assert len(api.states('West')) == 4
    districts = api.districts('Maharashtra')
    assert len(districts) == 36
    assert any(x['district'] == 'Pune' for x in districts)
    locations = api.locations('Maharashtra', 'Pune')
    assert locations and all(x['location'] for x in locations)
    try:
        api.locations('Maharashtra', 'Not a district')
        assert False
    except HTTPException as exc:
        assert exc.status_code == 404


def test_india_map_layers_are_backend_connected():
    rows = api.map_production('Rice')
    assert len(rows) == 784 and all(
        x['data_type'] == 'synthetic' for x in rows)
    assert (ROOT/'frontend/india_crop_map.html').exists()
    assert (ROOT/'frontend/india_district_boundaries.geojson.gz').exists()
    assert (ROOT/'frontend/india_district_apy_2024_25.json.gz').exists()


def test_recommendation_irrigation_and_profit():
    api.startup()
    r = api.recommend(api.Recommendation(N=100, P=50, K=100,
                      temperature=25, humidity=60, ph=6.5, rainfall=750))
    assert r['recommended_crop']
    assert r['model_estimate'] and r['model_estimate']['data_type'] == 'synthetic'
    assert api.predict_prod('Tamil Nadu', 'Rice', 2)[
        'predicted_production_t'] > 0
    r = api.irrigation(api.Irrigation(crop='Rice', growth_stage='Vegetative',
                       temperature=30, humidity=60, rainfall=0, soil_moisture=15))
    assert r['water_requirement_mm'] >= 0
    r = api.profit(api.Profit(crop='Rice', area_ha=2,
                   yield_t_ha=3, price_per_quintal=2000))
    assert r['revenue_inr'] == 120000


def test_image_upload_validation_and_model_response():
    import numpy as np
    image = Image.fromarray(np.random.default_rng(4).integers(20, 230, (192, 256, 3), dtype=np.uint8))
    buf = io.BytesIO()
    image.save(buf, format='JPEG')
    r = api.image_upload_result('leaf.jpg', 'image/jpeg', buf.getvalue(), 'Tomato')
    assert r['image']['width'] == 256
    assert r['selected_crop'] == 'Tomato'
    assert r.get('reason') in {'model_not_ready', 'image_quality_rejected', 'crop_uncertain',
                           'crop_mismatch', 'disease_uncertain', None}
    try:
        api.image_upload_result('leaf.jpg', 'image/jpeg', buf.getvalue())
        assert False, 'crop choice is required'
    except HTTPException as exc:
        assert exc.status_code == 422
    try:
        api.image_upload_result('bad.txt', 'text/plain', b'x')
        assert False
    except HTTPException as exc:
        assert exc.status_code == 415
    try:
        api.image_upload_result('bad.jpg', 'image/jpeg', b'not an image')
        assert False
    except HTTPException as exc:
        assert exc.status_code == 422
    try:
        api.image_upload_result('misleading.png', 'image/jpeg', buf.getvalue())
        assert False
    except HTTPException as exc:
        assert exc.status_code == 415
    try:
        api.image_upload_result('large.jpg', 'image/jpeg', b'x'*10_000_001)
        assert False
    except HTTPException as exc:
        assert exc.status_code == 413


def test_trained_disease_model_inference_on_held_out_image():
    import pytest
    import json
    import csv
    from backend.disease import predict_image
    model = ROOT/'models'/'disease_classifier.pt'
    manifest = ROOT/'data'/'processed'/'cleaned_annotations.csv'
    dataset_root = ROOT/'data'/'plant_disease'/'digigreen'
    metadata_path = ROOT/'models'/'disease_model_metadata.json'
    if not model.is_file() or not manifest.is_file() or not metadata_path.is_file():
        pytest.skip(
            'Trained DigiGreen model or acquired held-out dataset sample is not present.')
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    with manifest.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    test_image_ids = set(metadata['split'].get('test_image_ids', []))
    sample_row = next((row for row in rows if row['image_id'] in test_image_ids and
                       row['canonical_crop'] in metadata['crop_classes']), None)
    if sample_row is None:
        pytest.skip('No crop-labeled DigiGreen held-out sample is available.')
    sample = dataset_root/sample_row['image_path']
    result = predict_image(sample.name, 'image/jpeg', sample.read_bytes(), sample_row['canonical_crop'])
    assert result['selected_crop'] == sample_row['canonical_crop']
    assert result['synthetic'] is False
    assert result.get('reason') in (None, 'crop_uncertain', 'crop_mismatch', 'disease_uncertain')
    if result.get('crop_confidence') is not None:
        assert 0 <= result['crop_confidence'] <= 1
    if result.get('predictions'):
        assert all(0 <= row['confidence'] <= 1 for row in result['predictions'])


def test_disease_health_does_not_treat_existing_files_as_a_loaded_model(tmp_path, monkeypatch):
    import json
    from backend import disease
    weights = tmp_path/'disease_classifier.pt'
    metadata = tmp_path/'disease_model_metadata.json'
    weights.write_bytes(b'not a real checkpoint')
    metadata.write_text(json.dumps({'model_type': 'not the crop disease model'}), encoding='utf-8')
    monkeypatch.setenv('DISEASE_MODEL_PATH', str(weights))
    monkeypatch.setenv('DISEASE_MODEL_METADATA_PATH', str(metadata))
    disease._model = None
    disease._metadata = None
    disease._model_error = None
    disease._loaded_signature = None
    status = disease.disease_status()
    assert status['configured'] is True
    assert status['weights_available'] is True and status['metadata_available'] is True
    assert status['available'] is False and status['ready_for_inference'] is False
    assert 'not for the crop-gated' in status['reason']


def test_digigreen_cleaner_groups_duplicate_photos_and_preserves_labels(tmp_path):
    import csv
    import json
    from PIL import Image
    from scripts.prepare_digigreen_dataset import prepare
    source = tmp_path/'source'
    (source/'images').mkdir(parents=True)
    image = Image.effect_noise((160, 160), 80).convert('RGB')
    image.save(source/'images'/'001.jpg')
    image.save(source/'images'/'duplicate-content.jpg')
    Image.effect_noise((160, 160), 30).convert('RGB').save(source/'images'/'002.jpg')
    records = [
        {'image_file': 'images/001.jpg', 'crop': 'Tomato', 'diagnosis': 'Healthy', 'details': 'one expert note'},
        {'image_file': 'images/duplicate-content.jpg', 'crop': 'tomato', 'diagnosis': 'Early Blight; Aphids', 'details': 'another expert note'},
        {'image_file': 'images/002.jpg', 'crop': 'Potato', 'diagnosis': 'Aphids', 'details': 'potato note'},
        {'image_file': 'images/missing.jpg', 'crop': 'Tomato', 'diagnosis': 'Healthy', 'details': ''},
    ]
    report = prepare(source, records, {'source_url': 'fixture', 'license': 'CC-BY-4.0', 'revision': 'test'}, tmp_path/'project')
    manifest = tmp_path/'project'/'data'/'processed'/'cleaned_annotations.csv'
    with manifest.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert report['annotation_rows_received'] == 4
    assert report['unique_photo_content_hashes'] == 2
    assert report['duplicate_content_file_groups'] == 1
    assert report['missing_or_invalid_image_references'] == 1
    duplicate = next(row for row in rows if row['duplicate_image_hash'] == 'True')
    assert duplicate['annotation_count'] == '2'
    assert set(json.loads(duplicate['diagnoses_json'])) == {'Healthy', 'Early Blight', 'Aphids'}
    assert len(json.loads(duplicate['expert_notes_json'])) == 2
    assert report['images_with_expert_conflicts'] == 1


def test_weather_schema_coverage_and_rolling_retention(tmp_path, monkeypatch):
    from datetime import timedelta
    from backend import weather as service
    monkeypatch.setattr(service, 'DB', tmp_path/'weather.sqlite')
    monkeypatch.setattr(service, '_seeded', False)
    coverage = service.initialize_weather_service()
    assert coverage['districts'] == 784
    assert coverage['geocoded_districts'] > 600
    with service._db() as con:
        loc = con.execute(
            'SELECT id FROM weather_locations LIMIT 1').fetchone()[0]
        old = (service._archive_start()-timedelta(days=1)).isoformat()
        con.execute("INSERT INTO weather_history_daily(location_id,valid_date,fetched_at,source,data_kind) VALUES(?,?,?,?,?)",
                    (loc, old, service._stamp(), 'test', 'reanalysis'))
    assert service.run_retention_cleanup() == 1
    assert service.system_status()['weather']['districts'] == 784


def test_live_weather_routes_are_connected_without_network():
    from backend import weather as service
    status = service.system_status()
    assert status['disease']['domain'] == 'plant_disease'
    assert '/api/weather/live' in [route.path for route in api.app.routes]
    assert '/api/weather/history' in [route.path for route in api.app.routes]
    assert '/api/weather/overview' in [route.path for route in api.app.routes]
    assert '/api/system/status' in [route.path for route in api.app.routes]
    assert '/api/disease/status' in [route.path for route in api.app.routes]


def test_weather_scheduler_starts_and_stops_without_page_triggered_work(monkeypatch):
    from backend import weather as service
    monkeypatch.setenv('WEATHER_AUTO_UPDATE', 'true')
    monkeypatch.setenv('WEATHER_INITIAL_DELAY_SECONDS', '3600')
    service.start_weather_scheduler()
    assert service._worker and service._worker.is_alive()
    service.stop_weather_scheduler()
    assert not service._worker.is_alive()


def test_weather_returns_cached_value_when_provider_fails(tmp_path, monkeypatch):
    from backend import weather as service
    monkeypatch.setattr(service, 'DB', tmp_path/'fallback.sqlite')
    monkeypatch.setattr(service, '_seeded', False)
    service.initialize_weather_service()
    with service._db() as con:
        location = con.execute(
            "SELECT state,district,id FROM weather_locations WHERE latitude IS NOT NULL LIMIT 1").fetchone()
        con.execute("INSERT INTO weather_current(location_id,valid_time,temperature_c,fetched_at,source,data_kind) VALUES(?,?,?,?,?,?)",
                    (location['id'], '2026-11-09T12:00', '28.0', service._stamp(), 'Open-Meteo', 'model_based_current'))

    def fail(_): raise RuntimeError('provider offline')
    monkeypatch.setattr(service, '_fetch_forecast_batch', fail)
    cached = service.live_weather(
        location['state'], location['district'], refresh=True)
    assert cached['available'] and cached['stale'] and cached['current']['temperature_c'] == 28.0


def test_admin_directory_is_28_states_8_uts_and_duplicate_free():
    from backend import weather as service
    coverage = service.administrative_coverage()
    assert coverage['state_count'] == 36 and coverage['union_territory_count'] == 8
    assert coverage['regular_state_count'] == 28 and coverage['district_count'] == 784
    assert coverage['duplicate_state_districts'] == 0 and coverage['directory_verified'] is True
    assert coverage['source_snapshot_date'] == '2026-09-23'


def test_geocoder_rejects_same_state_but_wrong_district(monkeypatch):
    from backend import weather as service
    monkeypatch.setattr(service, '_request_json', lambda *a, **k: {'results': [
        {'name': 'Pune', 'admin1': 'Maharashtra', 'admin2': 'Satara', 'country_code': 'IN', 'latitude': 17.68, 'longitude': 74.02}]})
    assert service._geocode('Maharashtra', 'Pune') is None
    monkeypatch.setattr(service, '_request_json', lambda *a, **k: {'results': [
        {'name': 'Pune', 'admin1': 'Maharashtra', 'admin2': 'Pune', 'country_code': 'IN', 'latitude': 18.52, 'longitude': 73.85}]})
    point = service._geocode('Maharashtra', 'Pune')
    assert point and point[:2] == (18.52, 73.85)


def test_history_upsert_is_chronological_duplicate_safe_and_never_regresses_sync(tmp_path, monkeypatch):
    from backend import weather as service
    from datetime import date
    monkeypatch.setattr(service, 'DB', tmp_path/'history.sqlite')
    monkeypatch.setattr(service, '_seeded', False)
    service.initialize_weather_service()
    with service._db() as con:
        location = con.execute(
            'SELECT * FROM weather_locations WHERE latitude IS NOT NULL LIMIT 1').fetchone()
    payload = {'daily': {'time': ['2024-03-02', '2024-03-01'], 'temperature_2m_mean': [12, 11],
                         'precipitation_sum': [2, 1]}}
    assert service._save_history_response(
        [location], payload, date(2024, 3, 2)) == 2
    assert service._save_history_response(
        [location], payload, date(2024, 3, 2)) == 2
    with service._db() as con:
        rows = con.execute(
            'SELECT valid_date,temperature_mean_c FROM weather_history_daily WHERE location_id=? ORDER BY valid_date', (location['id'],)).fetchall()
        synced = con.execute(
            'SELECT history_synced_through FROM weather_locations WHERE id=?', (location['id'],)).fetchone()[0]
    assert [(r['valid_date'], r['temperature_mean_c'])
            for r in rows] == [('2024-03-01', 11), ('2024-03-02', 12)]
    assert synced == '2024-03-02'
    service._save_history_response([location], {'daily': {
                                   'time': ['2024-02-29'], 'temperature_2m_mean': [10]}}, date(2024, 2, 29))
    with service._db() as con:
        assert con.execute('SELECT history_synced_through FROM weather_locations WHERE id=?',
                           (location['id'],)).fetchone()[0] == '2024-03-02'
        assert con.execute('SELECT count(*) FROM weather_history_daily WHERE location_id=?',
                           (location['id'],)).fetchone()[0] == 3


def test_history_backfill_resumes_at_first_missing_day(tmp_path, monkeypatch):
    from backend import weather as service
    from datetime import date, datetime, timezone
    monkeypatch.setattr(service, 'DB', tmp_path/'gap.sqlite')
    monkeypatch.setattr(service, '_seeded', False)
    monkeypatch.setattr(service, '_archive_start', lambda: date(2024, 1, 1))
    monkeypatch.setattr(service, '_utc_now', lambda: datetime(
        2024, 1, 6, tzinfo=timezone.utc))
    service.initialize_weather_service()
    with service._db() as con:
        location = con.execute(
            'SELECT * FROM weather_locations WHERE latitude IS NOT NULL LIMIT 1').fetchone()
        con.executemany('INSERT INTO weather_history_daily(location_id,valid_date,fetched_at,source,data_kind) VALUES(?,?,?,?,?)', [
            (location['id'], '2024-01-01',
             service._stamp(), 'Open-Meteo', 'reanalysis'),
            (location['id'], '2024-01-03', service._stamp(), 'Open-Meteo', 'reanalysis')])
    calls = []

    def fill_gap(locations, start, end):
        calls.append((start, end))
        return service._save_history_response(locations, {'daily': {'time': ['2024-01-04', '2024-01-02'],
                                                                    'temperature_2m_mean': [4, 2]}}, end)
    monkeypatch.setattr(service, '_fetch_history_batch', fill_gap)
    service._sync_history_batch([location])
    assert calls == [(date(2024, 1, 2), date(2024, 1, 4))]
    with service._db() as con:
        dates = [r[0] for r in con.execute(
            'SELECT valid_date FROM weather_history_daily WHERE location_id=? ORDER BY valid_date', (location['id'],))]
    assert dates == ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04']


def test_failed_archive_response_preserves_existing_history(tmp_path, monkeypatch):
    from backend import weather as service
    from datetime import date
    monkeypatch.setattr(service, 'DB', tmp_path/'preserve.sqlite')
    monkeypatch.setattr(service, '_seeded', False)
    service.initialize_weather_service()
    with service._db() as con:
        location = con.execute(
            'SELECT state,district,id FROM weather_locations WHERE latitude IS NOT NULL LIMIT 1').fetchone()
        con.execute('INSERT INTO weather_history_daily(location_id,valid_date,fetched_at,source,data_kind) VALUES(?,?,?,?,?)',
                    (location['id'], '2024-01-01', service._stamp(), 'Open-Meteo', 'reanalysis'))

    def fail(*args, **kwargs): raise RuntimeError('provider rate limited')
    monkeypatch.setattr(service, '_fetch_history_batch', fail)
    try:
        service.historical_weather(
            location['state'], location['district'], date(2024, 1, 1), date(2024, 1, 2))
        assert False
    except HTTPException as exc:
        assert exc.status_code == 502
    with service._db() as con:
        assert con.execute('SELECT count(*) FROM weather_history_daily WHERE location_id=?',
                           (location['id'],)).fetchone()[0] == 1


def test_weather_job_database_lease_prevents_overlap(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from backend import weather as service
    monkeypatch.setattr(service, 'DB', tmp_path/'lease.sqlite')
    monkeypatch.setattr(service, '_seeded', False)
    service.initialize_weather_service()
    owner = service._acquire_job_lock('india_weather_refresh')
    assert owner and service._acquire_job_lock('india_weather_refresh') is None
    service._release_job_lock('india_weather_refresh', owner)
    gate = threading.Barrier(2)

    def race():
        gate.wait()
        return service._acquire_job_lock('india_weather_refresh')
    with ThreadPoolExecutor(max_workers=2) as pool:
        owners = list(pool.map(lambda _: race(), range(2)))
    winners = [value for value in owners if value]
    assert len(winners) == 1
    service._release_job_lock('india_weather_refresh', winners[0])


def test_weather_lease_recovers_dead_worker_without_touching_weather_rows(tmp_path, monkeypatch):
    from datetime import timedelta
    from backend import weather as service
    monkeypatch.setattr(service, 'DB', tmp_path/'stale-lease.sqlite')
    monkeypatch.setattr(service, '_seeded', False)
    service.initialize_weather_service()
    now = service._utc_now()
    with service._db() as con:
        con.execute("INSERT INTO weather_job_runs(job_name,status,started_at) VALUES(?,?,?)",
                    ('india_weather_refresh', 'running', service._stamp(now-timedelta(minutes=2))))
        con.execute("INSERT INTO weather_job_lock(name,owner,lease_until,owner_pid) VALUES(?,?,?,?)",
                    ('india_weather_refresh', 'dead-worker', service._stamp(now+timedelta(hours=1)), 99999999))
    owner = service._acquire_job_lock('india_weather_refresh')
    assert owner
    with service._db() as con:
        assert con.execute("SELECT status FROM weather_job_runs WHERE id=1").fetchone()[
            0] == 'interrupted'
        assert con.execute(
            "SELECT count(*) FROM weather_history_daily").fetchone()[0] == 0
    service._release_job_lock('india_weather_refresh', owner)


def test_weather_rate_limit_sets_persistent_cooldown_and_stops_retry_storm(tmp_path, monkeypatch):
    import pytest
    from backend import weather as service
    monkeypatch.setattr(service, 'DB', tmp_path/'provider-state.sqlite')
    monkeypatch.setattr(service, '_seeded', False)
    service.initialize_weather_service()

    class LimitedResponse:
        status_code = 429
        headers = {'Retry-After': '120'}
        text = 'provider quota exceeded'
    monkeypatch.setattr(service.requests, 'get',
                        lambda *args, **kwargs: LimitedResponse())
    with pytest.raises(service.ProviderRateLimitedError, match='rate limit'):
        service._request_json('https://weather.invalid/test', {})
    with service._db() as con:
        state = con.execute(
            'SELECT cooldown_until,last_error FROM weather_provider_state WHERE name=?', ('open_meteo',)).fetchone()
    assert state and 'quota exceeded' in state[1]

    def forbidden_request(*args, **kwargs):
        raise AssertionError(
            'An open cooldown must prevent another API request.')
    monkeypatch.setattr(service.requests, 'get', forbidden_request)
    with pytest.raises(service.ProviderRateLimitedError, match='cooldown active'):
        service._request_json('https://weather.invalid/test', {})


def test_weather_refresh_skips_recent_locations_but_keeps_stale_queue(tmp_path, monkeypatch):
    from backend import weather as service
    monkeypatch.setattr(service, 'DB', tmp_path/'stale-forecast.sqlite')
    monkeypatch.setattr(service, '_seeded', False)
    service.initialize_weather_service()
    with service._db() as con:
        fresh = con.execute(
            'SELECT * FROM weather_locations WHERE latitude IS NOT NULL LIMIT 1').fetchone()
        con.execute("INSERT INTO weather_current(location_id,valid_time,fetched_at,source,data_kind) VALUES(?,?,?,?,?)",
                    (fresh['id'], service._utc_now().isoformat(timespec='minutes'), service._stamp(),
                     'Open-Meteo', 'model_based_current'))
    queued = {row['id']
              for row in service._locations_needing_forecast_refresh()}
    assert fresh['id'] not in queued
    assert len(queued) > 0


def test_unavailable_districts_are_not_filled_with_weather_values(tmp_path, monkeypatch):
    from backend import weather as service
    monkeypatch.setattr(service, 'DB', tmp_path/'unavailable.sqlite')
    monkeypatch.setattr(service, '_seeded', False)
    service.initialize_weather_service()
    with service._db() as con:
        location = con.execute(
            'SELECT * FROM weather_locations LIMIT 1').fetchone()
        con.execute(
            'UPDATE weather_locations SET latitude=NULL,longitude=NULL WHERE id=?', (location['id'],))
        location = con.execute(
            'SELECT * FROM weather_locations WHERE id=?', (location['id'],)).fetchone()
    monkeypatch.setattr(service, '_named_location', lambda *args: location)
    result = service.live_weather(location['state'], location['district'])
    assert result['available'] is False and result['location_status'] == 'coordinate_unavailable'
    rows = service.weather_overview(location['state'])['records']
    matching = next(
        row for row in rows if row['district'] == location['district'])
    assert matching['location_status'] == 'coordinate_unavailable'


def test_plantdoc_preparation_requires_license_and_preserves_splits(tmp_path):
    import json
    import zipfile
    from scripts.download_disease_dataset import prepare_archive
    image = Image.new('RGB', (160, 160), (30, 120, 60))
    buf = io.BytesIO()
    image.save(buf, format='JPEG')
    archive = tmp_path/'plantdoc.zip'
    destination = tmp_path/'prepared'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('PlantDoc-Dataset-master/LICENSE.txt',
                   'Creative Commons Attribution 4.0 International')
        z.writestr(
            'PlantDoc-Dataset-master/train/Tomato healthy/leaf?1.jpg', buf.getvalue())
        z.writestr(
            'PlantDoc-Dataset-master/train/tomato healthy/leaf?1.jpg', buf.getvalue())
        z.writestr(
            'PlantDoc-Dataset-master/test/Tomato healthy/leaf?1.jpg', buf.getvalue())
        z.writestr(
            'PlantDoc-Dataset-master/test/tomato healthy/leaf?1.jpg', buf.getvalue())
    result = prepare_archive(archive, destination)
    assert result['license'] == 'CC BY 4.0' and result['image_counts'] == {
        'train': 2, 'test': 2}
    assert (destination/'train').is_dir() and (destination/'test').is_dir()
    assert (destination/'LICENSE.txt').is_file() and (destination /
                                                      'class-map.json').is_file()
    class_map = json.loads((destination/'class-map.json').read_text())
    assert set(class_map.values()) == {'Tomato healthy', 'tomato healthy'}
    assert all('?' not in path.name for path in destination.rglob(
        '*') if path.is_file())
    bad = tmp_path/'unlicensed.zip'
    target = tmp_path/'refused'
    with zipfile.ZipFile(bad, 'w') as z:
        z.writestr('PlantDoc-Dataset-master/LICENSE.txt',
                   'All rights reserved')
        z.writestr('PlantDoc-Dataset-master/train/class/image.jpg',
                   buf.getvalue())
    try:
        prepare_archive(bad, target)
        assert False
    except ValueError as exc:
        assert 'license' in str(exc).casefold()
    assert not target.exists()


def test_frontend_api_integration_references_modules():
    html = (ROOT/'frontend'/'index.html').read_text(encoding='utf-8')
    for endpoint in ('/dashboard', '/regions', '/states', '/districts/', '/locations/', '/recommend-crop', '/irrigation/recommend', '/disease/predict', '/weather/live', '/weather/history', '/weather/overview', '/system/status', '/market-prices', '/profit-calculator', '/growth-stages'):
        assert endpoint in html
    assert all(f'name="{n}"' in html for n in (
        'region', 'state', 'district', 'location'))
    assert 'India Crop Map' in html and 'Maharashtra APY Map' not in html and 'INDIA_MAP_URL' in html
    assert "location.origin" in html
    map_html = (ROOT/'frontend' /
                'india_crop_map.html').read_text(encoding='utf-8')
    for endpoint in ('/map/production', '/production?crop=', '/crops', '/regions', '/states'):
        assert endpoint in map_html
    assert '/static/india_district_boundaries.geojson.gz' in map_html
    assert '/static/india_district_apy_2024_25.json.gz' in map_html
    assert '<summary>All ${seasonal.length} seasonal crop records</summary>' in map_html
    assert '<summary>All ${totals.length} crop total records</summary>' in map_html


def test_run_launcher_prefers_project_virtual_environment(tmp_path):
    from run import needs_project_venv_handoff

    system_python = tmp_path/'python.exe'
    project_python = tmp_path/'.venv'/'Scripts'/'python.exe'
    assert needs_project_venv_handoff(system_python, project_python)
    assert not needs_project_venv_handoff(project_python, project_python)
