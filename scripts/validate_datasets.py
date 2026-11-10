from pathlib import Path
import sys
import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(errors='replace')

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'/'synthetic'
REPORT = ROOT/'reports'/'dataset_validation_report.txt'
MINIMUM = {'indian_locations.csv': 784, 'crop_information.csv': 30, 'crop_production.csv': 50000, 'weather_data.csv': 20000, 'soil_information.csv': 10000, 'crop_recommendation.csv': 10000,
           'irrigation_data.csv': 1, 'fertilizer_data.csv': 1, 'disease_information.csv': 500, 'pest_information.csv': 1, 'growth_stages.csv': 1, 'market_prices.csv': 1, 'farm_economics.csv': 1}


def validate():
    checks = []
    frames = {}
    for name, minimum in MINIMUM.items():
        path = DATA/name
        if not path.exists():
            checks.append(f'FAIL missing file: {name}')
            continue
        df = pd.read_csv(path)
        frames[name] = df
        checks.append(
            f'{"PASS" if len(df) >= minimum else "FAIL"} {name}: {len(df)} rows (minimum {minimum})')
        checks.append(
            f'{"PASS" if not df.isna().any().any() else "FAIL"} {name}: no missing values')
        checks.append(
            f'{"PASS" if not df.duplicated().any() else "FAIL"} {name}: no duplicate rows')
        expected = {'administrative_reference'} if name == 'indian_locations.csv' else {
            'synthetic'}
        checks.append(
            f'{"PASS" if set(df.data_type) == expected else "FAIL"} {name}: provenance explicitly labeled')
        numeric = df.select_dtypes(include='number')
        finite = bool((numeric.notna().all().all()) and (numeric.map(lambda x: pd.notna(
            x) and abs(x) != float('inf')).all().all())) if not numeric.empty else True
        checks.append(
            f'{"PASS" if finite else "FAIL"} {name}: numeric values are finite')
    loc = frames.get('indian_locations.csv')
    crop = frames.get('crop_information.csv')
    if loc is not None:
        checks.append(
            f'{"PASS" if loc.state.nunique() == 36 and loc.district_id.nunique() == 784 else "FAIL"} national administrative coverage: 36 States/UTs and 784 districts')
    admin_path = DATA/'indian_administrative_units.csv'
    if admin_path.exists():
        admin = pd.read_csv(admin_path, keep_default_na=False)
        counts = admin.unit_type.value_counts().to_dict()
        expected = {'state': 36, 'district': 784, 'location': 7092}
        checks.append(
            f'{"PASS" if counts == expected else "FAIL"} administrative hierarchy counts: {counts}')
        checks.append(
            f'{"PASS" if set(admin.data_type) == {"administrative_reference"} else "FAIL"} administrative directory provenance labeled')
        district_keys = set(zip(admin.loc[admin.unit_type == 'district', 'state_code'],
                            admin.loc[admin.unit_type == 'district', 'district_code']))
        location_keys = set(zip(admin.loc[admin.unit_type == 'location', 'state_code'],
                            admin.loc[admin.unit_type == 'location', 'district_code']))
        checks.append(
            f'{"PASS" if location_keys.issubset(district_keys) else "FAIL"} subdistrict parent district foreign keys')
    else:
        checks.append('FAIL missing all-India administrative hierarchy')
        location_keys = set(zip(loc.state, loc.district))
        for name in ('weather_data.csv', 'soil_information.csv', 'market_prices.csv'):
            if name in frames:
                d = frames[name]
                ok = set(zip(d.state, d.district)).issubset(location_keys)
                checks.append(
                    f'{"PASS" if ok else "FAIL"} {name} state/district foreign keys')
    if crop is not None:
        crop_names = set(crop.crop_name)
        for name in ('crop_production.csv', 'crop_recommendation.csv', 'irrigation_data.csv', 'fertilizer_data.csv', 'growth_stages.csv', 'disease_information.csv', 'pest_information.csv', 'farm_economics.csv', 'market_prices.csv'):
            if name in frames:
                ok = set(frames[name].crop).issubset(crop_names)
                checks.append(
                    f'{"PASS" if ok else "FAIL"} {name} crop foreign keys')
    if 'crop_production.csv' in frames:
        d = frames['crop_production.csv']
        ok = ((d.production_t-d.area_ha*d.productivity_t_ha).abs() < .005).all()
        checks.append(
            f'{"PASS" if ok else "FAIL"} production = area × productivity')
        l = frames.get('indian_locations.csv')
        ok = l is not None and set(zip(d.state, d.district)).issubset(
            set(zip(l.state, l.district)))
        checks.append(
            f'{"PASS" if ok else "FAIL"} production state/district foreign keys')
    if 'farm_economics.csv' in frames:
        d = frames['farm_economics.csv']
        ok = ((d.estimated_profit_loss_inr -
              (d.revenue_inr-d.total_expenses_inr)).abs() < .02).all()
        checks.append(
            f'{"PASS" if ok else "FAIL"} profit = revenue − expenses')
        ok = ((d.total_expenses_inr-d[['seed_expenses_inr', 'fertilizer_expenses_inr', 'irrigation_expenses_inr',
              'labour_expenses_inr', 'other_expenses_inr']].sum(axis=1)).abs() < .02).all()
        checks.append(
            f'{"PASS" if ok else "FAIL"} total expenses sum component expenses')
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text('AGROVISION SYNTHETIC DATA VALIDATION\nAll generated data is synthetic and must not be interpreted as government statistics.\n\n' +
                      '\n'.join(checks)+'\n', encoding='utf-8')
    print(REPORT.read_text(encoding='utf-8'))
    return not any(x.startswith('FAIL') for x in checks)


if __name__ == '__main__':
    raise SystemExit(0 if validate() else 1)
