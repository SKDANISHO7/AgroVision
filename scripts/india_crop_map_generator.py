"""Build the all-India interactive district map from the NWIC/SOI boundary layer."""
import json
import gzip
import csv
import re
import math
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOUNDARY_ARCHIVE = ROOT / "data" / "real" / "india_district_nwic_geojson.zip"
MAP_OUT = ROOT / "frontend" / "india_crop_map.html"
GEO_OUT = ROOT / "frontend" / "india_district_boundaries.geojson.gz"
APY_SOURCE = ROOT / "data" / "real" / "upag_district_apy.csv.gz"
MAHARASHTRA_APY_SOURCE = ROOT / "data" / \
    "real" / "districtwise_apy_2024_25.json"
APY_OUT = ROOT / "frontend" / "india_district_apy_2024_25.json.gz"

STATE_ALIASES = {
    "andamanandnicobarisland": "Andaman and Nicobar Islands",
    "andamannicobarisland": "Andaman and Nicobar Islands",
    "arunanchalpradesh": "Arunachal Pradesh",
    "dadranagarhavellianddamandiu": "Dadra and Nagar Haveli and Daman and Diu",
    "jammuandkashmir": "Jammu and Kashmir",
    "jammukashmir": "Jammu and Kashmir",
    "orissa": "Odisha",
    "uttaranchal": "Uttarakhand",
}
DISTRICT_ALIASES = {
    ("Andhra Pradesh", "Anantapur"): "Ananthapuramu",
    ("Andhra Pradesh", "Y.S.R."): "Y.S.R. Kadapa",
    ("Andhra Pradesh", "Spsr Nellore"): "Sri Potti Sriramulu Nellore",
    ("Andhra Pradesh", "Visakhapatanam"): "Visakhapatnam",
    ("Assam", "Karimganj"): "Sribhumi",
    ("Chhattisgarh", "Dantewada"): "Dakshin Bastar Dantewada",
    ("Chhattisgarh", "Kanker"): "Uttar Bastar Kanker",
    ("Chhattisgarh", "Kabirdham"): "Kabeerdham",
    ("Chhattisgarh", "Baloda Bazar"): "Balodabazar-Bhatapara",
    ("Chhattisgarh", "Balrampur"): "Balrampur-Ramanujganj",
    ("Chhattisgarh", "Gaurella Pendra Marwahi"): "Gaurela-Pendra-Marwahi",
    ("Dadra and Nagar Haveli and Daman and Diu", "Dadra And Nagar Haveli"): "Dadra and Nagar Haveli",
    ("Dadra and Nagar Haveli and Daman and Diu", "Daman"): "Daman",
    ("Dadra and Nagar Haveli and Daman and Diu", "Diu"): "Diu",
    ("Gujarat", "Ahmadabad"): "Ahmedabad",
    ("Gujarat", "Dang"): "Dangs",
    ("Gujarat", "Dohad"): "Dahod",
    ("Himachal Pradesh", "Lahul And Spiti"): "Lahaul And Spiti",
    ("Haryana", "Charki Dadri"): "Charkhi Dadri",
    ("Karnataka", "Chamarajanagara"): "Chamarajanagar",
    ("Karnataka", "Davangere"): "Davanagere",
    ("Karnataka", "Ramanagara"): "Bengaluru South",
    ("Madhya Pradesh", "East Nimar"): "Khandwa (East Nimar)",
    ("Madhya Pradesh", "Khargone"): "Khargone (West Nimar)",
    ("Madhya Pradesh", "Narsinghpur"): "Narsimhapur",
    ("Maharashtra", "Ahmednagar"): "Ahilyanagar",
    ("Maharashtra", "Chh.Sambhajinagar"): "Chhatrapati Sambhajinagar",
    ("Maharashtra", "Aurangabad"): "Chhatrapati Sambhajinagar",
    ("Maharashtra", "Osmanabad"): "Dharashiv",
    ("Mizoram", "Saiha"): "Siaha",
    ("Odisha", "Anugul"): "Anugola",
    ("Odisha", "Angul"): "Anugola",
    ("Odisha", "Balasore"): "Baleshwar",
    ("Odisha", "Keonjhar"): "Kendujhar",
    ("Odisha", "Bargarh"): "Baragada",
    ("Odisha", "Cuttack"): "Kataka",
    ("Odisha", "Deogarh"): "Debagada",
    ("Odisha", "Jajapur"): "Jajpur",
    ("Odisha", "Kandhamal"): "Kandhamala",
    ("Odisha", "Kendrapara"): "Kendrapada",
    ("Odisha", "Nayagarh"): "Nayagada",
    ("Odisha", "Sonepur"): "Subarnapur",
    ("Odisha", "Sundargarh"): "Sundaragada",
    ("Tamil Nadu", "Kanchipuram"): "Kancheepuram",
    ("Tamil Nadu", "Tuticorin"): "Thoothukkudi",
    ("Tamil Nadu", "Villupuram"): "Viluppuram",
    ("Puducherry", "Puducherry"): "Pondicherry",
    ("Uttarakhand", "Udam Singh Nagar"): "Udham Singh Nagar",
    ("Uttar Pradesh", "Maharajganj"): "Mahrajganj",
    ("Uttar Pradesh", "Sant Kabeer Nagar"): "Sant Kabir Nagar",
    ("Uttar Pradesh", "Shravasti"): "Shrawasti",
    ("West Bengal", "24 Paraganas North"): "North 24 Parganas",
    ("West Bengal", "24 Paraganas South"): "South 24 Parganas",
    ("West Bengal", "Dinajpur Dakshin"): "Dakshin Dinajpur",
    ("West Bengal", "Dinajpur Uttar"): "Uttar Dinajpur",
    ("West Bengal", "Maldah"): "Malda",
    ("West Bengal", "Medinipur East"): "Purba Medinipur",
    ("West Bengal", "Medinipur West"): "Paschim Medinipur",
}


def norm(text):
    return re.sub(r"[^a-z0-9]", "", str(text).casefold())


def india_lcc_to_lonlat(x, y):
    """Convert NWIC's EPSG:7755 India LCC coordinates to WGS84 lon/lat."""
    a, inv_f = 6378137.0, 298.257223563
    f = 1 / inv_f
    eccentricity = math.sqrt(2 * f - f * f)
    phi1, phi2, phi0 = map(
        math.radians, (12.4729444444444, 35.1728055555556, 24.0))
    lambda0 = math.radians(80.0)

    def m(phi):
        sine = math.sin(phi)
        return math.cos(phi) / math.sqrt(1 - eccentricity**2 * sine**2)

    def t(phi):
        sine = math.sin(phi)
        ratio = (1 - eccentricity * sine) / (1 + eccentricity * sine)
        return math.tan(math.pi / 4 - phi / 2) / ratio ** (eccentricity / 2)

    n = (math.log(m(phi1)) - math.log(m(phi2))) / \
        (math.log(t(phi1)) - math.log(t(phi2)))
    factor = m(phi1) / (n * t(phi1) ** n)
    rho0 = a * factor * t(phi0) ** n
    dx, dy = x - 4_000_000.0, rho0 - (y - 4_000_000.0)
    rho = math.copysign(math.hypot(dx, dy), n)
    theta = math.atan2(dx, dy)
    target_t = (rho / (a * factor)) ** (1 / n)
    phi = math.pi / 2 - 2 * math.atan(target_t)
    for _ in range(8):
        sine = math.sin(phi)
        ratio = (1 - eccentricity * sine) / (1 + eccentricity * sine)
        phi = math.pi / 2 - 2 * \
            math.atan(target_t * ratio ** (eccentricity / 2))
    return math.degrees(lambda0 + theta / n), math.degrees(phi)


def project_coordinates(coordinates):
    if not coordinates:
        return coordinates
    if isinstance(coordinates[0], (int, float)):
        lon, lat = india_lcc_to_lonlat(coordinates[0], coordinates[1])
        return [lon, lat, *coordinates[2:]]
    return [project_coordinates(item) for item in coordinates]


def build_apy_details():
    """Pivot the UPAg 2024-25 district APY extract into popup-ready records."""
    if not APY_SOURCE.exists():
        raise SystemExit(
            f"Nationwide UPAg district APY source is missing: {APY_SOURCE}")
    districts = {}
    with gzip.open(APY_SOURCE, "rt", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row.get("Crop Year") != "2024-25" or row.get("Estimation Cycle") != "Final Estimate":
                continue
            state = str(row.get("State") or "").strip()
            state = STATE_ALIASES.get(norm(state), state)
            district = str(row.get("District") or "").strip()
            district = DISTRICT_ALIASES.get((state, district), district)
            key = norm(state) + "|" + norm(district)
            entry = districts.setdefault(key, {
                "state": state, "district": district, "seasonal": {}, "totals": {},
                "source_label": "UPAg · 2024–25", "estimation_cycle": "Final Estimate",
            })
            season = str(row.get("Season") or "").strip()
            crop = str(row.get("Crop") or "").strip()
            records = entry["totals"] if season.casefold(
            ) == "total" else entry["seasonal"]
            detail = records.setdefault((crop, season), {
                                        "crop": crop, "season": season, "category": row.get("Crop Category", "")})
            unit, metric = row.get("Unit Of Measure"), row.get("Metric")
            value = float(row["Value"]) if row.get(
                "Value") not in (None, "") else None
            if metric == "Area" and unit == "Lakh Ha":
                detail["area_00_ha"] = round(
                    value * 1000, 2) if value is not None else None
            elif metric == "Production" and unit == "Lakh Tonnes":
                detail["production_00_tonnes"] = round(
                    value * 1000, 2) if value is not None else None
            elif metric == "Yield" and unit == "Kg/Ha":
                detail["yield_kg_ha"] = round(
                    value, 2) if value is not None else None
    local_report = json.loads(
        MAHARASHTRA_APY_SOURCE.read_text(encoding="utf-8"))
    for name, record in local_report.get("districts", {}).items():
        state = "Maharashtra"
        district = DISTRICT_ALIASES.get((state, name), name)
        key = norm(state) + "|" + norm(district)
        seasonal = []
        for source_row in record.get("detailed_crops", []):
            label = str(source_row.get("crop") or "")
            match = re.match(r"^(?:Kh|Kharif)\s+(.+)$", label, re.I)
            season = "Kharif" if match else "Rabi" if label.casefold().startswith(
                "rabi ") else "Summer" if label.casefold().startswith(("summer ", "su. ", "other su.")) else "Annual"
            seasonal.append({
                "crop": label,
                "season": season,
                "area_00_ha": source_row.get("area_00_ha"),
                "production_00_tonnes": source_row.get("production_00_tonnes"),
                "yield_kg_ha": source_row.get("productivity_kg_ha"),
            })
        totals = [{
            "crop": row.get("crop", ""),
            "season": "Total",
            "area_00_ha": row.get("area_00_ha"),
            "production_00_tonnes": row.get("production_00_tonnes"),
            "yield_kg_ha": row.get("productivity_kg_ha"),
        } for row in record.get("summary_totals", [])]
        districts[key] = {
            "state": state, "district": district, "seasonal": seasonal, "totals": totals,
            "source_label": "Supplied Maharashtra APY report · 2024–25",
            "estimation_cycle": "Final Advance Estimates",
        }
    for entry in districts.values():
        if isinstance(entry["seasonal"], dict):
            entry["seasonal"] = list(entry["seasonal"].values())
        if isinstance(entry["totals"], dict):
            entry["totals"] = list(entry["totals"].values())
    with gzip.open(APY_OUT, "wt", encoding="utf-8", compresslevel=9) as output:
        json.dump({"year": "2024-25", "estimation_cycle": "Final Estimate", "source": "UPAg, Ministry of Agriculture and Farmers Welfare",
                  "source_units": "Lakh hectares, lakh tonnes, kg/ha", "display_units": "00 hectares, 00 tonnes, kg/ha", "districts": districts}, output, ensure_ascii=False, separators=(",", ":"))
    return len(districts)


def simplify_line(points, tolerance):
    """Iterative Douglas-Peucker line simplification in lon/lat coordinates."""
    if len(points) < 3:
        return points
    keep = {0, len(points) - 1}
    stack = [(0, len(points) - 1)]
    tolerance2 = tolerance * tolerance
    while stack:
        first, last = stack.pop()
        x1, y1 = points[first][:2]
        x2, y2 = points[last][:2]
        dx, dy = x2 - x1, y2 - y1
        denom = dx * dx + dy * dy
        best_distance, best_index = -1.0, None
        for index in range(first + 1, last):
            x, y = points[index][:2]
            if denom:
                fraction = max(0.0, min(1.0, ((x-x1)*dx + (y-y1)*dy) / denom))
                px, py = x1 + fraction * dx, y1 + fraction * dy
            else:
                px, py = x1, y1
            distance = (x-px)**2 + (y-py)**2
            if distance > best_distance:
                best_distance, best_index = distance, index
        if best_index is not None and best_distance > tolerance2:
            keep.add(best_index)
            stack.extend(((first, best_index), (best_index, last)))
    return [point for index, point in enumerate(points) if index in keep]


def simplify_ring(ring, tolerance=0.008):
    if len(ring) < 5:
        return ring
    open_ring = ring[:-1] if ring[0][:2] == ring[-1][:2] else ring[:]
    if len(open_ring) < 4:
        return ring
    start = open_ring[0]
    farthest = max(range(1, len(open_ring)), key=lambda i: (
        open_ring[i][0]-start[0])**2 + (open_ring[i][1]-start[1])**2)
    a = simplify_line(open_ring[:farthest+1], tolerance)
    b = simplify_line(open_ring[farthest:] + [start], tolerance)
    result = a[:-1] + b
    if result[0][:2] != result[-1][:2]:
        result.append(result[0])
    result = result if len(result) >= 4 else ring
    return [[round(value, 4) for value in point] for point in result]


def simplify_geometry(geometry):
    kind, coords = geometry["type"], geometry["coordinates"]
    if kind == "Polygon":
        coords = [simplify_ring(ring) for ring in coords]
    elif kind == "MultiPolygon":
        coords = [[simplify_ring(ring) for ring in polygon]
                  for polygon in coords]
    geometry["coordinates"] = coords
    return geometry


def build():
    if not BOUNDARY_ARCHIVE.exists():
        raise SystemExit(f"Boundary archive is missing: {BOUNDARY_ARCHIVE}")
    with zipfile.ZipFile(BOUNDARY_ARCHIVE) as archive:
        source = json.loads(archive.read("district_nwic.GeoJSON"))
    features = []
    for feature in source["features"]:
        p = feature["properties"]
        state = str(p.get("state_name") or "").strip()
        state = STATE_ALIASES.get(norm(state), state)
        district = str(p.get("district") or "").strip()
        district = DISTRICT_ALIASES.get((state, district), district)
        features.append({
            "type": "Feature",
            "properties": {
                "district": str(p.get("district") or "").strip(),
                "state": str(p.get("state_name") or "").strip(),
                "join_state": state,
                "join_district": district,
                "boundary_district_code": str(p.get("dtcode") or ""),
            },
            "geometry": simplify_geometry({
                **feature["geometry"],
                "coordinates": project_coordinates(feature["geometry"]["coordinates"]),
            }),
        })
    with gzip.open(GEO_OUT, "wt", encoding="utf-8", compresslevel=9) as output:
        json.dump({"type": "FeatureCollection", "features": features},
                  output, separators=(",", ":"))
    apy_district_count = build_apy_details()
    html = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>India Crop Intelligence | AgroVision</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
:root{--forest:#123c2b;--green:#24714b;--leaf:#73c779;--lime:#c6e975;--ink:#182b20;--muted:#728077;--line:#e3ebe5;--paper:#f6f9f6}*{box-sizing:border-box}html,body,#map{height:100%;width:100%;margin:0;font:14px/1.45 Inter,ui-sans-serif,system-ui,"Segoe UI",sans-serif}#map{background:#eaf1ec}.panel{position:fixed;z-index:800;left:18px;top:18px;width:365px;max-height:calc(100vh - 36px);display:flex;flex-direction:column;background:#fffffff2;backdrop-filter:blur(16px);border:1px solid #ffffff;border-radius:22px;box-shadow:0 16px 50px #143b2540;padding:19px;color:var(--ink)}.head{display:flex;align-items:center;gap:11px}.logo{display:grid;place-items:center;width:43px;height:43px;background:#e6f4e9;border-radius:14px;font-size:23px}.eyebrow{font-size:9px;color:var(--green);font-weight:850;letter-spacing:.14em}.head h1{font-size:21px;margin:1px 0 0;letter-spacing:-.04em}.intro{font-size:12px;color:var(--muted);margin:12px 0 14px}.coverage{display:flex;align-items:center;gap:8px;padding:11px 12px;background:linear-gradient(110deg,#eff9ed,#f8fcf4);border:1px solid #dfeee0;border-radius:13px;margin-bottom:14px}.coverage b{font-size:19px;color:var(--forest)}.coverage span{font-size:10px;color:#617166}.coverage .live{margin-left:auto;background:#def3df;padding:5px 8px;border-radius:20px;color:#207646;font-weight:800}.field{display:grid;gap:5px;margin:6px 0}.field label{font-size:10px;color:#607067;font-weight:750}.field input,.field select{height:38px;width:100%;border:1px solid var(--line);border-radius:10px;padding:0 10px;background:white;color:var(--ink);font:inherit;font-size:12px;outline:none}.field input:focus,.field select:focus{border-color:#51a56e;box-shadow:0 0 0 3px #51a56e22}.twocol{display:grid;grid-template-columns:1fr 1fr;gap:9px}.actions{display:flex;gap:8px;margin-top:10px}.button{height:38px;border:0;border-radius:10px;padding:0 12px;background:var(--forest);color:white;font:inherit;font-size:11px;font-weight:800;cursor:pointer}.button:hover{background:#1a7249}.button.secondary{background:#edf4ee;color:var(--forest)}.count{font-size:10px;color:var(--muted);margin:10px 2px 3px}.district-list{overflow:auto;min-height:55px;overscroll-behavior:contain}.district{display:flex;width:100%;gap:8px;align-items:center;text-align:left;border:0;border-bottom:1px solid #edf1ed;background:transparent;padding:8px 5px;cursor:pointer;color:var(--ink)}.district:hover{background:#f3f8f3;border-radius:9px}.pin{width:23px;height:23px;display:grid;place-items:center;background:#eaf4ec;border-radius:8px;color:var(--green);font-size:10px}.dtext{flex:1;min-width:0}.dname{display:block;font-size:11px;font-weight:750;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.dstate{display:block;font-size:9px;color:var(--muted)}.badge{font-size:9px;color:#54715e;background:#edf4ee;padding:3px 6px;border-radius:8px}.foot{padding-top:11px;margin-top:10px;border-top:1px solid var(--line);font-size:9px;color:#78857c}.swatch{display:inline-block;width:10px;height:10px;border-radius:3px;background:#8dcc72;margin-right:5px}.legend{display:flex;align-items:center;gap:9px;margin-top:6px}.legend i{display:inline-block;width:22px;height:7px;border-radius:5px;background:linear-gradient(90deg,#edf3d5,#b5dd77,#4ca963,#126441)}.leaflet-popup-content-wrapper{border-radius:15px!important}.popup{min-width:230px}.popup h3{font-size:16px;margin:0 0 4px;color:var(--forest)}.popup .meta{font-size:10px;color:var(--muted);margin-bottom:10px}.popup .big{font-weight:850;font-size:19px;color:var(--green)}.popup .small{font-size:10px;color:var(--muted)}.popup table{width:100%;font-size:10px;border-collapse:collapse;margin-top:8px}.popup td,.popup th{padding:5px 3px;border-bottom:1px solid #edf1ed;text-align:right}.popup th:first-child,.popup td:first-child{text-align:left}.popup .alert{padding:8px;background:#fff7e8;border-radius:8px;color:#806233;font-size:10px;margin-top:8px}.toast{position:fixed;z-index:1200;right:18px;top:18px;background:#fff;border:1px solid var(--line);border-radius:12px;padding:10px 14px;box-shadow:0 8px 26px #183b2522;color:var(--ink);font-size:11px}.loading{opacity:.68}.collapse{position:absolute;right:15px;top:15px;border:0;background:transparent;font-size:18px;color:var(--muted);cursor:pointer}.reopen{display:none;position:fixed;z-index:801;left:18px;top:18px;border:0;border-radius:11px;padding:10px 12px;background:#fff;box-shadow:0 6px 20px #123c2b30;color:var(--forest);font-weight:800;cursor:pointer}.source{position:fixed;z-index:500;right:12px;bottom:12px;background:#fffE;padding:6px 9px;border-radius:8px;font-size:9px;color:#68776d;box-shadow:0 3px 10px #123c2b18}.leaflet-tooltip{font:11px/1.4 Inter,system-ui,sans-serif;border:0;border-radius:8px;box-shadow:0 4px 12px #123c2b20}.error{padding:12px;color:#9e3b32;background:#fff4f2;border-radius:10px;font-size:11px}@media(max-width:600px){.panel{left:8px;top:8px;width:calc(100vw - 16px);max-height:55vh;padding:13px;border-radius:17px}.head h1{font-size:18px}.coverage{margin-bottom:8px;padding:8px}.intro{margin:7px 0}.field{margin:4px 0}.district-list{min-height:28px}.foot{padding-top:7px;margin-top:6px}.source{right:7px;bottom:7px;font-size:8px}.reopen{left:8px;top:8px}}@media(max-width:380px){.twocol{grid-template-columns:1fr}}
</style><style>.popup h4{font-size:11px;margin:11px 0 5px;color:#294938}.popup .apy-table-wrap{max-height:190px;overflow:auto;border:1px solid #edf1ed;border-radius:8px}.popup .apy-table-wrap table{margin:0}.popup details{margin:9px 0;border:1px solid #e5ece6;border-radius:8px;padding:7px}.popup summary{font-size:10px;font-weight:750;color:#315c42;cursor:pointer}.popup .alert{padding:7px;background:#fff7e8;border-radius:8px;color:#806233;font-size:10px;margin:8px 0}</style></head><body><div id="map"></div>
<aside class="panel" id="panel"><button id="collapse" class="collapse" aria-label="Hide map filters">×</button><div class="head"><div class="logo">🌿</div><div><div class="eyebrow">AGROVISION · ALL INDIA</div><h1>Crop intelligence</h1></div></div><p class="intro">Explore crop signals across India, from State/UT to district.</p><div class="coverage"><b id="coverage-count">733</b><span>district boundary areas<br><span id="apy-coverage">APY coverage loading…</span></span><span class="live">● LIVE DATA</span></div>
<div class="twocol"><div class="field"><label for="region">REGION</label><select id="region"><option value="">All regions</option></select></div><div class="field"><label for="state">STATE / UT</label><select id="state"><option value="">All India</option></select></div></div>
<div class="field"><label for="crop">CROP</label><select id="crop"><option value="">Loading crop list…</option></select></div>
<div class="field"><label for="search">FIND DISTRICT</label><input id="search" type="search" placeholder="Search across India" autocomplete="off"></div><div class="actions"><button class="button" id="reset">Reset map</button><button class="button secondary" id="zoom-india">Show all India</button></div>
<div id="count" class="count">Loading administrative boundaries…</div><div id="district-list" class="district-list"></div><div class="foot"><span class="swatch"></span> Green intensity shows synthetic production for the selected crop<div class="legend"><span>Lower</span><i></i><span>Higher</span></div><p id="caveat">District popups include 2024–25 reported APY records where available. Map colors use synthetic reference data.</p></div></aside><button id="reopen" class="reopen">☰ Map filters</button><div class="source">Boundaries: Survey of India · NWIC | APY: UPAg and supplied Maharashtra report</div><div id="toast" class="toast" hidden></div>
<script>
const apiBase='/api';const map=L.map('map',{zoomControl:false,preferCanvas:true}).setView([22.7,79],5);L.control.zoom({position:'topright'}).addTo(map);L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:18,attribution:'© OpenStreetMap'}).addTo(map);const panel=document.querySelector('#panel'),regionBox=document.querySelector('#region'),stateBox=document.querySelector('#state'),cropBox=document.querySelector('#crop'),searchBox=document.querySelector('#search'),listBox=document.querySelector('#district-list');let features=[],boundaries=null,metricRows=[],metricIndex=new Map(),apyData=null,regions=[],activeRegionStates=[],allBounds=null,metricValues=[];
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const norm=s=>String(s??'').normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLocaleLowerCase().replace(/[^a-z0-9]/g,'');function toast(s){const e=document.querySelector('#toast');e.textContent=s;e.hidden=false;setTimeout(()=>e.hidden=true,2400)}async function api(path){const r=await fetch(apiBase+path);let d;try{d=await r.json()}catch{throw Error('The AgroVision API returned an unreadable response.')}if(!r.ok)throw Error(d.detail||'Unable to load map data.');return d}async function loadBoundaries(){const r=await fetch('/static/india_district_boundaries.geojson.gz');if(!r.ok)throw Error('India district boundary file is unavailable.');if(typeof DecompressionStream==='undefined')throw Error('This browser cannot open the compressed district boundary file. Update the browser and reload.');const stream=r.body.pipeThrough(new DecompressionStream('gzip'));return await new Response(stream).json()}async function cropMetrics(crop){let rows;try{rows=await api('/map/production?crop='+encodeURIComponent(crop))}catch{rows=await api('/production?crop='+encodeURIComponent(crop)+'&limit=5000')}const grouped=new Map();for(const x of rows){const k=norm(x.state)+'|'+norm(x.district),old=grouped.get(k)||{state:x.state,district:x.district,production_t:0,area_ha:0};old.production_t+=Number(x.production_t||0);old.area_ha+=Number(x.area_ha||0);grouped.set(k,old)}return [...grouped.values()].map(x=>({...x,productivity_t_ha:x.area_ha?x.production_t/x.area_ha:0}))}function currentState(f){return f.properties.join_state||f.properties.state}function currentDistrict(f){return f.properties.join_district||f.properties.district}function filtered(){const q=norm(searchBox.value),reg=regionBox.value,st=stateBox.value;return features.filter(f=>(!reg||activeRegionStates.some(s=>norm(s)===norm(currentState(f))))&&(!st||norm(currentState(f))===norm(st))&&(!q||norm(currentDistrict(f)).includes(q)||norm(f.properties.district).includes(q)))}
function selectedMetric(f){return metricIndex.get(norm(currentState(f))+'|'+norm(currentDistrict(f)))||null}function selectedApy(f){return apyData?.districts?.[norm(currentState(f))+'|'+norm(currentDistrict(f))]||null}function hasApy(f){return Boolean(selectedApy(f))}function color(value){if(value==null||!metricValues.length)return'#e7ece8';const q=metricValues;return value<=q[1]?'#e2efc8':value<=q[2]?'#b8dd7c':value<=q[3]?'#65b96a':'#177547'}function format(v){return v==null?'—':Number(v).toLocaleString(undefined,{maximumFractionDigits:2})}function detailTable(rows){return `<div class="apy-table-wrap"><table><thead><tr><th>Crop</th><th>Season</th><th>Area<br>(00 ha)</th><th>Production<br>(00 tonnes)</th><th>Yield<br>(kg/ha)</th></tr></thead><tbody>${rows.map(x=>`<tr><td>${esc(x.crop)}</td><td>${esc(x.season)}</td><td>${format(x.area_00_ha)}</td><td>${format(x.production_00_tonnes)}</td><td>${format(x.yield_kg_ha)}</td></tr>`).join('')}</tbody></table></div>`}
function popupHtml(f){const m=selectedMetric(f),a=selectedApy(f),title=esc(currentDistrict(f)),state=esc(currentState(f));if(!a)return `<div class="popup"><h3>${title}</h3><div class="meta">${state} · District boundary</div><div class="alert">No APY record is available for 2024–25 in the loaded reports. This district remains searchable on the national map.</div>${m?`<div class="small">Synthetic ${esc(cropBox.value)} reference: ${format(m.production_t)} tonnes across ${format(m.area_ha)} ha.</div>`:''}</div>`;const totals=a.totals||[],seasonal=a.seasonal||[],food=totals.find(x=>norm(x.crop)==='totalfoodgrains'),groups=totals.filter(x=>['cereals','totalpulses','totalfoodgrains','totaloilseeds'].includes(norm(x.crop))),top=seasonal.filter(x=>!norm(x.crop).startsWith('total')&&(x.production_00_tonnes||0)>0).sort((x,y)=>y.production_00_tonnes-x.production_00_tonnes).slice(0,8);return `<div class="popup"><h3>${title}</h3><div class="meta">${state} · ${esc(a.source_label)} · ${esc(a.estimation_cycle)}</div><div class="big">${format(food?.production_00_tonnes)} <span class="small">00 tonnes · total foodgrains</span></div><div class="small">Foodgrains area ${format(food?.area_00_ha)} (00 ha) · yield ${format(food?.yield_kg_ha)} kg/ha</div>${m?`<div class="alert">Synthetic map color: ${format(m.production_t)} tonnes of ${esc(cropBox.value)}. APY figures below are reported source data.</div>`:''}<h4>Highest production crop groups</h4>${detailTable(top)}<h4>Season totals</h4>${detailTable(groups)}<details><summary>All ${seasonal.length} seasonal crop records</summary>${detailTable(seasonal)}</details><details><summary>All ${totals.length} crop total records</summary>${detailTable(totals)}</details><div class="small">Area and production are shown in 00 units (100 hectares / 100 tonnes).</div></div>`}
function styleFeature(f){const row=selectedMetric(f);return{color:'#fff',weight:1,opacity:.95,fillColor:color(row?.production_t),fillOpacity:.82}}function renderList(){const visible=filtered();document.querySelector('#count').textContent=`${visible.length} of ${features.length} boundary districts${stateBox.value?' · '+stateBox.value:''}`;listBox.innerHTML=visible.slice(0,180).map((f,i)=>`<button class="district" data-id="${i}"><span class="pin">⌖</span><span class="dtext"><span class="dname">${esc(currentDistrict(f))}</span><span class="dstate">${esc(currentState(f))}</span></span><span class="badge">${hasApy(f)?'APY 24–25':'No APY'}</span></button>`).join('')||(visible.length?'<div class="count">Showing map results; zoom in for more.</div>':'<div class="count">No districts found for these filters.</div>');listBox.querySelectorAll('.district').forEach(b=>b.onclick=()=>{const f=visible[Number(b.dataset.id)],layer=boundaries.getLayers().find(l=>l.feature===f);if(layer){panel.style.display='none';document.querySelector('#reopen').style.display='block';map.fitBounds(layer.getBounds(),{maxZoom:8,padding:[40,40]});layer.openPopup()}})}function refresh(){if(!boundaries)return;boundaries.setStyle(styleFeature);boundaries.eachLayer(l=>{l.unbindTooltip();l.unbindPopup();l.bindTooltip(`${currentDistrict(l.feature)}, ${currentState(l.feature)}`);l.bindPopup(()=>popupHtml(l.feature),{maxWidth:440});l.setStyle(styleFeature(l.feature))});const fs=filtered(),ids=new Set(fs);boundaries.eachLayer(l=>{const on=ids.has(l.feature);if(on&&!map.hasLayer(l))l.addTo(map);else if(!on&&map.hasLayer(l))map.removeLayer(l)});renderList()}function fill(sel,values,first){sel.innerHTML=`<option value="">${esc(first)}</option>`+values.map(x=>`<option value="${esc(x)}">${esc(x)}</option>`).join('')}
async function loadApy(){const r=await fetch('/static/india_district_apy_2024_25.json.gz');if(!r.ok)throw Error('Nationwide APY data file is unavailable.');const data=await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).json();return data}
async function loadMetrics(){document.querySelector('#caveat').textContent='District popups use the supplied Maharashtra APY report where available and UPAg 2024–25 final APY records elsewhere. Map colors use synthetic reference data.';const crops=await api('/crops'),prior=cropBox.value;fill(cropBox,crops.map(x=>x.crop_name),'Select a crop');cropBox.value=crops.some(x=>x.crop_name===prior)?prior:(crops.find(x=>x.crop_name==='Rice')?.crop_name||crops[0]?.crop_name||'');metricRows=await cropMetrics(cropBox.value);metricIndex=new Map(metricRows.map(x=>[norm(x.state)+'|'+norm(x.district),x]));metricValues=metricRows.map(x=>x.production_t).filter(Number.isFinite).sort((a,b)=>a-b);refresh()}
async function init(){try{const [geo,reg,states,apy]=await Promise.all([loadBoundaries(),api('/regions'),api('/states'),loadApy().catch(()=>null)]);apyData=apy;features=geo.features||[];regions=reg;document.querySelector('#coverage-count').textContent=features.length.toLocaleString();const apyMatches=features.filter(hasApy).length;document.querySelector('#apy-coverage').textContent=apyData?`${apyMatches} districts with APY data`:'APY data unavailable';fill(regionBox,regions.map(x=>x.region),'All regions');fill(stateBox,states,'All India');boundaries=L.geoJSON(geo,{style:styleFeature,onEachFeature:(f,l)=>{l.bindTooltip(`${currentDistrict(f)}, ${currentState(f)}`);l.bindPopup(()=>popupHtml(f),{maxWidth:440});l.on({mouseover:e=>e.target.setStyle({weight:2,color:'#14472f',fillOpacity:.96}),mouseout:e=>e.target.setStyle(styleFeature(f))})}}).addTo(map);allBounds=boundaries.getBounds();if(allBounds.isValid())map.fitBounds(allBounds,{padding:[22,22]});await loadMetrics();document.querySelector('.coverage .live').textContent='● API CONNECTED';document.querySelector('#count').textContent=`${features.length} district boundary areas loaded`;}catch(e){document.querySelector('#count').innerHTML=`<div class="error">${esc(e.message)}. Start AgroVision with <code>.venv\Scripts\python.exe run.py</code>.</div>`;document.querySelector('.coverage .live').textContent='● API OFFLINE';}}
regionBox.onchange=async()=>{activeRegionStates=await api('/states'+(regionBox.value?'?region='+encodeURIComponent(regionBox.value):''));fill(stateBox,activeRegionStates,regionBox.value?'All states in selected region':'All India');refresh()};stateBox.onchange=refresh;searchBox.oninput=refresh;cropBox.onchange=async()=>{try{metricRows=await cropMetrics(cropBox.value);metricIndex=new Map(metricRows.map(x=>[norm(x.state)+'|'+norm(x.district),x]));metricValues=metricRows.map(x=>x.production_t).filter(Number.isFinite).sort((a,b)=>a-b);refresh()}catch(e){toast(e.message)}};document.querySelector('#reset').onclick=()=>{regionBox.value='';activeRegionStates=[];fill(stateBox,regions.flatMap(x=>x.states).sort(),'All India');searchBox.value='';cropBox.value='Rice';loadMetrics()};document.querySelector('#zoom-india').onclick=()=>allBounds?.isValid()&&map.fitBounds(allBounds,{padding:[22,22]});document.querySelector('#collapse').onclick=()=>{panel.style.display='none';document.querySelector('#reopen').style.display='block'};document.querySelector('#reopen').onclick=()=>{panel.style.display='flex';document.querySelector('#reopen').style.display='none'};init();
</script></body></html>'''
    MAP_OUT.write_text(html, encoding="utf-8")
    print(f"Built {len(features)} nationwide boundary areas and {apy_district_count} nationwide APY district records; {GEO_OUT.stat().st_size:,} byte boundaries, {APY_OUT.stat().st_size:,} byte APY detail; map: {MAP_OUT}")


if __name__ == "__main__":
    build()
