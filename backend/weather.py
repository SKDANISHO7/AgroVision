"""Live, cached and historical Open-Meteo weather services for AgroVision.

All returned values retain a source/type label. Current conditions from the
Open-Meteo model are not represented as station observations.
"""
from __future__ import annotations

import csv
import ctypes
import ctypes.wintypes
from email.utils import parsedate_to_datetime
import gzip
import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import requests
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "agrovision.sqlite"
FRONT = ROOT / "frontend"
ADMIN_CSV = ROOT / "data" / "synthetic" / "indian_administrative_units.csv"
LOGGER = logging.getLogger("agrovision.weather")
ATTRIBUTION = "Weather data by Open-Meteo.com"
PROVIDER = "Open-Meteo"
CURRENT_FIELDS = (
    "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,"
    "rain,weather_code,cloud_cover,pressure_msl,surface_pressure,wind_speed_10m,"
    "wind_direction_10m,wind_gusts_10m,is_day"
)
HOURLY_FIELDS = (
    "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation_probability,"
    "precipitation,rain,weather_code,pressure_msl,cloud_cover,wind_speed_10m,"
    "wind_direction_10m,wind_gusts_10m,uv_index,visibility"
)
DAILY_FIELDS = (
    "weather_code,temperature_2m_max,temperature_2m_min,apparent_temperature_max,"
    "apparent_temperature_min,sunrise,sunset,uv_index_max,precipitation_sum,rain_sum,"
    "precipitation_probability_max,wind_speed_10m_max,wind_gusts_10m_max,"
    "wind_direction_10m_dominant"
)
HISTORY_FIELDS = (
    "temperature_2m_mean,temperature_2m_max,temperature_2m_min,"
    "relative_humidity_2m_mean,dew_point_2m_mean,pressure_msl_mean,cloud_cover_mean,"
    "precipitation_sum,rain_sum,wind_speed_10m_max,wind_gusts_10m_max,"
    "wind_direction_10m_dominant,weather_code,sunrise,sunset"
)
CURRENT_COLUMNS = {
    "temperature_2m": "temperature_c", "relative_humidity_2m": "humidity_pct",
    "apparent_temperature": "feels_like_c", "precipitation": "precipitation_mm",
    "rain": "rain_mm", "weather_code": "weather_code", "cloud_cover": "cloud_cover_pct",
    "pressure_msl": "pressure_hpa", "surface_pressure": "surface_pressure_hpa",
    "wind_speed_10m": "wind_speed_kmh", "wind_direction_10m": "wind_direction_deg",
    "wind_gusts_10m": "wind_gust_kmh", "is_day": "is_day",
}
HOURLY_COLUMNS = {
    "temperature_2m": "temperature_c", "relative_humidity_2m": "humidity_pct",
    "apparent_temperature": "feels_like_c", "precipitation_probability": "precipitation_probability_pct",
    "precipitation": "precipitation_mm", "rain": "rain_mm", "weather_code": "weather_code",
    "pressure_msl": "pressure_hpa", "cloud_cover": "cloud_cover_pct",
    "wind_speed_10m": "wind_speed_kmh", "wind_direction_10m": "wind_direction_deg",
    "wind_gusts_10m": "wind_gust_kmh", "uv_index": "uv_index", "visibility": "visibility_m",
}
DAILY_COLUMNS = {
    "weather_code": "weather_code", "temperature_2m_max": "temperature_max_c",
    "temperature_2m_min": "temperature_min_c", "apparent_temperature_max": "feels_like_max_c",
    "apparent_temperature_min": "feels_like_min_c", "sunrise": "sunrise", "sunset": "sunset",
    "uv_index_max": "uv_index_max", "precipitation_sum": "precipitation_mm",
    "rain_sum": "rain_mm", "precipitation_probability_max": "precipitation_probability_pct",
    "wind_speed_10m_max": "wind_speed_kmh", "wind_gusts_10m_max": "wind_gust_kmh",
    "wind_direction_10m_dominant": "wind_direction_deg",
}
HISTORY_COLUMNS = {
    "temperature_2m_mean": "temperature_mean_c", "temperature_2m_max": "temperature_max_c",
    "temperature_2m_min": "temperature_min_c", "relative_humidity_2m_mean": "humidity_mean_pct",
    "dew_point_2m_mean": "dew_point_mean_c", "pressure_msl_mean": "pressure_mean_hpa",
    "cloud_cover_mean": "cloud_cover_mean_pct", "precipitation_sum": "precipitation_mm",
    "rain_sum": "rain_mm", "wind_speed_10m_max": "wind_speed_max_kmh",
    "wind_gusts_10m_max": "wind_gust_max_kmh", "wind_direction_10m_dominant": "wind_direction_deg",
    "weather_code": "weather_code", "sunrise": "sunrise", "sunset": "sunset",
}
_stop = threading.Event()
_worker: threading.Thread | None = None
_seed_lock = threading.Lock()
_request_lock = threading.Lock()
_last_request_started = 0.0
_seeded = False
INDIA_UTS = {
    "Andaman and Nicobar Islands", "Chandigarh",
    "Dadra and Nagar Haveli and Daman and Diu", "Delhi",
    "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry",
}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _stamp(value: datetime | None = None) -> str:
    return (value or _utc_now()).isoformat(timespec="seconds")


def _norm(value: Any) -> str:
    folded = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", folded.casefold())


def _db() -> sqlite3.Connection:
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA busy_timeout=30000")
    return con


def _weather_config() -> dict[str, Any]:
    commercial = os.getenv("AGROVISION_COMMERCIAL_WEATHER", "false").casefold() in {"1", "true", "yes"}
    key = os.getenv("OPEN_METEO_API_KEY", "").strip()
    enabled = not commercial or bool(key)
    host = "customer-api.open-meteo.com" if commercial else "api.open-meteo.com"
    archive_host = "customer-archive-api.open-meteo.com" if commercial else "archive-api.open-meteo.com"
    return {"commercial": commercial, "key": key, "enabled": enabled,
            "forecast_url": f"https://{host}/v1/forecast",
            "archive_url": f"https://{archive_host}/v1/archive"}


def _int_env(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        LOGGER.warning("Invalid integer setting %s; using default %s", name, default)
        value = default
    return max(minimum, min(value, maximum))


def _float_env(name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        LOGGER.warning("Invalid numeric setting %s; using default %s", name, default)
        value = default
    if not math.isfinite(value):
        value = default
    return max(minimum, min(value, maximum))


def administrative_coverage() -> dict[str, Any]:
    if not ADMIN_CSV.exists():
        return {"state_count": 0, "union_territory_count": 0, "district_count": 0, "duplicate_state_districts": 0}
    metadata_path = ROOT / "data" / "real" / "india_admin" / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    with ADMIN_CSV.open("r", encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    states = {r["state"] for r in rows if r.get("unit_type") == "state"}
    districts = [(r["state"], r["district"]) for r in rows if r.get("unit_type") == "district"]
    keys = [(_norm(s), _norm(d)) for s, d in districts]
    duplicate_count = len(keys) - len(set(keys))
    declared_district_count = int(metadata.get("components", {}).get("districts", {}).get("records", -1))
    return {"source": metadata.get("source", "Unknown administrative source"),
            "source_snapshot_date": str(metadata.get("syncedAt", ""))[:10] or None,
            "state_count": len(states), "union_territory_count": len(states & INDIA_UTS),
            "regular_state_count": len(states - INDIA_UTS), "district_count": len(districts),
            "duplicate_state_districts": duplicate_count,
            "directory_verified": len(states) == 36 and len(states & INDIA_UTS) == 8
            and len(states - INDIA_UTS) == 28 and len(districts) == declared_district_count
            and declared_district_count == 784 and duplicate_count == 0}


def _archive_start() -> date:
    today = _utc_now().date()
    try:
        return today.replace(year=today.year - 4)
    except ValueError:  # 29 February in a leap year
        return today.replace(year=today.year - 4, day=28)


def _weather_tables() -> None:
    with _db() as con:
        con.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS weather_locations (
            id TEXT PRIMARY KEY, state TEXT NOT NULL, district TEXT NOT NULL,
            location TEXT NOT NULL DEFAULT 'District centroid',
            latitude REAL, longitude REAL, timezone TEXT,
            coordinate_source TEXT, history_synced_through TEXT,
            geocode_attempted_at TEXT, geocode_retry_after TEXT, geocode_error TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            UNIQUE(state, district, location)
        );
        CREATE INDEX IF NOT EXISTS ix_weather_locations_state ON weather_locations(state,district);
        CREATE TABLE IF NOT EXISTS weather_current (
            location_id TEXT PRIMARY KEY REFERENCES weather_locations(id) ON DELETE CASCADE,
            valid_time TEXT NOT NULL, timezone TEXT, temperature_c REAL, humidity_pct REAL,
            feels_like_c REAL, precipitation_mm REAL, rain_mm REAL, weather_code INTEGER,
            cloud_cover_pct REAL, pressure_hpa REAL, surface_pressure_hpa REAL,
            wind_speed_kmh REAL, wind_direction_deg REAL, wind_gust_kmh REAL, is_day INTEGER,
            fetched_at TEXT NOT NULL, source TEXT NOT NULL, data_kind TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS weather_forecasts (
            location_id TEXT NOT NULL REFERENCES weather_locations(id) ON DELETE CASCADE,
            valid_time TEXT NOT NULL, granularity TEXT NOT NULL, timezone TEXT,
            temperature_c REAL, temperature_min_c REAL, temperature_max_c REAL,
            feels_like_c REAL, feels_like_min_c REAL, feels_like_max_c REAL,
            humidity_pct REAL, precipitation_mm REAL, rain_mm REAL,
            precipitation_probability_pct REAL, weather_code INTEGER, cloud_cover_pct REAL,
            pressure_hpa REAL, wind_speed_kmh REAL, wind_direction_deg REAL, wind_gust_kmh REAL,
            uv_index REAL, uv_index_max REAL, visibility_m REAL, sunrise TEXT, sunset TEXT, fetched_at TEXT NOT NULL,
            source TEXT NOT NULL, data_kind TEXT NOT NULL,
            PRIMARY KEY(location_id, valid_time, granularity)
        );
        CREATE INDEX IF NOT EXISTS ix_weather_forecast_time ON weather_forecasts(valid_time,granularity);
        CREATE TABLE IF NOT EXISTS weather_history_daily (
            location_id TEXT NOT NULL REFERENCES weather_locations(id) ON DELETE CASCADE,
            valid_date TEXT NOT NULL, temperature_mean_c REAL, temperature_min_c REAL,
            temperature_max_c REAL, humidity_mean_pct REAL, dew_point_mean_c REAL,
            pressure_mean_hpa REAL, cloud_cover_mean_pct REAL, precipitation_mm REAL,
            rain_mm REAL, wind_speed_max_kmh REAL, wind_gust_max_kmh REAL,
            wind_direction_deg REAL, weather_code INTEGER, sunrise TEXT, sunset TEXT,
            fetched_at TEXT NOT NULL, source TEXT NOT NULL, data_kind TEXT NOT NULL,
            PRIMARY KEY(location_id, valid_date)
        );
        CREATE INDEX IF NOT EXISTS ix_weather_history_date ON weather_history_daily(valid_date);
        CREATE TABLE IF NOT EXISTS weather_job_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, job_name TEXT NOT NULL,
            status TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT,
            locations_requested INTEGER NOT NULL DEFAULT 0, records_written INTEGER NOT NULL DEFAULT 0,
            error TEXT
        );
        CREATE INDEX IF NOT EXISTS ix_weather_jobs_started ON weather_job_runs(started_at);
        CREATE TABLE IF NOT EXISTS weather_job_lock (
            name TEXT PRIMARY KEY, owner TEXT NOT NULL, lease_until TEXT NOT NULL,
            owner_pid INTEGER
        );
        CREATE TABLE IF NOT EXISTS weather_provider_state (
            name TEXT PRIMARY KEY, cooldown_until TEXT, last_error TEXT, updated_at TEXT NOT NULL
        );
        """)
        # Additive migration for databases initialized by earlier service builds.
        forecast_columns = {row[1] for row in con.execute("PRAGMA table_info(weather_forecasts)")}
        if "uv_index_max" not in forecast_columns:
            con.execute("ALTER TABLE weather_forecasts ADD COLUMN uv_index_max REAL")
        lock_columns = {row[1] for row in con.execute("PRAGMA table_info(weather_job_lock)")}
        if "owner_pid" not in lock_columns:
            con.execute("ALTER TABLE weather_job_lock ADD COLUMN owner_pid INTEGER")
        location_columns = {row[1] for row in con.execute("PRAGMA table_info(weather_locations)")}
        for column in ("geocode_attempted_at", "geocode_retry_after", "geocode_error"):
            if column not in location_columns:
                con.execute(f"ALTER TABLE weather_locations ADD COLUMN {column} TEXT")


def _ring_centroid(ring: list[list[float]]) -> tuple[float, float, float] | None:
    points = ring[:-1] if len(ring) > 1 and ring[0][:2] == ring[-1][:2] else ring
    if len(points) < 3:
        return None
    twice_area = cx = cy = 0.0
    for i, p in enumerate(points):
        q = points[(i + 1) % len(points)]
        cross = p[0] * q[1] - q[0] * p[1]
        twice_area += cross
        cx += (p[0] + q[0]) * cross
        cy += (p[1] + q[1]) * cross
    if abs(twice_area) < 1e-12:
        return None
    area = abs(twice_area / 2)
    return cx / (3 * twice_area), cy / (3 * twice_area), area


def _geometry_centroid(geometry: dict[str, Any]) -> tuple[float, float] | None:
    coords = geometry.get("coordinates") or []
    polygons = [coords] if geometry.get("type") == "Polygon" else coords if geometry.get("type") == "MultiPolygon" else []
    centers = []
    for polygon in polygons:
        if not polygon:
            continue
        result = _ring_centroid(polygon[0])
        if result:
            centers.append(result)
    if not centers:
        return None
    total = sum(row[2] for row in centers)
    return (sum(row[0] * row[2] for row in centers) / total,
            sum(row[1] * row[2] for row in centers) / total)


def _district_key(state: str, district: str) -> str:
    return f"{_norm(state)}|{_norm(district)}"


def _boundary_coordinates() -> dict[str, tuple[float, float]]:
    path = FRONT / "india_district_boundaries.geojson.gz"
    if not path.exists():
        return {}
    try:
        with gzip.open(path, "rt", encoding="utf-8") as source:
            geo = json.load(source)
        aliases_state: dict[str, str] = {}
        aliases_district: dict[tuple[str, str], str] = {}
        try:
            from scripts.india_crop_map_generator import DISTRICT_ALIASES, STATE_ALIASES
            aliases_state, aliases_district = STATE_ALIASES, DISTRICT_ALIASES
        except Exception:
            LOGGER.exception("Administrative geometry aliases could not be loaded")
        result = {}
        for feature in geo.get("features", []):
            p = feature.get("properties") or {}
            state = str(p.get("join_state") or p.get("state") or "").strip()
            district = str(p.get("join_district") or p.get("district") or "").strip()
            state = aliases_state.get(_norm(state), state)
            district = aliases_district.get((state, district), district)
            point = _geometry_centroid(feature.get("geometry") or {})
            if point and -180 <= point[0] <= 180 and -90 <= point[1] <= 90:
                result[_district_key(state, district)] = point
        return result
    except Exception:
        LOGGER.exception("Could not load district geometry for weather coordinates")
        return {}


def initialize_weather_service() -> dict[str, int]:
    """Create the weather schema and seed all 784 administrative districts."""
    global _seeded
    _weather_tables()
    if _seeded:
        return weather_coverage()
    with _seed_lock:
        if _seeded:
            return weather_coverage()
        coordinates = _boundary_coordinates()
        rows = []
        if ADMIN_CSV.exists():
            with ADMIN_CSV.open("r", encoding="utf-8-sig", newline="") as source:
                for row in csv.DictReader(source):
                    if row.get("unit_type") != "district":
                        continue
                    state, district = row.get("state", "").strip(), row.get("district", "").strip()
                    if not state or not district:
                        continue
                    latlon = coordinates.get(_district_key(state, district))
                    stable = hashlib.sha256(_district_key(state, district).encode()).hexdigest()[:24]
                    rows.append((stable, state, district, "District centroid",
                                 latlon[1] if latlon else None, latlon[0] if latlon else None,
                                 "Asia/Kolkata" if latlon else None,
                                 "Survey of India · NWIC district boundary centroid" if latlon else None,
                                 _stamp(), _stamp()))
        with _db() as con:
            con.executemany("""INSERT INTO weather_locations
                (id,state,district,location,latitude,longitude,timezone,coordinate_source,created_at,updated_at)
                VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(state,district,location) DO UPDATE SET
                latitude=COALESCE(weather_locations.latitude,excluded.latitude),
                longitude=COALESCE(weather_locations.longitude,excluded.longitude),
                timezone=COALESCE(weather_locations.timezone,excluded.timezone),
                coordinate_source=COALESCE(weather_locations.coordinate_source,excluded.coordinate_source),
                updated_at=excluded.updated_at""", rows)
        _seeded = True
    return weather_coverage()


def weather_coverage() -> dict[str, int]:
    _weather_tables()
    history_start = _archive_start().isoformat()
    history_end = (_utc_now().date() - timedelta(days=2)).isoformat()
    expected_history_days = (date.fromisoformat(history_end) - date.fromisoformat(history_start)).days + 1
    fresh_cutoff = _stamp(_utc_now() - timedelta(hours=24))
    with _db() as con:
        total, geocoded = con.execute("""SELECT count(*),sum(CASE WHEN latitude IS NOT NULL AND longitude IS NOT NULL THEN 1 ELSE 0 END)
            FROM weather_locations WHERE location='District centroid'""").fetchone()
        history = con.execute("SELECT count(*) FROM weather_history_daily").fetchone()[0]
        current_districts = con.execute("""SELECT count(*) FROM weather_current c JOIN weather_locations l ON l.id=c.location_id
            WHERE l.location='District centroid'""").fetchone()[0]
        fresh_districts = con.execute("""SELECT count(*) FROM weather_current c JOIN weather_locations l ON l.id=c.location_id
            WHERE l.location='District centroid' AND c.fetched_at>=?""", (fresh_cutoff,)).fetchone()[0]
        history_synced = con.execute("""SELECT count(*) FROM weather_locations WHERE location='District centroid'
            AND history_synced_through IS NOT NULL""").fetchone()[0]
        history_complete = con.execute("""SELECT count(*) FROM weather_locations l WHERE l.location='District centroid'
            AND l.latitude IS NOT NULL AND l.longitude IS NOT NULL
            AND (SELECT count(*) FROM weather_history_daily h WHERE h.location_id=l.id
                 AND h.valid_date BETWEEN ? AND ?) >= ?""",
            (history_start, history_end, expected_history_days)).fetchone()[0]
    return {"districts": int(total or 0), "geocoded_districts": int(geocoded or 0),
            "current_data_districts": int(current_districts or 0),
            "fresh_current_districts_24h": int(fresh_districts or 0),
            "history_synced_districts": int(history_synced or 0),
            "history_complete_districts": int(history_complete or 0),
            "history_expected_daily_records_per_district": expected_history_days,
            "history_daily_records": int(history or 0)}


def _safe_float(value: Any, *, minimum: float | None = None, maximum: float | None = None) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed) or (minimum is not None and parsed < minimum) or (maximum is not None and parsed > maximum):
        return None
    return parsed


def _validate_values(values: dict[str, Any], mapping: dict[str, str]) -> dict[str, Any]:
    ranges = {
        "temperature_c": (-90, 65), "temperature_min_c": (-90, 65), "temperature_max_c": (-90, 65),
        "temperature_mean_c": (-90, 65), "feels_like_c": (-100, 70), "feels_like_min_c": (-100, 70),
        "feels_like_max_c": (-100, 70), "humidity_pct": (0, 100), "humidity_mean_pct": (0, 100),
        "precipitation_probability_pct": (0, 100), "cloud_cover_pct": (0, 100),
        "cloud_cover_mean_pct": (0, 100), "pressure_hpa": (300, 1200), "pressure_mean_hpa": (300, 1200),
        "surface_pressure_hpa": (300, 1200), "wind_direction_deg": (0, 360), "weather_code": (0, 99),
        "is_day": (0, 1), "uv_index": (0, 50), "uv_index_max": (0, 50),
        "visibility_m": (0, 200000), "precipitation_mm": (0, 2000), "rain_mm": (0, 2000),
        "wind_speed_kmh": (0, 500), "wind_speed_max_kmh": (0, 500),
        "wind_gust_kmh": (0, 600), "wind_gust_max_kmh": (0, 600),
    }
    out: dict[str, Any] = {}
    for source_key, target_key in mapping.items():
        raw = values.get(source_key)
        if target_key in {"sunrise", "sunset"}:
            out[target_key] = str(raw) if raw not in (None, "") else None
        elif target_key == "weather_code":
            number = _safe_float(raw, minimum=0, maximum=99)
            out[target_key] = int(number) if number is not None else None
        elif target_key == "is_day":
            number = _safe_float(raw, minimum=0, maximum=1)
            out[target_key] = int(number) if number is not None else None
        else:
            bounds = ranges.get(target_key, (None, None))
            out[target_key] = _safe_float(raw, minimum=bounds[0], maximum=bounds[1])
    return out


class ProviderRateLimitedError(RuntimeError):
    """Raised while the persisted provider cooldown is active."""


def _request_json(url: str, params: dict[str, Any], attempts: int = 5) -> Any:
    global _last_request_started
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            # Pace all provider calls, including concurrent worker tasks and geocoding.
            with _request_lock:
                cooldown_until = _provider_cooldown_until()
                if cooldown_until and datetime.fromisoformat(cooldown_until) > _utc_now():
                    raise ProviderRateLimitedError(f"Open-Meteo rate-limit cooldown active until {cooldown_until}.")
                interval = _float_env("WEATHER_REQUEST_INTERVAL_SECONDS", 3.0, 0.0, 30.0)
                wait = interval - (time.monotonic() - _last_request_started)
                if wait > 0:
                    time.sleep(wait)
                _last_request_started = time.monotonic()
            response = requests.get(url, params=params, timeout=(5, 30),
                                    headers={"User-Agent": "AgroVision/1.0 weather-integration"})
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                delay = _retry_after_seconds(retry_after, fallback=min(60 * (2 ** attempt), 3600))
                cooldown_until = _stamp(_utc_now() + timedelta(seconds=delay))
                _set_provider_cooldown(cooldown_until, response.text[:400])
                if attempt == 0 and delay <= 30:
                    time.sleep(delay)
                    continue
                raise ProviderRateLimitedError(f"Open-Meteo rate limit (HTTP 429); pausing provider calls for {delay}s. "
                                               f"Response: {response.text[:400]}")
            if response.status_code >= 500:
                if attempt + 1 < attempts:
                    time.sleep(min(2 ** attempt, 20))
                    continue
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict) and payload.get("error"):
                raise RuntimeError(str(payload.get("reason") or "Weather provider returned an error"))
            return payload
        except ProviderRateLimitedError:
            raise
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"{PROVIDER} request failed after {attempts} attempts: {last_error}")


def _retry_after_seconds(value: str | None, *, fallback: int) -> int:
    if value:
        try:
            return max(1, min(3600, int(float(value))))
        except (TypeError, ValueError):
            try:
                target = parsedate_to_datetime(value)
                if target.tzinfo is None:
                    target = target.replace(tzinfo=timezone.utc)
                return max(1, min(3600, int((target - _utc_now()).total_seconds())))
            except (TypeError, ValueError, OverflowError):
                pass
    return max(1, min(3600, fallback))


def _provider_cooldown_until() -> str | None:
    try:
        with _db() as con:
            row = con.execute("SELECT cooldown_until FROM weather_provider_state WHERE name=?", ("open_meteo",)).fetchone()
        return row[0] if row else None
    except sqlite3.Error:
        LOGGER.exception("Could not read Open-Meteo cooldown state; failing closed")
        raise


def _set_provider_cooldown(until: str, reason: str) -> None:
    with _db() as con:
        con.execute("INSERT INTO weather_provider_state(name,cooldown_until,last_error,updated_at) VALUES(?,?,?,?) "
                    "ON CONFLICT(name) DO UPDATE SET cooldown_until=excluded.cooldown_until,"
                    "last_error=excluded.last_error,updated_at=excluded.updated_at",
                    ("open_meteo", until, reason[:400], _stamp()))


def _provider_params(params: dict[str, Any], *, archive: bool = False) -> tuple[str, dict[str, Any]]:
    config = _weather_config()
    if not config["enabled"]:
        raise RuntimeError("Commercial Open-Meteo access requires OPEN_METEO_API_KEY; see .env.example.")
    output = dict(params)
    if config["commercial"] and config["key"]:
        output["apikey"] = config["key"]
    return (config["archive_url"] if archive else config["forecast_url"], output)


def _location_rows(ids: list[str] | None = None) -> list[sqlite3.Row]:
    _weather_tables()
    with _db() as con:
        if ids is None:
            return list(con.execute("""SELECT * FROM weather_locations WHERE latitude IS NOT NULL AND longitude IS NOT NULL
                ORDER BY state,district"""))
        if not ids:
            return []
        marks = ",".join("?" for _ in ids)
        return list(con.execute(f"SELECT * FROM weather_locations WHERE id IN ({marks})", ids))


def _locations_needing_forecast_refresh() -> list[sqlite3.Row]:
    interval = _int_env("WEATHER_CURRENT_REFRESH_SECONDS", 21600, 900, 2_592_000)
    stale_before = _stamp(_utc_now() - timedelta(seconds=interval))
    with _db() as con:
        ids = [row[0] for row in con.execute("""SELECT l.id FROM weather_locations l
            LEFT JOIN weather_current c ON c.location_id=l.id
            WHERE l.location='District centroid' AND l.latitude IS NOT NULL AND l.longitude IS NOT NULL
            AND (c.location_id IS NULL OR c.fetched_at<?)
            ORDER BY l.state,l.district""", (stale_before,))]
    return _location_rows(ids)


def _chunks(rows: list[sqlite3.Row], size: int = 50):
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


def _payload_list(payload: Any, expected: int) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict) and expected == 1:
        items = [payload]
    elif isinstance(payload, dict) and isinstance(payload.get("results"), list):
        items = payload["results"]
    else:
        raise RuntimeError("Weather provider returned an unexpected response shape")
    if len(items) != expected or not all(isinstance(item, dict) for item in items):
        raise RuntimeError(f"Weather provider returned {len(items)} locations for a batch of {expected}")
    return items


def _save_forecast_response(locations: list[sqlite3.Row], payload: dict[str, Any]) -> int:
    now = _stamp()
    current_rows, forecast_rows = [], []
    for loc, item in zip(locations, _payload_list(payload, len(locations)), strict=False):
        timezone_name = str(item.get("timezone") or loc["timezone"] or "Asia/Kolkata")
        current = item.get("current") or {}
        if current.get("time"):
            normalized = _validate_values(current, CURRENT_COLUMNS)
            cols = ["location_id", "valid_time", "timezone", *normalized.keys(), "fetched_at", "source", "data_kind"]
            vals = [loc["id"], str(current["time"]), timezone_name, *normalized.values(), now,
                    PROVIDER, "model_based_current"]
            current_rows.append((cols, vals))
        hourly = item.get("hourly") or {}
        hourly_times = hourly.get("time") or []
        for i, value_time in enumerate(hourly_times):
            raw = {key: (values[i] if i < len(values) else None)
                   for key, values in hourly.items() if key != "time" and isinstance(values, list)}
            normalized = _validate_values(raw, HOURLY_COLUMNS)
            fields = {"location_id": loc["id"], "valid_time": str(value_time), "granularity": "hourly",
                      "timezone": timezone_name, **normalized, "fetched_at": now,
                      "source": PROVIDER, "data_kind": "forecast" if str(value_time) >= str(current.get("time", "")) else "recent_model_history"}
            forecast_rows.append(fields)
        daily = item.get("daily") or {}
        daily_times = daily.get("time") or []
        for i, value_time in enumerate(daily_times):
            raw = {key: (values[i] if i < len(values) else None)
                   for key, values in daily.items() if key != "time" and isinstance(values, list)}
            normalized = _validate_values(raw, DAILY_COLUMNS)
            forecast_rows.append({"location_id": loc["id"], "valid_time": str(value_time), "granularity": "daily",
                                  "timezone": timezone_name, **normalized, "fetched_at": now,
                                  "source": PROVIDER, "data_kind": "forecast"})
        # The forecast endpoint's past days are a model-based recent record, not a station observation.
        # Persist daily summaries only after the provider has returned them in the regular archive API.
    with _db() as con:
        for cols, vals in current_rows:
            assignments = ",".join(f"{c}=excluded.{c}" for c in cols if c != "location_id")
            con.execute(f"INSERT INTO weather_current ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)}) "
                        f"ON CONFLICT(location_id) DO UPDATE SET {assignments}", vals)
        if forecast_rows:
            cols = list(dict.fromkeys(key for row in forecast_rows for key in row))
            sql = f"INSERT INTO weather_forecasts ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)}) "
            sql += "ON CONFLICT(location_id,valid_time,granularity) DO UPDATE SET "
            sql += ",".join(f"{c}=excluded.{c}" for c in cols if c not in {"location_id", "valid_time", "granularity"})
            con.executemany(sql, [[row.get(c) for c in cols] for row in forecast_rows])
        con.executemany("UPDATE weather_locations SET timezone=?,updated_at=? WHERE id=?",
                        [(str(item.get("timezone") or "Asia/Kolkata"), now, loc["id"])
                         for loc, item in zip(locations, _payload_list(payload, len(locations)), strict=False)])
    return len(current_rows) + len(forecast_rows)


def _fetch_forecast_batch(locations: list[sqlite3.Row]) -> int:
    if not locations:
        return 0
    url, params = _provider_params({
        "latitude": ",".join(f"{row['latitude']:.5f}" for row in locations),
        "longitude": ",".join(f"{row['longitude']:.5f}" for row in locations),
        "current": CURRENT_FIELDS, "hourly": HOURLY_FIELDS, "daily": DAILY_FIELDS,
        "forecast_days": 7, "past_days": 1, "timezone": "auto",
    })
    payload = _request_json(url, params)
    return _save_forecast_response(locations, payload)


def _save_history_response(locations: list[sqlite3.Row], payload: Any, requested_end: date) -> int:
    items = _payload_list(payload, len(locations))
    now = _stamp()
    rows = []
    synced = []
    for loc, item in zip(locations, items, strict=False):
        daily = item.get("daily") or {}
        dates = daily.get("time") or []
        for i in sorted(range(len(dates)), key=lambda index: str(dates[index])):
            valid_date = dates[i]
            raw = {key: (values[i] if i < len(values) else None)
                   for key, values in daily.items() if key != "time" and isinstance(values, list)}
            normalized = _validate_values(raw, HISTORY_COLUMNS)
            rows.append((loc["id"], str(valid_date), *normalized.values(), now,
                         "Open-Meteo · ERA5-Land reanalysis", "reanalysis"))
        if dates:
            synced.append((max(str(value) for value in dates), now, loc["id"]))
    columns = ["location_id", "valid_date", *HISTORY_COLUMNS.values(), "fetched_at", "source", "data_kind"]
    with _db() as con:
        if rows:
            sql = f"INSERT INTO weather_history_daily ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)}) "
            sql += "ON CONFLICT(location_id,valid_date) DO UPDATE SET "
            sql += ",".join(f"{c}=excluded.{c}" for c in columns if c not in {"location_id", "valid_date"})
            con.executemany(sql, rows)
        if synced:
            con.executemany("""UPDATE weather_locations
                SET history_synced_through=CASE
                    WHEN history_synced_through IS NULL OR history_synced_through < ? THEN ?
                    ELSE history_synced_through END, updated_at=? WHERE id=?""",
                           [(latest, latest, now, location_id) for latest, now, location_id in synced])
    return len(rows)


def _fetch_history_batch(locations: list[sqlite3.Row], start: date, end: date) -> int:
    if not locations or start > end:
        return 0
    url, params = _provider_params({
        "latitude": ",".join(f"{row['latitude']:.5f}" for row in locations),
        "longitude": ",".join(f"{row['longitude']:.5f}" for row in locations),
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "daily": HISTORY_FIELDS, "timezone": "auto", "models": "era5_land",
    }, archive=True)
    payload = _request_json(url, params)
    return _save_history_response(locations, payload, end)


def _geocode(state: str, district: str, location: str | None = None) -> tuple[float, float, str] | None:
    district_query, state_query = district, state
    try:
        from scripts.india_crop_map_generator import DISTRICT_ALIASES, STATE_ALIASES
        district_query = DISTRICT_ALIASES.get((state, district), district)
        state_query = STATE_ALIASES.get(_norm(state), state)
    except Exception:
        LOGGER.debug("No administrative alias available while geocoding %s, %s", district, state)
    district_query = {
        "Ntr": "NTR", "Manendragarh-Chirmiri-Bharatpur(M C B)": "Manendragarh-Chirmiri-Bharatpur",
        "Mohla-Manpur-Ambagarh Chouki": "Mohla-Manpur-Ambagarh Chowki", "MAUGANJ": "Mauganj",
    }.get(district, district_query)
    target_name = location or district_query
    qualifier = ", ".join(x for x in [target_name, state_query, "India"] if x)
    params = {"name": qualifier, "count": 10, "language": "en", "countryCode": "IN"}
    response = _request_json("https://geocoding-api.open-meteo.com/v1/search", params)
    results = response.get("results") or []
    state_key, district_key = _norm(state_query), _norm(target_name)
    candidates = [row for row in results if row.get("country_code") == "IN"
                  and _norm(row.get("admin1")) == state_key]
    # Only accept an exact administrative match (or a named town explicitly
    # requested by the user). A same-state fallback could silently map a district
    # to an unrelated city and would make national coverage misleading.
    if location:
        candidates = [row for row in candidates if _norm(row.get("name")) == district_key
                      and _norm(row.get("admin2")) == _norm(district_query)]
    else:
        candidates = [row for row in candidates
                      if _norm(row.get("admin2")) == district_key
                      or (_norm(row.get("name")) == district_key and not row.get("admin2"))]
    if not candidates:
        return None
    candidates.sort(key=lambda row: -(int(row.get("population") or 0)))
    result = candidates[0]
    try:
        lat, lon = float(result["latitude"]), float(result["longitude"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(lat) or not math.isfinite(lon) or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lat, lon, "Open-Meteo Geocoding API · GeoNames"


def _district_location(state: str, district: str) -> sqlite3.Row:
    initialize_weather_service()
    with _db() as con:
        row = con.execute("""SELECT * FROM weather_locations WHERE state=? COLLATE NOCASE
            AND district=? COLLATE NOCASE AND location='District centroid'""", (state, district)).fetchone()
    if not row:
        raise HTTPException(404, "District was not found in the India administrative directory.")
    if row["latitude"] is None or row["longitude"] is None:
        try:
            point = _geocode(state, district)
        except Exception as exc:
            LOGGER.warning("District geocoding failed for %s, %s: %s", district, state, exc)
            point = None
        if not point:
            raise HTTPException(503, "No verified district coordinate is available yet. Weather lookup is unavailable for this district.")
        lat, lon, source = point
        with _db() as con:
            con.execute("UPDATE weather_locations SET latitude=?,longitude=?,timezone='Asia/Kolkata',coordinate_source=?,updated_at=? WHERE id=?",
                        (lat, lon, source, _stamp(), row["id"]))
            row = con.execute("SELECT * FROM weather_locations WHERE id=?", (row["id"],)).fetchone()
    return row


def _named_location(state: str, district: str, name: str) -> sqlite3.Row:
    district_row = _district_location(state, district)
    name = name.strip()
    if not name or _norm(name) == _norm("District centroid"):
        return district_row
    with _db() as con:
        row = con.execute("SELECT * FROM weather_locations WHERE state=? COLLATE NOCASE AND district=? COLLATE NOCASE AND location=? COLLATE NOCASE",
                           (state, district, name)).fetchone()
    if row:
        return row
    try:
        point = _geocode(state, district, name)
    except Exception as exc:
        LOGGER.warning("Location geocoding failed for %s, %s, %s: %s", name, district, state, exc)
        point = None
    if not point:
        raise HTTPException(404, "No matching weather location was found in the selected district and State/UT.")
    lat, lon, source = point
    stable = hashlib.sha256(f"{_district_key(state,district)}|{_norm(name)}".encode()).hexdigest()[:24]
    with _db() as con:
        con.execute("""INSERT INTO weather_locations(id,state,district,location,latitude,longitude,timezone,coordinate_source,created_at,updated_at)
            VALUES(?,?,?,?,?,?,'Asia/Kolkata',?,?,?) ON CONFLICT(state,district,location) DO UPDATE SET
            latitude=excluded.latitude,longitude=excluded.longitude,coordinate_source=excluded.coordinate_source,updated_at=excluded.updated_at""",
            (stable, state, district, name, lat, lon, source, _stamp(), _stamp()))
        row = con.execute("SELECT * FROM weather_locations WHERE state=? COLLATE NOCASE AND district=? COLLATE NOCASE AND location=? COLLATE NOCASE",
                          (state, district, name)).fetchone()
    return row


def _condition(code: Any) -> str:
    try:
        value = int(code)
    except (TypeError, ValueError):
        return "Unknown"
    return {0: "Clear", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
            45: "Fog", 48: "Rime fog", 51: "Light drizzle", 53: "Drizzle", 55: "Dense drizzle",
            56: "Freezing drizzle", 57: "Dense freezing drizzle", 61: "Light rain", 63: "Rain",
            65: "Heavy rain", 66: "Freezing rain", 67: "Heavy freezing rain", 71: "Light snow",
            73: "Snow", 75: "Heavy snow", 77: "Snow grains", 80: "Rain showers", 81: "Showers",
            82: "Heavy showers", 85: "Snow showers", 86: "Heavy snow showers", 95: "Thunderstorm",
            96: "Thunderstorm with hail", 99: "Severe thunderstorm with hail"}.get(value, "Unknown")


def _row_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row else None


def _weather_payload(location: sqlite3.Row, *, stale: bool = False) -> dict[str, Any]:
    with _db() as con:
        current = con.execute("SELECT * FROM weather_current WHERE location_id=?", (location["id"],)).fetchone()
        hourly = con.execute("""SELECT * FROM weather_forecasts WHERE location_id=? AND granularity='hourly'
            ORDER BY valid_time LIMIT 168""", (location["id"],)).fetchall()
        daily = con.execute("""SELECT * FROM weather_forecasts WHERE location_id=? AND granularity='daily'
            ORDER BY valid_time LIMIT 7""", (location["id"],)).fetchall()
    if not current:
        has_coordinates = location["latitude"] is not None and location["longitude"] is not None
        return {"available": False, "state": location["state"], "district": location["district"],
                "location": location["location"],
                "location_status": "weather_unavailable" if has_coordinates else "coordinate_unavailable",
                "message": "No successful live weather fetch is available yet." if has_coordinates
                else "No verified district coordinates are available; weather cannot be retrieved for this location.",
                "source": PROVIDER, "attribution": ATTRIBUTION}
    c = dict(current)
    c["condition"] = _condition(c.get("weather_code"))
    return {"available": True, "state": location["state"], "district": location["district"],
            "location": location["location"], "coordinates": {"latitude": location["latitude"], "longitude": location["longitude"]},
            "coordinate_source": location["coordinate_source"], "timezone": c.get("timezone"),
            "current": c, "hourly_forecast": [dict(x) | {"condition": _condition(x["weather_code"])} for x in hourly],
            "daily_forecast": [dict(x) | {"condition": _condition(x["weather_code"])} for x in daily],
            "current_kind": "model_based_current_estimate", "forecast_kind": "forecast",
            "observed_station_data": False, "stale": stale, "source": PROVIDER,
            "attribution": ATTRIBUTION, "last_updated": c.get("fetched_at")}


def live_weather(state: str, district: str, location_name: str | None = None, refresh: bool = False) -> dict[str, Any]:
    location = _named_location(state, district, location_name or "")
    with _db() as con:
        existing = con.execute("SELECT fetched_at FROM weather_current WHERE location_id=?", (location["id"],)).fetchone()
    if not refresh and existing:
        try:
            age = _utc_now() - datetime.fromisoformat(existing["fetched_at"])
        except ValueError:
            age = timedelta(days=2)
        if age <= timedelta(minutes=15):
            return _weather_payload(location)
    if location["latitude"] is None or location["longitude"] is None:
        return _weather_payload(location)
    try:
        _fetch_forecast_batch([location])
        return _weather_payload(location)
    except Exception as exc:
        LOGGER.exception("Live weather refresh failed for %s, %s", district, state)
        if existing:
            return _weather_payload(location, stale=True) | {"refresh_error": str(exc)}
        raise HTTPException(502, f"Live weather service is unavailable: {exc}") from exc


def historical_weather(state: str, district: str, from_date: date | None = None,
                       to_date: date | None = None, location_name: str | None = None) -> dict[str, Any]:
    location = _named_location(state, district, location_name or "")
    today = _utc_now().date()
    lower = max(from_date or _archive_start(), _archive_start())
    upper = min(to_date or today, today)
    if lower > upper:
        raise HTTPException(422, "History start date must be on or before its end date.")
    if location["latitude"] is None or location["longitude"] is None:
        return {"available": False, "state": state, "district": district,
                "location": location["location"], "from": lower.isoformat(), "to": upper.isoformat(),
                "record_count": 0, "daily_records": [], "monthly": [], "yearly": [],
                "location_status": "coordinate_unavailable",
                "message": "No verified district coordinates are available; historical weather cannot be retrieved.",
                "data_kind": "reanalysis", "source": "Open-Meteo · ERA5-Land reanalysis",
                "attribution": ATTRIBUTION, "climate_normal": False}
    with _db() as con:
        count = con.execute("SELECT count(*) FROM weather_history_daily WHERE location_id=? AND valid_date BETWEEN ? AND ?",
                             (location["id"], lower.isoformat(), upper.isoformat())).fetchone()[0]
    # Fill an uncached selection from the historical archive, and retain the source and timestamp.
    expected_days = (upper - lower).days + 1
    if count < expected_days:
        try:
            _fetch_history_batch([location], lower, upper)
        except Exception as exc:
            LOGGER.exception("Historical weather request failed for %s, %s", district, state)
            raise HTTPException(502, f"Historical weather service is unavailable: {exc}") from exc
    with _db() as con:
        rows = con.execute("""SELECT valid_date,temperature_mean_c,temperature_min_c,temperature_max_c,
            humidity_mean_pct,dew_point_mean_c,pressure_mean_hpa,cloud_cover_mean_pct,precipitation_mm,
            rain_mm,wind_speed_max_kmh,wind_gust_max_kmh,wind_direction_deg,weather_code,sunrise,sunset,source,data_kind
            FROM weather_history_daily WHERE location_id=? AND valid_date BETWEEN ? AND ? ORDER BY valid_date""",
                           (location["id"], lower.isoformat(), upper.isoformat())).fetchall()
    data = [dict(row) for row in rows]
    if data:
        by_month: dict[str, list[dict[str, Any]]] = {}
        by_year: dict[str, list[dict[str, Any]]] = {}
        for row in data:
            by_month.setdefault(row["valid_date"][:7], []).append(row)
            by_year.setdefault(row["valid_date"][:4], []).append(row)
        monthly = [{"period": month, **_aggregate_days(group)} for month, group in sorted(by_month.items())]
        yearly = [{"period": year, **_aggregate_days(group)} for year, group in sorted(by_year.items())]
    else:
        monthly, yearly = [], []
    return {"available": bool(data), "state": state, "district": district,
            "location": location["location"], "from": lower.isoformat(), "to": upper.isoformat(),
            "record_count": len(data), "daily_records": data, "monthly": monthly, "yearly": yearly,
            "data_kind": "reanalysis", "source": "Open-Meteo · ERA5-Land reanalysis",
            "attribution": ATTRIBUTION, "climate_normal": False,
            "note": "Four-year reanalysis history; not a long-term climate normal or station observation."}


def _aggregate_days(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fields = ("temperature_mean_c", "temperature_min_c", "temperature_max_c", "humidity_mean_pct",
              "pressure_mean_hpa", "cloud_cover_mean_pct", "precipitation_mm", "rain_mm", "wind_speed_max_kmh")
    result: dict[str, Any] = {"day_count": len(rows)}
    for field in fields:
        values = [float(row[field]) for row in rows if row.get(field) is not None]
        if not values:
            result[field] = None
        elif field in {"precipitation_mm", "rain_mm"}:
            result[field] = round(sum(values), 2)
        elif field in {"temperature_min_c"}:
            result[field] = round(min(values), 2)
        elif field in {"temperature_max_c", "wind_speed_max_kmh"}:
            result[field] = round(max(values), 2)
        else:
            result[field] = round(sum(values) / len(values), 2)
    return result


def weather_overview(state: str | None = None) -> dict[str, Any]:
    _weather_tables()
    query = """SELECT l.state,l.district,l.location,l.latitude,l.longitude,l.coordinate_source,l.history_synced_through,
        c.valid_time,c.temperature_c,c.feels_like_c,c.humidity_pct,c.precipitation_mm,c.rain_mm,
        c.weather_code,c.cloud_cover_pct,c.pressure_hpa,c.wind_speed_kmh,c.wind_direction_deg,
        c.wind_gust_kmh,c.fetched_at,c.source,c.data_kind,
        (SELECT count(*) FROM weather_history_daily h WHERE h.location_id=l.id
         AND h.valid_date BETWEEN ? AND ?) AS history_day_count
        FROM weather_locations l LEFT JOIN weather_current c ON c.location_id=l.id
        WHERE l.location='District centroid'"""
    history_start = _archive_start().isoformat()
    history_end = (_utc_now().date() - timedelta(days=2)).isoformat()
    expected_days = (date.fromisoformat(history_end) - date.fromisoformat(history_start)).days + 1
    args: tuple[Any, ...] = (history_start, history_end)
    if state:
        query += " AND l.state=? COLLATE NOCASE"
        args += (state,)
    query += " ORDER BY l.state,l.district"
    with _db() as con:
        rows = [dict(row) for row in con.execute(query, args)]
    valid = [row for row in rows if row.get("valid_time")]
    fresh_cutoff = _stamp(_utc_now() - timedelta(hours=24))
    fresh_count = sum(1 for row in rows if row.get("fetched_at") and row["fetched_at"] >= fresh_cutoff)
    coordinate_count = sum(1 for row in rows if row.get("latitude") is not None and row.get("longitude") is not None)
    history_complete = sum(1 for row in rows if row.get("history_day_count", 0) >= expected_days)
    for row in rows:
        row["location_status"] = ("available" if row.get("valid_time") else
                                   "coordinate_unavailable" if row.get("latitude") is None or row.get("longitude") is None
                                   else "weather_unavailable")
        row["freshness_status"] = ("fresh" if row.get("fetched_at") and row["fetched_at"] >= fresh_cutoff
                                   else "stale" if row.get("fetched_at") else "never_updated")
    return {"state": state or "India", "available": bool(valid),
            "district_count": len(rows), "districts_with_current_data": len(valid),
            "districts_with_fresh_current_data_24h": fresh_count,
            "coverage_percent": round(100 * fresh_count / max(len(rows), 1), 2),
            "history_complete_districts": history_complete,
            "history_coverage_percent": round(100 * history_complete / max(len(rows), 1), 2),
            "coordinate_coverage_percent": round(100 * coordinate_count / max(len(rows), 1), 2),
            "current_kind": "model_based_current_estimate", "observed_station_data": False,
            "source": PROVIDER, "attribution": ATTRIBUTION, "records": rows}


def _retention_cleanup() -> int:
    cutoff = _archive_start().isoformat()
    forecasts_cutoff = (_utc_now() - timedelta(days=1)).replace(tzinfo=None).isoformat(timespec="minutes")
    with _db() as con:
        cur = con.execute("DELETE FROM weather_history_daily WHERE valid_date < ?", (cutoff,))
        removed = cur.rowcount
        con.execute("DELETE FROM weather_forecasts WHERE valid_time < ?", (forecasts_cutoff,))
        con.execute("DELETE FROM weather_job_runs WHERE started_at < ?", (_stamp(_utc_now() - timedelta(days=120)),))
        return max(removed, 0)


def _history_batches_missing(limit: int) -> list[list[sqlite3.Row]]:
    start, end = _archive_start(), _utc_now().date() - timedelta(days=2)
    if limit <= 0:
        return []
    expected_days = (end - start).days + 1
    with _db() as con:
        rows = list(con.execute("""SELECT l.* FROM weather_locations l WHERE l.latitude IS NOT NULL AND l.longitude IS NOT NULL
            AND (SELECT count(*) FROM weather_history_daily h WHERE h.location_id=l.id
                 AND h.valid_date BETWEEN ? AND ?) < ?
            ORDER BY (SELECT count(*) FROM weather_history_daily h WHERE h.location_id=l.id
                      AND h.valid_date BETWEEN ? AND ?), l.state,l.district""",
                                (start.isoformat(), end.isoformat(), expected_days,
                                 start.isoformat(), end.isoformat())))
    batches = []
    for batch in _chunks(rows, 50):
        # A location with a partially synced history resumes after its last successful day.
        batches.append(batch)
        if len(batches) >= limit:
            break
    return batches


def _sync_history_batch(batch: list[sqlite3.Row]) -> int:
    start = _archive_start()
    end = _utc_now().date() - timedelta(days=2)
    with _db() as con:
        groups: dict[date, list[sqlite3.Row]] = {}
        for loc in batch:
            existing = {date.fromisoformat(row[0]) for row in con.execute(
                "SELECT valid_date FROM weather_history_daily WHERE location_id=? AND valid_date BETWEEN ? AND ?",
                (loc["id"], start.isoformat(), end.isoformat()))}
            loc_start = next((day for day in (start + timedelta(days=i) for i in range((end - start).days + 1))
                              if day not in existing), end + timedelta(days=1))
            if loc_start <= end:
                groups.setdefault(loc_start, []).append(loc)
    total = 0
    # Multi-coordinate archive calls share a date range. Group districts by the
    # next missing day so partial backfills resume without refetching four years.
    for loc_start, locations in groups.items():
        for subset in _chunks(locations, _int_env("WEATHER_HISTORY_API_BATCH_SIZE", 10, 1, 25)):
            total += _fetch_history_batch(subset, loc_start, end)
    return total


def _acquire_job_lock(name: str, lease_seconds: int = 3600) -> str | None:
    owner = hashlib.sha256(f"{os.getpid()}|{threading.get_ident()}|{time.time()}".encode()).hexdigest()[:16]
    now = _utc_now()
    with _db() as con:
        # Serialize the read/lease-write pair across processes. A deferred
        # transaction here would let two workers both observe an empty lock row.
        con.execute("BEGIN IMMEDIATE")
        row = con.execute("SELECT owner,lease_until,owner_pid FROM weather_job_lock WHERE name=?", (name,)).fetchone()
        if row and row[1] and datetime.fromisoformat(row[1]) > now:
            if row[2] is None or _process_is_alive(int(row[2])):
                return None
            # A worker from a previous process died while holding the lease.
            # Its committed data remains valid; mark only its job run as interrupted.
            con.execute("UPDATE weather_job_runs SET status='interrupted',finished_at=?,error=? "
                        "WHERE job_name=? AND status='running' AND started_at<=?",
                        (_stamp(now), "Worker process exited before completing the refresh.", name,
                         row[1] if isinstance(row[1], str) else _stamp(now)))
        elif row:
            con.execute("UPDATE weather_job_runs SET status='interrupted',finished_at=?,error=? "
                        "WHERE job_name=? AND status='running' AND started_at<=?",
                        (_stamp(now), "Weather worker lease expired before completion.", name, row[1]))
        con.execute("INSERT INTO weather_job_lock(name,owner,lease_until,owner_pid) VALUES(?,?,?,?) "
                    "ON CONFLICT(name) DO UPDATE SET owner=excluded.owner,lease_until=excluded.lease_until,"
                    "owner_pid=excluded.owner_pid",
                    (name, owner, _stamp(now + timedelta(seconds=lease_seconds)), os.getpid()))
    return owner


def _process_is_alive(pid: int) -> bool:
    """Check whether the process that owns a weather lease still exists."""
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        open_process = kernel.OpenProcess
        open_process.argtypes = [ctypes.wintypes.DWORD, ctypes.wintypes.BOOL, ctypes.wintypes.DWORD]
        open_process.restype = ctypes.wintypes.HANDLE
        handle = open_process(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # Access denied still means the process exists.
        try:
            exit_code = ctypes.wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return True
            return exit_code.value == 259  # STILL_ACTIVE
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        # Unknown OS errors should fail closed: a live process must not be overlapped.
        return True
    return True


def _release_job_lock(name: str, owner: str) -> None:
    with _db() as con:
        con.execute("DELETE FROM weather_job_lock WHERE name=? AND owner=?", (name, owner))


def refresh_weather() -> dict[str, Any]:
    """Refresh stale mapped districts in API batches and backfill remaining archive history."""
    initialize_weather_service()
    owner = _acquire_job_lock("india_weather_refresh", lease_seconds=7200)
    if not owner:
        return {"status": "skipped", "reason": "Another weather worker holds the database lease."}
    started = _stamp()
    run_id = None
    locations: list[sqlite3.Row] = []
    with _db() as con:
        cur = con.execute("INSERT INTO weather_job_runs(job_name,status,started_at,locations_requested) VALUES(?,?,?,?)",
                          ("india_weather_refresh", "running", started, 0))
        run_id = cur.lastrowid
    total_written = 0
    errors: list[str] = []
    try:
        # Resolve missing district centroids before taking the forecast snapshot so
        # newly verified locations are included in this same refresh cycle.
        geocode_limit = _int_env("WEATHER_GEOCODE_BATCH_PER_RUN", 50, 0, 50)
        if geocode_limit:
            with _db() as con:
                now_stamp = _stamp()
                missing = list(con.execute("""SELECT * FROM weather_locations WHERE location='District centroid'
                    AND latitude IS NULL AND (geocode_retry_after IS NULL OR geocode_retry_after<=?)
                    ORDER BY state,district LIMIT ?""", (now_stamp, geocode_limit)))
            for loc in missing:
                attempt_stamp = _stamp()
                try:
                    point = _geocode(loc["state"], loc["district"])
                    if point:
                        lat, lon, source = point
                        with _db() as con:
                            con.execute("UPDATE weather_locations SET latitude=?,longitude=?,timezone='Asia/Kolkata',coordinate_source=?,"
                                        "geocode_attempted_at=?,geocode_retry_after=NULL,geocode_error=NULL,updated_at=? WHERE id=?",
                                        (lat, lon, source, attempt_stamp, attempt_stamp, loc["id"]))
                    else:
                        errors.append(f"No verified geocoding result for {loc['district']}, {loc['state']}.")
                        with _db() as con:
                            con.execute("UPDATE weather_locations SET geocode_attempted_at=?,geocode_retry_after=?,"
                                        "geocode_error=?,updated_at=? WHERE id=?",
                                        (attempt_stamp, _stamp(_utc_now()+timedelta(days=7)),
                                         "No exact state-and-district match returned by the geocoder.", attempt_stamp, loc["id"]))
                except Exception as exc:
                    errors.append(f"Geocoding {loc['district']}: {exc}")
                    retry_after = _provider_cooldown_until() or _stamp(_utc_now()+timedelta(days=1))
                    with _db() as con:
                        con.execute("UPDATE weather_locations SET geocode_attempted_at=?,geocode_retry_after=?,"
                                    "geocode_error=?,updated_at=? WHERE id=?",
                                    (attempt_stamp, retry_after, str(exc)[:400], attempt_stamp, loc["id"]))
        locations = _locations_needing_forecast_refresh()
        with _db() as con:
            con.execute("UPDATE weather_job_runs SET locations_requested=? WHERE id=?", (len(locations), run_id))
        batches = list(_chunks(locations, _int_env("WEATHER_API_BATCH_SIZE", 10, 1, 50)))
        workers = _int_env("WEATHER_API_CONCURRENCY", 1, 1, 4)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_fetch_forecast_batch, batch): batch for batch in batches}
            for future in as_completed(futures):
                try:
                    total_written += future.result()
                except Exception as exc:
                    errors.append(str(exc))
                    LOGGER.warning("Weather refresh batch failed: %s", exc)
        history_limit = _int_env("WEATHER_HISTORY_BATCHES_PER_RUN", 4, 1, 12)
        try:
            for batch in _history_batches_missing(history_limit):
                total_written += _sync_history_batch(batch)
        except Exception as exc:
            errors.append(f"Historical backfill: {exc}")
            LOGGER.warning("Historical backfill batch failed: %s", exc)
        removed = _retention_cleanup()
        status = "partial" if errors else "success"
        with _db() as con:
            con.execute("UPDATE weather_job_runs SET status=?,finished_at=?,records_written=?,error=? WHERE id=?",
                        (status, _stamp(), total_written, " | ".join(errors)[:2000] or None, run_id))
        return {"status": status, "districts_requested": len(locations), "records_written": total_written,
                "retention_deleted": removed, "errors": errors[:10], "finished_at": _stamp()}
    except Exception as exc:
        LOGGER.exception("Weather background refresh failed")
        with _db() as con:
            con.execute("UPDATE weather_job_runs SET status='failed',finished_at=?,error=? WHERE id=?",
                        (_stamp(), str(exc)[:2000], run_id))
        return {"status": "failed", "error": str(exc)}
    finally:
        _release_job_lock("india_weather_refresh", owner)


def _scheduler_loop() -> None:
    interval = _int_env("WEATHER_UPDATE_INTERVAL_SECONDS", 21600, 900, 2_592_000)
    # Start soon after server boot; do not make API or UI requests responsible for background work.
    if _stop.wait(_int_env("WEATHER_INITIAL_DELAY_SECONDS", 10, 0, 3600)):
        return
    while not _stop.is_set():
        try:
            LOGGER.info("Scheduled India weather refresh started")
            result = refresh_weather()
            LOGGER.info("Scheduled India weather refresh finished: %s", result)
        except Exception:
            LOGGER.exception("Scheduled India weather refresh crashed")
        _stop.wait(interval)


def start_weather_scheduler() -> None:
    global _worker
    initialize_weather_service()
    if os.getenv("WEATHER_AUTO_UPDATE", "true").casefold() in {"0", "false", "no"}:
        LOGGER.info("Weather background scheduler disabled by WEATHER_AUTO_UPDATE")
        return
    if _worker and _worker.is_alive():
        return
    _stop.clear()
    _worker = threading.Thread(target=_scheduler_loop, name="agrovision-weather-scheduler", daemon=True)
    _worker.start()


def stop_weather_scheduler() -> None:
    _stop.set()
    if _worker and _worker.is_alive() and _worker is not threading.current_thread():
        _worker.join(timeout=5)


def system_status() -> dict[str, Any]:
    _weather_tables()
    config = _weather_config()
    coverage = weather_coverage()
    with _db() as con:
        latest = con.execute("SELECT max(fetched_at) FROM weather_current").fetchone()[0]
        latest_job = con.execute("SELECT status,started_at,finished_at,error FROM weather_job_runs ORDER BY id DESC LIMIT 1").fetchone()
        forecasts = con.execute("SELECT count(*) FROM weather_forecasts").fetchone()[0]
        provider_state = con.execute("SELECT cooldown_until,last_error FROM weather_provider_state WHERE name=?",
                                     ("open_meteo",)).fetchone()
    cooldown_until = provider_state[0] if provider_state else None
    cooldown_active = bool(cooldown_until and datetime.fromisoformat(cooldown_until) > _utc_now())
    return {"weather": {"provider": PROVIDER, "configured": config["enabled"],
                         "commercial_mode": config["commercial"], "commercial_key_present": bool(config["key"]),
                         "scheduler_enabled": os.getenv("WEATHER_AUTO_UPDATE", "true").casefold() not in {"0", "false", "no"},
                         "scheduler_running": bool(_worker and _worker.is_alive()),
                         "update_interval_seconds": _int_env("WEATHER_UPDATE_INTERVAL_SECONDS", 21600, 900, 2_592_000),
                         **coverage, "administrative_directory": administrative_coverage(),
                         "coordinate_coverage_percent": round(100 * coverage.get("geocoded_districts", 0) / max(coverage.get("districts", 0), 1), 2),
                         "forecast_records": int(forecasts), "last_successful_refresh": latest,
                           "provider_rate_limited": cooldown_active,
                           "provider_cooldown_until": cooldown_until,
                           "provider_last_error": provider_state[1] if provider_state else None,
                         "last_job": dict(latest_job) if latest_job else None,
                         "attribution": ATTRIBUTION},
            "disease": _disease_status(),
            "synthetic_weather_data_available": True}


def _disease_status() -> dict[str, Any]:
    try:
        from .disease import disease_status
        return disease_status()
    except Exception as exc:
        LOGGER.warning("Disease model status could not be read: %s", exc)
        return {"available": False, "reason": "Disease model configuration could not be read."}


def run_retention_cleanup() -> int:
    return _retention_cleanup()
