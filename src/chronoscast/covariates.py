"""Weather covariates (Open-Meteo) and Home Assistant calendar event ingestion."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from .config import Settings
from .models import WeatherSummary

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0)"
WEATHER_COLUMNS = (
    "temperature_2m",
    "cloud_cover",
    "shortwave_radiation",
    "direct_normal_irradiance",
)


def _to_naive_utc(dt: datetime | pd.Timestamp | None) -> pd.Timestamp:
    if dt is None:
        return pd.Timestamp.now(tz="UTC").tz_localize(None)
    ts = pd.Timestamp(dt)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def _synthetic_weather_df(timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    """Build deterministic diurnal weather covariates for fallback or historical backfills."""
    steps = len(timestamps)
    hours = (timestamps.hour + timestamps.minute / 60.0).to_numpy(dtype=float)
    day_of_year = timestamps.day_of_year.to_numpy(dtype=float)

    temp_c = (
        13.5
        + 4.5 * np.sin(2.0 * np.pi * (hours - 9.0) / 24.0)
        + 3.0 * np.sin(2.0 * np.pi * (day_of_year - 80.0) / 365.0)
    )
    cloud_cover = np.clip(35.0 + 25.0 * np.sin(2.0 * np.pi * np.arange(steps) / max(1, steps / 4.0)), 5.0, 95.0)
    solar_elev = np.clip(np.sin(np.pi * (hours - 6.0) / 13.0), 0.0, None)
    solar_elev = np.where((hours >= 6.0) & (hours <= 19.0), solar_elev, 0.0)
    shortwave = np.clip(780.0 * (solar_elev ** 1.3) * (1.0 - 0.65 * (cloud_cover / 100.0)), 0.0, None)
    dni = np.clip(900.0 * solar_elev * (1.0 - 0.85 * (cloud_cover / 100.0)), 0.0, None)

    return pd.DataFrame(
        {
            "timestamp": pd.Series(timestamps).dt.tz_localize(None),
            "temperature_2m": np.round(temp_c, 2),
            "cloud_cover": np.round(cloud_cover, 2),
            "shortwave_radiation": np.round(shortwave, 2),
            "direct_normal_irradiance": np.round(dni, 2),
        }
    )


def _parse_open_meteo_payload(payload: dict[str, Any], step_minutes: int) -> pd.DataFrame:
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or not hourly.get("time"):
        raise ValueError("Open-Meteo response missing 'hourly.time'")

    ts = pd.to_datetime(hourly["time"], utc=True, errors="coerce").tz_convert("UTC").tz_localize(None)
    data: dict[str, Any] = {"timestamp": ts}
    for col in WEATHER_COLUMNS:
        raw_vals = hourly.get(col)
        if raw_vals is None:
            data[col] = np.nan
        else:
            data[col] = pd.to_numeric(pd.Series(raw_vals), errors="coerce")

    raw_df = pd.DataFrame(data).dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    if raw_df.empty:
        raise ValueError("Open-Meteo hourly dataframe is empty")

    resampled = raw_df.resample(f"{step_minutes}min").interpolate(method="linear")
    resampled = resampled.ffill().bfill().fillna(0.0)
    out = resampled.reset_index()
    out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.tz_localize(None)
    for col in WEATHER_COLUMNS:
        out[col] = out[col].astype("float64")
    return out[["timestamp", *WEATHER_COLUMNS]]


def _align_weather_to_window(
    df: pd.DataFrame,
    start_utc: datetime | None,
    total_steps: int,
    step_minutes: int,
) -> pd.DataFrame:
    if start_utc is None:
        return df.reset_index(drop=True)

    freq = f"{step_minutes}min"
    start_ts = _to_naive_utc(start_utc).floor(freq)
    target_idx = pd.date_range(start=start_ts, periods=total_steps, freq=freq)

    src_min = df["timestamp"].min()
    src_max = df["timestamp"].max()
    overlaps = src_min <= target_idx[-1] and src_max >= target_idx[0]
    if overlaps:
        indexed = df.set_index("timestamp").reindex(df["timestamp"].tolist() + target_idx.tolist())
        indexed = indexed[~indexed.index.duplicated(keep="first")].sort_index()
        interpolated = indexed.interpolate(method="time").ffill().bfill()
        aligned = interpolated.reindex(target_idx).ffill().bfill()
    else:
        # Align fetched diurnal values by repeating/slicing onto requested historical/test window
        n_src = len(df)
        indices = np.arange(total_steps) % n_src
        aligned = df.iloc[indices][list(WEATHER_COLUMNS)].copy()
        aligned.index = target_idx

    out = aligned.reset_index()
    out.columns = ["timestamp", *WEATHER_COLUMNS]
    out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.tz_localize(None)
    return out


def fetch_weather_covariates(
    lat: float,
    lon: float,
    past_days: int = 14,
    forecast_days: int = 7,
    step_minutes: int = 60,
    cache_dir: Path | None = None,
    start_utc: datetime | None = None,
) -> tuple[pd.DataFrame, WeatherSummary]:
    """Fetch Open-Meteo hourly weather covariates with disk cache and synthetic fallback."""
    total_steps = max(1, int(round((past_days + forecast_days) * 24 * 60 / step_minutes)))
    cache_file: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"open_meteo_{lat:.3f}_{lon:.3f}_{past_days}_{forecast_days}.json"

    params = {
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "hourly": ",".join(WEATHER_COLUMNS),
        "past_days": str(max(0, past_days)),
        "forecast_days": str(max(1, forecast_days)),
        "timezone": "UTC",
    }

    payload: dict[str, Any] | None = None
    source = "open-meteo"
    used_cache = False

    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.get(OPEN_METEO_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()
        if cache_file is not None and isinstance(payload, dict) and "hourly" in payload:
            cache_file.write_text(json.dumps(payload), encoding="utf-8")
    except (httpx.HTTPError, ValueError, OSError):
        payload = None

    if payload is not None:
        try:
            parsed = _parse_open_meteo_payload(payload, step_minutes=step_minutes)
            aligned = _align_weather_to_window(parsed, start_utc, total_steps, step_minutes)
            return aligned, WeatherSummary(
                source=source,
                points=len(aligned),
                cached=used_cache,
                attribution=WEATHER_ATTRIBUTION,
            )
        except ValueError:
            pass

    if cache_file is not None and cache_file.is_file():
        try:
            cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))
            parsed = _parse_open_meteo_payload(cached_payload, step_minutes=step_minutes)
            aligned = _align_weather_to_window(parsed, start_utc, total_steps, step_minutes)
            return aligned, WeatherSummary(
                source="cached",
                points=len(aligned),
                cached=True,
                attribution=WEATHER_ATTRIBUTION,
            )
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    freq = f"{step_minutes}min"
    if start_utc is not None:
        start_ts = _to_naive_utc(start_utc).floor(freq)
    else:
        now_ts = pd.Timestamp.now(tz="UTC").tz_localize(None).floor(freq)
        start_ts = now_ts - pd.Timedelta(hours=past_days * 24)
    target_idx = pd.date_range(start=start_ts, periods=total_steps, freq=freq)
    synth = _synthetic_weather_df(target_idx)
    return synth, WeatherSummary(
        source="synthetic-fallback",
        points=len(synth),
        cached=False,
        attribution=WEATHER_ATTRIBUTION,
    )


def _format_calendar_event(event: dict[str, Any]) -> str | None:
    summary = str(event.get("summary") or "").strip()
    if not summary:
        return None
    start_raw = event.get("start")
    end_raw = event.get("end")
    start_str = start_raw.get("dateTime") or start_raw.get("date") if isinstance(start_raw, dict) else start_raw
    end_str = end_raw.get("dateTime") or end_raw.get("date") if isinstance(end_raw, dict) else end_raw
    if start_str and end_str:
        return f"{summary} ({start_str} to {end_str})"
    if start_str:
        return f"{summary} ({start_str})"
    return summary


def fetch_ha_calendar_events(settings: Settings, hours_ahead: int = 168) -> list[str]:
    """Query configured Home Assistant calendars and return human-readable event strings."""
    if not settings.ha_url or not settings.ha_token or not settings.calendar_entities:
        return []

    base = settings.ha_url.rstrip("/")
    now_dt = datetime.now(timezone.utc)
    end_dt = now_dt + timedelta(hours=max(1, hours_ahead))
    headers = {"Authorization": f"Bearer {settings.ha_token}", "Content-Type": "application/json"}
    params = {"start": now_dt.isoformat(), "end": end_dt.isoformat()}

    events: list[str] = []
    try:
        with httpx.Client(timeout=8.0) as client:
            for entity_id in settings.calendar_entities:
                resp = client.get(f"{base}/api/calendars/{entity_id}", headers=headers, params=params)
                if resp.status_code >= 400:
                    continue
                payload = resp.json()
                if not isinstance(payload, list):
                    continue
                for item in payload:
                    if isinstance(item, dict):
                        formatted = _format_calendar_event(item)
                        if formatted:
                            events.append(formatted)
    except (httpx.HTTPError, ValueError):
        return []

    return events
