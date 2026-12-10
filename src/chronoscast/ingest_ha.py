"""Home Assistant, CSV/Parquet, and synthetic household data ingestion."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from .config import Settings

_IGNORED_STATES = {"unavailable", "unknown", "none", ""}


def _to_naive_utc_series(series: pd.Series) -> pd.Series:
    """Parse mixed, timezone-aware, DST, or epoch timestamps into timezone-naive UTC."""
    if pd.api.types.is_numeric_dtype(series):
        parsed = pd.to_datetime(series, unit="s", utc=True, errors="coerce")
    else:
        parsed = pd.to_datetime(series, utc=True, format="mixed", errors="coerce")
    return parsed.dt.tz_convert("UTC").dt.tz_localize(None)


def _to_naive_utc_timestamp(dt: datetime | pd.Timestamp | None) -> pd.Timestamp:
    if dt is None:
        return pd.Timestamp.now(tz="UTC").tz_localize(None)
    ts = pd.Timestamp(dt)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def resample_series_df(
    raw_df: pd.DataFrame,
    step_minutes: int = 60,
    max_gap_hours: float = 2.0,
) -> pd.DataFrame:
    """Normalize timestamps to tz-naive UTC and resample onto a uniform step grid without NaNs."""
    if step_minutes <= 0:
        raise ValueError(f"step_minutes must be positive, got {step_minutes}")
    if raw_df is None or raw_df.empty:
        return pd.DataFrame({"timestamp": pd.Series(dtype="datetime64[ns]"), "value": pd.Series(dtype="float64")})
    if "timestamp" not in raw_df.columns or "value" not in raw_df.columns:
        raise ValueError("raw_df must contain 'timestamp' and 'value' columns")

    df = pd.DataFrame(
        {
            "timestamp": _to_naive_utc_series(raw_df["timestamp"]),
            "value": pd.to_numeric(raw_df["value"], errors="coerce"),
        }
    )
    df = df.dropna(subset=["timestamp", "value"])
    if df.empty:
        return pd.DataFrame({"timestamp": pd.Series(dtype="datetime64[ns]"), "value": pd.Series(dtype="float64")})

    df = df.groupby("timestamp", as_index=True)["value"].mean().sort_index()
    freq = f"{step_minutes}min"
    resampled = df.resample(freq).mean()

    ffill_limit = max(1, int(round(max(0.0, max_gap_hours) * 60.0 / step_minutes)))
    filled = resampled.ffill(limit=ffill_limit)
    filled = filled.interpolate(method="linear", limit_direction="both").ffill().bfill()

    out = filled.reset_index()
    out.columns = ["timestamp", "value"]
    out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.tz_localize(None)
    out["value"] = out["value"].astype("float64")
    return out


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(row[1]) for row in rows}


def load_ha_sqlite(
    db_path: str | Path,
    entity_id: str,
    days: int = 14,
    step_minutes: int = 60,
) -> pd.DataFrame:
    """Load and resample an entity's numeric history from a Home Assistant SQLite database."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"Home Assistant database not found: {path}")

    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
    except sqlite3.OperationalError:
        conn = sqlite3.connect(str(path))

    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "states" not in tables:
            return resample_series_df(pd.DataFrame(columns=["timestamp", "value"]), step_minutes=step_minutes)

        cols = _table_columns(conn, "states")
        if "last_updated_ts" in cols and "last_changed_ts" in cols:
            ts_expr = "COALESCE(s.last_updated_ts, s.last_changed_ts)"
            is_epoch = True
        elif "last_updated_ts" in cols:
            ts_expr = "s.last_updated_ts"
            is_epoch = True
        elif "last_updated" in cols and "last_changed" in cols:
            ts_expr = "COALESCE(s.last_updated, s.last_changed)"
            is_epoch = False
        else:
            ts_col = "last_updated" if "last_updated" in cols else "last_changed"
            ts_expr = f"s.{ts_col}"
            is_epoch = False

        if "states_meta" in tables and "metadata_id" in cols:
            query = (
                f"SELECT {ts_expr} AS ts, s.state AS state "
                "FROM states s "
                "JOIN states_meta m ON s.metadata_id = m.metadata_id "
                "WHERE m.entity_id = ? "
                "ORDER BY ts ASC"
            )
        elif "entity_id" in cols:
            query = (
                f"SELECT {ts_expr} AS ts, s.state AS state "
                "FROM states s "
                "WHERE s.entity_id = ? "
                "ORDER BY ts ASC"
            )
        else:
            raise ValueError("Unsupported Home Assistant states schema: neither metadata_id nor entity_id found")

        rows = conn.execute(query, (entity_id,)).fetchall()
    finally:
        conn.close()

    records: list[tuple[object, float]] = []
    for raw_ts, raw_state in rows:
        if raw_ts is None or raw_state is None:
            continue
        state_str = str(raw_state).strip()
        if state_str.lower() in _IGNORED_STATES:
            continue
        try:
            val = float(state_str)
        except ValueError:
            continue
        if not np.isfinite(val):
            continue
        records.append((raw_ts, val))

    if not records:
        return resample_series_df(pd.DataFrame(columns=["timestamp", "value"]), step_minutes=step_minutes)

    raw_df = pd.DataFrame(records, columns=["timestamp", "value"])
    if is_epoch:
        raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"], unit="s", utc=True, errors="coerce").dt.tz_localize(
            None
        )
    else:
        raw_df["timestamp"] = _to_naive_utc_series(raw_df["timestamp"])

    raw_df = raw_df.dropna(subset=["timestamp"])
    if not raw_df.empty and days > 0:
        cutoff = raw_df["timestamp"].max() - pd.Timedelta(days=days)
        raw_df = raw_df[raw_df["timestamp"] >= cutoff]

    return resample_series_df(raw_df, step_minutes=step_minutes)


def load_ha_rest(
    ha_url: str,
    ha_token: str,
    entity_id: str,
    days: int = 14,
    step_minutes: int = 60,
) -> pd.DataFrame:
    """Fetch and resample an entity's history from the Home Assistant REST API."""
    base = ha_url.rstrip("/")
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days)
    url = f"{base}/api/history/period/{start_dt.isoformat()}"
    headers = {"Authorization": f"Bearer {ha_token}", "Content-Type": "application/json"}
    params = {
        "filter_entity_id": entity_id,
        "end_time": end_dt.isoformat(),
        "minimal_response": "1",
    }

    with httpx.Client(timeout=15.0) as client:
        resp = client.get(url, headers=headers, params=params)
        resp.raise_for_status()
        payload = resp.json()

    entries = payload[0] if isinstance(payload, list) and payload else []
    records: list[tuple[str, float]] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        state_str = str(item.get("state", "")).strip()
        if state_str.lower() in _IGNORED_STATES:
            continue
        ts_val = item.get("last_updated") or item.get("last_changed")
        if not ts_val:
            continue
        try:
            val = float(state_str)
        except ValueError:
            continue
        if np.isfinite(val):
            records.append((str(ts_val), val))

    raw_df = pd.DataFrame(records, columns=["timestamp", "value"])
    return resample_series_df(raw_df, step_minutes=step_minutes)


def load_csv_or_parquet(
    path: str | Path,
    timestamp_col: str = "timestamp",
    value_col: str = "value",
    step_minutes: int = 60,
) -> pd.DataFrame:
    """Load a CSV or Parquet series and resample to a tz-naive UTC uniform grid."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Series file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(file_path)
    else:
        df = pd.read_csv(file_path)

    if timestamp_col not in df.columns or value_col not in df.columns:
        raise ValueError(f"File {file_path} missing required columns {timestamp_col!r}, {value_col!r}")

    renamed = df[[timestamp_col, value_col]].rename(columns={timestamp_col: "timestamp", value_col: "value"})
    return resample_series_df(renamed, step_minutes=step_minutes)


def generate_demo_household_df(
    days: int = 14,
    step_minutes: int = 60,
    include_pv: bool = True,
    end_time: datetime | None = None,
) -> pd.DataFrame:
    """Generate a deterministic realistic household load and optional solar PV DataFrame."""
    end_ts = _to_naive_utc_timestamp(end_time).floor(f"{step_minutes}min")
    steps = max(1, int(round(days * 24 * 60 / step_minutes)))
    start_ts = end_ts - pd.Timedelta(minutes=step_minutes * (steps - 1))
    timestamps = pd.date_range(start=start_ts, periods=steps, freq=f"{step_minutes}min")

    rng = np.random.default_rng(42)
    hours = np.asarray(timestamps.hour + timestamps.minute / 60.0, dtype=float)
    day_of_year = np.asarray(timestamps.dayofyear, dtype=float)
    is_weekend = np.asarray(timestamps.dayofweek >= 5, dtype=float)

    # Synthetic outdoor temperature (C) and cloud fraction (0..1)
    temp_c = 14.0 + 5.0 * np.sin(2.0 * np.pi * (hours - 9.0) / 24.0) + 2.0 * np.sin(2.0 * np.pi * day_of_year / 365.0)
    cloud_frac = np.clip(
        0.35 + 0.30 * np.sin(2.0 * np.pi * np.arange(steps) / (3.7 * 24.0 * 60.0 / step_minutes)) + rng.normal(0.0, 0.08, steps),
        0.05,
        0.95,
    )

    morning_peak = 0.85 * np.exp(-0.5 * ((hours - 7.75) / 1.15) ** 2)
    evening_peak = 1.65 * np.exp(-0.5 * ((hours - 19.0) / 1.75) ** 2)
    midday_weekend = is_weekend * 0.45 * np.exp(-0.5 * ((hours - 13.0) / 3.0) ** 2)
    heating_sens = 0.045 * np.maximum(0.0, 16.0 - temp_c)
    cooling_sens = 0.060 * np.maximum(0.0, temp_c - 23.0)
    noise = rng.normal(0.0, 0.09, steps)

    load_kw = np.clip(0.45 + morning_peak + evening_peak + midday_weekend + heating_sens + cooling_sens + noise, 0.15, None)
    data: dict[str, object] = {
        "timestamp": pd.Series(timestamps).dt.tz_localize(None),
        "load_kw": np.round(load_kw, 4),
    }

    if include_pv:
        solar_window = np.clip(np.sin(np.pi * (hours - 6.0) / 13.0), 0.0, None)
        clear_sky_kw = 4.2 * (solar_window ** 1.35)
        pv_kw = np.clip(clear_sky_kw * (1.0 - 0.65 * cloud_frac) + rng.normal(0.0, 0.03, steps), 0.0, None)
        pv_kw = np.where((hours >= 6.0) & (hours <= 19.0), pv_kw, 0.0)
        data["pv_kw"] = np.round(pv_kw, 4)

    return pd.DataFrame(data)


def load_ha_history(
    entity_id: str,
    settings: Settings,
    days: int = 14,
    step_minutes: int = 60,
    use_demo: bool = True,
    csv_path: str | None = None,
) -> pd.DataFrame:
    """Load series history trying CSV/Parquet, HA SQLite, HA REST, then deterministic demo fallback."""
    if csv_path:
        return load_csv_or_parquet(csv_path, step_minutes=step_minutes)

    if settings.ha_db_path:
        db_file = Path(settings.ha_db_path)
        if db_file.is_file():
            df = load_ha_sqlite(db_file, entity_id=entity_id, days=days, step_minutes=step_minutes)
            if not df.empty:
                return df

    if settings.ha_url and settings.ha_token:
        try:
            df = load_ha_rest(settings.ha_url, settings.ha_token, entity_id=entity_id, days=days, step_minutes=step_minutes)
            if not df.empty:
                return df
        except httpx.HTTPError:
            pass

    if not use_demo:
        raise FileNotFoundError(f"No data source available for entity {entity_id!r} and use_demo=False")

    demo = generate_demo_household_df(days=days, step_minutes=step_minutes, include_pv=True)
    col = "pv_kw" if ("pv" in entity_id.lower() or "solar" in entity_id.lower()) else "load_kw"
    return pd.DataFrame({"timestamp": demo["timestamp"], "value": demo[col].astype("float64")})
