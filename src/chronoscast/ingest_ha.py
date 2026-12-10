"""Home Assistant, CSV/Parquet, and synthetic household data ingestion."""

from __future__ import annotations

import io
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from .config import Settings
from .models import DataQualityReport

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


def _resample_clean_series(
    clean_df: pd.DataFrame,
    step_minutes: int,
    max_gap_hours: float,
) -> tuple[pd.DataFrame, int]:
    """Resample a validated (timestamp, value) DataFrame onto a uniform tz-naive UTC grid."""
    if clean_df.empty:
        empty = pd.DataFrame({"timestamp": pd.Series(dtype="datetime64[ns]"), "value": pd.Series(dtype="float64")})
        return empty, 0

    grouped = clean_df.groupby("timestamp", as_index=True)["value"].mean().sort_index()
    freq = f"{step_minutes}min"
    resampled = grouped.resample(freq).mean()
    gaps_filled = int(resampled.isna().sum())

    ffill_limit = max(1, int(round(max(0.0, max_gap_hours) * 60.0 / step_minutes)))
    filled = resampled.ffill(limit=ffill_limit)
    filled = filled.interpolate(method="linear", limit_direction="both").ffill().bfill()

    out = filled.reset_index()
    out.columns = ["timestamp", "value"]
    out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.tz_localize(None)
    out["value"] = out["value"].astype("float64")
    return out, gaps_filled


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
    out, _ = _resample_clean_series(df, step_minutes=step_minutes, max_gap_hours=max_gap_hours)
    return out


def sanitize_meter_series(
    raw_df: pd.DataFrame,
    step_minutes: int = 60,
    max_gap_hours: float = 2.0,
    unit_mode: str = "auto",
    max_kw_clamp: float = 50.0,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Clean messy meter telemetry (unavailable states, kWh resets, W->kW, spikes, gaps) with a DataQualityReport."""
    if step_minutes <= 0:
        raise ValueError(f"step_minutes must be positive, got {step_minutes}")
    if raw_df is None or raw_df.empty:
        empty = pd.DataFrame({"timestamp": pd.Series(dtype="datetime64[ns]"), "value": pd.Series(dtype="float64")})
        return empty, DataQualityReport(
            rows_in=0,
            rows_out=0,
            gaps_filled=0,
            unavailable_dropped=0,
            counter_resets_handled=0,
            outliers_clamped=0,
            unit_converted="kW",
        )
    if "timestamp" not in raw_df.columns or "value" not in raw_df.columns:
        raise ValueError("raw_df must contain 'timestamp' and 'value' columns")

    rows_in = len(raw_df)
    ts = _to_naive_utc_series(raw_df["timestamp"])
    raw_vals = raw_df["value"]
    if not pd.api.types.is_numeric_dtype(raw_vals):
        str_vals = raw_vals.astype(str).str.strip()
        ignored_mask = str_vals.str.lower().isin(_IGNORED_STATES)
        num_vals = pd.to_numeric(raw_vals.where(~ignored_mask), errors="coerce")
    else:
        num_vals = pd.to_numeric(raw_vals, errors="coerce")

    valid_mask = ts.notna() & num_vals.notna() & np.isfinite(num_vals.to_numpy(dtype=float, na_value=np.nan))
    unavailable_dropped = int((~valid_mask).sum())

    if not valid_mask.any():
        empty = pd.DataFrame({"timestamp": pd.Series(dtype="datetime64[ns]"), "value": pd.Series(dtype="float64")})
        return empty, DataQualityReport(
            rows_in=rows_in,
            rows_out=0,
            gaps_filled=0,
            unavailable_dropped=unavailable_dropped,
            counter_resets_handled=0,
            outliers_clamped=0,
            unit_converted="kW",
        )

    clean = pd.DataFrame(
        {
            "timestamp": ts[valid_mask],
            "value": num_vals[valid_mask].astype("float64"),
        }
    )
    clean = clean.groupby("timestamp", as_index=False)["value"].mean().sort_values("timestamp").reset_index(drop=True)

    vals = clean["value"].to_numpy(dtype=float)
    counter_resets_handled = 0
    is_cumulative = False
    unit_converted = "kW"

    if len(vals) >= 3:
        diffs = np.diff(vals)
        dt_secs = np.diff(clean["timestamp"].to_numpy()).astype("timedelta64[s]").astype(float)
        dt_hours = np.maximum(dt_secs / 3600.0, 1e-3)
        pos_diffs = diffs[diffs > 1e-9]
        neg_indices = np.where(diffs < -1e-6)[0]
        non_decreasing_frac = float(np.mean(diffs >= -1e-6))
        med_pos_delta = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 0.0
        total_pos_gain = float(np.sum(pos_diffs)) if pos_diffs.size > 0 else 0.0
        max_allowed_resets = max(1, len(vals) // 24)
        all_drops_are_resets = bool(
            len(neg_indices) <= max_allowed_resets
            and all(
                vals[idx + 1] <= 0.25 * max(vals[idx], 1e-6)
                or (vals[idx + 1] <= 2.0 * med_pos_delta and vals[idx + 1] < 0.5 * vals[idx])
                for idx in neg_indices
            )
        )
        min_monotone_frac = 0.80 if len(vals) < 8 else 0.88

        if unit_mode == "energy_kwh" or (
            unit_mode == "auto"
            and non_decreasing_frac >= min_monotone_frac
            and all_drops_are_resets
            and med_pos_delta > 0.0
            and total_pos_gain > 4.0 * med_pos_delta
            and bool(np.all(vals >= -1e-6))
        ):
            is_cumulative = True
            unit_converted = "kWh -> kW"
            kw_vals = np.zeros_like(vals)
            for idx in range(1, len(vals)):
                delta = diffs[idx - 1]
                if delta < -1e-6:
                    counter_resets_handled += 1
                    interval_energy = max(0.0, vals[idx])
                else:
                    interval_energy = max(0.0, delta)
                kw_vals[idx] = interval_energy / dt_hours[idx - 1]
            if len(kw_vals) > 1:
                kw_vals[0] = kw_vals[1]
            vals = kw_vals

    med_val = float(np.median(vals)) if vals.size > 0 else 0.0
    if unit_mode == "power_w" or (unit_mode == "auto" and med_val > 50.0):
        vals = vals / 1000.0
        unit_converted = "W -> kW" if not is_cumulative else "Wh -> kW"

    outliers_clamped = 0
    if vals.size > 0:
        q1, q3 = np.percentile(vals, [25.0, 75.0])
        iqr = float(q3 - q1)
        upper_cap = float(max_kw_clamp)
        if iqr > 0.05:
            upper_cap = min(upper_cap, float(q3 + 8.0 * iqr))
        outlier_mask = (vals < 0.0) | (vals > upper_cap)
        outliers_clamped = int(np.sum(outlier_mask))
        vals = np.clip(vals, 0.0, upper_cap)

    clean["value"] = vals
    out, gaps_filled = _resample_clean_series(clean, step_minutes=step_minutes, max_gap_hours=max_gap_hours)
    report = DataQualityReport(
        rows_in=rows_in,
        rows_out=len(out),
        gaps_filled=gaps_filled,
        unavailable_dropped=unavailable_dropped,
        counter_resets_handled=counter_resets_handled,
        outliers_clamped=outliers_clamped,
        unit_converted=unit_converted,
    )
    return out, report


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


_TS_COLUMN_CANDIDATES: tuple[str, ...] = (
    "timestamp",
    "time",
    "datetime",
    "date_time",
    "date",
    "ts",
    "ds",
    "last_changed",
    "last_updated",
    "last_changed_ts",
    "last_updated_ts",
    "created_at",
    "start_time",
    "period_end",
)

_VALUE_COLUMN_CANDIDATES: tuple[str, ...] = (
    "value",
    "val",
    "load_kw",
    "load",
    "power_kw",
    "power",
    "kw",
    "watts",
    "watt",
    "w",
    "y",
    "target",
    "consumption",
    "usage",
    "pv_kw",
    "pv",
    "solar",
    "state",
)


def _detect_csv_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Detect timestamp and numeric value columns from standard, HA, or arbitrary CSV exports."""
    lower_to_orig: dict[str, str] = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key not in lower_to_orig:
            lower_to_orig[key] = str(col)

    ts_col: str | None = next((lower_to_orig[c] for c in _TS_COLUMN_CANDIDATES if c in lower_to_orig), None)
    val_col: str | None = next((lower_to_orig[c] for c in _VALUE_COLUMN_CANDIDATES if c in lower_to_orig), None)

    if ts_col is None:
        for orig in df.columns:
            col_name = str(orig)
            if col_name == val_col or col_name.strip().lower() in {"entity_id", "id", "item_id", "state"}:
                continue
            series = df[col_name]
            if pd.api.types.is_numeric_dtype(series):
                continue
            non_null = series.dropna()
            if non_null.empty:
                continue
            parsed = pd.to_datetime(non_null, utc=True, format="mixed", errors="coerce")
            if parsed.notna().sum() >= max(1, int(len(non_null) * 0.5)):
                ts_col = col_name
                break

    if val_col is None:
        skip_names = {"entity_id", "id", "item_id", "unit", "units", "attributes"}
        for orig in df.columns:
            col_name = str(orig)
            if col_name == ts_col or col_name.strip().lower() in skip_names:
                continue
            non_null = df[col_name].dropna()
            if non_null.empty:
                continue
            cleaned = non_null.astype(str).str.strip()
            valid_mask = ~cleaned.str.lower().isin(_IGNORED_STATES)
            if not valid_mask.any():
                continue
            numeric = pd.to_numeric(cleaned[valid_mask], errors="coerce")
            if numeric.notna().sum() >= max(1, int(valid_mask.sum() * 0.5)):
                val_col = col_name
                break

    if ts_col is None or val_col is None:
        raise ValueError(
            f"Could not detect timestamp and value columns from CSV columns: {list(df.columns)}"
        )
    return ts_col, val_col


def parse_uploaded_csv_bytes_with_report(
    raw_bytes: bytes,
    step_minutes: int = 60,
    unit_mode: str = "auto",
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Parse uploaded CSV bytes (standard, HA export, or auto-detected) and return cleaned series + quality report."""
    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("Uploaded CSV is empty")

    text: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError("Uploaded CSV could not be decoded as text")

    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception as exc:
        raise ValueError(f"Failed to parse uploaded CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Uploaded CSV contains no rows")

    ts_col, val_col = _detect_csv_columns(df)
    lower_cols = {str(c).strip().lower(): str(c) for c in df.columns}
    work = df.copy()

    if "entity_id" in lower_cols:
        ent_col = lower_cols["entity_id"]
        num_probe = pd.to_numeric(work[val_col], errors="coerce")
        valid_entities = [
            str(e).strip()
            for e in work.loc[num_probe.notna(), ent_col].dropna().unique()
            if str(e).strip()
        ]
        if len(valid_entities) > 1:
            preferred = next(
                (e for e in valid_entities if any(k in e.lower() for k in ("load", "power", "consumption", "energy"))),
                valid_entities[0],
            )
            work = work[work[ent_col].astype(str).str.strip() == preferred]
        elif len(valid_entities) == 1:
            work = work[work[ent_col].astype(str).str.strip() == valid_entities[0]]

    renamed = pd.DataFrame({"timestamp": work[ts_col], "value": work[val_col]})
    out, report = sanitize_meter_series(renamed, step_minutes=step_minutes, unit_mode=unit_mode)
    if out.empty:
        raise ValueError("Uploaded CSV contains no valid timestamp/value pairs")
    return out, report


def parse_uploaded_csv_bytes(raw_bytes: bytes, step_minutes: int = 60) -> pd.DataFrame:
    """Parse uploaded CSV bytes (standard, Home Assistant export, or auto-detected) into tz-naive UTC series."""
    out, _ = parse_uploaded_csv_bytes_with_report(raw_bytes, step_minutes=step_minutes)
    return out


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
    day_of_year = np.asarray(timestamps.day_of_year, dtype=float)
    is_weekend = np.asarray(timestamps.day_of_week >= 5, dtype=float)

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
