"""Shared pytest fixtures and Home Assistant SQLite test database builders."""

from __future__ import annotations

import math
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)


FIXTURES_DIR = Path(__file__).parent / "fixtures"
SAMPLE_CSV_PATH = FIXTURES_DIR / "sample_household.csv"


def build_ha_sqlite_db(
    db_path: Path,
    *,
    hours: int = 168,
    short_gap_start_hour: int = 26,
    short_gap_hours: int = 2,
    long_gap_start_hour: int = 72,
    long_gap_hours: int = 6,
) -> Path:
    """Create a realistic Home Assistant recorder SQLite DB with DST and sensor gaps.

    Starts at 2026-03-06T00:00:00Z so 7 days (168h) crosses the 2026-03-08 US DST
    spring-forward boundary cleanly in UTC.
    """
    start = datetime(2026, 3, 6, 0, 0, 0, tzinfo=timezone.utc)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE states_meta (
                metadata_id INTEGER PRIMARY KEY AUTOINCREMENT,
                entity_id TEXT UNIQUE NOT NULL
            );
            CREATE TABLE states (
                state_id INTEGER PRIMARY KEY AUTOINCREMENT,
                metadata_id INTEGER NOT NULL,
                state TEXT NOT NULL,
                last_updated_ts REAL NOT NULL,
                last_changed_ts REAL NOT NULL
            );
            """
        )
        conn.execute(
            "INSERT INTO states_meta (metadata_id, entity_id) VALUES (1, 'sensor.home_power')"
        )
        conn.execute(
            "INSERT INTO states_meta (metadata_id, entity_id) VALUES (2, 'sensor.solar_power')"
        )

        rows: list[tuple[int, str, float, float]] = []
        for idx in range(hours):
            ts = (start + timedelta(hours=idx)).timestamp()
            hour_of_day = idx % 24
            base_load = 1.2 + 0.9 * math.sin((hour_of_day - 6) * math.pi / 12.0) ** 2
            if 17 <= hour_of_day <= 21:
                base_load += 1.1

            if short_gap_start_hour <= idx < short_gap_start_hour + short_gap_hours:
                load_state = "unavailable"
            elif long_gap_start_hour <= idx < long_gap_start_hour + long_gap_hours:
                load_state = "unknown"
            else:
                load_state = f"{max(0.25, round(base_load, 3))}"

            rows.append((1, load_state, ts, ts))

            solar_kw = max(0.0, 4.2 * math.sin((hour_of_day - 6) * math.pi / 12.0)) if 6 <= hour_of_day <= 18 else 0.0
            rows.append((2, f"{round(solar_kw, 3)}", ts, ts))

        conn.executemany(
            "INSERT INTO states (metadata_id, state, last_updated_ts, last_changed_ts) VALUES (?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def make_synthetic_history_df(
    hours: int = 168,
    *,
    item_id: str = "home_load",
    start_utc: str = "2026-02-28T00:00:00",
) -> pd.DataFrame:
    """Build a tz-naive UTC household load DataFrame ready for Chronos-3."""
    timestamps = pd.date_range(start=start_utc, periods=hours, freq="1h")
    hours_arr = np.arange(hours, dtype=float)
    hour_of_day = hours_arr % 24.0
    load = (
        0.75
        + 0.65 * np.exp(-0.5 * ((hour_of_day - 8.0) / 2.0) ** 2)
        + 2.10 * np.exp(-0.5 * ((hour_of_day - 18.5) / 2.2) ** 2)
        + 0.08 * np.sin(2.0 * np.pi * hours_arr / 24.0)
    )
    return pd.DataFrame(
        {
            "item_id": item_id,
            "timestamp": timestamps,
            "target": np.round(load, 4),
        }
    )


def make_offline_weather_df(
    hours: int = 216,
    *,
    start_utc: str = "2026-02-28T00:00:00",
) -> pd.DataFrame:
    """Build deterministic offline weather covariates covering history + horizon."""
    timestamps = pd.date_range(start=start_utc, periods=hours, freq="1h")
    hours_arr = np.arange(hours, dtype=float)
    hour_of_day = hours_arr % 24.0
    temp_c = 14.0 + 6.0 * np.sin((hour_of_day - 9.0) * np.pi / 12.0)
    radiation = np.where(
        (hour_of_day >= 6.0) & (hour_of_day <= 18.0),
        700.0 * np.sin((hour_of_day - 6.0) * np.pi / 12.0),
        0.0,
    )
    cloud_cover = 25.0 + 15.0 * np.cos(2.0 * np.pi * hours_arr / 48.0)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "temperature_2m": np.round(temp_c, 2),
            "shortwave_radiation": np.round(np.maximum(0.0, radiation), 2),
            "cloud_cover": np.round(np.clip(cloud_cover, 0.0, 100.0), 1),
        }
    )


@pytest.fixture
def ha_sqlite_db(tmp_path: Path) -> Path:
    """Temporary SQLite Home Assistant recorder DB fixture."""
    return build_ha_sqlite_db(tmp_path / "home-assistant_v2.db")


@pytest.fixture
def sample_csv_path() -> Path:
    """Path to the bundled CSV household fixture."""
    return SAMPLE_CSV_PATH


@pytest.fixture
def synthetic_history_df() -> pd.DataFrame:
    """168-hour tz-naive UTC synthetic load history DataFrame."""
    return make_synthetic_history_df(hours=168)


@pytest.fixture
def offline_weather_df() -> pd.DataFrame:
    """216-hour deterministic offline weather covariate DataFrame."""
    return make_offline_weather_df(hours=216)
