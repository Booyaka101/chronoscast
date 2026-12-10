"""Tests for Home Assistant SQLite, CSV, DST normalization, and gap resampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chronoscast.config import Settings
from chronoscast.ingest_ha import (
    generate_demo_household_df,
    load_csv_or_parquet,
    load_ha_history,
    load_ha_sqlite,
    parse_uploaded_csv_bytes,
    resample_series_df,
)


def _assert_chronos_compatible_utc(df: pd.DataFrame) -> None:
    """Verify timestamps are tz-naive UTC and support Chronos int64 numpy view."""
    assert not df.empty
    assert df["timestamp"].dt.tz is None
    assert df["timestamp"].is_monotonic_increasing
    assert not df["value"].isna().any()
    viewed = df["timestamp"].to_numpy().view("int64")
    assert viewed.dtype == np.int64


def test_load_ha_sqlite_handles_gaps_and_dst(ha_sqlite_db: Path) -> None:
    load_df = load_ha_sqlite(ha_sqlite_db, entity_id="sensor.home_power", days=14, step_minutes=60)
    assert len(load_df) == 168
    _assert_chronos_compatible_utc(load_df)

    solar_df = load_ha_sqlite(ha_sqlite_db, entity_id="sensor.solar_power", days=14, step_minutes=60)
    assert len(solar_df) == 168
    _assert_chronos_compatible_utc(solar_df)
    assert (solar_df["value"] >= 0.0).all()


def test_load_csv_fixture_is_tz_naive_utc(sample_csv_path: Path) -> None:
    df = load_csv_or_parquet(sample_csv_path, step_minutes=60)
    assert len(df) == 96
    _assert_chronos_compatible_utc(df)
    assert df["timestamp"].iloc[0] == pd.Timestamp("2026-03-06 00:00:00")
    assert df["timestamp"].iloc[-1] == pd.Timestamp("2026-03-09 23:00:00")


def test_resample_2h_gap_ffill_and_large_gap_masking() -> None:
    timestamps = pd.date_range("2026-03-01T00:00:00Z", periods=24, freq="1h")
    values = [1.0 + 0.1 * i for i in range(24)]
    raw = pd.DataFrame({"timestamp": timestamps, "value": values})

    # Remove 2 hours (hours 4 and 5) -> should forward-fill from hour 3 (1.3)
    # Remove 6 hours (hours 12..17) -> should fill cleanly without NaNs or failure
    dropped_indices = {4, 5, 12, 13, 14, 15, 16, 17}
    gapped = raw.drop(index=list(dropped_indices)).reset_index(drop=True)

    resampled = resample_series_df(gapped, step_minutes=60, max_gap_hours=2.0)
    assert len(resampled) == 24
    _assert_chronos_compatible_utc(resampled)

    # 2h gap forward-fills from hour 3 value (1.3)
    assert resampled.loc[4, "value"] == pytest.approx(1.3)
    assert resampled.loc[5, "value"] == pytest.approx(1.3)

    # Larger 6h gap: first 2 steps forward-fill, remaining steps interpolate cleanly
    assert np.isfinite(resampled["value"]).all()
    assert resampled.loc[12, "value"] == pytest.approx(2.1)
    assert resampled.loc[17, "value"] > 2.1
    assert resampled.loc[17, "value"] < 2.8


def test_resample_dst_spring_forward_and_fall_back() -> None:
    # America/New_York spring forward on 2026-03-08 (2:00 AM skipped) and fall back on 2026-11-01
    spring_local = pd.date_range("2026-03-08 00:00", periods=6, freq="1h", tz="America/New_York")
    fall_local = pd.date_range("2026-11-01 00:00", periods=6, freq="1h", tz="America/New_York")

    for local_idx in (spring_local, fall_local):
        df = pd.DataFrame(
            {
                "timestamp": [ts.isoformat() for ts in local_idx],
                "value": [1.0 + 0.2 * i for i in range(len(local_idx))],
            }
        )
        out = resample_series_df(df, step_minutes=60)
        _assert_chronos_compatible_utc(out)
        diffs = out["timestamp"].diff().dropna()
        assert (diffs == pd.Timedelta(hours=1)).all()


def test_load_ha_history_sources_and_demo(ha_sqlite_db: Path, sample_csv_path: Path) -> None:
    cfg = Settings(ha_db_path=str(ha_sqlite_db))
    from_db = load_ha_history("sensor.home_power", cfg, days=7, step_minutes=60, use_demo=False)
    assert len(from_db) == 168
    _assert_chronos_compatible_utc(from_db)

    from_csv = load_ha_history(
        "sensor.home_power",
        Settings(),
        step_minutes=60,
        use_demo=False,
        csv_path=str(sample_csv_path),
    )
    assert len(from_csv) == 96

    demo = load_ha_history("sensor.home_power", Settings(), days=3, step_minutes=60, use_demo=True)
    assert len(demo) == 72
    _assert_chronos_compatible_utc(demo)

    demo_full = generate_demo_household_df(days=2, step_minutes=60, include_pv=True)
    assert {"timestamp", "load_kw", "pv_kw"} <= set(demo_full.columns)
    assert len(demo_full) == 48


def test_parse_uploaded_csv_bytes_standard_and_ha_export() -> None:
    std_csv = (
        "timestamp,value\n"
        "2026-03-10T00:00:00Z,1.2\n"
        "2026-03-10T01:00:00Z,1.5\n"
        "2026-03-10T02:00:00Z,1.8\n"
    ).encode("utf-8")
    std_df = parse_uploaded_csv_bytes(std_csv, step_minutes=60)
    assert len(std_df) == 3
    _assert_chronos_compatible_utc(std_df)
    assert std_df["value"].tolist() == pytest.approx([1.2, 1.5, 1.8])

    ha_csv = (
        "entity_id,state,last_changed\n"
        "sensor.home_power,1.1,2026-03-10T00:00:00Z\n"
        "sensor.home_power,unavailable,2026-03-10T01:00:00Z\n"
        "sensor.home_power,1.7,2026-03-10T02:00:00Z\n"
    ).encode("utf-8")
    ha_df = parse_uploaded_csv_bytes(ha_csv, step_minutes=60)
    assert len(ha_df) == 3
    _assert_chronos_compatible_utc(ha_df)
    assert ha_df.loc[0, "value"] == pytest.approx(1.1)
    assert ha_df.loc[2, "value"] == pytest.approx(1.7)
