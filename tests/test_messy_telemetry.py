"""Tests for messy Home Assistant meter hygiene, counter resets, W->kW, spikes, DST, and Chronos-3 inference."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chronoscast.config import Settings
from chronoscast.forecaster import ChronosForecaster
from chronoscast.ingest_ha import parse_uploaded_csv_bytes_with_report, sanitize_meter_series


def test_cumulative_kwh_counter_with_reset_to_zero() -> None:
    start = datetime(2026, 3, 1, 0, 0, 0, tzinfo=timezone.utc)
    # 12h cumulative kWh counter increasing by 1.5 kWh/h, resetting to 0.0 at hour 6
    readings = [10.0, 11.5, 13.0, 14.5, 16.0, 17.5, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    raw = pd.DataFrame(
        {
            "timestamp": [(start + timedelta(hours=i)).isoformat() for i in range(len(readings))],
            "value": readings,
        }
    )

    cleaned, report = sanitize_meter_series(raw, step_minutes=60, unit_mode="auto")
    assert report.counter_resets_handled == 1
    assert report.unit_converted == "kWh -> kW"
    assert report.rows_out == 12
    assert cleaned["timestamp"].dt.tz is None
    assert not cleaned["value"].isna().any()
    assert cleaned.loc[1, "value"] == pytest.approx(1.5)
    assert cleaned.loc[6, "value"] == pytest.approx(0.0)
    assert cleaned.loc[7, "value"] == pytest.approx(2.0)


def test_watt_auto_conversion_spike_clamping_unavailable_and_outage() -> None:
    # 48h series in Watts (median ~1500 W -> W -> kW), with unavailable floods, 99999 W spike, and 12h outage
    start = datetime(2026, 3, 6, 0, 0, 0, tzinfo=timezone.utc)
    rows: list[tuple[str, str]] = []
    for h in range(48):
        ts = (start + timedelta(hours=h)).isoformat()
        if 10 <= h < 22:
            # 12-hour outage gap (missing rows + unavailable flood)
            if h % 2 == 0:
                rows.append((ts, "unavailable"))
            continue
        if h == 30:
            rows.append((ts, "99999"))
        elif h == 35:
            rows.append((ts, "unknown"))
        else:
            watts = 1200.0 + 600.0 * np.sin(h * np.pi / 12.0)
            rows.append((ts, f"{watts:.1f}"))

    raw = pd.DataFrame(rows, columns=["timestamp", "value"])
    cleaned, report = sanitize_meter_series(raw, step_minutes=60, max_gap_hours=2.0, max_kw_clamp=50.0)

    assert report.unit_converted == "W -> kW"
    assert report.unavailable_dropped >= 7
    assert report.outliers_clamped >= 1
    assert report.gaps_filled >= 12
    assert report.rows_out == 48
    assert cleaned["timestamp"].dt.tz is None
    assert cleaned["timestamp"].is_monotonic_increasing
    assert not cleaned["value"].isna().any()
    assert (cleaned["value"] >= 0.0).all()
    assert (cleaned["value"] <= 50.0).all()
    # Spike at hour 30 was clamped well below 99.999 kW
    assert float(cleaned.loc[30, "value"]) < 20.0


def test_messy_dst_csv_upload_and_chronos3_tiny_inference(
    offline_weather_df: pd.DataFrame, tmp_path: Path
) -> None:
    # Crosses 2026-03-08 US DST spring-forward in America/New_York with Watts, spikes, and unavailable rows
    local_idx = pd.date_range("2026-03-06 00:00", periods=72, freq="1h", tz="America/New_York")
    csv_lines = ["entity_id,state,last_changed"]
    for idx, ts in enumerate(local_idx):
        if idx in (12, 13, 40):
            state_str = "unavailable"
        elif idx == 25:
            state_str = "99999"
        else:
            state_str = f"{round(1100.0 + 400.0 * np.sin(idx * np.pi / 12.0), 1)}"
        csv_lines.append(f"sensor.home_power,{state_str},{ts.isoformat()}")

    cleaned_df, report = parse_uploaded_csv_bytes_with_report(
        "\n".join(csv_lines).encode("utf-8"), step_minutes=60
    )
    assert report.unit_converted == "W -> kW"
    assert report.unavailable_dropped == 3
    assert report.outliers_clamped >= 1
    assert cleaned_df["timestamp"].dt.tz is None
    assert cleaned_df["timestamp"].diff().dropna().eq(pd.Timedelta(hours=1)).all()
    assert (cleaned_df["value"] <= 50.0).all()

    settings = Settings(model_id="amazon/chronos-3-tiny", device="cpu", data_dir=tmp_path)
    forecaster = ChronosForecaster(settings=settings)
    result = forecaster.forecast(
        history_df=cleaned_df,
        weather_df=offline_weather_df,
        prediction_length=24,
        step_minutes=60,
        scenario_text="",
    )
    baseline = result["baseline"]
    assert len(baseline) == 24
    for pt in baseline:
        assert pt.p25 is not None and pt.p75 is not None
        assert 0.0 <= pt.p10 <= pt.p25 <= pt.p50 <= pt.p75 <= pt.p90
