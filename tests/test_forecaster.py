"""Smoke tests for ChronosForecaster with real amazon/chronos-3-tiny CPU inference."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch

from chronoscast.config import Settings
from chronoscast.forecaster import ChronosForecaster


def test_chronos3_tiny_cpu_48h_baseline_steered_and_pv(
    synthetic_history_df: pd.DataFrame,
    offline_weather_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    settings = Settings(
        model_id="amazon/chronos-3-tiny",
        device="cpu",
        data_dir=tmp_path,
    )
    forecaster = ChronosForecaster(settings=settings)
    hist = synthetic_history_df[["timestamp", "target"]].rename(
        columns={"target": "value"}
    )
    pv_hist = pd.DataFrame(
        {
            "timestamp": hist["timestamp"],
            "value": (offline_weather_df["shortwave_radiation"].iloc[: len(hist)].to_numpy() / 200.0),
        }
    )

    result = forecaster.forecast(
        history_df=hist,
        weather_df=offline_weather_df,
        prediction_length=48,
        step_minutes=60,
        scenario_text="Hosting 6 guests Sat-Sun",
        calendar_events=[],
        tariff_per_kwh=0.30,
        pv_history_df=pv_hist,
    )

    assert result["model_id"] == "amazon/chronos-3-tiny"
    assert result["device"] == "cpu"

    baseline = result["baseline"]
    steered = result["steered"]
    pv_forecast = result["pv_forecast"]
    statements = result["statements"]
    aggregates = result["aggregates"]

    assert len(baseline) == 48
    assert len(steered) == 48
    assert len(pv_forecast) == 48
    assert len(statements) >= 1
    assert [a.horizon_hours for a in aggregates] == [24, 48, 168, 672]

    for pt in (*baseline, *steered, *pv_forecast):
        assert pt.time.endswith("+00:00")
        assert pt.p10 >= 0.0
        assert pt.p50 >= pt.p10
        assert pt.p90 >= pt.p50

    steered_deltas = [abs(s.p50 - b.p50) for s, b in zip(steered, baseline)]
    assert max(steered_deltas) > 1e-4

    # Verify steered mean exceeds baseline mean for positive guest load shift
    base_mean = sum(b.p50 for b in baseline) / len(baseline)
    steered_mean = sum(s.p50 for s in steered) / len(steered)
    assert steered_mean > base_mean


def test_cuda_oom_falls_back_to_cpu_tiny(
    monkeypatch: pytest.MonkeyPatch,
    synthetic_history_df: pd.DataFrame,
    offline_weather_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    settings = Settings(
        model_id="amazon/chronos-3-base",
        device="cuda",
        data_dir=tmp_path,
    )
    forecaster = ChronosForecaster(settings=settings)
    original_load = forecaster._load_pipeline
    attempts: list[tuple[str, str]] = []

    def fake_load(model_id: str, device: str):
        attempts.append((model_id, device))
        if device.startswith("cuda"):
            raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM")
        return original_load(model_id, device)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(forecaster, "_load_pipeline", fake_load)

    hist = synthetic_history_df[["timestamp", "target"]].rename(
        columns={"target": "value"}
    )
    result = forecaster.forecast(
        history_df=hist,
        weather_df=offline_weather_df,
        prediction_length=24,
        step_minutes=60,
        scenario_text="",
    )

    assert ("amazon/chronos-3-base", "cuda") in attempts
    assert ("amazon/chronos-3-tiny", "cpu") in attempts
    assert result["model_id"] == "amazon/chronos-3-tiny"
    assert result["device"] == "cpu"
    assert len(result["baseline"]) == 24
