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
        assert pt.p25 is not None
        assert pt.p75 is not None
        assert 0.0 <= pt.p10 <= pt.p25 <= pt.p50 <= pt.p75 <= pt.p90

    assert result["vram_mb"] is None
    assert result["pv_dampening"] == pytest.approx(1.0)
    assert result["conformal_applied"] is False

    steered_deltas = [abs(s.p50 - b.p50) for s, b in zip(steered, baseline)]
    assert max(steered_deltas) > 1e-4

    # Verify steered mean exceeds baseline mean for positive guest load shift
    base_mean = sum(b.p50 for b in baseline) / len(baseline)
    steered_mean = sum(s.p50 for s in steered) / len(steered)
    assert steered_mean > base_mean

    # Verify pv_dampening and conformal_margin behavior
    modified = forecaster.forecast(
        history_df=hist,
        weather_df=offline_weather_df,
        prediction_length=48,
        step_minutes=60,
        scenario_text="Hosting 6 guests Sat-Sun",
        calendar_events=[],
        tariff_per_kwh=0.30,
        pv_history_df=pv_hist,
        pv_dampening=0.5,
        conformal_margin=0.4,
    )
    assert modified["pv_dampening"] == pytest.approx(0.5)
    assert modified["conformal_applied"] is True
    for orig_pv, damp_pv in zip(pv_forecast, modified["pv_forecast"]):
        assert damp_pv.p25 is not None and damp_pv.p75 is not None
        assert 0.0 <= damp_pv.p10 <= damp_pv.p25 <= damp_pv.p50 <= damp_pv.p75 <= damp_pv.p90
        assert damp_pv.p50 == pytest.approx(round(orig_pv.p50 * 0.5, 4), abs=1e-3)

    for orig_pt, conf_pt in zip(steered, modified["steered"]):
        assert conf_pt.p25 is not None and conf_pt.p75 is not None
        assert 0.0 <= conf_pt.p10 <= conf_pt.p25 <= conf_pt.p50 <= conf_pt.p75 <= conf_pt.p90
        assert conf_pt.p10 == pytest.approx(max(0.0, orig_pt.p10 - 0.4), abs=1e-4)
        assert conf_pt.p90 == pytest.approx(orig_pt.p90 + 0.4, abs=1e-4)


def test_forecaster_reports_vram_mb_on_cuda(
    monkeypatch: pytest.MonkeyPatch,
    synthetic_history_df: pd.DataFrame,
    offline_weather_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    settings = Settings(
        model_id="amazon/chronos-3-tiny",
        device="cuda",
        data_dir=tmp_path,
    )
    forecaster = ChronosForecaster(settings=settings)
    original_load = forecaster._load_pipeline

    # Wrap CPU pipeline on simulated CUDA path so vram_mb telemetry branch is exercised deterministically
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: int(512.5 * 1024 * 1024))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: int(256.0 * 1024 * 1024))
    monkeypatch.setattr(
        forecaster,
        "_load_pipeline",
        lambda _model_id, _device: original_load("amazon/chronos-3-tiny", "cpu"),
    )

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
    assert result["device"] == "cuda"
    assert result["vram_mb"] == pytest.approx(512.5)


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
