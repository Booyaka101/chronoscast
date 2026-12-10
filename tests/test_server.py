"""FastAPI TestClient tests for ChronosCast endpoints and dashboard serving."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import chronoscast.server as server_mod
from chronoscast.config import Settings
from chronoscast.models import WeatherSummary


@pytest.fixture
def test_client(
    monkeypatch: pytest.MonkeyPatch,
    offline_weather_df: pd.DataFrame,
    tmp_path: Path,
) -> TestClient:
    """Create a TestClient configured for CPU chronos-3-tiny and offline weather."""

    def fake_fetch_weather(
        lat: float,
        lon: float,
        past_days: int = 14,
        forecast_days: int = 7,
        step_minutes: int = 60,
        cache_dir: Path | None = None,
        start_utc=None,
    ) -> tuple[pd.DataFrame, WeatherSummary]:
        _ = (lat, lon, past_days, forecast_days, step_minutes, cache_dir, start_utc)
        return offline_weather_df.copy(), WeatherSummary(
            source="offline-fixture",
            points=len(offline_weather_df),
            cached=True,
        )

    monkeypatch.setattr(server_mod, "fetch_weather_covariates", fake_fetch_weather)
    settings = Settings(
        model_id="amazon/chronos-3-tiny",
        device="cpu",
        data_dir=tmp_path,
        port=8790,
    )
    app = server_mod.create_app(settings=settings)
    return TestClient(app)


def test_health_and_dashboard_html(test_client: TestClient) -> None:
    health_resp = test_client.get("/api/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["model_id"] == "amazon/chronos-3-tiny"
    assert health["device"] == "cpu"
    assert health["port"] == 8790

    html_resp = test_client.get("/")
    assert html_resp.status_code == 200
    assert "text/html" in html_resp.headers["content-type"]
    assert "ChronosCast" in html_resp.text
    assert "Open-Meteo.com (CC BY 4.0)" in html_resp.text


def test_demo_endpoint_returns_48h_forecast_and_payloads(test_client: TestClient) -> None:
    resp = test_client.get("/api/demo")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_id"] == "amazon/chronos-3-tiny"
    assert data["device"] == "cpu"
    assert len(data["baseline"]) == 48
    assert len(data["steered"]) == 48
    assert len(data["pv_forecast"]) == 48
    assert data["weather"]["attribution"] == "Weather data by Open-Meteo.com (CC BY 4.0)"
    assert data["hafo_payload"]["entity_id"] == "sensor.chronoscast_home_power_forecast"
    assert data["emhass_payload"]["prediction_horizon"] == 48


def test_forecast_baseline_and_steered_and_calibration(test_client: TestClient) -> None:
    base_resp = test_client.post(
        "/api/forecast",
        json={
            "entity_id": "sensor.home_power",
            "pv_entity_id": "sensor.solar_power",
            "horizon_hours": 48,
            "step_minutes": 60,
            "scenario_text": "",
            "use_demo": True,
        },
    )
    assert base_resp.status_code == 200
    base_data = base_resp.json()
    assert base_data["statements"] == []
    assert len(base_data["baseline"]) == 48
    assert len(base_data["steered"]) == 48

    steer_resp = test_client.post(
        "/api/forecast",
        json={
            "entity_id": "sensor.home_power",
            "pv_entity_id": "sensor.solar_power",
            "horizon_hours": 48,
            "step_minutes": 60,
            "scenario_text": "Hosting 6 guests for 48 hours",
            "use_demo": True,
        },
    )
    assert steer_resp.status_code == 200
    steer_data = steer_resp.json()
    assert len(steer_data["statements"]) >= 1
    base_p50 = [pt["p50"] for pt in steer_data["baseline"]]
    steer_p50 = [pt["p50"] for pt in steer_data["steered"]]
    assert any(abs(s - b) > 1e-4 for s, b in zip(steer_p50, base_p50))

    cal_resp = test_client.get("/api/calibration")
    assert cal_resp.status_code == 200
    cal_data = cal_resp.json()
    assert "runs" in cal_data
    assert len(cal_data["runs"]) >= 1
