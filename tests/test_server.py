"""FastAPI TestClient tests for ChronosCast endpoints and dashboard serving."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

import chronoscast.server as server_mod
from chronoscast.calibration import CalibrationStore
from chronoscast.config import Settings
from chronoscast.models import ForecastPoint, SeriesPoint, WeatherSummary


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
    assert health["version"] == "1.0.0"
    assert health["model_id"] == "amazon/chronos-3-tiny"
    assert health["device"] == "cpu"
    assert health["hardware_mode"] in {"cpu", "cuda"}
    assert health["timezone"] == "UTC"
    assert "ha_tariff_entity" in health
    assert health["port"] == 8790
    assert health["tariff_profile"] == "tou_peak_offpeak"
    assert "amazon/chronos-3-base" in health["available_models"]
    assert "amazon/chronos-3-tiny" in health["available_models"]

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
    assert cal_data["summary"] is not None
    assert cal_data["summary"]["skill_score"] > 0.0
    assert "runs" in cal_data
    assert len(cal_data["runs"]) >= 1
    assert all(
        r["mae"] is not None and r["rmse"] is not None and r["skill_score"] is not None
        for r in cal_data["runs"]
    )
    assert "hourly_profile" in cal_data
    assert len(cal_data["hourly_profile"]) == 24


def test_scenarios_crud_endpoints(test_client: TestClient) -> None:
    initial_resp = test_client.get("/api/scenarios")
    assert initial_resp.status_code == 200
    initial = initial_resp.json()
    assert len(initial) == 4

    create_resp = test_client.post(
        "/api/scenarios",
        json={
            "name": "Winter Heat Pump",
            "scenario_text": "Cold snap heat pump boost tomorrow morning",
            "category": "heating",
            "pinned": True,
        },
    )
    assert create_resp.status_code == 200
    created = create_resp.json()
    assert created["name"] == "Winter Heat Pump"
    assert created["pinned"] is True
    scenario_id = created["id"]

    after_create = test_client.get("/api/scenarios").json()
    assert len(after_create) == 5
    assert any(item["id"] == scenario_id for item in after_create)

    del_resp = test_client.delete(f"/api/scenarios/{scenario_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["status"] == "deleted"

    missing_resp = test_client.delete(f"/api/scenarios/{scenario_id}")
    assert missing_resp.status_code == 404


def test_settings_get_put_and_port_8787_rejection(
    test_client: TestClient, tmp_path: Path
) -> None:
    get_resp = test_client.get("/api/settings")
    assert get_resp.status_code == 200
    initial = get_resp.json()
    assert initial["port"] == 8790

    bad_resp = test_client.put("/api/settings", json={"port": 8787})
    assert bad_resp.status_code == 400
    assert "8787" in bad_resp.json()["detail"]

    put_resp = test_client.put(
        "/api/settings",
        json={
            "tariff_profile": "dynamic_spot",
            "pv_dampening": 0.75,
            "conformal_calibrate": True,
            "currency": "EUR",
        },
    )
    assert put_resp.status_code == 200
    updated = put_resp.json()
    assert updated["tariff_profile"] == "dynamic_spot"
    assert updated["pv_dampening"] == pytest.approx(0.75)
    assert updated["conformal_calibrate"] is True
    assert updated["currency"] == "EUR"
    assert (tmp_path / "settings.json").is_file()

    health_after = test_client.get("/api/health").json()
    assert health_after["tariff_profile"] == "dynamic_spot"


def test_upload_csv_and_tariff_enriched_forecast_and_export_csv(
    test_client: TestClient, sample_csv_path: Path
) -> None:
    csv_bytes = sample_csv_path.read_bytes()

    # JSON upload
    json_upload = test_client.post(
        "/api/upload-csv",
        json={"filename": "sample_household.csv", "content": csv_bytes.decode("utf-8")},
    )
    assert json_upload.status_code == 200
    up_meta = json_upload.json()
    assert up_meta["rows"] == 96
    assert up_meta["mean_kw"] > 0.0
    assert up_meta["peak_kw"] >= up_meta["mean_kw"]
    upload_id = up_meta["upload_id"]

    # Multipart upload
    mp_upload = test_client.post(
        "/api/upload-csv",
        files={"file": ("sample_household.csv", csv_bytes, "text/csv")},
        data={"step_minutes": "60"},
    )
    assert mp_upload.status_code == 200
    assert mp_upload.json()["rows"] == 96

    # Tariff-enriched forecast using uploaded CSV + dynamic_spot + pv_dampening + conformal
    fc_resp = test_client.post(
        "/api/forecast",
        json={
            "entity_id": "sensor.home_power",
            "pv_entity_id": "sensor.solar_power",
            "horizon_hours": 48,
            "step_minutes": 60,
            "scenario_text": "Hosting 6 guests tomorrow + EV charging overnight",
            "tariff_profile": "dynamic_spot",
            "tariff_per_kwh": 0.30,
            "export_tariff_per_kwh": 0.08,
            "standing_charge_per_day": 0.45,
            "pv_dampening": 0.65,
            "conformal_calibrate": True,
            "csv_upload_id": upload_id,
            "use_demo": True,
        },
    )
    assert fc_resp.status_code == 200
    fc = fc_resp.json()
    assert fc["pv_dampening"] == pytest.approx(0.65)
    assert isinstance(fc["conformal_applied"], bool)
    assert len(fc["statements"]) == 2
    assert fc["tariff"] is not None
    assert fc["tariff"]["profile"] == "dynamic_spot"
    assert fc["tariff"]["plunge_pricing"] is True
    assert len(fc["tariff"]["slots"]) == 48
    assert fc["tariff"]["next_cheap_window"] is not None
    assert len(fc["emhass_payload"]["load_cost_forecast"]) == 48
    assert len(fc["emhass_payload"]["prod_price_forecast"]) == 48
    assert len(fc["hafo_payload"]["attributes"]["p25"]) == 48
    assert len(fc["hafo_payload"]["attributes"]["p75"]) == 48
    assert "tariff_summary" in fc["hafo_payload"]["attributes"]
    for pt in fc["steered"]:
        assert 0.0 <= pt["p10"] <= pt["p25"] <= pt["p50"] <= pt["p75"] <= pt["p90"]

    # CSV export from ForecastResponse payload
    export_resp = test_client.post("/api/export/csv", json=fc)
    assert export_resp.status_code == 200
    assert "text/csv" in export_resp.headers["content-type"]
    lines = export_resp.text.strip().splitlines()
    assert lines[0] == (
        "timestamp,baseline_kw,p10_kw,p25_kw,p50_kw,p75_kw,p90_kw,pv_kw,net_grid_kw,import_rate,tier"
    )
    assert len(lines) == 49


def test_forecast_conformal_calibrate_applies_positive_margin(
    test_client: TestClient, tmp_path: Path
) -> None:
    store = CalibrationStore(tmp_path / "calibration.db")
    base_ts = datetime(2026, 3, 1, 0, 0, 0, tzinfo=timezone.utc)
    hist = [
        SeriesPoint(time=base_ts + timedelta(hours=i), value=1.0)
        for i in range(48)
    ]
    preds = [
        ForecastPoint(
            time=(base_ts + timedelta(hours=48 + i)).isoformat(),
            p10=0.9,
            p25=0.95,
            p50=1.0,
            p75=1.05,
            p90=1.1,
        )
        for i in range(4)
    ]
    actuals = [
        SeriesPoint(time=base_ts + timedelta(hours=48 + i), value=1.5)
        for i in range(4)
    ]
    run_id = store.record_run(
        entity_id="sensor.conformal_test",
        model_id="amazon/chronos-3-tiny",
        horizon_hours=4,
        forecast=preds,
        history=hist,
    )
    store.score_against_actuals(run_id, actuals=actuals)
    assert store.compute_conformal_margin("sensor.conformal_test") > 0.0

    uncal = test_client.post(
        "/api/forecast",
        json={
            "entity_id": "sensor.conformal_test",
            "pv_entity_id": None,
            "horizon_hours": 24,
            "step_minutes": 60,
            "conformal_calibrate": False,
            "use_demo": True,
        },
    ).json()
    cal = test_client.post(
        "/api/forecast",
        json={
            "entity_id": "sensor.conformal_test",
            "pv_entity_id": None,
            "horizon_hours": 24,
            "step_minutes": 60,
            "conformal_calibrate": True,
            "use_demo": True,
        },
    ).json()
    assert uncal["conformal_applied"] is False
    assert cal["conformal_applied"] is True
    assert any(c["p90"] > u["p90"] for c, u in zip(cal["steered"], uncal["steered"]))


def test_ha_snippet_and_connections_test_endpoints(
    test_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    snippet_resp = test_client.get(
        "/api/ha-snippet",
        params={
            "worker_url": "http://127.0.0.1:8790",
            "entity_id": "sensor.home_power",
            "emhass_url": "http://127.0.0.1:5000",
        },
    )
    assert snippet_resp.status_code == 200
    yaml_text = snippet_resp.json()["yaml"]
    assert "rest_command:" in yaml_text
    assert "http://127.0.0.1:8790/api/forecast" in yaml_text
    assert "http://127.0.0.1:5000/action/naive-mpc-optim" in yaml_text

    class _FakeResp:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def get(self, url: str, headers=None, params=None) -> _FakeResp:
            _ = (headers, params)
            if "11434" in url:
                raise httpx.ConnectError("Connection refused")
            return _FakeResp(200)

    monkeypatch.setattr(server_mod.httpx, "Client", _FakeClient)

    conn_resp = test_client.post(
        "/api/connections/test",
        json={
            "ha_url": "http://127.0.0.1:8123",
            "ha_token": "tok",
            "emhass_url": "",
            "ollama_url": "http://127.0.0.1:11434",
            "test_open_meteo": True,
        },
    )
    assert conn_resp.status_code == 200
    targets = {t["name"]: t for t in conn_resp.json()["targets"]}
    assert set(targets.keys()) == {"home_assistant", "emhass", "open_meteo", "ollama"}
    assert targets["home_assistant"]["ok"] is True
    assert targets["home_assistant"]["status"] == "connected"
    assert targets["emhass"]["ok"] is False
    assert targets["emhass"]["status"] == "not_configured"
    assert targets["open_meteo"]["ok"] is True
    assert targets["ollama"]["ok"] is False
    assert targets["ollama"]["status"] == "unreachable"


def test_timezone_settings_and_live_ha_tariff_sensor_fetch(
    test_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    put_resp = test_client.put(
        "/api/settings",
        json={
            "timezone": "Australia/Sydney",
            "ha_url": "http://127.0.0.1:8123",
            "ha_token": "secret-token",
            "ha_tariff_entity": "sensor.amber_general_price",
        },
    )
    assert put_resp.status_code == 200
    assert put_resp.json()["timezone"] == "Australia/Sydney"
    assert put_resp.json()["ha_tariff_entity"] == "sensor.amber_general_price"

    health = test_client.get("/api/health").json()
    assert health["timezone"] == "Australia/Sydney"
    assert health["ha_tariff_entity"] == "sensor.amber_general_price"

    # Mock HA Amber Electric tariff state endpoint
    class _HaTariffResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            base = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
            return {
                "entity_id": "sensor.amber_general_price",
                "state": "0.19",
                "attributes": {
                    "forecasts": [
                        {
                            "start_time": (base + timedelta(hours=i)).isoformat(),
                            "end_time": (base + timedelta(hours=i + 1)).isoformat(),
                            "per_kwh": round(0.11 + (i % 4) * 0.05, 4),
                        }
                        for i in range(48)
                    ]
                },
            }

    class _FakeHaClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

        def __enter__(self) -> "_FakeHaClient":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def get(self, url: str, headers=None, params=None) -> _HaTariffResp:
            _ = (headers, params)
            if "/api/history/period/" in url:
                raise httpx.ConnectError("No live history server in test")
            assert url.endswith("/api/states/sensor.amber_general_price")
            return _HaTariffResp()

    monkeypatch.setattr(server_mod.httpx, "Client", _FakeHaClient)

    fc_resp = test_client.post(
        "/api/forecast",
        json={
            "entity_id": "sensor.home_power",
            "pv_entity_id": None,
            "horizon_hours": 24,
            "step_minutes": 60,
            "timezone": "Australia/Sydney",
            "use_demo": True,
        },
    )
    assert fc_resp.status_code == 200
    fc = fc_resp.json()
    assert fc["tariff"]["timezone"] == "Australia/Sydney"
    assert fc["tariff"]["source"] == "ha_sensor:sensor.amber_general_price"
    assert len(fc["tariff"]["slots"]) == 24
    assert {s["import_rate"] for s in fc["tariff"]["slots"]} <= {0.11, 0.16, 0.21, 0.26}


def test_calibration_score_endpoint_demo_and_ha_sqlite(
    test_client: TestClient, ha_sqlite_db: Path, tmp_path: Path
) -> None:
    # 1. Demo mode (no HA URL/token/DB configured) returns guidance with scored_count=0
    demo_score = test_client.post("/api/calibration/score")
    assert demo_score.status_code == 200
    demo_body = demo_score.json()
    assert demo_body["scored_count"] == 0
    assert "Configure Home Assistant" in demo_body["detail"]

    # 2. Configure ha_db_path pointing to ha_sqlite_db (2026-03-06..2026-03-13) and record an elapsed run
    put_resp = test_client.put(
        "/api/settings",
        json={"ha_db_path": str(ha_sqlite_db)},
    )
    assert put_resp.status_code == 200

    store = CalibrationStore(tmp_path / "calibration.db")
    elapsed_start = datetime(2026, 3, 7, 0, 0, 0, tzinfo=timezone.utc)
    elapsed_fc = [
        ForecastPoint(
            time=(elapsed_start + timedelta(hours=i)).isoformat(),
            p10=1.0,
            p25=1.1,
            p50=1.25,
            p75=1.4,
            p90=1.6,
        )
        for i in range(6)
    ]
    store.record_run(
        entity_id="sensor.home_power",
        model_id="amazon/chronos-3-tiny",
        horizon_hours=6,
        forecast=elapsed_fc,
        history=[
            SeriesPoint(time=elapsed_start - timedelta(hours=24 - i), value=1.2)
            for i in range(24)
        ],
    )

    live_score = test_client.post("/api/calibration/score")
    assert live_score.status_code == 200
    body = live_score.json()
    assert body["scored_count"] == 1
    assert body["pending_count"] == 0
    assert body["summary"] is not None
    assert body["summary"]["mae"] >= 0.0


def test_cpu_docker_packaging_files() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    dockerfile = (repo_root / "Dockerfile.cpu").read_text(encoding="utf-8")
    compose = (repo_root / "docker-compose.cpu.yml").read_text(encoding="utf-8")

    assert "https://download.pytorch.org/whl/cpu" in dockerfile
    assert "CHRONOSCAST_DEVICE=cpu" in dockerfile
    assert "amazon/chronos-3-tiny" in dockerfile
    assert "EXPOSE 8790" in dockerfile
    assert "--port" in dockerfile and "8790" in dockerfile

    assert "Dockerfile.cpu" in compose
    assert "8790:8790" in compose
    assert "./data:/app/data" in compose
    assert "nvidia" not in compose.lower()
    assert "gpus" not in compose.lower()


def test_external_solcast_pv_passthrough_and_upload_data_quality(
    test_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Messy CSV upload returns DataQualityReport and forecast preserves it
    start = datetime(2026, 3, 1, 0, 0, 0, tzinfo=timezone.utc)
    lines = ["timestamp,value"]
    for h in range(48):
        ts = (start + timedelta(hours=h)).isoformat()
        if h == 10:
            lines.append(f"{ts},unavailable")
        elif h == 20:
            lines.append(f"{ts},99999")
        else:
            lines.append(f"{ts},{1200 + (h % 6) * 200}")
    up_resp = test_client.post(
        "/api/upload-csv",
        json={"filename": "messy_watts.csv", "content": "\n".join(lines)},
    )
    assert up_resp.status_code == 200
    up_data = up_resp.json()
    dq = up_data["data_quality"]
    assert dq["unit_converted"] == "W -> kW"
    assert dq["unavailable_dropped"] == 1
    assert dq["outliers_clamped"] >= 1
    assert dq["gaps_filled"] >= 1
    upload_id = up_data["upload_id"]

    # 2. Configure external Solcast PV forecast entity and mock HA REST
    test_client.put(
        "/api/settings",
        json={
            "ha_url": "http://127.0.0.1:8123",
            "ha_token": "tok",
            "ha_pv_forecast_entity": "sensor.solcast_pv_forecast_forecast_today",
        },
    )

    class _SolcastResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            base = start + timedelta(hours=48)
            return {
                "entity_id": "sensor.solcast_pv_forecast_forecast_today",
                "state": "4.2",
                "attributes": {
                    "detailedForecast": [
                        {
                            "period_start": (base + timedelta(hours=i)).isoformat(),
                            "pv_estimate": 4.2 if 2 <= (i % 24) <= 6 else 0.3,
                            "pv_estimate10": 3.5 if 2 <= (i % 24) <= 6 else 0.1,
                            "pv_estimate90": 4.9 if 2 <= (i % 24) <= 6 else 0.5,
                        }
                        for i in range(24)
                    ]
                },
            }

    class _FakeSolcastClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

        def __enter__(self) -> "_FakeSolcastClient":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def get(self, url: str, headers=None, params=None) -> _SolcastResp:
            _ = (headers, params)
            if "/api/history/period/" in url:
                raise httpx.ConnectError("No live history")
            assert url.endswith("/api/states/sensor.solcast_pv_forecast_forecast_today")
            return _SolcastResp()

    monkeypatch.setattr(server_mod.httpx, "Client", _FakeSolcastClient)

    fc_resp = test_client.post(
        "/api/forecast",
        json={
            "entity_id": "sensor.home_power",
            "pv_entity_id": "sensor.solar_power",
            "horizon_hours": 24,
            "step_minutes": 60,
            "csv_upload_id": upload_id,
            "use_demo": True,
        },
    )
    assert fc_resp.status_code == 200
    fc = fc_resp.json()
    assert fc["pv_source"] == "ha_sensor:sensor.solcast_pv_forecast_forecast_today"
    assert fc["data_quality"] is not None
    assert fc["data_quality"]["unit_converted"] == "W -> kW"
    assert fc["pv_forecast"][3]["p50"] == pytest.approx(4.2)
    assert fc["tariff"]["solar_surplus_window"] is not None
    assert fc["tariff"]["solar_surplus_window"]["avg_surplus_kw"] > 0.1


def test_real_chronos3_tiny_backtest_endpoint(test_client: TestClient) -> None:
    resp = test_client.post(
        "/api/calibration/backtest",
        json={
            "entity_id": "sensor.home_power",
            "model_id": "amazon/chronos-3-tiny",
            "windows": 2,
            "horizon_hours": 24,
            "step_minutes": 60,
            "use_demo": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["runs_scored"] == 2
    assert data["model_id"] == "amazon/chronos-3-tiny"
    assert data["summary"] is not None
    assert data["summary"]["mae"] >= 0.0
    assert any(r["model_id"] == "amazon/chronos-3-tiny" for r in data["runs"])


def test_haos_ingress_relative_assets_and_addon_yaml(test_client: TestClient) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    index_html = (repo_root / "src" / "chronoscast" / "static" / "index.html").read_text(encoding="utf-8")
    app_js = (repo_root / "src" / "chronoscast" / "static" / "app.js").read_text(encoding="utf-8")

    assert 'href="/styles.css"' not in index_html
    assert 'src="/app.js"' not in index_html
    assert 'href="styles.css"' in index_html
    assert 'src="app.js"' in index_html
    assert 'fetch("/api/' not in app_js
    assert 'fetchJson("/api/' not in app_js
    assert "apiUrl(" in app_js

    ingress_prefix = "/api/hassio_ingress/demo-token-123"
    health = test_client.get(
        f"{ingress_prefix}/api/health",
        headers={"X-Ingress-Path": ingress_prefix},
    )
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    root_html = test_client.get(
        f"{ingress_prefix}/",
        headers={"X-Ingress-Path": ingress_prefix},
    )
    assert root_html.status_code == 200
    assert "ChronosCast" in root_html.text

    repo_yaml = yaml.safe_load((repo_root / "repository.yaml").read_text(encoding="utf-8"))
    addon_cfg = yaml.safe_load((repo_root / "chronoscast_addon" / "config.yaml").read_text(encoding="utf-8"))
    assert repo_yaml["name"] == "ChronosCast"
    assert addon_cfg["slug"] == "chronoscast"
    assert addon_cfg["ingress"] is True
    assert addon_cfg["ingress_port"] == 8790
    assert addon_cfg["homeassistant_api"] is True
    assert {"amd64", "aarch64"} <= set(addon_cfg["arch"])
