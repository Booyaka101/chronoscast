"""Regression and E2E tests for v1.2.0 publish parity, sub-hourly scoring, MPC UI, CLI, HACS, and add-on."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sqlite3
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

import chronoscast.cli as cli_mod
import chronoscast.optimizer as opt_mod
import chronoscast.server as server_mod
from chronoscast.calibration import CalibrationStore, normalize_step_minutes
from chronoscast.config import Settings
from chronoscast.models import (
    ChargeWindow,
    ForecastPoint,
    MpcConfig,
    SeriesPoint,
    TariffSlot,
    TariffSummary,
    WeatherSummary,
)
from chronoscast.optimizer import optimize_mpc_schedule

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
from test_publishers import _RecordingServer  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def _build_points_and_slots(count: int = 4, step_minutes: int = 60) -> tuple[list[ForecastPoint], list[ForecastPoint], list[TariffSlot]]:
    base = datetime(2026, 6, 15, 0, 0, 0, tzinfo=timezone.utc)
    load_pts: list[ForecastPoint] = []
    pv_pts: list[ForecastPoint] = []
    slots: list[TariffSlot] = []
    for i in range(count):
        ts = (base + timedelta(minutes=i * step_minutes)).isoformat()
        load_val = 1.4 + (0.9 if i % 6 in (4, 5) else 0.0)
        load_pts.append(
            ForecastPoint(
                time=ts,
                p10=round(load_val - 0.3, 4),
                p25=round(load_val - 0.15, 4),
                p50=round(load_val, 4),
                p75=round(load_val + 0.15, 4),
                p90=round(load_val + 0.4, 4),
            )
        )
        pv_val = 2.0 if 2 <= (i % 8) <= 5 else 0.0
        pv_pts.append(
            ForecastPoint(
                time=ts,
                p10=round(max(0.0, pv_val - 0.3), 4),
                p25=round(max(0.0, pv_val - 0.15), 4),
                p50=pv_val,
                p75=round(pv_val + 0.15, 4),
                p90=round(pv_val + 0.3, 4),
            )
        )
        rate = 0.12 if i % 2 == 0 else 0.45
        slots.append(
            TariffSlot(
                time=ts,
                import_rate=rate,
                export_rate=0.08,
                tier="cheap" if rate < 0.2 else "peak",
            )
        )
    return load_pts, pv_pts, slots


def _make_client(
    monkeypatch: pytest.MonkeyPatch,
    offline_weather_df: pd.DataFrame,
    tmp_path: Path,
    **settings_overrides: Any,
) -> TestClient:
    def fake_fetch_weather(*_args: Any, **_kwargs: Any) -> tuple[pd.DataFrame, WeatherSummary]:
        return offline_weather_df.copy(), WeatherSummary(
            source="offline-fixture",
            points=len(offline_weather_df),
            cached=True,
        )

    monkeypatch.setattr(server_mod, "fetch_weather_covariates", fake_fetch_weather)
    cfg = Settings(
        model_id="amazon/chronos-3-tiny",
        device="cpu",
        data_dir=tmp_path,
        port=8790,
        **settings_overrides,
    )
    return TestClient(server_mod.create_app(settings=cfg))


def test_publish_emhass_hafo_and_mpc_forward_full_payloads(
    monkeypatch: pytest.MonkeyPatch,
    offline_weather_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    load_pts, pv_pts, slots = _build_points_and_slots(count=4, step_minutes=60)
    schedule = optimize_mpc_schedule(
        load_pts,
        pv_pts,
        slots,
        config=MpcConfig(battery_capacity_kwh=13.5, uncertainty_mode="chance_constrained"),
    )
    tariff_summary = TariffSummary(
        profile="dynamic_spot",
        currency="USD",
        timezone="UTC",
        source="profile",
        standing_charge_per_day=0.45,
        current_rate=0.12,
        current_tier="cheap",
        plunge_pricing=False,
        next_cheap_window=ChargeWindow(
            start_time=load_pts[0].time,
            end_time=load_pts[1].time,
            duration_hours=2.0,
            avg_rate=0.12,
            estimated_cost=0.34,
            starts_in_minutes=0,
        ),
        next_peak_window=None,
        net_cost_p50=1.2,
        baseline_net_cost_p50=1.2,
        standing_charge_total=0.075,
        export_credit_p50=0.16,
        flat_comparison_cost=1.5,
        savings_vs_flat=0.3,
        slots=slots,
    )

    with _RecordingServer() as srv:
        client = _make_client(
            monkeypatch,
            offline_weather_df,
            tmp_path,
            ha_url=srv.base_url,
            ha_token="tok-123",
            emhass_url=srv.base_url,
        )

        # EMHASS full payload with load_cost_forecast and prod_price_forecast
        em_full = client.post(
            "/api/publish/emhass",
            json={
                "load_power_forecast": [1400.0, 1400.0],
                "pv_power_forecast": [0.0, 0.0],
                "prediction_horizon": 2,
                "soc_init": 0.4,
                "soc_final": 0.8,
                "load_cost_forecast": [0.12, 0.45],
                "prod_price_forecast": [0.08, 0.08],
            },
        )
        assert em_full.status_code == 200
        assert em_full.json()["prediction_horizon"] == 2

        # EMHASS legacy request without tariff vectors stays backwards compatible
        em_legacy = client.post(
            "/api/publish/emhass",
            json={
                "load_power_forecast": [1200.0, 1300.0],
                "pv_power_forecast": [100.0, 200.0],
                "prediction_horizon": 2,
            },
        )
        assert em_legacy.status_code == 200

        # HAFO full payload with tariff_summary and mpc_schedule
        hafo_full = client.post(
            "/api/publish/hafo",
            json={
                "entity_id": "sensor.chronoscast_home_power_forecast",
                "source_entity": "sensor.home_power",
                "forecast": [p.model_dump() for p in load_pts],
                "tariff_summary": tariff_summary.model_dump(),
                "mpc_schedule": schedule.model_dump(),
            },
        )
        assert hafo_full.status_code == 200

        # HAFO legacy request without optional fields omits them
        hafo_legacy = client.post(
            "/api/publish/hafo",
            json={
                "entity_id": "sensor.chronoscast_home_power_forecast",
                "source_entity": "sensor.home_power",
                "forecast": [p.model_dump() for p in load_pts],
            },
        )
        assert hafo_legacy.status_code == 200

        # Dedicated MPC sensor publish
        mpc_pub = client.post(
            "/api/publish/mpc",
            json={
                "schedule": schedule.model_dump(),
                "entity_id": "sensor.chronoscast_mpc_schedule",
            },
        )
        assert mpc_pub.status_code == 200
        assert mpc_pub.json()["entity_id"] == "sensor.chronoscast_mpc_schedule"

    assert len(srv.requests) == 5
    em_full_body = srv.requests[0]["body"]
    assert em_full_body["load_cost_forecast"] == [0.12, 0.45]
    assert em_full_body["prod_price_forecast"] == [0.08, 0.08]
    assert em_full_body["soc_init"] == pytest.approx(0.4)

    em_legacy_body = srv.requests[1]["body"]
    assert "load_cost_forecast" not in em_legacy_body
    assert "prod_price_forecast" not in em_legacy_body

    hafo_full_attrs = srv.requests[2]["body"]["attributes"]
    assert hafo_full_attrs["tariff_summary"]["current_rate"] == pytest.approx(0.12)
    assert hafo_full_attrs["mpc_schedule"]["status"] == "optimal"
    assert len(hafo_full_attrs["mpc_schedule"]["steps"]) == 4

    hafo_legacy_attrs = srv.requests[3]["body"]["attributes"]
    assert "tariff_summary" not in hafo_legacy_attrs
    assert "mpc_schedule" not in hafo_legacy_attrs

    mpc_req = srv.requests[4]
    assert mpc_req["path"] == "/api/states/sensor.chronoscast_mpc_schedule"
    assert mpc_req["headers"].get("Authorization") == "Bearer tok-123"
    assert mpc_req["body"]["attributes"]["status"] == "optimal"
    assert len(mpc_req["body"]["attributes"]["battery_schedule"]) == 4
    assert len(mpc_req["body"]["attributes"]["soc_schedule"]) == 4

    # Missing HA credentials returns HTTP 400 on /api/publish/mpc
    no_ha_client = _make_client(monkeypatch, offline_weather_df, tmp_path / "noha")
    resp_400 = no_ha_client.post("/api/publish/mpc", json={"schedule": schedule.model_dump()})
    assert resp_400.status_code == 400


def test_subhourly_auto_scoring_and_ha_actuals_fetcher(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    base = datetime(2026, 3, 1, 0, 0, 0, tzinfo=timezone.utc)
    hist = [SeriesPoint(time=base + timedelta(minutes=15 * i), value=1.2) for i in range(96)]
    fc_15 = [
        ForecastPoint(
            time=(base + timedelta(hours=24, minutes=15 * i)).isoformat(),
            p10=1.0,
            p50=1.3,
            p90=1.6,
        )
        for i in range(8)
    ]
    fc_30 = [
        ForecastPoint(
            time=(base + timedelta(hours=24, minutes=30 * i)).isoformat(),
            p10=1.0,
            p50=1.4,
            p90=1.8,
        )
        for i in range(6)
    ]

    assert normalize_step_minutes(15, fc_15) == 15
    assert normalize_step_minutes(30, fc_30) == 30
    assert normalize_step_minutes(0, fc_15) == 15
    assert normalize_step_minutes(None, fc_30) == 30
    assert normalize_step_minutes(None, []) == 60

    store = CalibrationStore(tmp_path / "subhourly.db")
    run_15 = store.record_run(
        entity_id="sensor.home_power",
        model_id="amazon/chronos-3-tiny",
        horizon_hours=2,
        forecast=fc_15,
        history=hist,
        step_minutes=15,
    )
    run_30 = store.record_run(
        entity_id="sensor.home_power",
        model_id="amazon/chronos-3-tiny",
        horizon_hours=3,
        forecast=fc_30,
        history=hist,
        step_minutes=30,
    )
    # Invalid stored step_minutes falls back to timestamp diff (15m)
    run_fallback = store.record_run(
        entity_id="sensor.home_power",
        model_id="amazon/chronos-3-tiny",
        horizon_hours=2,
        forecast=fc_15,
        history=hist,
        step_minutes=0,
    )

    seen_steps: list[int] = []

    def kw_fetcher(
        entity_id: str,
        start_dt: datetime,
        end_dt: datetime,
        step_minutes: int = 60,
    ) -> list[SeriesPoint]:
        _ = (entity_id, start_dt, end_dt)
        seen_steps.append(step_minutes)
        src = fc_30 if step_minutes == 30 else fc_15
        return [SeriesPoint(time=datetime.fromisoformat(p.time), value=p.p50 + 0.1) for p in src]

    scored, remaining = store.auto_score_pending_runs(
        kw_fetcher,
        max_runs=10,
        now_utc=base + timedelta(hours=30),
    )
    assert scored == 3
    assert remaining == 0
    assert seen_steps == [15, 30, 15]

    # Legacy 3-arg fetcher remains supported
    store_legacy = CalibrationStore(tmp_path / "legacy.db")
    store_legacy.record_run(
        entity_id="sensor.home_power",
        model_id="amazon/chronos-3-tiny",
        horizon_hours=2,
        forecast=fc_15,
        history=hist,
        step_minutes=15,
    )

    def legacy_fetcher(entity_id: str, start_dt: datetime, end_dt: datetime) -> list[SeriesPoint]:
        _ = (entity_id, start_dt, end_dt)
        return [SeriesPoint(time=datetime.fromisoformat(p.time), value=p.p50) for p in fc_15]

    leg_scored, leg_rem = store_legacy.auto_score_pending_runs(
        legacy_fetcher,
        max_runs=10,
        now_utc=base + timedelta(hours=30),
    )
    assert leg_scored == 1
    assert leg_rem == 0

    # Positional 4-arg fetcher (non-kw name) also receives step_minutes
    store_pos = CalibrationStore(tmp_path / "pos.db")
    store_pos.record_run(
        entity_id="sensor.home_power",
        model_id="amazon/chronos-3-tiny",
        horizon_hours=3,
        forecast=fc_30,
        history=hist,
        step_minutes=30,
    )
    pos_steps: list[int] = []

    def pos_fetcher(entity_id: str, start_dt: datetime, end_dt: datetime, resolution: int) -> list[SeriesPoint]:
        _ = (entity_id, start_dt, end_dt)
        pos_steps.append(resolution)
        return [SeriesPoint(time=datetime.fromisoformat(p.time), value=p.p50) for p in fc_30]

    assert store_pos.auto_score_pending_runs(pos_fetcher, now_utc=base + timedelta(hours=30)) == (1, 0)
    assert pos_steps == [30]

    # _build_ha_actuals_fetcher passes true step_minutes to both load_ha_sqlite and load_ha_rest
    sqlite_calls: list[int] = []
    rest_calls: list[int] = []
    fake_db = tmp_path / "home-assistant_v2.db"
    fake_db.write_bytes(b"")

    def fake_sqlite(_path: Any, *, entity_id: str, days: int, step_minutes: int) -> pd.DataFrame:
        _ = (entity_id, days)
        sqlite_calls.append(step_minutes)
        return pd.DataFrame()

    def fake_rest(_url: str, _token: str, *, entity_id: str, days: int, step_minutes: int) -> pd.DataFrame:
        _ = (entity_id, days)
        rest_calls.append(step_minutes)
        return pd.DataFrame(
            {
                "timestamp": [pd.Timestamp(p.time).tz_convert("UTC").tz_localize(None) for p in fc_15],
                "value": [p.p50 + 0.05 for p in fc_15],
            }
        )

    monkeypatch.setattr(server_mod, "load_ha_sqlite", fake_sqlite)
    monkeypatch.setattr(server_mod, "load_ha_rest", fake_rest)
    cfg = Settings(
        ha_db_path=str(fake_db),
        ha_url="http://127.0.0.1:8123",
        ha_token="tok",
        data_dir=tmp_path,
    )
    fetcher = server_mod._build_ha_actuals_fetcher(cfg)
    pts = fetcher(
        "sensor.home_power",
        datetime.fromisoformat(fc_15[0].time),
        datetime.fromisoformat(fc_15[-1].time),
        step_minutes=15,
    )
    assert sqlite_calls == [15]
    assert rest_calls == [15]
    assert len(pts) == len(fc_15)

    # Confirm real sqlite 15-min end-to-end scoring without mocking load_ha_sqlite
    monkeypatch.undo()
    real_db = tmp_path / "real_ha_v2.db"
    now_anchor = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=4)
    start_15 = now_anchor - timedelta(hours=2)
    conn = sqlite3.connect(str(real_db))
    conn.execute("CREATE TABLE states_meta (metadata_id INTEGER PRIMARY KEY, entity_id TEXT)")
    conn.execute(
        "CREATE TABLE states (state_id INTEGER PRIMARY KEY, metadata_id INTEGER, state TEXT, last_updated_ts REAL)"
    )
    conn.execute("INSERT INTO states_meta (metadata_id, entity_id) VALUES (1, 'sensor.home_power')")
    for i in range(16):
        ts = (start_15 + timedelta(minutes=15 * i)).timestamp()
        conn.execute(
            "INSERT INTO states (metadata_id, state, last_updated_ts) VALUES (1, ?, ?)",
            (str(round(1.0 + 0.1 * (i % 4), 2)), ts),
        )
    conn.commit()
    conn.close()

    real_store = CalibrationStore(tmp_path / "real_cal.db")
    real_fc_15 = [
        ForecastPoint(
            time=(start_15 + timedelta(minutes=15 * i)).isoformat(),
            p10=0.8,
            p50=1.2,
            p90=1.6,
        )
        for i in range(8)
    ]
    real_store.record_run(
        entity_id="sensor.home_power",
        model_id="amazon/chronos-3-tiny",
        horizon_hours=2,
        forecast=real_fc_15,
        history=[],
        step_minutes=15,
    )
    real_fetcher = server_mod._build_ha_actuals_fetcher(Settings(ha_db_path=str(real_db), data_dir=tmp_path))
    assert real_store.auto_score_pending_runs(real_fetcher, now_utc=datetime.now(timezone.utc)) == (1, 0)
    assert run_15 < run_30 < run_fallback


def test_cli_mpc_config_output_mpc_inference_backend_and_publish(
    monkeypatch: pytest.MonkeyPatch,
    offline_weather_df: pd.DataFrame,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mpc_file = tmp_path / "battery.json"
    mpc_file.write_text(
        json.dumps({"battery_capacity_kwh": 13.5, "soc_init": 0.5, "uncertainty_mode": "chance_constrained"}),
        encoding="utf-8",
    )

    def fake_fetch_weather(*_args: Any, **_kwargs: Any) -> tuple[pd.DataFrame, WeatherSummary]:
        return offline_weather_df.copy(), WeatherSummary(
            source="offline-fixture", points=len(offline_weather_df), cached=True
        )

    monkeypatch.setattr(server_mod, "fetch_weather_covariates", fake_fetch_weather)
    monkeypatch.setenv("CHRONOSCAST_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CHRONOSCAST_DEVICE", "cpu")
    monkeypatch.setenv("CHRONOSCAST_MODEL_ID", "amazon/chronos-3-tiny")

    rc = cli_mod.main(
        ["forecast", "--horizon", "24", "--mpc-config", str(mpc_file), "--output", "mpc"]
    )
    assert rc == 0
    mpc_json = json.loads(capsys.readouterr().out)
    assert mpc_json["status"] == "optimal"
    assert "optimized_cost" in mpc_json
    assert "savings" in mpc_json
    assert len(mpc_json["steps"]) == 24

    # Publish with --mpc-config pushes hafo, mpc, and emhass (with tariff vectors)
    with _RecordingServer() as srv:
        rc_pub = cli_mod.main(
            [
                "publish",
                "--horizon",
                "24",
                "--mpc-config",
                str(mpc_file),
                "--ha-url",
                srv.base_url,
                "--ha-token",
                "cli-tok",
                "--emhass-url",
                srv.base_url,
            ]
        )
    assert rc_pub == 0
    pub_summary = json.loads(capsys.readouterr().out)
    assert {"hafo", "mpc", "emhass"} <= set(pub_summary["published"].keys())
    paths = [r["path"] for r in srv.requests]
    assert "/api/states/sensor.chronoscast_home_power_forecast" in paths
    assert "/api/states/sensor.chronoscast_mpc_schedule" in paths
    assert "/action/naive-mpc-optim" in paths
    em_req = next(r for r in srv.requests if r["path"] == "/action/naive-mpc-optim")
    assert len(em_req["body"]["load_cost_forecast"]) == 24
    assert len(em_req["body"]["prod_price_forecast"]) == 24

    # Missing SciPy returns exit code 2 cleanly on --output mpc
    real_import = importlib.import_module

    def missing_scipy(name: str, package: str | None = None) -> Any:
        if name.startswith("scipy"):
            raise ModuleNotFoundError("No module named 'scipy'")
        return real_import(name, package)

    monkeypatch.setattr(opt_mod.importlib, "import_module", missing_scipy)
    rc_unavail = cli_mod.main(
        ["forecast", "--horizon", "12", "--mpc-config", str(mpc_file), "--output", "mpc"]
    )
    assert rc_unavail == 2
    assert "chronoscast[mpc]" in capsys.readouterr().err

    # --inference-backend onnx_int8 passes through and exits 2 cleanly when unconfigured
    monkeypatch.setattr(opt_mod.importlib, "import_module", real_import)
    rc_onnx = cli_mod.main(
        ["forecast", "--horizon", "12", "--inference-backend", "onnx_int8"]
    )
    assert rc_onnx == 2
    assert "onnx" in capsys.readouterr().err.lower()


def _load_hacs_modules(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Any]:
    """Load custom_components/chronoscast with minimal Home Assistant/aiohttp stubs."""
    class _Base:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.args = args
            self.kwargs = kwargs

    ha_mod = types.ModuleType("homeassistant")
    cfg_mod = types.ModuleType("homeassistant.config_entries")
    cfg_mod.ConfigEntry = _Base
    cfg_mod.ConfigFlow = type("ConfigFlow", (), {"__init_subclass__": classmethod(lambda cls, **kw: None)})
    cfg_mod.ConfigFlowResult = dict
    cfg_mod.OptionsFlow = _Base

    const_mod = types.ModuleType("homeassistant.const")
    const_mod.Platform = types.SimpleNamespace(SENSOR="sensor")
    const_mod.UnitOfPower = types.SimpleNamespace(KILO_WATT="kW")

    core_mod = types.ModuleType("homeassistant.core")
    core_mod.HomeAssistant = object
    core_mod.callback = lambda fn: fn

    helpers_mod = types.ModuleType("homeassistant.helpers")
    aio_helper_mod = types.ModuleType("homeassistant.helpers.aiohttp_client")
    aio_helper_mod.async_get_clientsession = lambda hass: None
    ent_plat_mod = types.ModuleType("homeassistant.helpers.entity_platform")
    ent_plat_mod.AddEntitiesCallback = Any
    uc_mod = types.ModuleType("homeassistant.helpers.update_coordinator")

    class _DataUpdateCoordinator:
        def __class_getitem__(cls, _item: Any) -> type:
            return cls

        def __init__(self, hass: Any, _logger: Any, config_entry: Any = None, name: str = "", update_interval: Any = None) -> None:
            self.hass = hass
            self.config_entry = config_entry
            self.name = name
            self.update_interval = update_interval
            self.data: dict[str, Any] = {}

    class _CoordinatorEntity:
        def __class_getitem__(cls, _item: Any) -> type:
            return cls

        def __init__(self, coordinator: Any) -> None:
            self.coordinator = coordinator

    uc_mod.DataUpdateCoordinator = _DataUpdateCoordinator
    uc_mod.CoordinatorEntity = _CoordinatorEntity
    uc_mod.UpdateFailed = RuntimeError

    comp_mod = types.ModuleType("homeassistant.components")
    comp_sensor_mod = types.ModuleType("homeassistant.components.sensor")
    comp_sensor_mod.SensorDeviceClass = types.SimpleNamespace(POWER="power")
    comp_sensor_mod.SensorStateClass = types.SimpleNamespace(MEASUREMENT="measurement")
    comp_sensor_mod.SensorEntity = type("SensorEntity", (), {})

    aiohttp_mod = types.ModuleType("aiohttp")
    aiohttp_mod.ClientError = RuntimeError
    aiohttp_mod.ClientTimeout = lambda **kw: kw

    vol_mod = types.ModuleType("voluptuous")
    vol_mod.Schema = lambda mapping: mapping
    vol_mod.Required = lambda key, default=None: key
    vol_mod.Optional = lambda key, default=None: key
    vol_mod.Coerce = lambda t: t
    vol_mod.All = lambda *args: args
    vol_mod.Range = lambda **kw: kw
    vol_mod.In = lambda vals: vals

    stubs = {
        "homeassistant": ha_mod,
        "homeassistant.config_entries": cfg_mod,
        "homeassistant.const": const_mod,
        "homeassistant.core": core_mod,
        "homeassistant.helpers": helpers_mod,
        "homeassistant.helpers.aiohttp_client": aio_helper_mod,
        "homeassistant.helpers.entity_platform": ent_plat_mod,
        "homeassistant.helpers.update_coordinator": uc_mod,
        "homeassistant.components": comp_mod,
        "homeassistant.components.sensor": comp_sensor_mod,
        "aiohttp": aiohttp_mod,
        "voluptuous": vol_mod,
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    pkg_dir = REPO_ROOT / "custom_components" / "chronoscast"
    init_spec = importlib.util.spec_from_file_location(
        "cc_test_pkg", pkg_dir / "__init__.py", submodule_search_locations=[str(pkg_dir)]
    )
    assert init_spec and init_spec.loader
    init_mod = importlib.util.module_from_spec(init_spec)
    monkeypatch.setitem(sys.modules, "cc_test_pkg", init_mod)
    init_spec.loader.exec_module(init_mod)

    sensor_spec = importlib.util.spec_from_file_location("cc_test_pkg.sensor", pkg_dir / "sensor.py")
    assert sensor_spec and sensor_spec.loader
    sensor_mod = importlib.util.module_from_spec(sensor_spec)
    monkeypatch.setitem(sys.modules, "cc_test_pkg.sensor", sensor_mod)
    sensor_spec.loader.exec_module(sensor_mod)

    cf_spec = importlib.util.spec_from_file_location("cc_test_pkg.config_flow", pkg_dir / "config_flow.py")
    assert cf_spec and cf_spec.loader
    cf_mod = importlib.util.module_from_spec(cf_spec)
    monkeypatch.setitem(sys.modules, "cc_test_pkg.config_flow", cf_mod)
    cf_spec.loader.exec_module(cf_mod)

    return init_mod, sensor_mod, cf_mod


def test_hacs_options_mpc_sensor_and_translations(monkeypatch: pytest.MonkeyPatch) -> None:
    init_mod, sensor_mod, cf_mod = _load_hacs_modules(monkeypatch)

    # Legacy entry without new keys stays compatible
    legacy_entry = types.SimpleNamespace(
        entry_id="legacy-1",
        data={
            "worker_url": "http://127.0.0.1:8790",
            "entity_id": "sensor.home_power",
            "pv_entity_id": "sensor.solar_power",
            "tariff_per_kwh": 0.28,
            "scan_interval_minutes": 30,
        },
        options={},
    )
    legacy_coord = init_mod.ChronosCastCoordinator(object(), legacy_entry)
    assert legacy_coord.step_minutes == 60
    assert legacy_coord.tariff_profile == "tou_peak_offpeak"
    assert legacy_coord.timezone == "UTC"
    assert legacy_coord.enable_mpc is False
    assert legacy_coord.battery_capacity_kwh == pytest.approx(13.5)

    # New MPC-enabled entry with sub-hourly resolution & timezone
    mpc_entry = types.SimpleNamespace(
        entry_id="mpc-1",
        data=legacy_entry.data,
        options={
            "step_minutes": 15,
            "tariff_profile": "dynamic_spot",
            "timezone": "Australia/Sydney",
            "enable_mpc": True,
            "battery_capacity_kwh": 20.0,
        },
    )
    mpc_coord = init_mod.ChronosCastCoordinator(object(), mpc_entry)
    assert mpc_coord.step_minutes == 15
    assert mpc_coord.tariff_profile == "dynamic_spot"
    assert mpc_coord.timezone == "Australia/Sydney"
    assert mpc_coord.enable_mpc is True
    assert mpc_coord.battery_capacity_kwh == pytest.approx(20.0)

    load_pts, pv_pts, slots = _build_points_and_slots(count=4, step_minutes=15)
    schedule = optimize_mpc_schedule(load_pts, pv_pts, slots, step_minutes=15)
    mpc_coord.data = {
        "weather": {"attribution": "Weather data by Open-Meteo.com (CC BY 4.0)"},
        "mpc_schedule": schedule.model_dump(),
    }
    sensor = sensor_mod.ChronosCastMpcScheduleSensor(mpc_coord, mpc_entry)
    assert sensor.native_value == pytest.approx(round(schedule.steps[0].battery_net_kw, 4))
    attrs = sensor.extra_state_attributes
    assert attrs["status"] == "optimal"
    assert attrs["current_action"] in {"charge", "discharge", "idle"}
    assert len(attrs["battery_schedule"]) == 4
    assert len(attrs["soc_schedule"]) == 4
    assert attrs["savings"] == pytest.approx(schedule.savings)

    # Schema contains all 10 fields and matches strings.json + translations/en.json
    schema = cf_mod._build_schema()
    expected_keys = {
        "worker_url",
        "entity_id",
        "pv_entity_id",
        "tariff_per_kwh",
        "scan_interval_minutes",
        "step_minutes",
        "tariff_profile",
        "timezone",
        "enable_mpc",
        "battery_capacity_kwh",
    }
    assert set(schema.keys()) == expected_keys
    strings = json.loads((REPO_ROOT / "custom_components" / "chronoscast" / "strings.json").read_text(encoding="utf-8"))
    en = json.loads((REPO_ROOT / "custom_components" / "chronoscast" / "translations" / "en.json").read_text(encoding="utf-8"))
    assert strings == en
    assert set(strings["config"]["step"]["user"]["data"].keys()) == expected_keys
    assert set(strings["options"]["step"]["init"]["data"].keys()) == expected_keys


def test_addon_onnx_options_and_optimizer_tab_markup() -> None:
    addon_cfg = yaml.safe_load((REPO_ROOT / "chronoscast_addon" / "config.yaml").read_text(encoding="utf-8"))
    assert addon_cfg["options"]["inference_backend"] == "torch"
    assert addon_cfg["options"]["onnx_model_path"] == ""
    assert addon_cfg["options"]["onnx_quantization"] == "int8"
    assert "onnx_int8" in addon_cfg["schema"]["inference_backend"]
    assert "int8" in addon_cfg["schema"]["onnx_quantization"]
    assert "onnx_model_path" in addon_cfg["schema"]

    run_sh = (REPO_ROOT / "chronoscast_addon" / "run.sh").read_text(encoding="utf-8")
    for env_key in (
        "CHRONOSCAST_INFERENCE_BACKEND",
        "CHRONOSCAST_ONNX_MODEL_PATH",
        "CHRONOSCAST_ONNX_QUANTIZATION",
    ):
        assert env_key in run_sh

    index_html = (REPO_ROOT / "src" / "chronoscast" / "static" / "index.html").read_text(encoding="utf-8")
    app_js = (REPO_ROOT / "src" / "chronoscast" / "static" / "app.js").read_text(encoding="utf-8")
    for token in (
        'id="nav-tab-mpc"',
        'data-panel="view-mpc"',
        'id="view-mpc"',
        'id="mpc-unavailable-banner"',
        'id="run-mpc-btn"',
        'id="mpc-chart"',
        'id="publish-mpc-btn"',
        'id="tab-mpc-ha"',
        'id="tab-mpc-mqtt"',
        'id="tab-mpc-emhass"',
        'id="mpc-kpi-opt-cost"',
        'id="mpc-kpi-base-cost"',
        'id="mpc-kpi-savings"',
        'id="mpc-kpi-final-soc"',
        'id="mpc-kpi-max-reserve"',
        'id="mpc-ev-enabled"',
        'id="mpc-def-enabled"',
    ):
        assert token in index_html

    assert 'fetchJson("api/optimize/mpc"' in app_js
    assert 'fetchJson("api/publish/mpc"' in app_js
    assert "tariff_summary: state.forecast.tariff" in app_js
    assert "load_cost_forecast: em.load_cost_forecast" in app_js
    assert "prod_price_forecast: em.prod_price_forecast" in app_js
    assert "\u2014" not in index_html
    assert "\u2014" not in app_js
