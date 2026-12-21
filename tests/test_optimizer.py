"""Tests for HiGHS/SciPy chance-constrained MILP MPC optimizer, publishers, and API endpoints."""

from __future__ import annotations

import importlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import chronoscast.optimizer as opt_mod
import chronoscast.server as server_mod
from chronoscast.config import Settings
from chronoscast.models import (
    DeferrableLoadConfig,
    EvChargingConfig,
    ForecastPoint,
    MpcConfig,
    TariffSlot,
    WeatherSummary,
)
from chronoscast.optimizer import (
    OptimizerUnavailableError,
    is_mpc_available,
    optimize_mpc_schedule,
)
from chronoscast.publishers import (
    build_emhass_schedule_payload,
    build_ha_mpc_sensor_payload,
    build_hafo_payload,
    build_mqtt_mpc_payload,
)


def _build_synthetic_mpc_inputs(
    hours: int = 24,
    *,
    uncertainty_load_kw: float = 0.8,
    uncertainty_pv_kw: float = 0.6,
    include_plunge: bool = False,
) -> tuple[list[ForecastPoint], list[ForecastPoint], list[TariffSlot]]:
    base = datetime(2026, 6, 15, 0, 0, 0, tzinfo=timezone.utc)
    load_pts: list[ForecastPoint] = []
    pv_pts: list[ForecastPoint] = []
    slots: list[TariffSlot] = []

    for h in range(hours):
        ts = (base + timedelta(hours=h)).isoformat()
        hour = h % 24
        # Household load with evening peak
        load_p50 = 1.2 + (2.4 if 17 <= hour <= 20 else 0.4 if 7 <= hour <= 9 else 0.0)
        load_p10 = max(0.2, load_p50 - 0.5 * uncertainty_load_kw)
        load_p90 = load_p50 + uncertainty_load_kw
        load_pts.append(
            ForecastPoint(
                time=ts,
                p10=round(load_p10, 4),
                p25=round(0.5 * (load_p10 + load_p50), 4),
                p50=round(load_p50, 4),
                p75=round(0.5 * (load_p50 + load_p90), 4),
                p90=round(load_p90, 4),
            )
        )

        # Bell-shaped daytime solar
        if 7 <= hour <= 17:
            pv_p50 = max(0.0, 4.5 * (1.0 - abs(hour - 12.0) / 5.5))
        else:
            pv_p50 = 0.0
        pv_p10 = max(0.0, pv_p50 - uncertainty_pv_kw) if pv_p50 > 0.0 else 0.0
        pv_p90 = pv_p50 + (0.5 * uncertainty_pv_kw if pv_p50 > 0.0 else 0.0)
        pv_pts.append(
            ForecastPoint(
                time=ts,
                p10=round(pv_p10, 4),
                p25=round(0.5 * (pv_p10 + pv_p50), 4),
                p50=round(pv_p50, 4),
                p75=round(0.5 * (pv_p50 + pv_p90), 4),
                p90=round(pv_p90, 4),
            )
        )

        if include_plunge and 12 <= hour <= 13:
            imp_rate = -0.15
            tier = "plunge"
        elif 0 <= hour < 6:
            imp_rate = 0.10
            tier = "cheap"
        elif 17 <= hour <= 20:
            imp_rate = 0.55
            tier = "peak"
        else:
            imp_rate = 0.28
            tier = "standard"

        slots.append(
            TariffSlot(
                time=ts,
                import_rate=imp_rate,
                export_rate=0.08,
                tier=tier,  # type: ignore[arg-type]
            )
        )
    return load_pts, pv_pts, slots


def test_milp_battery_arbitrage_and_strict_binary_exclusivity() -> None:
    assert is_mpc_available() is True
    load_pts, pv_pts, slots = _build_synthetic_mpc_inputs(hours=24, include_plunge=True)
    cfg = MpcConfig(
        battery_capacity_kwh=13.5,
        soc_init=0.5,
        soc_min=0.1,
        soc_max=0.95,
        max_charge_kw=5.0,
        max_discharge_kw=5.0,
        charge_efficiency=0.95,
        discharge_efficiency=0.95,
        uncertainty_mode="expected",
    )

    res = optimize_mpc_schedule(load_pts, pv_pts, slots, step_minutes=60, config=cfg)

    assert res.status == "optimal"
    assert res.solver == "scipy-highs-milp"
    assert res.horizon_steps == 24
    assert res.savings > 0.5
    assert res.optimized_cost < res.baseline_cost

    # Verify strict no-simultaneous charge/discharge and import/export even under negative tariffs,
    # plus exact SoC energy dynamics and power balance at every single step.
    prev_energy = cfg.soc_init * cfg.battery_capacity_kwh
    for step in res.steps:
        assert not (step.battery_charge_kw > 1e-4 and step.battery_discharge_kw > 1e-4)
        assert not (step.grid_import_kw > 1e-4 and step.grid_export_kw > 1e-4)
        assert cfg.soc_min - 1e-4 <= step.soc <= cfg.soc_max + 1e-4
        assert step.battery_net_kw == pytest.approx(
            step.battery_discharge_kw - step.battery_charge_kw, abs=1e-3
        )

        # Power balance: grid_import - grid_export - bat_charge + bat_discharge = load - pv
        lhs = step.grid_import_kw - step.grid_export_kw - step.battery_charge_kw + step.battery_discharge_kw
        assert lhs == pytest.approx(step.load_kw - step.pv_kw, abs=1e-3)

        # SoC conservation
        expected_energy = (
            prev_energy
            + cfg.charge_efficiency * step.battery_charge_kw
            - step.battery_discharge_kw / cfg.discharge_efficiency
        )
        assert step.soc * cfg.battery_capacity_kwh == pytest.approx(expected_energy, abs=1e-2)
        prev_energy = step.soc * cfg.battery_capacity_kwh

    # Peak evening steps should avoid heavy grid import via battery discharge
    peak_discharge = sum(res.steps[h].battery_discharge_kw for h in range(17, 21))
    assert peak_discharge > 5.0


def test_milp_chance_constrained_reserve_margins_vs_expected_and_worst_case() -> None:
    load_pts, pv_pts, slots = _build_synthetic_mpc_inputs(
        hours=24,
        uncertainty_load_kw=2.2,
        uncertainty_pv_kw=1.6,
    )
    base_kwargs = dict(
        battery_capacity_kwh=13.5,
        soc_init=0.5,
        soc_min=0.1,
        soc_max=0.95,
        max_charge_kw=5.0,
        max_discharge_kw=5.0,
    )

    exp_res = optimize_mpc_schedule(
        load_pts,
        pv_pts,
        slots,
        config=MpcConfig(**base_kwargs, uncertainty_mode="expected"),
    )
    cc_res = optimize_mpc_schedule(
        load_pts,
        pv_pts,
        slots,
        config=MpcConfig(**base_kwargs, uncertainty_mode="chance_constrained", chance_alpha=0.85),
    )
    wc_res = optimize_mpc_schedule(
        load_pts,
        pv_pts,
        slots,
        config=MpcConfig(**base_kwargs, uncertainty_mode="worst_case"),
    )

    assert exp_res.max_reserve_kwh == 0.0
    assert cc_res.max_reserve_kwh > 1.5
    assert cc_res.reserve_shortfall_kwh == pytest.approx(0.0, abs=1e-4)
    # Chance-constrained mode holds strictly higher SoC floor than expected mode during uncertainty
    assert cc_res.min_soc > exp_res.min_soc + 0.05
    # Verify every step respects E[t+1] >= E_min + reserve_margin_kwh
    for step in cc_res.steps:
        assert step.soc * 13.5 >= (0.1 * 13.5 + step.reserve_margin_kwh) - 1e-2
    # Worst-case dispatches directly against p90 load and p10 solar
    assert wc_res.steps[12].load_kw == pytest.approx(load_pts[12].p90, abs=1e-3)
    assert wc_res.steps[12].pv_kw == pytest.approx(pv_pts[12].p10, abs=1e-3)

    # Zero-uncertainty forecast collapses chance-constrained reserve to 0
    zero_unc_load, zero_unc_pv, _ = _build_synthetic_mpc_inputs(
        hours=12, uncertainty_load_kw=0.0, uncertainty_pv_kw=0.0
    )
    zero_cc = optimize_mpc_schedule(
        zero_unc_load,
        zero_unc_pv,
        slots[:12],
        config=MpcConfig(**base_kwargs, uncertainty_mode="chance_constrained", chance_alpha=0.9),
    )
    assert zero_cc.max_reserve_kwh == 0.0


def test_milp_ev_deadline_and_heat_pump_deferrable_windows() -> None:
    load_pts, pv_pts, slots = _build_synthetic_mpc_inputs(hours=24, include_plunge=True)
    ev_cfg = EvChargingConfig(
        battery_capacity_kwh=60.0,
        initial_soc=0.5,
        target_soc=0.8,  # 18 kWh delivered -> 19.565 kWh grid draw at 0.92 efficiency
        max_charge_kw=7.4,
        min_charge_kw=1.4,
        efficiency=0.92,
        arrival_step=0,
        departure_step=8,
    )
    hp_binary = DeferrableLoadConfig(
        name="heat_pump",
        power_kw=2.5,
        duration_steps=3,
        window_start_step=10,
        window_end_step=18,
        is_binary=True,
    )
    dhw_mod = DeferrableLoadConfig(
        name="hot_water",
        power_kw=2.0,
        required_kwh=4.0,
        window_start_step=10,
        window_end_step=16,
        is_binary=False,
    )

    cfg = MpcConfig(
        battery_capacity_kwh=10.0,
        soc_init=0.4,
        soc_final_min=0.35,
        ev=ev_cfg,
        deferrable_loads=[hp_binary, dhw_mod],
        uncertainty_mode="chance_constrained",
    )
    res = optimize_mpc_schedule(load_pts, pv_pts, slots, step_minutes=60, config=cfg)

    # EV delivered energy meets exact deadline target and stops after departure_step
    delivered_ev_kwh = sum(step.ev_charge_kw * ev_cfg.efficiency for step in res.steps[:8])
    assert delivered_ev_kwh == pytest.approx(18.0, abs=1e-2)
    assert all(step.ev_charge_kw == 0.0 for step in res.steps[8:])
    # Respects min_charge_kw binary threshold
    for step in res.steps[:8]:
        assert step.ev_charge_kw == 0.0 or step.ev_charge_kw >= ev_cfg.min_charge_kw - 1e-3
    # Prefers cheap 00:00-05:00 slots over 06:00-07:00 standard slots
    cheap_ev = sum(step.ev_charge_kw for step in res.steps[:6])
    std_ev = sum(step.ev_charge_kw for step in res.steps[6:8])
    assert cheap_ev > std_ev

    # Heat pump binary load runs exactly 3 steps inside [10, 18) at 2.5 kW
    hp_vals = [step.deferrable_kw["heat_pump"] for step in res.steps]
    assert all(v == 0.0 for v in hp_vals[:10] + hp_vals[18:])
    active_hp = [v for v in hp_vals[10:18] if v > 1e-3]
    assert len(active_hp) == 3
    assert all(v == pytest.approx(2.5, abs=1e-3) for v in active_hp)
    # Plunge hours 12 and 13 must be selected by heat pump
    assert hp_vals[12] == pytest.approx(2.5, abs=1e-3)
    assert hp_vals[13] == pytest.approx(2.5, abs=1e-3)

    # Modulating hot water delivers 4.0 kWh inside [10, 16)
    dhw_vals = [step.deferrable_kw["hot_water"] for step in res.steps]
    assert all(v == 0.0 for v in dhw_vals[:10] + dhw_vals[16:])
    assert sum(dhw_vals[10:16]) == pytest.approx(4.0, abs=1e-2)

    # Final SoC satisfies soc_final_min
    assert res.final_soc >= 0.35 - 1e-3

    # Infeasible EV deadline raises ValueError cleanly
    bad_ev = EvChargingConfig(
        battery_capacity_kwh=80.0,
        initial_soc=0.1,
        target_soc=0.9,
        max_charge_kw=3.7,
        arrival_step=0,
        departure_step=2,
    )
    with pytest.raises(ValueError, match="EV deadline infeasible"):
        optimize_mpc_schedule(load_pts, pv_pts, slots, config=MpcConfig(ev=bad_ev))


def test_milp_graceful_degradation_when_scipy_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> Any:
        if name.startswith("scipy"):
            raise ModuleNotFoundError("No module named 'scipy'")
        return real_import(name, package)

    monkeypatch.setattr(opt_mod.importlib, "import_module", fake_import)
    assert is_mpc_available() is False

    load_pts, pv_pts, slots = _build_synthetic_mpc_inputs(hours=6)
    with pytest.raises(OptimizerUnavailableError, match=r"chronoscast\[mpc\]"):
        optimize_mpc_schedule(load_pts, pv_pts, slots)


def test_mpc_publisher_exports_ha_mqtt_emhass_and_hafo_backwards_compat() -> None:
    load_pts, pv_pts, slots = _build_synthetic_mpc_inputs(hours=12, include_plunge=True)
    cfg = MpcConfig(
        deferrable_loads=[
            DeferrableLoadConfig(name="heat_pump", power_kw=2.0, duration_steps=2, window_start_step=0, window_end_step=12)
        ]
    )
    schedule = optimize_mpc_schedule(load_pts, pv_pts, slots, config=cfg)

    # Default HAFO payload without mpc_schedule stays 100% backwards-compatible
    hafo_default = build_hafo_payload("sensor.chronoscast_home_power_forecast", "sensor.home_power", load_pts)
    assert "mpc_schedule" not in hafo_default.attributes

    # Opt-in HAFO payload embeds mpc_schedule summary
    hafo_with_mpc = build_hafo_payload(
        "sensor.chronoscast_home_power_forecast",
        "sensor.home_power",
        load_pts,
        mpc_schedule=schedule,
    )
    assert hafo_with_mpc.attributes["mpc_schedule"]["status"] == "optimal"
    assert len(hafo_with_mpc.attributes["mpc_schedule"]["steps"]) == 12

    # Dedicated HA MPC sensor payload
    ha_mpc = build_ha_mpc_sensor_payload(schedule)
    assert ha_mpc.entity_id == "sensor.chronoscast_mpc_schedule"
    assert ha_mpc.attributes["current_action"] in {"charge", "discharge", "idle"}
    assert len(ha_mpc.attributes["battery_schedule"]) == 12
    assert len(ha_mpc.attributes["soc_schedule"]) == 12
    assert "heat_pump" in ha_mpc.attributes["deferrable_schedules"]

    # MQTT schedule + HA discovery export
    mqtt_payload = build_mqtt_mpc_payload(schedule, topic_prefix="home/chronoscast/mpc")
    assert mqtt_payload["topic_prefix"] == "home/chronoscast/mpc"
    topics = {msg["topic"] for msg in mqtt_payload["messages"]}
    assert "home/chronoscast/mpc/state" in topics
    assert "home/chronoscast/mpc/schedule" in topics
    assert "homeassistant/sensor/home_chronoscast_mpc_battery_power/config" in topics

    # EMHASS schedule export
    emhass_w = build_emhass_schedule_payload(schedule, scale_to_watts=True)
    assert emhass_w["unit"] == "W"
    assert emhass_w["prediction_horizon"] == 12
    assert len(emhass_w["P_batt"]) == 12
    assert len(emhass_w["SOC_opt"]) == 12
    assert emhass_w["deferrable_names"] == ["heat_pump"]
    assert len(emhass_w["P_deferrable0"]) == 12
    assert emhass_w["P_batt"][0] == pytest.approx(round(schedule.steps[0].battery_net_kw * 1000.0, 1))


def test_mpc_server_endpoints_and_503_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    offline_weather_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    def fake_fetch_weather(*_args: Any, **_kwargs: Any) -> tuple[pd.DataFrame, WeatherSummary]:
        return offline_weather_df.copy(), WeatherSummary(
            source="offline-fixture", points=len(offline_weather_df), cached=True
        )

    monkeypatch.setattr(server_mod, "fetch_weather_covariates", fake_fetch_weather)
    app = server_mod.create_app(
        Settings(model_id="amazon/chronos-3-tiny", device="cpu", data_dir=tmp_path, port=8790)
    )
    client = TestClient(app)

    health = client.get("/api/health").json()
    assert health["mpc_available"] is True
    assert "onnx_available" in health

    load_pts, pv_pts, slots = _build_synthetic_mpc_inputs(hours=24, include_plunge=True)
    opt_resp = client.post(
        "/api/optimize/mpc",
        json={
            "load_forecast": [p.model_dump() for p in load_pts],
            "pv_forecast": [p.model_dump() for p in pv_pts],
            "tariff_slots": [s.model_dump() for s in slots],
            "step_minutes": 60,
            "mpc_config": {"battery_capacity_kwh": 13.5, "uncertainty_mode": "chance_constrained"},
        },
    )
    assert opt_resp.status_code == 200
    body = opt_resp.json()
    assert body["schedule"]["status"] == "optimal"
    assert body["schedule"]["savings"] > 0.0
    assert body["ha_sensor_payload"]["entity_id"] == "sensor.chronoscast_mpc_schedule"
    assert len(body["mqtt_payload"]["messages"]) == 3
    assert len(body["emhass_schedule"]["P_batt"]) == 24

    # Opt-in forecast + MPC in one call
    fc_mpc = client.post(
        "/api/forecast",
        json={
            "entity_id": "sensor.home_power",
            "pv_entity_id": "sensor.solar_power",
            "horizon_hours": 24,
            "step_minutes": 60,
            "tariff_profile": "dynamic_spot",
            "use_demo": True,
            "mpc_config": {
                "battery_capacity_kwh": 10.0,
                "soc_init": 0.5,
                "uncertainty_mode": "chance_constrained",
            },
        },
    )
    assert fc_mpc.status_code == 200
    fc_data = fc_mpc.json()
    assert fc_data["mpc_schedule"] is not None
    assert fc_data["mpc_schedule"]["horizon_steps"] == 24
    assert "mpc_schedule" in fc_data["hafo_payload"]["attributes"]

    # Missing SciPy maps cleanly to HTTP 503
    real_import = importlib.import_module

    def missing_scipy(name: str, package: str | None = None) -> Any:
        if name.startswith("scipy"):
            raise ModuleNotFoundError("No module named 'scipy'")
        return real_import(name, package)

    monkeypatch.setattr(opt_mod.importlib, "import_module", missing_scipy)
    resp_503 = client.post(
        "/api/optimize/mpc",
        json={"load_forecast": [p.model_dump() for p in load_pts[:6]]},
    )
    assert resp_503.status_code == 503
    assert "chronoscast[mpc]" in resp_503.json()["detail"]


@pytest.mark.parametrize("step_minutes", [15, 30, 60])
def test_mpc_unit_consistency_across_step_minutes(step_minutes: int) -> None:
    steps = int(6 * 60 / step_minutes)
    base = datetime(2026, 6, 15, 0, 0, 0, tzinfo=timezone.utc)
    load_pts = [
        ForecastPoint(
            time=(base + timedelta(minutes=i * step_minutes)).isoformat(),
            p10=2.0,
            p25=2.0,
            p50=2.0,
            p75=2.0,
            p90=2.0,
        )
        for i in range(steps)
    ]
    slots = [
        TariffSlot(time=pt.time, import_rate=0.50, export_rate=0.10, tier="standard")
        for pt in load_pts
    ]
    schedule = optimize_mpc_schedule(
        load_pts,
        tariff_slots=slots,
        step_minutes=step_minutes,
        config=MpcConfig(
            battery_capacity_kwh=0.0,
            uncertainty_mode="expected",
            ev=EvChargingConfig(
                enabled=True,
                battery_capacity_kwh=40.0,
                initial_soc=0.5,
                target_soc=0.75,
                max_charge_kw=10.0,
                efficiency=1.0,
            ),
        ),
    )
    # 2.0 kW * 6h = 12.0 kWh base load + 10.0 kWh EV = 22.0 kWh at $0.50/kWh = $11.00.
    assert schedule.total_ev_charge_kwh == pytest.approx(10.0, abs=1e-3)
    assert schedule.total_grid_import_kwh == pytest.approx(22.0, abs=1e-3)
    assert schedule.optimized_cost == pytest.approx(11.0, abs=1e-3)


def test_mpc_infeasible_ev_min_charge_and_negative_export_tariff() -> None:
    load_pts, _, _ = _build_synthetic_mpc_inputs(hours=6)
    with pytest.raises(ValueError, match="infeasible|Infeasible"):
        optimize_mpc_schedule(
            load_pts,
            config=MpcConfig(
                ev=EvChargingConfig(
                    enabled=True,
                    battery_capacity_kwh=10.0,
                    initial_soc=0.0,
                    target_soc=0.1,
                    max_charge_kw=7.4,
                    min_charge_kw=5.0,
                    efficiency=1.0,
                    arrival_step=0,
                    departure_step=6,
                )
            ),
        )

    neg_slots = [
        TariffSlot(time=pt.time, import_rate=-0.30, export_rate=-0.20, tier="plunge")
        for pt in load_pts
    ]
    res = optimize_mpc_schedule(load_pts, tariff_slots=neg_slots)
    assert res.status == "optimal"
    for step in res.steps:
        assert not (step.grid_import_kw > 1e-4 and step.grid_export_kw > 1e-4)
        assert not (step.battery_charge_kw > 1e-4 and step.battery_discharge_kw > 1e-4)
