"""Home Assistant (HAFO) and EMHASS MPC payload builders and HTTP publishers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import Any, TypeVar

import httpx

from chronoscast.models import (
    EmhassMpcPayload,
    ForecastPoint,
    HafoSensorPayload,
    MpcScheduleResult,
    TariffSlot,
    TariffSummary,
)

OPEN_METEO_ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0)"

_ItemT = TypeVar("_ItemT")


def _align_to_forecast(
    load_forecast: list[ForecastPoint],
    items: Sequence[_ItemT] | None,
    time_fn: Callable[[_ItemT], str],
    value_fn: Callable[[_ItemT], float],
    default: float = 0.0,
) -> list[float]:
    """Align an auxiliary time series to load_forecast by timestamp overlap or index."""
    if not load_forecast:
        return []
    if not items:
        return [default] * len(load_forecast)

    by_time = {time_fn(item): value_fn(item) for item in items}
    has_overlap = any(p.time in by_time for p in load_forecast)
    if has_overlap:
        return [by_time.get(p.time, default) for p in load_forecast]
    return [
        value_fn(items[idx]) if idx < len(items) else default
        for idx in range(len(load_forecast))
    ]


def build_hafo_payload(
    entity_id: str,
    source_entity: str,
    forecast: list[ForecastPoint],
    unit: str = "kW",
    tariff_summary: TariffSummary | None = None,
    mpc_schedule: MpcScheduleResult | None = None,
) -> HafoSensorPayload:
    """Build a Home Assistant sensor payload compatible with HAFO/HAEO consumers."""
    utc_now_iso = datetime.now(timezone.utc).isoformat()
    state = round(forecast[0].p50, 4) if forecast else 0.0
    p25_items = [
        {
            "time": p.time,
            "value": round(p.p25 if p.p25 is not None else (p.p10 + p.p50) / 2.0, 4),
        }
        for p in forecast
    ]
    p75_items = [
        {
            "time": p.time,
            "value": round(p.p75 if p.p75 is not None else (p.p50 + p.p90) / 2.0, 4),
        }
        for p in forecast
    ]
    attributes: dict[str, Any] = {
        "source_entity": source_entity,
        "last_forecast_update": utc_now_iso,
        "unit_of_measurement": unit,
        "forecast": [{"time": p.time, "value": round(p.p50, 4)} for p in forecast],
        "p10": [{"time": p.time, "value": round(p.p10, 4)} for p in forecast],
        "p25": p25_items,
        "p75": p75_items,
        "p90": [{"time": p.time, "value": round(p.p90, 4)} for p in forecast],
        "attribution": OPEN_METEO_ATTRIBUTION,
    }
    if tariff_summary is not None:
        attributes["tariff_summary"] = {
            "current_rate": tariff_summary.current_rate,
            "current_tier": tariff_summary.current_tier,
            "plunge_pricing": tariff_summary.plunge_pricing,
            "next_cheap_window": (
                tariff_summary.next_cheap_window.model_dump()
                if tariff_summary.next_cheap_window is not None
                else None
            ),
            "net_cost_p50": tariff_summary.net_cost_p50,
            "currency": tariff_summary.currency,
            "solar_surplus_window": (
                tariff_summary.solar_surplus_window.model_dump()
                if tariff_summary.solar_surplus_window is not None
                else None
            ),
        }
    if mpc_schedule is not None:
        attributes["mpc_schedule"] = _summarize_mpc_schedule(mpc_schedule)
    return HafoSensorPayload(entity_id=entity_id, state=state, attributes=attributes)


def _battery_action_label(battery_net_kw: float) -> str:
    if battery_net_kw > 1e-3:
        return "discharge"
    if battery_net_kw < -1e-3:
        return "charge"
    return "idle"


def _summarize_mpc_schedule(schedule: MpcScheduleResult) -> dict[str, Any]:
    first_step = schedule.steps[0] if schedule.steps else None
    return {
        "status": schedule.status,
        "solver": schedule.solver,
        "uncertainty_mode": schedule.uncertainty_mode,
        "chance_alpha": schedule.chance_alpha,
        "currency": schedule.currency,
        "optimized_cost": schedule.optimized_cost,
        "baseline_cost": schedule.baseline_cost,
        "savings": schedule.savings,
        "min_soc": schedule.min_soc,
        "max_soc": schedule.max_soc,
        "final_soc": schedule.final_soc,
        "max_reserve_kwh": schedule.max_reserve_kwh,
        "reserve_shortfall_kwh": schedule.reserve_shortfall_kwh,
        "current_action": _battery_action_label(first_step.battery_net_kw) if first_step else "idle",
        "steps": [step.model_dump() for step in schedule.steps],
    }


def build_ha_mpc_sensor_payload(
    schedule: MpcScheduleResult,
    entity_id: str = "sensor.chronoscast_mpc_schedule",
    unit: str = "kW",
) -> HafoSensorPayload:
    """Build a Home Assistant sensor payload representing the optimized MPC battery/EV/heat-pump plan."""
    utc_now_iso = datetime.now(timezone.utc).isoformat()
    first = schedule.steps[0] if schedule.steps else None
    state = round(first.battery_net_kw, 4) if first is not None else 0.0

    deferrable_names: list[str] = []
    if schedule.steps:
        deferrable_names = sorted(schedule.steps[0].deferrable_kw.keys())

    attributes: dict[str, Any] = {
        "last_schedule_update": utc_now_iso,
        "unit_of_measurement": unit,
        "status": schedule.status,
        "solver": schedule.solver,
        "uncertainty_mode": schedule.uncertainty_mode,
        "chance_alpha": schedule.chance_alpha,
        "currency": schedule.currency,
        "current_action": _battery_action_label(state),
        "optimized_cost": schedule.optimized_cost,
        "baseline_cost": schedule.baseline_cost,
        "savings": schedule.savings,
        "min_soc": schedule.min_soc,
        "max_soc": schedule.max_soc,
        "final_soc": schedule.final_soc,
        "max_reserve_kwh": schedule.max_reserve_kwh,
        "reserve_shortfall_kwh": schedule.reserve_shortfall_kwh,
        "battery_schedule": [
            {
                "time": s.time,
                "battery_net_kw": s.battery_net_kw,
                "charge_kw": s.battery_charge_kw,
                "discharge_kw": s.battery_discharge_kw,
            }
            for s in schedule.steps
        ],
        "soc_schedule": [{"time": s.time, "soc": s.soc} for s in schedule.steps],
        "ev_schedule": [{"time": s.time, "kw": s.ev_charge_kw} for s in schedule.steps],
        "deferrable_schedules": {
            name: [{"time": s.time, "kw": s.deferrable_kw.get(name, 0.0)} for s in schedule.steps]
            for name in deferrable_names
        },
    }
    return HafoSensorPayload(entity_id=entity_id, state=state, attributes=attributes)


def build_mqtt_mpc_payload(
    schedule: MpcScheduleResult,
    topic_prefix: str = "chronoscast/mpc",
) -> dict[str, Any]:
    """Build MQTT topics, state/schedule JSON messages, and HA MQTT Discovery config for an MPC schedule."""
    prefix = (topic_prefix or "chronoscast/mpc").strip().strip("/")
    first = schedule.steps[0] if schedule.steps else None
    current_state: dict[str, Any] = (
        {
            "time": first.time,
            "action": _battery_action_label(first.battery_net_kw),
            "battery_net_kw": first.battery_net_kw,
            "battery_charge_kw": first.battery_charge_kw,
            "battery_discharge_kw": first.battery_discharge_kw,
            "soc": first.soc,
            "ev_charge_kw": first.ev_charge_kw,
            "deferrable_kw": dict(first.deferrable_kw),
            "grid_import_kw": first.grid_import_kw,
            "grid_export_kw": first.grid_export_kw,
        }
        if first is not None
        else {"action": "idle", "battery_net_kw": 0.0, "soc": 0.0}
    )

    state_topic = f"{prefix}/state"
    schedule_topic = f"{prefix}/schedule"
    discovery_topic = f"homeassistant/sensor/{prefix.replace('/', '_')}_battery_power/config"
    discovery_payload = {
        "name": "ChronosCast MPC Battery Setpoint",
        "unique_id": f"{prefix.replace('/', '_')}_battery_power",
        "state_topic": state_topic,
        "value_template": "{{ value_json.battery_net_kw }}",
        "json_attributes_topic": schedule_topic,
        "unit_of_measurement": "kW",
        "device_class": "power",
    }
    return {
        "topic_prefix": prefix,
        "messages": [
            {"topic": state_topic, "payload": current_state, "retain": True},
            {"topic": schedule_topic, "payload": _summarize_mpc_schedule(schedule), "retain": True},
            {"topic": discovery_topic, "payload": discovery_payload, "retain": True},
        ],
    }


def build_emhass_schedule_payload(
    schedule: MpcScheduleResult,
    scale_to_watts: bool = True,
) -> dict[str, Any]:
    """Export an optimized MPC schedule using EMHASS-compatible series keys (P_batt, P_grid, SOC_opt)."""
    multiplier = 1000.0 if scale_to_watts else 1.0
    decimals = 1 if scale_to_watts else 4
    dt_hours = schedule.step_minutes / 60.0

    def _scale(val: float) -> float:
        return round(val * multiplier, decimals)

    deferrable_names = sorted(schedule.steps[0].deferrable_kw.keys()) if schedule.steps else []
    p_deferrable: dict[str, list[float]] = {
        f"P_deferrable{idx}": [_scale(s.deferrable_kw.get(name, 0.0)) for s in schedule.steps]
        for idx, name in enumerate(deferrable_names)
    }

    return {
        "timestamps": [s.time for s in schedule.steps],
        "prediction_horizon": schedule.horizon_steps,
        "unit": "W" if scale_to_watts else "kW",
        "P_batt": [_scale(s.battery_net_kw) for s in schedule.steps],
        "P_grid": [_scale(s.grid_import_kw - s.grid_export_kw) for s in schedule.steps],
        "P_load": [_scale(s.load_kw) for s in schedule.steps],
        "P_PV": [_scale(s.pv_kw) for s in schedule.steps],
        "P_ev": [_scale(s.ev_charge_kw) for s in schedule.steps],
        "SOC_opt": [s.soc for s in schedule.steps],
        "unit_load_cost": [s.import_rate for s in schedule.steps],
        "unit_prod_price": [s.export_rate for s in schedule.steps],
        "cost_profit": [
            round((s.grid_export_kw * s.export_rate - s.grid_import_kw * s.import_rate) * dt_hours, 4)
            for s in schedule.steps
        ],
        "deferrable_names": deferrable_names,
        **p_deferrable,
        "optimized_cost": schedule.optimized_cost,
        "baseline_cost": schedule.baseline_cost,
        "savings": schedule.savings,
        "uncertainty_mode": schedule.uncertainty_mode,
        "solver": schedule.solver,
    }


def build_emhass_payload(
    load_forecast: list[ForecastPoint],
    pv_forecast: list[ForecastPoint] | None = None,
    soc_init: float | None = None,
    soc_final: float | None = None,
    scale_to_watts: bool = True,
    tariff_slots: list[TariffSlot] | None = None,
) -> EmhassMpcPayload:
    """Align load, PV, and tariff forecasts into an EMHASS naive-mpc-optim payload."""
    multiplier = 1000.0 if scale_to_watts else 1.0
    decimals = 1 if scale_to_watts else 4

    load_values = [round(p.p50 * multiplier, decimals) for p in load_forecast]
    timestamps = [p.time for p in load_forecast]

    raw_pv = _align_to_forecast(
        load_forecast,
        pv_forecast,
        time_fn=lambda p: p.time,
        value_fn=lambda p: p.p50,
        default=0.0,
    )
    pv_values = [round(max(0.0, val) * multiplier, decimals) for val in raw_pv]

    load_cost_forecast: list[float] = []
    prod_price_forecast: list[float] = []
    if tariff_slots:
        raw_import = _align_to_forecast(
            load_forecast,
            tariff_slots,
            time_fn=lambda s: s.time,
            value_fn=lambda s: float(s.import_rate),
            default=0.0,
        )
        raw_export = _align_to_forecast(
            load_forecast,
            tariff_slots,
            time_fn=lambda s: s.time,
            value_fn=lambda s: float(s.export_rate),
            default=0.0,
        )
        load_cost_forecast = [round(val, 4) for val in raw_import]
        prod_price_forecast = [round(val, 4) for val in raw_export]

    return EmhassMpcPayload(
        load_power_forecast=load_values,
        pv_power_forecast=pv_values,
        prediction_horizon=len(load_forecast),
        timestamps=timestamps,
        soc_init=soc_init,
        soc_final=soc_final,
        load_cost_forecast=load_cost_forecast,
        prod_price_forecast=prod_price_forecast,
    )


def generate_ha_yaml_snippet(
    worker_url: str,
    entity_id: str,
    emhass_url: str = "",
) -> str:
    """Generate a ready-to-paste Home Assistant YAML snippet for ChronosCast and EMHASS."""
    base_url = (worker_url or "http://127.0.0.1:8790").strip().rstrip("/")
    source_entity = (entity_id or "sensor.home_power").strip()
    slug = source_entity.split(".")[-1].strip() or "home_power"
    hafo_entity = f"sensor.chronoscast_{slug}_forecast"
    clean_emhass = emhass_url.strip().rstrip("/")

    lines = [
        "# ChronosCast Home Assistant configuration.yaml snippet",
        "rest_command:",
        "  chronoscast_refresh_forecast:",
        f'    url: "{base_url}/api/forecast"',
        "    method: POST",
        "    headers:",
        '      Content-Type: "application/json"',
        "    payload: >-",
        f'      {{"entity_id": "{source_entity}", "horizon_hours": 48, "step_minutes": 60, "use_demo": false}}',
    ]
    if clean_emhass:
        lines.extend(
            [
                "  chronoscast_push_emhass_mpc:",
                f'    url: "{clean_emhass}/action/naive-mpc-optim"',
                "    method: POST",
                "    headers:",
                '      Content-Type: "application/json"',
                "    payload: >-",
                f'      {{"load_power_forecast": {{{{ state_attr("{hafo_entity}", "forecast") | map(attribute="value") | map("multiply", 1000) | list }}}}, "prediction_horizon": 48}}',
            ]
        )

    lines.extend(
        [
            "",
            "template:",
            "  - sensor:",
            "      - name: ChronosCast Next Cheap Window",
            "        unique_id: chronoscast_next_cheap_window",
            f'        state: >- {{{{ (state_attr("{hafo_entity}", "tariff_summary") or {{}}).get("next_cheap_window", {{}}).get("start_time", "unknown") }}}}',
            "        attributes:",
            f'          current_rate: >- {{{{ (state_attr("{hafo_entity}", "tariff_summary") or {{}}).get("current_rate") }}}}',
            f'          current_tier: >- {{{{ (state_attr("{hafo_entity}", "tariff_summary") or {{}}).get("current_tier") }}}}',
            f'          plunge_pricing: >- {{{{ (state_attr("{hafo_entity}", "tariff_summary") or {{}}).get("plunge_pricing", false) }}}}',
            "",
            "automation:",
            "  - alias: ChronosCast Charge During Cheap Or Plunge Tariff",
            "    trigger:",
            "      - platform: time_pattern",
            "        minutes: /15",
            "    condition:",
            "      - condition: template",
            f'        value_template: >- {{{{ (state_attr("{hafo_entity}", "tariff_summary") or {{}}).get("current_tier") in ["plunge", "cheap"] }}}}',
            "    action:",
            "      - service: rest_command.chronoscast_refresh_forecast",
        ]
    )
    return "\n".join(lines) + "\n"


def _post_json(
    url: str,
    json_body: dict[str, Any],
    headers: dict[str, str] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Send an HTTP POST with JSON payload, reusing a caller client when supplied."""
    if client is not None:
        response = client.post(url, json=json_body, headers=headers)
    else:
        with httpx.Client(timeout=15.0) as own_client:
            response = own_client.post(url, json=json_body, headers=headers)

    response.raise_for_status()
    if not response.content:
        return {"status_code": response.status_code}
    try:
        parsed = response.json()
        if isinstance(parsed, dict):
            return parsed
        return {"status_code": response.status_code, "data": parsed}
    except ValueError:
        return {"status_code": response.status_code, "text": response.text}


def push_hafo_sensor(
    payload: HafoSensorPayload,
    ha_url: str,
    ha_token: str,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Push a forecast sensor state and attributes to Home Assistant REST API."""
    base_url = ha_url.strip().rstrip("/")
    token = ha_token.strip()
    if not base_url or not token:
        raise ValueError("Both ha_url and ha_token are required to publish to Home Assistant.")

    url = f"{base_url}/api/states/{payload.entity_id}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    body = {
        "state": payload.state,
        "attributes": payload.attributes,
    }
    return _post_json(url, body, headers=headers, client=client)


def push_emhass_mpc(
    payload: EmhassMpcPayload,
    emhass_url: str,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Post load and PV power forecasts to EMHASS naive-mpc-optim endpoint."""
    base_url = emhass_url.strip().rstrip("/")
    if not base_url:
        raise ValueError("emhass_url is required to publish to EMHASS.")

    url = f"{base_url}/action/naive-mpc-optim"
    body: dict[str, Any] = {
        "load_power_forecast": payload.load_power_forecast,
        "pv_power_forecast": payload.pv_power_forecast,
        "prediction_horizon": payload.prediction_horizon,
    }
    if payload.soc_init is not None:
        body["soc_init"] = payload.soc_init
    if payload.soc_final is not None:
        body["soc_final"] = payload.soc_final
    if payload.load_cost_forecast:
        body["load_cost_forecast"] = payload.load_cost_forecast
    if payload.prod_price_forecast:
        body["prod_price_forecast"] = payload.prod_price_forecast

    return _post_json(
        url,
        body,
        headers={"Content-Type": "application/json"},
        client=client,
    )
