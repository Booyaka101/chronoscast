"""Home Assistant (HAFO) and EMHASS MPC payload builders and HTTP publishers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import httpx

from chronoscast.models import EmhassMpcPayload, ForecastPoint, HafoSensorPayload

OPEN_METEO_ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0)"


def build_hafo_payload(
    entity_id: str,
    source_entity: str,
    forecast: list[ForecastPoint],
    unit: str = "kW",
) -> HafoSensorPayload:
    """Build a Home Assistant sensor payload compatible with HAFO/HAEO consumers."""
    utc_now_iso = datetime.now(timezone.utc).isoformat()
    state = round(forecast[0].p50, 4) if forecast else 0.0
    attributes: dict[str, Any] = {
        "source_entity": source_entity,
        "last_forecast_update": utc_now_iso,
        "unit_of_measurement": unit,
        "forecast": [{"time": p.time, "value": round(p.p50, 4)} for p in forecast],
        "p10": [{"time": p.time, "value": round(p.p10, 4)} for p in forecast],
        "p90": [{"time": p.time, "value": round(p.p90, 4)} for p in forecast],
        "attribution": OPEN_METEO_ATTRIBUTION,
    }
    return HafoSensorPayload(entity_id=entity_id, state=state, attributes=attributes)


def build_emhass_payload(
    load_forecast: list[ForecastPoint],
    pv_forecast: list[ForecastPoint] | None = None,
    soc_init: float | None = None,
    soc_final: float | None = None,
    scale_to_watts: bool = True,
) -> EmhassMpcPayload:
    """Align load and PV forecasts into an EMHASS naive-mpc-optim payload."""
    multiplier = 1000.0 if scale_to_watts else 1.0
    decimals = 1 if scale_to_watts else 4

    load_values = [round(p.p50 * multiplier, decimals) for p in load_forecast]
    timestamps = [p.time for p in load_forecast]

    if not pv_forecast:
        pv_values = [0.0] * len(load_forecast)
    else:
        pv_by_time = {p.time: p.p50 for p in pv_forecast}
        has_time_overlap = any(p.time in pv_by_time for p in load_forecast)
        if has_time_overlap:
            raw_pv = [pv_by_time.get(p.time, 0.0) for p in load_forecast]
        else:
            raw_pv = [
                pv_forecast[idx].p50 if idx < len(pv_forecast) else 0.0
                for idx in range(len(load_forecast))
            ]
        pv_values = [round(max(0.0, val) * multiplier, decimals) for val in raw_pv]

    return EmhassMpcPayload(
        load_power_forecast=load_values,
        pv_power_forecast=pv_values,
        prediction_horizon=len(load_forecast),
        timestamps=timestamps,
        soc_init=soc_init,
        soc_final=soc_final,
    )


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

    return _post_json(
        url,
        body,
        headers={"Content-Type": "application/json"},
        client=client,
    )
