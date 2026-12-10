"""Tests for HAFO/HAEO and EMHASS payload builders and HTTP publishers."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from chronoscast.models import ForecastPoint
from chronoscast.publishers import (
    OPEN_METEO_ATTRIBUTION,
    build_emhass_payload,
    build_hafo_payload,
    push_emhass_mpc,
    push_hafo_sensor,
)


def _sample_points(prefix_val: float = 1.0, count: int = 4) -> list[ForecastPoint]:
    return [
        ForecastPoint(
            time=f"2026-03-10T0{i}:00:00+00:00",
            p10=round(prefix_val + i * 0.1 - 0.2, 4),
            p50=round(prefix_val + i * 0.1, 4),
            p90=round(prefix_val + i * 0.1 + 0.3, 4),
        )
        for i in range(count)
    ]


class _RecordingServer:
    """Context manager wrapping a local http.server instance recording POST requests."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                parent.requests.append(
                    {
                        "path": self.path,
                        "headers": dict(self.headers.items()),
                        "body": json.loads(raw),
                    }
                )
                resp = json.dumps({"ok": True, "path": self.path}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> _RecordingServer:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


def test_build_hafo_payload_schema() -> None:
    points = _sample_points(prefix_val=1.5, count=6)
    payload = build_hafo_payload(
        entity_id="sensor.chronoscast_home_power_forecast",
        source_entity="sensor.home_power",
        forecast=points,
    )

    assert payload.entity_id == "sensor.chronoscast_home_power_forecast"
    assert payload.state == pytest.approx(1.5)
    attrs = payload.attributes
    assert attrs["source_entity"] == "sensor.home_power"
    assert "last_forecast_update" in attrs
    assert attrs["attribution"] == OPEN_METEO_ATTRIBUTION

    assert len(attrs["forecast"]) == 6
    assert attrs["forecast"][0] == {"time": points[0].time, "value": pytest.approx(1.5)}
    assert len(attrs["p10"]) == 6
    assert attrs["p10"][0] == {"time": points[0].time, "value": pytest.approx(1.3)}
    assert len(attrs["p90"]) == 6
    assert attrs["p90"][0] == {"time": points[0].time, "value": pytest.approx(1.8)}


def test_build_emhass_payload_scaling_and_alignment() -> None:
    load_pts = _sample_points(prefix_val=1.2, count=4)
    pv_pts = _sample_points(prefix_val=0.4, count=4)

    payload_w = build_emhass_payload(
        load_pts, pv_pts, soc_init=0.45, soc_final=0.80, scale_to_watts=True
    )
    assert payload_w.prediction_horizon == 4
    assert payload_w.load_power_forecast == [1200.0, 1300.0, 1400.0, 1500.0]
    assert payload_w.pv_power_forecast == [400.0, 500.0, 600.0, 700.0]
    assert payload_w.soc_init == pytest.approx(0.45)
    assert payload_w.soc_final == pytest.approx(0.80)

    payload_kw = build_emhass_payload(load_pts, None, scale_to_watts=False)
    assert payload_kw.load_power_forecast == [1.2, 1.3, 1.4, 1.5]
    assert payload_kw.pv_power_forecast == [0.0, 0.0, 0.0, 0.0]


def test_push_emhass_mpc_over_local_http_server() -> None:
    load_pts = _sample_points(prefix_val=2.0, count=3)
    pv_pts = _sample_points(prefix_val=0.5, count=3)
    payload = build_emhass_payload(
        load_pts, pv_pts, soc_init=0.5, soc_final=0.9, scale_to_watts=True
    )

    with _RecordingServer() as srv:
        result = push_emhass_mpc(payload, emhass_url=srv.base_url)

    assert result["ok"] is True
    assert len(srv.requests) == 1
    req = srv.requests[0]
    assert req["path"] == "/action/naive-mpc-optim"
    assert req["body"]["load_power_forecast"] == [2000.0, 2100.0, 2200.0]
    assert req["body"]["pv_power_forecast"] == [500.0, 600.0, 700.0]
    assert req["body"]["prediction_horizon"] == 3
    assert req["body"]["soc_init"] == pytest.approx(0.5)
    assert req["body"]["soc_final"] == pytest.approx(0.9)


def test_push_hafo_sensor_over_local_http_server() -> None:
    points = _sample_points(prefix_val=1.1, count=2)
    payload = build_hafo_payload(
        entity_id="sensor.chronoscast_home_power_forecast",
        source_entity="sensor.home_power",
        forecast=points,
    )

    with _RecordingServer() as srv:
        result = push_hafo_sensor(
            payload,
            ha_url=srv.base_url,
            ha_token="test-ha-token",
        )

    assert result["ok"] is True
    assert len(srv.requests) == 1
    req = srv.requests[0]
    assert req["path"] == "/api/states/sensor.chronoscast_home_power_forecast"
    assert req["headers"].get("Authorization") == "Bearer test-ha-token"
    assert req["body"]["state"] == pytest.approx(1.1)
    assert req["body"]["attributes"]["source_entity"] == "sensor.home_power"
