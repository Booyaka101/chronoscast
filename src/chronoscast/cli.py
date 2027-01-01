"""Command-line interface for ChronosCast."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import uvicorn

from chronoscast.calibration import CalibrationStore
from chronoscast.config import Settings, get_settings
from chronoscast.forecaster import OnnxRuntimeUnavailableError
from chronoscast.ingest_ha import load_ha_history
from chronoscast.models import ForecastRequest, MpcConfig
from chronoscast.optimizer import OptimizerUnavailableError
from chronoscast.publishers import (
    build_ha_mpc_sensor_payload,
    push_emhass_mpc,
    push_hafo_sensor,
)
from chronoscast.server import (
    RESERVED_PORT,
    create_app,
    get_calibration_summary_and_runs,
    run_forecast_pipeline,
)


def _override_settings(
    settings: Settings,
    *,
    host: str | None = None,
    port: int | None = None,
    model: str | None = None,
    device: str | None = None,
    ha_url: str | None = None,
    ha_token: str | None = None,
    emhass_url: str | None = None,
    inference_backend: str | None = None,
) -> Settings:
    updates: dict[str, Any] = {}
    if host is not None:
        updates["host"] = host
    if port is not None:
        updates["port"] = port
    if model is not None:
        updates["model_id"] = model
    if device is not None:
        updates["device"] = device
    if ha_url is not None:
        updates["ha_url"] = ha_url
    if ha_token is not None:
        updates["ha_token"] = ha_token
    if emhass_url is not None:
        updates["emhass_url"] = emhass_url
    if inference_backend is not None:
        updates["inference_backend"] = inference_backend
    if not updates:
        return settings
    return settings.model_copy(update=updates)


def _load_mpc_config(mpc_config_path: str | None) -> MpcConfig | None:
    if not mpc_config_path:
        return None
    path = Path(mpc_config_path)
    if not path.is_file():
        raise ValueError(f"MPC config file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("MPC config JSON must be an object.")
    return MpcConfig.model_validate(raw)


def _cmd_serve(args: argparse.Namespace) -> int:
    settings = get_settings()
    target_port = args.port if args.port is not None else settings.port
    if target_port == RESERVED_PORT:
        print(
            f"Error: port {RESERVED_PORT} is reserved for claude-phone. Choose another port (default 8790).",
            file=sys.stderr,
        )
        return 2

    if args.auto_publish:
        os.environ["CHRONOSCAST_AUTO_PUBLISH"] = "1"

    updated = _override_settings(
        settings,
        host=args.host,
        port=target_port,
        model=args.model,
        device=args.device,
    )
    app = create_app(updated)
    uvicorn.run(app, host=updated.host, port=updated.port)
    return 0


def _cmd_forecast(args: argparse.Namespace) -> int:
    settings = _override_settings(
        get_settings(),
        model=args.model,
        device=args.device,
        inference_backend=args.inference_backend,
    )
    try:
        mpc_config = _load_mpc_config(args.mpc_config)
    except Exception as exc:
        print(f"Error: invalid --mpc-config: {exc}", file=sys.stderr)
        return 2
    if args.output == "mpc" and mpc_config is None:
        mpc_config = MpcConfig()

    use_demo = not args.live and args.csv is None
    req = ForecastRequest(
        entity_id=args.entity,
        horizon_hours=args.horizon,
        step_minutes=args.step_minutes,
        scenario_text=args.scenario,
        model_id=args.model,
        inference_backend=args.inference_backend,
        tariff_per_kwh=args.tariff,
        tariff_profile=args.tariff_profile or settings.tariff_profile,
        pv_dampening=args.pv_dampening if args.pv_dampening is not None else settings.pv_dampening,
        conformal_calibrate=bool(args.conformal or settings.conformal_calibrate),
        timezone=args.timezone or settings.timezone,
        use_demo=use_demo,
        mpc_config=mpc_config,
    )
    try:
        response = run_forecast_pipeline(req, settings, csv_path=args.csv)
    except (OptimizerUnavailableError, OnnxRuntimeUnavailableError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.output == "hafo":
        print(response.hafo_payload.model_dump_json(indent=2))
    elif args.output == "emhass":
        print(response.emhass_payload.model_dump_json(indent=2))
    elif args.output == "mpc":
        if response.mpc_schedule is None:
            print("Error: MPC schedule was not produced.", file=sys.stderr)
            return 2
        print(response.mpc_schedule.model_dump_json(indent=2))
    else:
        print(response.model_dump_json(indent=2))
    return 0


def _cmd_publish(args: argparse.Namespace) -> int:
    settings = _override_settings(
        get_settings(),
        model=args.model,
        device=args.device,
        ha_url=args.ha_url,
        ha_token=args.ha_token,
        emhass_url=args.emhass_url,
        inference_backend=args.inference_backend,
    )
    ha_url = (settings.ha_url or "").strip()
    ha_token = (settings.ha_token or "").strip()
    emhass_url = (settings.emhass_url or "").strip()

    if not (ha_url and ha_token) and not emhass_url:
        print(
            "Error: no publish target configured. Pass --ha-url/--ha-token or --emhass-url, "
            "or set CHRONOSCAST_HA_URL/CHRONOSCAST_HA_TOKEN/CHRONOSCAST_EMHASS_URL.",
            file=sys.stderr,
        )
        return 1

    try:
        mpc_config = _load_mpc_config(args.mpc_config)
    except Exception as exc:
        print(f"Error: invalid --mpc-config: {exc}", file=sys.stderr)
        return 2

    req = ForecastRequest(
        entity_id=args.entity,
        horizon_hours=args.horizon,
        scenario_text=args.scenario,
        inference_backend=args.inference_backend,
        use_demo=not args.live,
        tariff_per_kwh=settings.tariff_per_kwh,
        tariff_profile=settings.tariff_profile,
        export_tariff_per_kwh=settings.export_tariff_per_kwh,
        standing_charge_per_day=settings.standing_charge_per_day,
        timezone=settings.timezone,
        mpc_config=mpc_config,
    )
    try:
        response = run_forecast_pipeline(req, settings)
    except (OptimizerUnavailableError, OnnxRuntimeUnavailableError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    summary: dict[str, Any] = {"entity_id": response.entity_id, "published": {}}

    if ha_url and ha_token:
        summary["published"]["hafo"] = push_hafo_sensor(
            response.hafo_payload,
            ha_url,
            ha_token,
        )
        if response.mpc_schedule is not None:
            summary["published"]["mpc"] = push_hafo_sensor(
                build_ha_mpc_sensor_payload(response.mpc_schedule),
                ha_url,
                ha_token,
            )
    if emhass_url:
        summary["published"]["emhass"] = push_emhass_mpc(
            response.emhass_payload,
            emhass_url,
        )

    print(json.dumps(summary, indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    settings = _override_settings(
        get_settings(),
        model=args.model,
        device=args.device,
    )
    t0 = time.perf_counter()
    baseline_req = ForecastRequest(
        horizon_hours=args.horizon,
        scenario_text="",
        model_id=args.model,
        use_demo=True,
    )
    baseline_resp = run_forecast_pipeline(baseline_req, settings)
    baseline_wall = time.perf_counter() - t0

    t1 = time.perf_counter()
    steered_req = ForecastRequest(
        horizon_hours=args.horizon,
        scenario_text="Hosting 6 guests Sat-Sun + EV charging Saturday night",
        model_id=args.model,
        use_demo=True,
    )
    steered_resp = run_forecast_pipeline(steered_req, settings)
    steered_wall = time.perf_counter() - t1

    history_df = load_ha_history("sensor.home_power", settings, days=14, step_minutes=60, use_demo=True)
    cal_dir = Path(settings.data_dir)
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal_store = CalibrationStore(cal_dir / "calibration.db")
    cal_metrics, _ = get_calibration_summary_and_runs(cal_store, history_df=history_df)

    base_mean = (
        sum(p.p50 for p in baseline_resp.steered) / len(baseline_resp.steered)
        if baseline_resp.steered
        else 0.0
    )
    steer_mean = (
        sum(p.p50 for p in steered_resp.steered) / len(steered_resp.steered)
        if steered_resp.steered
        else 0.0
    )

    report = {
        "model_id": steered_resp.model_id,
        "device": steered_resp.device,
        "horizon_hours": args.horizon,
        "unsteered_wall_seconds": round(baseline_wall, 4),
        "unsteered_inference_seconds": baseline_resp.inference_seconds,
        "steered_wall_seconds": round(steered_wall, 4),
        "steered_inference_seconds": steered_resp.inference_seconds,
        "baseline_mean_kw": round(base_mean, 4),
        "steered_mean_kw": round(steer_mean, 4),
        "steering_delta_kw": round(steer_mean - base_mean, 4),
        "statements_applied": [s.model_dump() for s in steered_resp.statements],
        "calibration": cal_metrics.model_dump() if cal_metrics else None,
    }
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chronoscast",
        description="ChronosCast: local text-steered energy forecaster for Home Assistant and EMHASS.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the ChronosCast API and web dashboard.")
    p_serve.add_argument("--host", default=None, help="Bind host (default 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port (default 8790; 8787 reserved).")
    p_serve.add_argument("--model", default=None, help="Chronos-3 model ID override.")
    p_serve.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    p_serve.add_argument("--auto-publish", action="store_true", help="Enable periodic auto-publishing.")
    p_serve.set_defaults(func=_cmd_serve)

    p_forecast = sub.add_parser("forecast", help="Run a one-shot forecast and print JSON.")
    p_forecast.add_argument("--horizon", type=int, default=48, help="Forecast horizon in hours (1-168).")
    p_forecast.add_argument("--step-minutes", type=int, default=60, help="Time step in minutes (15-60).")
    p_forecast.add_argument("--scenario", default="", help="Plain-English what-if steering prompt.")
    p_forecast.add_argument("--model", default=None, help="Chronos-3 model ID override.")
    p_forecast.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    p_forecast.add_argument("--csv", default=None, help="Optional CSV history path (timestamp, value).")
    p_forecast.add_argument("--entity", default="sensor.home_power", help="Source Home Assistant entity ID.")
    p_forecast.add_argument("--tariff", type=float, default=0.28, help="Tariff per kWh for cost estimates.")
    p_forecast.add_argument(
        "--tariff-profile",
        choices=["flat", "tou_peak_offpeak", "dynamic_spot", "custom"],
        default=None,
        help="Tariff schedule profile override.",
    )
    p_forecast.add_argument(
        "--pv-dampening",
        type=float,
        default=None,
        help="PV forecast multiplier (0.1 to 1.5).",
    )
    p_forecast.add_argument(
        "--conformal",
        action="store_true",
        help="Apply split-conformal calibration margins to prediction intervals.",
    )
    p_forecast.add_argument(
        "--timezone",
        default=None,
        help="IANA timezone for tariff evaluation (e.g. UTC, Australia/Sydney).",
    )
    p_forecast.add_argument(
        "--inference-backend",
        choices=["torch", "onnx_int8"],
        default=None,
        help="Inference backend override (torch or onnx_int8).",
    )
    p_forecast.add_argument(
        "--mpc-config",
        default=None,
        help="Path to JSON file matching MpcConfig to run the HiGHS MILP MPC optimizer.",
    )
    p_forecast.add_argument("--live", action="store_true", help="Fetch live history from Home Assistant.")
    p_forecast.add_argument(
        "--output",
        choices=["json", "hafo", "emhass", "mpc"],
        default="json",
        help="Output payload format.",
    )
    p_forecast.set_defaults(func=_cmd_forecast)

    p_publish = sub.add_parser("publish", help="Run forecast and push to HAFO and/or EMHASS.")
    p_publish.add_argument("--ha-url", default=None, help="Home Assistant base URL.")
    p_publish.add_argument("--ha-token", default=None, help="Home Assistant long-lived access token.")
    p_publish.add_argument("--emhass-url", default=None, help="EMHASS base URL.")
    p_publish.add_argument("--horizon", type=int, default=48, help="Forecast horizon in hours.")
    p_publish.add_argument("--scenario", default="", help="Plain-English what-if steering prompt.")
    p_publish.add_argument("--entity", default="sensor.home_power", help="Source Home Assistant entity ID.")
    p_publish.add_argument("--model", default=None, help="Chronos-3 model ID override.")
    p_publish.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    p_publish.add_argument(
        "--inference-backend",
        choices=["torch", "onnx_int8"],
        default=None,
        help="Inference backend override (torch or onnx_int8).",
    )
    p_publish.add_argument(
        "--mpc-config",
        default=None,
        help="Path to JSON file matching MpcConfig to also publish the MPC schedule sensor.",
    )
    p_publish.add_argument("--live", action="store_true", help="Fetch live history from Home Assistant.")
    p_publish.set_defaults(func=_cmd_publish)

    p_bench = sub.add_parser("benchmark", help="Benchmark inference latency, steering delta, and calibration.")
    p_bench.add_argument("--horizon", type=int, default=48, help="Benchmark horizon in hours.")
    p_bench.add_argument("--model", default=None, help="Chronos-3 model ID override.")
    p_bench.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    p_bench.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
