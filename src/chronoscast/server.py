"""FastAPI server and REST API for ChronosCast."""

from __future__ import annotations

import asyncio
import contextlib
import csv
from email.parser import BytesParser
from email.policy import default as email_default_policy
import inspect
import io
import logging
import math
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

import httpx
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query, Request, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError
from starlette.datastructures import UploadFile

from chronoscast import __version__
from chronoscast.calibration import (
    CalibrationStore,
    normalize_step_minutes,
    run_real_chronos_backtest,
)
from chronoscast.config import Settings, get_settings, save_settings
from chronoscast.covariates import fetch_ha_calendar_events, fetch_weather_covariates
from chronoscast.forecaster import (
    OnnxRuntimeUnavailableError,
    get_forecaster,
    is_onnx_runtime_available,
)
from chronoscast.ingest_ha import (
    generate_demo_household_df,
    load_ha_history,
    load_ha_rest,
    load_ha_sqlite,
    parse_uploaded_csv_bytes_with_report,
    sanitize_meter_series,
)
from chronoscast.models import (
    AggregateSummary,
    BacktestRequest,
    BacktestResponse,
    CalibrationMetrics,
    CalibrationRunSummary,
    ConnectionTargetStatus,
    ConnectionTestRequest,
    ConnectionTestResult,
    DataQualityReport,
    EmhassMpcPayload,
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    HafoSensorPayload,
    MpcScheduleResult,
    OptimizeMpcRequest,
    PublishEmhassRequest,
    PublishHafoRequest,
    PublishMpcRequest,
    SavedScenario,
    SavedScenarioCreate,
    ScoreRunsResponse,
    SeriesPoint,
    SettingsUpdateRequest,
    StatementRecord,
    WeatherSummary,
)
from chronoscast.optimizer import (
    OptimizerUnavailableError,
    is_mpc_available,
    optimize_mpc_schedule,
)
from chronoscast.publishers import (
    build_emhass_payload,
    build_emhass_schedule_payload,
    build_ha_mpc_sensor_payload,
    build_hafo_payload,
    build_mqtt_mpc_payload,
    generate_ha_yaml_snippet,
    push_emhass_mpc,
    push_hafo_sensor,
)
from chronoscast.tariffs import (
    build_tariff_schedule,
    evaluate_tariff,
    extract_ha_pv_forecast,
    extract_ha_tariff_rates,
)

logger = logging.getLogger(__name__)

RESERVED_PORT = 8787
STATIC_DIR = Path(__file__).resolve().parent / "static"
AVAILABLE_MODELS: tuple[str, ...] = (
    "amazon/chronos-3-base",
    "amazon/chronos-3-small",
    "amazon/chronos-3-mini",
    "amazon/chronos-3-tiny",
)

ModelT = TypeVar("ModelT", bound=BaseModel)


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _cuda_vram_mb() -> float | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        total_bytes = torch.cuda.get_device_properties(0).total_memory
        return round(total_bytes / (1024.0 * 1024.0), 1)
    except Exception:
        return None


def _resolve_device_label(settings: Settings) -> str:
    if settings.device and settings.device != "auto":
        return settings.device
    return "cuda" if _cuda_available() else "cpu"


def _coerce_models(items: list[Any], model_cls: type[ModelT]) -> list[ModelT]:
    result: list[ModelT] = []
    for item in items:
        if isinstance(item, model_cls):
            result.append(item)
        elif isinstance(item, BaseModel):
            result.append(model_cls.model_validate(item.model_dump()))
        elif isinstance(item, dict):
            result.append(model_cls.model_validate(item))
    return result


def _df_to_series_points(df: pd.DataFrame, max_points: int = 336) -> list[SeriesPoint]:
    if df.empty:
        return []
    sliced = df.tail(max_points)
    points: list[SeriesPoint] = []
    for row in sliced.itertuples(index=False):
        ts = pd.Timestamp(getattr(row, "timestamp"))
        if ts.tzinfo is None:
            dt = ts.tz_localize("UTC").to_pydatetime()
        else:
            dt = ts.tz_convert("UTC").to_pydatetime()
        points.append(SeriesPoint(time=dt, value=round(float(getattr(row, "value")), 4)))
    return points


def _hafo_entity_for(source_entity: str) -> str:
    slug = source_entity.split(".")[-1].strip() or "home_power"
    return f"sensor.chronoscast_{slug}_forecast"


def _get_calibration_store(settings: Settings) -> CalibrationStore:
    data_dir = Path(settings.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    return CalibrationStore(data_dir / "calibration.db")


def _fetch_calibration_summary(
    store: CalibrationStore,
    limit: int,
    scored_only: bool,
) -> Any:
    sig = inspect.signature(store.get_summary)
    if "scored_only" in sig.parameters:
        return store.get_summary(limit=limit, scored_only=scored_only)
    return store.get_summary(limit=limit)


def _is_scored_run(run: CalibrationRunSummary) -> bool:
    return (
        run.mae is not None
        and run.rmse is not None
        and run.p10_p90_coverage is not None
        and run.skill_score is not None
    )


def get_calibration_summary_and_runs(
    store: CalibrationStore,
    history_df: pd.DataFrame | None = None,
    limit: int = 20,
    entity_id: str = "sensor.home_power",
    scored_only: bool = False,
) -> tuple[CalibrationMetrics | None, list[CalibrationRunSummary]]:
    """Normalize CalibrationStore.get_summary across list and tuple return forms."""
    raw = _fetch_calibration_summary(store, limit=limit, scored_only=scored_only)
    if isinstance(raw, tuple) and len(raw) == 2:
        summary, runs = raw
        if summary is None and history_df is not None and not history_df.empty:
            seeded = store.seed_demo_calibration(history_df)
            if isinstance(seeded, CalibrationMetrics):
                summary = seeded
            _, runs = _fetch_calibration_summary(
                store, limit=limit, scored_only=scored_only
            )
        coerced = list(runs)
        if scored_only:
            coerced = [r for r in coerced if _is_scored_run(r)]
        return summary, coerced

    runs = _coerce_models(
        list(raw) if isinstance(raw, list) else [], CalibrationRunSummary
    )
    scored = [r for r in runs if _is_scored_run(r)]
    if not scored and history_df is not None and not history_df.empty:
        seeded = store.seed_demo_calibration(history_df)
        if isinstance(seeded, CalibrationMetrics):
            post = _fetch_calibration_summary(
                store, limit=limit, scored_only=scored_only
            )
            post_runs = post[1] if isinstance(post, tuple) else post
            coerced_post = _coerce_models(list(post_runs), CalibrationRunSummary)
            if scored_only:
                coerced_post = [r for r in coerced_post if _is_scored_run(r)]
            return seeded, coerced_post
        post_raw = _fetch_calibration_summary(
            store, limit=limit, scored_only=scored_only
        )
        runs = _coerce_models(
            list(post_raw) if isinstance(post_raw, list) else list(seeded or []),
            CalibrationRunSummary,
        )
        scored = [r for r in runs if _is_scored_run(r)]

    if scored_only:
        runs = scored

    if not scored:
        return None, runs

    n = len(scored)
    mae = sum(float(r.mae) for r in scored) / n
    rmse = sum(float(r.rmse) for r in scored) / n
    cov = sum(float(r.p10_p90_coverage) for r in scored) / n
    skill = sum(float(r.skill_score) for r in scored) / n
    baseline_mae = mae / (1.0 - skill) if skill < 0.99 else mae
    summary = CalibrationMetrics(
        series_id=scored[0].entity_id or entity_id,
        horizon_hours=scored[0].horizon_hours,
        sample_count=n,
        mae=round(mae, 4),
        rmse=round(rmse, 4),
        bias=0.0,
        p10_p90_coverage=round(cov, 4),
        baseline_mae=round(baseline_mae, 4),
        skill_score=round(skill, 4),
    )
    return summary, runs


def _record_calibration_run(
    store: CalibrationStore,
    req: ForecastRequest,
    model_id: str,
    steered: list[ForecastPoint],
    history: list[SeriesPoint],
) -> None:
    """Invoke CalibrationStore.record_run defensively across minor signature variants."""
    try:
        sig = inspect.signature(store.record_run)
        params = sig.parameters
        candidates: dict[str, Any] = {
            "entity_id": req.entity_id,
            "model_id": model_id,
            "horizon_hours": req.horizon_hours,
            "scenario_text": req.scenario_text,
            "forecast": steered,
            "steered": steered,
            "history": history,
            "step_minutes": req.step_minutes,
        }
        kwargs = {k: v for k, v in candidates.items() if k in params}
        if kwargs:
            store.record_run(**kwargs)
        else:
            store.record_run(req.entity_id, model_id, req.horizon_hours, req.scenario_text)
    except Exception as exc:
        logger.debug("Skipping calibration run record: %s", exc)


def _apply_supervisor_defaults(settings: Settings) -> Settings:
    """Auto-wire Home Assistant Supervisor API credentials inside HAOS add-on containers."""
    supervisor_token = os.environ.get("SUPERVISOR_TOKEN", "").strip()
    if supervisor_token and not (settings.ha_url or "").strip():
        updates: dict[str, Any] = {"ha_url": "http://supervisor/core"}
        if not (settings.ha_token or "").strip():
            updates["ha_token"] = supervisor_token
        return settings.model_copy(update=updates)
    return settings


def _fetch_ha_entity_state(settings: Settings, entity_id: str) -> dict[str, Any] | None:
    """Fetch a Home Assistant entity state payload via REST API, returning None on error."""
    clean_entity = (entity_id or "").strip()
    if not (settings.ha_url and settings.ha_token and clean_entity):
        return None
    url = f"{settings.ha_url.rstrip('/')}/api/states/{clean_entity}"
    headers = {
        "Authorization": f"Bearer {settings.ha_token}",
        "Content-Type": "application/json",
    }
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(url, headers=headers)
            resp.raise_for_status()
            payload = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Failed to fetch HA entity %s: %s", clean_entity, exc)
        return None
    return payload if isinstance(payload, dict) else None


def fetch_ha_tariff_rates(
    settings: Settings,
    timestamps: list[str],
    timezone_name: str = "UTC",
) -> tuple[list[float] | None, str]:
    """Fetch live tariff rates from a configured Home Assistant sensor entity."""
    entity_id = (settings.ha_tariff_entity or "").strip()
    if not timestamps:
        return None, "profile"
    payload = _fetch_ha_entity_state(settings, entity_id)
    if payload is None:
        return None, "profile"

    rates = extract_ha_tariff_rates(payload, timestamps, timezone_name=timezone_name)
    if not rates:
        return None, "profile"
    return rates, f"ha_sensor:{entity_id}"


def fetch_ha_pv_forecast(
    settings: Settings,
    timestamps: list[str],
    timezone_name: str = "UTC",
) -> tuple[list[ForecastPoint] | None, str]:
    """Fetch external PV forecast points from a configured Home Assistant sensor entity."""
    entity_id = (settings.ha_pv_forecast_entity or "").strip()
    if not timestamps:
        return None, "chronos-3"
    payload = _fetch_ha_entity_state(settings, entity_id)
    if payload is None:
        return None, "chronos-3"

    points = extract_ha_pv_forecast(payload, timestamps, timezone_name=timezone_name)
    if not points:
        return None, "chronos-3"
    return points, f"ha_sensor:{entity_id}"


def _has_ha_actuals_source(settings: Settings) -> bool:
    has_rest = bool(settings.ha_url.strip() and settings.ha_token.strip())
    has_db = bool(settings.ha_db_path.strip() and Path(settings.ha_db_path).is_file())
    return has_rest or has_db


def _build_ha_actuals_fetcher(settings: Settings):
    def _fetch(
        entity_id: str,
        start_dt: datetime,
        end_dt: datetime,
        step_minutes: int = 60,
    ) -> list[SeriesPoint]:
        now_utc = datetime.now(timezone.utc)
        start_utc = (
            start_dt.replace(tzinfo=timezone.utc)
            if start_dt.tzinfo is None
            else start_dt.astimezone(timezone.utc)
        )
        end_utc = (
            end_dt.replace(tzinfo=timezone.utc)
            if end_dt.tzinfo is None
            else end_dt.astimezone(timezone.utc)
        )
        days = max(2, math.ceil((now_utc - start_utc).total_seconds() / 86400.0) + 1)
        resolved_step = normalize_step_minutes(step_minutes)

        df: pd.DataFrame | None = None
        if settings.ha_db_path.strip() and Path(settings.ha_db_path).is_file():
            try:
                df = load_ha_sqlite(
                    settings.ha_db_path,
                    entity_id=entity_id,
                    days=days,
                    step_minutes=resolved_step,
                )
            except Exception as exc:
                logger.debug("HA SQLite actuals lookup failed: %s", exc)
                df = None

        if (df is None or df.empty) and settings.ha_url.strip() and settings.ha_token.strip():
            try:
                df = load_ha_rest(
                    settings.ha_url,
                    settings.ha_token,
                    entity_id=entity_id,
                    days=days,
                    step_minutes=resolved_step,
                )
            except Exception as exc:
                logger.debug("HA REST actuals lookup failed: %s", exc)
                df = None

        if df is None or df.empty:
            return []

        points = _df_to_series_points(df, max_points=max(336, len(df)))
        margin_start = start_utc.timestamp() - 3600.0
        margin_end = end_utc.timestamp() + 3600.0
        return [
            pt
            for pt in points
            if margin_start <= pt.time.timestamp() <= margin_end
        ]

    return _fetch


def _resolve_uploaded_csv_path(
    csv_path: str | None,
    csv_upload_id: str | None,
    settings: Settings,
) -> tuple[str | None, DataQualityReport | None]:
    if csv_path is not None:
        return csv_path, None
    if not csv_upload_id:
        return None, None
    safe_id = Path(csv_upload_id).name
    if safe_id != csv_upload_id or not safe_id or any(c in safe_id for c in ("/", "\\", "..")):
        raise ValueError("Invalid csv_upload_id")
    uploads_dir = Path(settings.data_dir) / "uploads"
    candidate = uploads_dir / f"{safe_id}.csv"
    if not candidate.is_file():
        raise FileNotFoundError(f"Uploaded CSV '{csv_upload_id}' not found")
    quality: DataQualityReport | None = None
    quality_path = uploads_dir / f"{safe_id}.quality.json"
    if quality_path.is_file():
        try:
            quality = DataQualityReport.model_validate_json(
                quality_path.read_text(encoding="utf-8")
            )
        except Exception:
            quality = None
    return str(candidate), quality


def _load_history_and_quality(
    entity_id: str,
    settings: Settings,
    *,
    step_minutes: int,
    use_demo: bool,
    csv_path: str | None = None,
    csv_upload_id: str | None = None,
) -> tuple[pd.DataFrame, DataQualityReport]:
    resolved_csv, stored_quality = _resolve_uploaded_csv_path(
        csv_path, csv_upload_id, settings
    )
    if resolved_csv is not None:
        history_df = load_ha_history(
            entity_id,
            settings,
            days=14,
            step_minutes=step_minutes,
            use_demo=False,
            csv_path=resolved_csv,
        )
    else:
        history_df = load_ha_history(
            entity_id,
            settings,
            days=14,
            step_minutes=step_minutes,
            use_demo=use_demo,
        )

    if stored_quality is not None:
        return history_df, stored_quality
    cleaned_df, quality_report = sanitize_meter_series(
        history_df, step_minutes=step_minutes
    )
    return cleaned_df, quality_report


def _fetch_weather_for_history(
    history_df: pd.DataFrame,
    settings: Settings,
    *,
    horizon_hours: int,
    step_minutes: int,
    latitude: float | None = None,
    longitude: float | None = None,
) -> tuple[pd.DataFrame, WeatherSummary]:
    lat = latitude if latitude is not None else settings.open_meteo_lat
    lon = longitude if longitude is not None else settings.open_meteo_lon
    forecast_days = max(7, math.ceil(horizon_hours / 24))
    cache_dir = Path(settings.data_dir) / "weather_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    start_utc: datetime | None = None
    if not history_df.empty and "timestamp" in history_df.columns:
        first_ts = pd.Timestamp(history_df["timestamp"].iloc[0])
        if first_ts.tzinfo is None:
            start_utc = first_ts.tz_localize("UTC").to_pydatetime()
        else:
            start_utc = first_ts.tz_convert("UTC").to_pydatetime()

    weather_df, weather_raw = fetch_weather_covariates(
        lat=lat,
        lon=lon,
        past_days=14,
        forecast_days=forecast_days,
        step_minutes=step_minutes,
        cache_dir=cache_dir,
        start_utc=start_utc,
    )
    weather_summary = (
        weather_raw
        if isinstance(weather_raw, WeatherSummary)
        else WeatherSummary.model_validate(weather_raw)
    )
    return weather_df, weather_summary


def _expected_future_timestamps(
    history_df: pd.DataFrame,
    prediction_length: int,
    step_minutes: int,
) -> list[str]:
    if history_df.empty:
        return []
    last_ts = pd.Timestamp(history_df["timestamp"].max())
    if last_ts.tzinfo is not None:
        last_ts = last_ts.tz_convert("UTC").tz_localize(None)
    freq = "1h" if step_minutes == 60 else f"{step_minutes}min"
    future_idx = pd.date_range(
        start=last_ts + pd.Timedelta(minutes=step_minutes),
        periods=prediction_length,
        freq=freq,
    )
    return [pd.Timestamp(ts).tz_localize("UTC").isoformat() for ts in future_idx]


def run_forecast_pipeline(
    req: ForecastRequest,
    settings: Settings,
    csv_path: str | None = None,
) -> ForecastResponse:
    """Execute end-to-end history, weather, Chronos-3 forecast, tariffs, and payload assembly."""
    history_df, data_quality = _load_history_and_quality(
        req.entity_id,
        settings,
        step_minutes=req.step_minutes,
        use_demo=req.use_demo,
        csv_path=csv_path,
        csv_upload_id=req.csv_upload_id,
    )

    weather_df, weather_summary = _fetch_weather_for_history(
        history_df,
        settings,
        horizon_hours=req.horizon_hours,
        step_minutes=req.step_minutes,
        latitude=req.latitude,
        longitude=req.longitude,
    )

    if req.calendar_events:
        calendar_events = list(req.calendar_events)
    elif not req.use_demo and settings.ha_url and settings.ha_token:
        calendar_events = fetch_ha_calendar_events(settings, hours_ahead=req.horizon_hours)
    else:
        calendar_events = []

    cal_store = _get_calibration_store(settings)
    try:
        cal_summary, _ = get_calibration_summary_and_runs(
            cal_store,
            history_df=history_df,
            limit=20,
            entity_id=req.entity_id,
            scored_only=True,
        )
    except Exception as exc:
        logger.debug("Calibration lookup/seed skipped: %s", exc)
        cal_summary = None

    conformal_margin = 0.0
    if req.conformal_calibrate:
        try:
            conformal_margin = float(cal_store.compute_conformal_margin(req.entity_id))
        except Exception as exc:
            logger.debug("Conformal margin lookup skipped: %s", exc)
            conformal_margin = 0.0

    tz_name = (req.timezone or settings.timezone or "UTC").strip() or "UTC"
    prediction_length = max(1, int(round(req.horizon_hours * 60 / req.step_minutes)))
    expected_timestamps = _expected_future_timestamps(
        history_df, prediction_length, req.step_minutes
    )

    effective_pv_entity = (
        req.ha_pv_forecast_entity
        if req.ha_pv_forecast_entity is not None
        else settings.ha_pv_forecast_entity
    ).strip()
    pv_settings = (
        settings.model_copy(update={"ha_pv_forecast_entity": effective_pv_entity})
        if effective_pv_entity != (settings.ha_pv_forecast_entity or "").strip()
        else settings
    )
    external_pv, pv_source = fetch_ha_pv_forecast(
        pv_settings, expected_timestamps, tz_name
    )

    pv_history_df: pd.DataFrame | None = None
    if external_pv is None and req.pv_entity_id:
        if req.use_demo:
            demo_df = generate_demo_household_df(
                days=14,
                step_minutes=req.step_minutes,
                include_pv=True,
            )
            if "pv_kw" in demo_df.columns:
                pv_history_df = demo_df[["timestamp", "pv_kw"]].rename(
                    columns={"pv_kw": "value"}
                )
                if len(pv_history_df) == len(history_df) and not history_df.empty:
                    pv_history_df = pv_history_df.copy()
                    pv_history_df["timestamp"] = history_df["timestamp"].values
        else:
            try:
                pv_history_df = load_ha_history(
                    req.pv_entity_id,
                    settings,
                    days=14,
                    step_minutes=req.step_minutes,
                    use_demo=False,
                )
            except Exception as exc:
                logger.warning("Could not load PV history for %s: %s", req.pv_entity_id, exc)
                pv_history_df = None

    forecaster = get_forecaster(settings)
    result = forecaster.forecast(
        history_df=history_df,
        weather_df=weather_df,
        prediction_length=prediction_length,
        step_minutes=req.step_minutes,
        scenario_text=req.scenario_text,
        calendar_events=calendar_events,
        model_id=req.model_id,
        include_quantiles=req.include_quantiles,
        tariff_per_kwh=req.tariff_per_kwh,
        pv_history_df=pv_history_df,
        pv_dampening=req.pv_dampening,
        conformal_margin=conformal_margin,
        inference_backend=req.inference_backend,
    )

    model_id = str(result.get("model_id") or req.model_id or settings.model_id)
    device = str(result.get("device") or _resolve_device_label(settings))
    inference_backend = str(result.get("inference_backend") or settings.inference_backend or "torch")
    inference_seconds = float(result.get("inference_seconds") or 0.0)
    raw_vram = result.get("vram_mb")
    vram_mb = float(raw_vram) if raw_vram is not None else None
    pv_dampening = float(result.get("pv_dampening", req.pv_dampening))
    conformal_applied = bool(result.get("conformal_applied", False))

    baseline = _coerce_models(result.get("baseline") or [], ForecastPoint)
    steered = _coerce_models(result.get("steered") or [], ForecastPoint)
    pv_forecast = (
        external_pv
        if external_pv is not None
        else _coerce_models(result.get("pv_forecast") or [], ForecastPoint)
    )
    statements = _coerce_models(result.get("statements") or [], StatementRecord)
    aggregates = _coerce_models(result.get("aggregates") or [], AggregateSummary)
    history = _df_to_series_points(history_df)

    timestamps = [p.time for p in steered]
    ha_rates, tariff_source = fetch_ha_tariff_rates(settings, timestamps, tz_name)
    if ha_rates is None and req.tariff_profile == "custom" and req.custom_rates:
        tariff_source = "custom"

    tariff_slots = build_tariff_schedule(
        timestamps=timestamps,
        profile=req.tariff_profile,
        base_rate=req.tariff_per_kwh,
        export_rate=req.export_tariff_per_kwh,
        custom_rates=req.custom_rates,
        ha_rates=ha_rates,
        timezone=tz_name,
    )
    tariff_summary = evaluate_tariff(
        steered_load=steered,
        baseline_load=baseline,
        pv_forecast=pv_forecast,
        slots=tariff_slots,
        step_minutes=req.step_minutes,
        standing_charge_per_day=req.standing_charge_per_day,
        currency=settings.currency,
        flat_rate=req.tariff_per_kwh,
        profile=req.tariff_profile,
        timezone=tz_name,
        source=tariff_source,
    )

    mpc_schedule: MpcScheduleResult | None = None
    if req.mpc_config is not None:
        mpc_schedule = optimize_mpc_schedule(
            load_forecast=steered,
            pv_forecast=pv_forecast or None,
            tariff_slots=tariff_slots,
            step_minutes=req.step_minutes,
            config=req.mpc_config,
            currency=settings.currency,
        )

    hafo_payload = build_hafo_payload(
        entity_id=_hafo_entity_for(req.entity_id),
        source_entity=req.entity_id,
        forecast=steered,
        tariff_summary=tariff_summary,
        mpc_schedule=mpc_schedule,
    )
    emhass_payload = build_emhass_payload(
        load_forecast=steered,
        pv_forecast=pv_forecast or None,
        tariff_slots=tariff_slots,
    )

    _record_calibration_run(cal_store, req, model_id, steered, history)

    return ForecastResponse(
        entity_id=req.entity_id,
        model_id=model_id,
        device=device,
        inference_backend=inference_backend,
        inference_seconds=round(inference_seconds, 4),
        step_minutes=req.step_minutes,
        horizon_hours=req.horizon_hours,
        history=history,
        baseline=baseline,
        steered=steered,
        pv_forecast=pv_forecast,
        pv_source=pv_source,
        data_quality=data_quality,
        statements=statements,
        aggregates=aggregates,
        tariff=tariff_summary,
        weather=weather_summary,
        hafo_payload=hafo_payload,
        emhass_payload=emhass_payload,
        mpc_schedule=mpc_schedule,
        calibration=(
            cal_summary
            if cal_summary is None or isinstance(cal_summary, CalibrationMetrics)
            else CalibrationMetrics.model_validate(cal_summary)
        ),
        vram_mb=vram_mb,
        pv_dampening=pv_dampening,
        conformal_applied=conformal_applied,
    )


async def _auto_publish_loop(settings: Settings) -> None:
    """Periodic background publisher enabled only when CHRONOSCAST_AUTO_PUBLISH=1."""
    interval_seconds = max(60, int(settings.publish_interval_minutes) * 60)
    while True:
        try:
            use_demo = not (settings.ha_url and settings.ha_token)
            req = ForecastRequest(
                horizon_hours=48,
                use_demo=use_demo,
                tariff_per_kwh=settings.tariff_per_kwh,
                tariff_profile=settings.tariff_profile,
                export_tariff_per_kwh=settings.export_tariff_per_kwh,
                standing_charge_per_day=settings.standing_charge_per_day,
                pv_dampening=settings.pv_dampening,
                conformal_calibrate=settings.conformal_calibrate,
                timezone=settings.timezone,
            )
            response = await asyncio.to_thread(run_forecast_pipeline, req, settings)
            if _has_ha_actuals_source(settings):
                cal_store = _get_calibration_store(settings)
                fetcher = _build_ha_actuals_fetcher(settings)
                await asyncio.to_thread(cal_store.auto_score_pending_runs, fetcher, 10)
            if settings.ha_url and settings.ha_token:
                await asyncio.to_thread(
                    push_hafo_sensor,
                    response.hafo_payload,
                    settings.ha_url,
                    settings.ha_token,
                )
            if settings.emhass_url:
                await asyncio.to_thread(
                    push_emhass_mpc,
                    response.emhass_payload,
                    settings.emhass_url,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Auto-publish cycle failed: %s", exc)
        await asyncio.sleep(interval_seconds)


def _probe_http_target(
    name: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    not_configured_detail: str = "",
) -> ConnectionTargetStatus:
    """Probe an external HTTP target and measure latency without raising."""
    clean_url = url.strip()
    if not clean_url:
        return ConnectionTargetStatus(
            name=name,
            ok=False,
            status="not_configured",
            latency_ms=None,
            detail=not_configured_detail or f"{name} URL is not configured",
        )
    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(clean_url, headers=headers, params=params)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ok = 200 <= resp.status_code < 300
        return ConnectionTargetStatus(
            name=name,
            ok=ok,
            status="connected" if ok else f"http_{resp.status_code}",
            latency_ms=latency_ms,
            detail=f"HTTP {resp.status_code}",
        )
    except httpx.HTTPError as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ConnectionTargetStatus(
            name=name,
            ok=False,
            status="unreachable",
            latency_ms=latency_ms,
            detail=str(exc),
        )


def _parse_multipart_fallback(
    content_type: str,
    body: bytes,
) -> tuple[bytes, str, int]:
    """Parse multipart/form-data without requiring python-multipart."""
    raw_msg = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
        + body
    )
    msg = BytesParser(policy=email_default_policy).parsebytes(raw_msg)
    if not msg.is_multipart():
        raise HTTPException(status_code=400, detail="Invalid multipart/form-data payload.")

    file_bytes: bytes | None = None
    filename = "upload.csv"
    step_minutes = 60

    for part in msg.iter_parts():
        field_name = part.get_param("name", header="content-disposition")
        payload = part.get_payload(decode=True)
        if field_name == "file" and payload is not None:
            file_bytes = payload
            part_filename = part.get_filename()
            if part_filename:
                filename = part_filename
        elif field_name == "step_minutes" and payload is not None:
            try:
                step_minutes = int(payload.decode("utf-8").strip())
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Invalid step_minutes") from exc

    if file_bytes is None:
        raise HTTPException(
            status_code=400,
            detail="Multipart request must include a 'file' upload field.",
        )
    return file_bytes, filename, step_minutes


def _build_forecast_csv(forecast_resp: ForecastResponse) -> str:
    """Serialize ForecastResponse curves and tariff slots into RFC-4180 CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(
        [
            "timestamp",
            "baseline_kw",
            "p10_kw",
            "p25_kw",
            "p50_kw",
            "p75_kw",
            "p90_kw",
            "pv_kw",
            "net_grid_kw",
            "import_rate",
            "tier",
        ]
    )
    slots = forecast_resp.tariff.slots if forecast_resp.tariff else []
    for idx, pt in enumerate(forecast_resp.steered):
        base_kw = (
            forecast_resp.baseline[idx].p50
            if idx < len(forecast_resp.baseline)
            else pt.p50
        )
        p25_val = pt.p25 if pt.p25 is not None else round((pt.p10 + pt.p50) / 2.0, 4)
        p75_val = pt.p75 if pt.p75 is not None else round((pt.p50 + pt.p90) / 2.0, 4)
        pv_kw = (
            forecast_resp.pv_forecast[idx].p50
            if idx < len(forecast_resp.pv_forecast)
            else 0.0
        )
        net_grid_kw = round(pt.p50 - pv_kw, 4)
        slot = slots[idx] if idx < len(slots) else None
        import_rate = slot.import_rate if slot else 0.0
        tier = slot.tier if slot else "standard"
        writer.writerow(
            [
                pt.time,
                round(base_kw, 4),
                round(pt.p10, 4),
                round(p25_val, 4),
                round(pt.p50, 4),
                round(p75_val, 4),
                round(pt.p90, 4),
                round(pv_kw, 4),
                net_grid_kw,
                round(import_rate, 4),
                tier,
            ]
        )
    return buf.getvalue()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    resolved_settings = _apply_supervisor_defaults(settings or get_settings())
    if resolved_settings.port == RESERVED_PORT:
        raise ValueError(
            f"Port {RESERVED_PORT} is reserved for claude-phone. Use port 8790 or another port."
        )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        task: asyncio.Task[None] | None = None
        if os.environ.get("CHRONOSCAST_AUTO_PUBLISH") == "1":
            task = asyncio.create_task(_auto_publish_loop(application.state.settings))
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    application = FastAPI(
        title="ChronosCast",
        version=__version__,
        description="Local Chronos-3 text-steered household load, solar, and tariff forecaster.",
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.demo_cache = None

    @application.middleware("http")
    async def ingress_prefix_middleware(request: Request, call_next):
        ingress_path = (request.headers.get("x-ingress-path") or "").strip().rstrip("/")
        if ingress_path:
            request.scope["root_path"] = ingress_path
            raw_path = request.scope.get("path", "")
            if raw_path == ingress_path or raw_path.startswith(f"{ingress_path}/"):
                stripped = raw_path[len(ingress_path) :] or "/"
                request.scope["path"] = stripped
                request.scope["raw_path"] = stripped.encode("utf-8")
        return await call_next(request)

    @application.get("/api/health")
    def get_health() -> dict[str, Any]:
        cfg: Settings = application.state.settings
        cuda_ok = _cuda_available()
        return {
            "status": "ok",
            "version": __version__,
            "model_id": cfg.model_id,
            "device": _resolve_device_label(cfg),
            "hardware_mode": "cuda" if cuda_ok else "cpu",
            "cuda_available": cuda_ok,
            "vram_mb": _cuda_vram_mb(),
            "available_models": list(AVAILABLE_MODELS),
            "tariff_profile": cfg.tariff_profile,
            "timezone": cfg.timezone,
            "ha_tariff_entity": cfg.ha_tariff_entity,
            "ha_pv_forecast_entity": cfg.ha_pv_forecast_entity,
            "inference_backend": cfg.inference_backend,
            "mpc_available": is_mpc_available(),
            "onnx_available": is_onnx_runtime_available(),
            "port": cfg.port,
        }

    @application.get("/api/demo", response_model=ForecastResponse)
    def get_demo(refresh: bool = Query(default=False)) -> ForecastResponse:
        if application.state.demo_cache is not None and not refresh:
            return application.state.demo_cache
        cfg: Settings = application.state.settings
        demo_req = ForecastRequest(
            horizon_hours=48,
            use_demo=True,
            tariff_per_kwh=cfg.tariff_per_kwh,
            tariff_profile=cfg.tariff_profile,
            export_tariff_per_kwh=cfg.export_tariff_per_kwh,
            standing_charge_per_day=cfg.standing_charge_per_day,
            pv_dampening=cfg.pv_dampening,
            conformal_calibrate=cfg.conformal_calibrate,
            timezone=cfg.timezone,
        )
        response = run_forecast_pipeline(demo_req, cfg)
        application.state.demo_cache = response
        return response

    @application.post("/api/forecast", response_model=ForecastResponse)
    def post_forecast(req: ForecastRequest) -> ForecastResponse:
        cfg: Settings = application.state.settings
        try:
            return run_forecast_pipeline(req, cfg)
        except (OptimizerUnavailableError, OnnxRuntimeUnavailableError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/optimize/mpc")
    def post_optimize_mpc(req: OptimizeMpcRequest) -> dict[str, Any]:
        cfg: Settings = application.state.settings
        try:
            if req.load_forecast:
                load_fc = req.load_forecast
                pv_fc = req.pv_forecast or None
                step_minutes = req.step_minutes
                tariff_slots = req.tariff_slots or build_tariff_schedule(
                    timestamps=[p.time for p in load_fc],
                    profile=req.tariff_profile,
                    base_rate=req.tariff_per_kwh,
                    export_rate=req.export_tariff_per_kwh,
                    custom_rates=req.custom_rates,
                    timezone=req.timezone or cfg.timezone,
                )
            elif req.forecast_request is not None:
                fc_req = req.forecast_request.model_copy(update={"mpc_config": None})
                fc_resp = run_forecast_pipeline(fc_req, cfg)
                load_fc = fc_resp.steered
                pv_fc = fc_resp.pv_forecast or None
                step_minutes = fc_resp.step_minutes
                tariff_slots = fc_resp.tariff.slots if fc_resp.tariff else []
            else:
                raise ValueError("Provide either load_forecast or forecast_request.")

            schedule = optimize_mpc_schedule(
                load_forecast=load_fc,
                pv_forecast=pv_fc,
                tariff_slots=tariff_slots,
                step_minutes=step_minutes,
                config=req.mpc_config,
                currency=req.currency or cfg.currency,
            )
        except (OptimizerUnavailableError, OnnxRuntimeUnavailableError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "schedule": schedule.model_dump(),
            "ha_sensor_payload": build_ha_mpc_sensor_payload(schedule).model_dump(),
            "mqtt_payload": build_mqtt_mpc_payload(schedule),
            "emhass_schedule": build_emhass_schedule_payload(schedule, scale_to_watts=True),
        }

    @application.get("/api/calibration")
    def get_calibration(
        limit: int = Query(default=20, ge=1, le=200),
        entity_id: str = Query(default="sensor.home_power"),
    ) -> dict[str, Any]:
        cfg: Settings = application.state.settings
        store = _get_calibration_store(cfg)
        summary, runs = get_calibration_summary_and_runs(
            store, limit=limit, entity_id=entity_id, scored_only=True
        )
        if summary is None or not runs:
            demo_history = load_ha_history(
                entity_id,
                cfg,
                days=14,
                step_minutes=60,
                use_demo=True,
            )
            summary, runs = get_calibration_summary_and_runs(
                store,
                history_df=demo_history,
                limit=limit,
                entity_id=entity_id,
                scored_only=True,
            )
        return {
            "summary": summary.model_dump() if summary else None,
            "runs": [
                r.model_dump() if isinstance(r, BaseModel) else r
                for r in runs
            ],
            "hourly_profile": store.hourly_error_profile(entity_id),
        }

    @application.post("/api/calibration/score", response_model=ScoreRunsResponse)
    def score_calibration_runs() -> ScoreRunsResponse:
        cfg: Settings = application.state.settings
        store = _get_calibration_store(cfg)
        if not _has_ha_actuals_source(cfg):
            _, pending_count = store.auto_score_pending_runs(
                lambda *_args: [],
                max_runs=0,
            )
            summary, _ = get_calibration_summary_and_runs(
                store, limit=20, scored_only=True
            )
            return ScoreRunsResponse(
                scored_count=0,
                pending_count=pending_count,
                detail=(
                    "Configure Home Assistant URL/token or Recorder DB in Settings "
                    "to score live runs against realized actuals."
                ),
                summary=summary,
            )

        fetcher = _build_ha_actuals_fetcher(cfg)
        scored_count, pending_count = store.auto_score_pending_runs(
            fetcher, max_runs=10
        )
        summary, _ = get_calibration_summary_and_runs(
            store, limit=20, scored_only=True
        )
        if scored_count > 0:
            detail = f"Scored {scored_count} realized forecast run(s); {pending_count} pending."
        elif pending_count > 0:
            detail = (
                f"0 runs eligible for scoring yet ({pending_count} pending "
                "horizon completion or actuals)."
            )
        else:
            detail = "All live forecast runs are scored."
        return ScoreRunsResponse(
            scored_count=scored_count,
            pending_count=pending_count,
            detail=detail,
            summary=summary,
        )

    @application.post("/api/calibration/backtest", response_model=BacktestResponse)
    def run_calibration_backtest(
        req: BacktestRequest = Body(default_factory=BacktestRequest),
    ) -> BacktestResponse:
        cfg: Settings = application.state.settings
        t0 = time.perf_counter()
        try:
            history_df, _ = _load_history_and_quality(
                req.entity_id,
                cfg,
                step_minutes=req.step_minutes,
                use_demo=req.use_demo,
                csv_upload_id=req.csv_upload_id,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        weather_df, _ = _fetch_weather_for_history(
            history_df,
            cfg,
            horizon_hours=req.horizon_hours,
            step_minutes=req.step_minutes,
        )
        store = _get_calibration_store(cfg)
        forecaster = get_forecaster(cfg)
        runs_scored, resolved_model, resolved_device, summary, runs = (
            run_real_chronos_backtest(
                store,
                forecaster,
                history_df,
                weather_df,
                entity_id=req.entity_id,
                model_id=req.model_id,
                windows=req.windows,
                horizon_hours=req.horizon_hours,
                step_minutes=req.step_minutes,
            )
        )
        return BacktestResponse(
            runs_scored=runs_scored,
            model_id=resolved_model,
            device=resolved_device,
            elapsed_seconds=round(time.perf_counter() - t0, 4),
            summary=summary,
            runs=runs,
        )

    @application.get("/api/scenarios", response_model=list[SavedScenario])
    def list_scenarios() -> list[SavedScenario]:
        store = _get_calibration_store(application.state.settings)
        return store.list_scenarios()

    @application.post("/api/scenarios", response_model=SavedScenario)
    def create_scenario(req: SavedScenarioCreate) -> SavedScenario:
        if not req.name.strip() or not req.scenario_text.strip():
            raise HTTPException(
                status_code=400,
                detail="Both scenario name and scenario_text must be non-empty.",
            )
        store = _get_calibration_store(application.state.settings)
        return store.create_scenario(req)

    @application.delete("/api/scenarios/{scenario_id}")
    def delete_scenario(scenario_id: int) -> dict[str, Any]:
        store = _get_calibration_store(application.state.settings)
        deleted = store.delete_scenario(scenario_id)
        if not deleted:
            raise HTTPException(
                status_code=404,
                detail=f"Saved scenario {scenario_id} not found.",
            )
        return {"status": "deleted", "id": scenario_id}

    @application.get("/api/settings")
    def get_runtime_settings() -> dict[str, Any]:
        cfg: Settings = application.state.settings
        return cfg.model_dump(mode="json")

    @application.put("/api/settings")
    def update_runtime_settings(req: SettingsUpdateRequest) -> dict[str, Any]:
        if req.port == RESERVED_PORT:
            raise HTTPException(
                status_code=400,
                detail=f"Port {RESERVED_PORT} is reserved for claude-phone. Use port 8790 or another port.",
            )
        cfg: Settings = application.state.settings
        updates = req.model_dump(exclude_none=True)
        if "data_dir" in updates:
            updates["data_dir"] = Path(updates["data_dir"])
        try:
            merged = cfg.model_dump()
            merged.update(updates)
            updated = Settings(**merged)
            save_settings(updated)
        except (ValidationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        application.state.settings = updated
        application.state.demo_cache = None
        return updated.model_dump(mode="json")

    @application.post("/api/connections/test", response_model=ConnectionTestResult)
    def test_connections(
        req: ConnectionTestRequest | None = Body(default=None),
    ) -> ConnectionTestResult:
        cfg: Settings = application.state.settings
        params_req = req or ConnectionTestRequest()

        ha_url = (
            params_req.ha_url if params_req.ha_url is not None else cfg.ha_url
        ).strip().rstrip("/")
        ha_token = (
            params_req.ha_token if params_req.ha_token is not None else cfg.ha_token
        ).strip()
        emhass_url = (
            params_req.emhass_url if params_req.emhass_url is not None else cfg.emhass_url
        ).strip().rstrip("/")
        ollama_url = (
            params_req.ollama_url if params_req.ollama_url is not None else cfg.ollama_url
        ).strip().rstrip("/")

        ha_headers = (
            {"Authorization": f"Bearer {ha_token}", "Content-Type": "application/json"}
            if ha_token
            else None
        )
        targets = [
            _probe_http_target(
                "home_assistant",
                f"{ha_url}/api/" if ha_url else "",
                headers=ha_headers,
                not_configured_detail="Home Assistant URL not configured",
            ),
            _probe_http_target(
                "emhass",
                f"{emhass_url}/" if emhass_url else "",
                not_configured_detail="EMHASS URL not configured",
            ),
            (
                _probe_http_target(
                    "open_meteo",
                    "https://api.open-meteo.com/v1/forecast",
                    params={
                        "latitude": cfg.open_meteo_lat,
                        "longitude": cfg.open_meteo_lon,
                        "hourly": "temperature_2m",
                        "forecast_days": 1,
                    },
                )
                if params_req.test_open_meteo
                else ConnectionTargetStatus(
                    name="open_meteo",
                    ok=True,
                    status="skipped",
                    detail="Skipped by request",
                )
            ),
            _probe_http_target(
                "ollama",
                f"{ollama_url}/api/tags" if ollama_url else "",
                not_configured_detail="Ollama URL not configured",
            ),
        ]
        return ConnectionTestResult(targets=targets)

    @application.post("/api/upload-csv")
    async def upload_csv(request: Request) -> dict[str, Any]:
        cfg: Settings = application.state.settings
        content_type = request.headers.get("content-type", "").lower()
        filename = "upload.csv"
        step_minutes = 60

        if "multipart/form-data" in content_type:
            try:
                form = await request.form()
                file_item = form.get("file")
                if not isinstance(file_item, UploadFile):
                    raise HTTPException(
                        status_code=400,
                        detail="Multipart request must include a 'file' upload field.",
                    )
                filename = file_item.filename or filename
                raw_bytes = await file_item.read()
                raw_step = form.get("step_minutes")
                if raw_step is not None:
                    try:
                        step_minutes = int(str(raw_step))
                    except ValueError as exc:
                        raise HTTPException(status_code=400, detail="Invalid step_minutes") from exc
            except (AssertionError, RuntimeError):
                raw_body = await request.body()
                raw_bytes, filename, step_minutes = _parse_multipart_fallback(
                    request.headers.get("content-type", ""),
                    raw_body,
                )
        else:
            try:
                body = await request.json()
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail="Expected multipart file or JSON {filename, content}.",
                ) from exc
            if not isinstance(body, dict) or body.get("content") is None:
                raise HTTPException(
                    status_code=400,
                    detail="JSON payload must include 'content'.",
                )
            filename = str(body.get("filename") or filename)
            raw_bytes = str(body["content"]).encode("utf-8")
            if body.get("step_minutes") is not None:
                try:
                    step_minutes = int(body["step_minutes"])
                except (TypeError, ValueError) as exc:
                    raise HTTPException(status_code=400, detail="Invalid step_minutes") from exc

        try:
            parsed_df, data_quality = parse_uploaded_csv_bytes_with_report(
                raw_bytes, step_minutes=step_minutes
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        upload_id = uuid.uuid4().hex[:12]
        uploads_dir = Path(cfg.data_dir) / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        target_path = uploads_dir / f"{upload_id}.csv"
        out_df = parsed_df[["timestamp", "value"]].copy()
        out_df["timestamp"] = pd.to_datetime(out_df["timestamp"]).dt.tz_localize("UTC").dt.strftime(
            "%Y-%m-%dT%H:%M:%S+00:00"
        )
        out_df.to_csv(target_path, index=False)
        (uploads_dir / f"{upload_id}.quality.json").write_text(
            data_quality.model_dump_json(), encoding="utf-8"
        )

        start_iso = pd.Timestamp(parsed_df["timestamp"].iloc[0]).tz_localize("UTC").isoformat()
        end_iso = pd.Timestamp(parsed_df["timestamp"].iloc[-1]).tz_localize("UTC").isoformat()
        return {
            "upload_id": upload_id,
            "filename": Path(filename).name,
            "rows": int(len(parsed_df)),
            "start": start_iso,
            "end": end_iso,
            "mean_kw": round(float(parsed_df["value"].mean()), 4),
            "peak_kw": round(float(parsed_df["value"].max()), 4),
            "data_quality": data_quality.model_dump(),
        }

    @application.post("/api/export/csv")
    def export_csv(payload: dict[str, Any] = Body(...)) -> Response:
        cfg: Settings = application.state.settings
        try:
            if "steered" in payload and "baseline" in payload:
                forecast_resp = ForecastResponse.model_validate(payload)
            else:
                req = ForecastRequest.model_validate(payload)
                forecast_resp = run_forecast_pipeline(req, cfg)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        csv_text = _build_forecast_csv(forecast_resp)
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="chronoscast-forecast.csv"'
            },
        )

    @application.get("/api/ha-snippet")
    def get_ha_snippet(
        request: Request,
        worker_url: str = Query(default=""),
        entity_id: str = Query(default="sensor.home_power"),
        emhass_url: str = Query(default=""),
    ) -> dict[str, str]:
        cfg: Settings = application.state.settings
        resolved_worker = (
            worker_url.strip().rstrip("/")
            or (
                f"{request.url.scheme}://{request.url.netloc}"
                if request.url.netloc
                else ""
            )
            or f"http://{cfg.host}:{cfg.port}"
        )
        resolved_emhass = emhass_url.strip().rstrip("/") or cfg.emhass_url
        yaml_text = generate_ha_yaml_snippet(
            worker_url=resolved_worker,
            entity_id=entity_id,
            emhass_url=resolved_emhass,
        )
        return {"yaml": yaml_text}

    def _publish_ha_sensor(
        payload: HafoSensorPayload,
        ha_url_override: str | None,
        ha_token_override: str | None,
        label: str,
    ) -> dict[str, Any]:
        cfg: Settings = application.state.settings
        ha_url = (ha_url_override or cfg.ha_url or "").strip()
        ha_token = (ha_token_override or cfg.ha_token or "").strip()
        if not ha_url or not ha_token:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Home Assistant URL and long-lived token are required. "
                    "Provide ha_url and ha_token or set CHRONOSCAST_HA_URL and CHRONOSCAST_HA_TOKEN."
                ),
            )
        try:
            ha_response = push_hafo_sensor(payload, ha_url, ha_token)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Failed to push {label} to Home Assistant: {exc}",
            ) from exc
        return {
            "status": "published",
            "entity_id": payload.entity_id,
            "state": payload.state,
            "ha_response": ha_response,
        }

    @application.post("/api/publish/hafo")
    def publish_hafo(req: PublishHafoRequest) -> dict[str, Any]:
        payload = build_hafo_payload(
            entity_id=req.entity_id,
            source_entity=req.source_entity,
            forecast=req.forecast,
            tariff_summary=req.tariff_summary,
            mpc_schedule=req.mpc_schedule,
        )
        return _publish_ha_sensor(payload, req.ha_url, req.ha_token, "HAFO sensor")

    @application.post("/api/publish/mpc")
    def publish_mpc(req: PublishMpcRequest) -> dict[str, Any]:
        payload = build_ha_mpc_sensor_payload(
            schedule=req.schedule,
            entity_id=req.entity_id,
        )
        return _publish_ha_sensor(payload, req.ha_url, req.ha_token, "MPC sensor")

    @application.post("/api/publish/emhass")
    def publish_emhass(req: PublishEmhassRequest) -> dict[str, Any]:
        cfg: Settings = application.state.settings
        emhass_url = (req.emhass_url or cfg.emhass_url or "").strip()
        if not emhass_url:
            raise HTTPException(
                status_code=400,
                detail=(
                    "EMHASS URL is required. "
                    "Provide emhass_url or set CHRONOSCAST_EMHASS_URL."
                ),
            )
        payload = EmhassMpcPayload(
            load_power_forecast=req.load_power_forecast,
            pv_power_forecast=req.pv_power_forecast,
            prediction_horizon=req.prediction_horizon,
            soc_init=req.soc_init,
            soc_final=req.soc_final,
            load_cost_forecast=list(req.load_cost_forecast or []),
            prod_price_forecast=list(req.prod_price_forecast or []),
        )
        try:
            emhass_response = push_emhass_mpc(payload, emhass_url)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Failed to push MPC forecast to EMHASS: {exc}",
            ) from exc
        return {
            "status": "published",
            "prediction_horizon": payload.prediction_horizon,
            "emhass_response": emhass_response,
        }

    if STATIC_DIR.is_dir():
        application.mount(
            "/",
            StaticFiles(directory=str(STATIC_DIR), html=True),
            name="static",
        )

    return application


app = create_app()
