"""FastAPI server and REST API for ChronosCast."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import math
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from chronoscast import __version__
from chronoscast.calibration import CalibrationStore
from chronoscast.config import Settings, get_settings
from chronoscast.covariates import fetch_ha_calendar_events, fetch_weather_covariates
from chronoscast.forecaster import get_forecaster
from chronoscast.ingest_ha import generate_demo_household_df, load_ha_history
from chronoscast.models import (
    AggregateSummary,
    CalibrationMetrics,
    CalibrationRunSummary,
    EmhassMpcPayload,
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    PublishEmhassRequest,
    PublishHafoRequest,
    SeriesPoint,
    StatementRecord,
    WeatherSummary,
)
from chronoscast.publishers import (
    build_emhass_payload,
    build_hafo_payload,
    push_emhass_mpc,
    push_hafo_sensor,
)

logger = logging.getLogger(__name__)

RESERVED_PORT = 8787
STATIC_DIR = Path(__file__).resolve().parent / "static"

ModelT = TypeVar("ModelT", bound=BaseModel)


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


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


def get_calibration_summary_and_runs(
    store: CalibrationStore,
    history_df: pd.DataFrame | None = None,
    limit: int = 20,
    entity_id: str = "sensor.home_power",
) -> tuple[CalibrationMetrics | None, list[CalibrationRunSummary]]:
    """Normalize CalibrationStore.get_summary across list and tuple return forms."""
    raw = store.get_summary(limit=limit)
    if isinstance(raw, tuple) and len(raw) == 2:
        summary, runs = raw
        if summary is None and history_df is not None and not history_df.empty:
            seeded = store.seed_demo_calibration(history_df)
            if isinstance(seeded, CalibrationMetrics):
                summary = seeded
            _, runs = store.get_summary(limit=limit)
        return summary, list(runs)

    runs = _coerce_models(list(raw) if isinstance(raw, list) else [], CalibrationRunSummary)
    if not runs and history_df is not None and not history_df.empty:
        seeded = store.seed_demo_calibration(history_df)
        if isinstance(seeded, CalibrationMetrics):
            post = store.get_summary(limit=limit)
            post_runs = post[1] if isinstance(post, tuple) else post
            return seeded, _coerce_models(list(post_runs), CalibrationRunSummary)
        runs = _coerce_models(
            list(seeded) if isinstance(seeded, list) else list(store.get_summary(limit=limit)),
            CalibrationRunSummary,
        )

    scored = [
        r
        for r in runs
        if r.mae is not None
        and r.rmse is not None
        and r.p10_p90_coverage is not None
        and r.skill_score is not None
    ]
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


def run_forecast_pipeline(
    req: ForecastRequest,
    settings: Settings,
    csv_path: str | None = None,
) -> ForecastResponse:
    """Execute end-to-end history, weather, Chronos-3 forecast, and payload assembly."""
    if csv_path is not None:
        history_df = load_ha_history(
            req.entity_id,
            settings,
            days=14,
            step_minutes=req.step_minutes,
            use_demo=False,
            csv_path=csv_path,
        )
    else:
        history_df = load_ha_history(
            req.entity_id,
            settings,
            days=14,
            step_minutes=req.step_minutes,
            use_demo=req.use_demo,
        )

    pv_history_df: pd.DataFrame | None = None
    if req.pv_entity_id:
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

    lat = req.latitude if req.latitude is not None else settings.open_meteo_lat
    lon = req.longitude if req.longitude is not None else settings.open_meteo_lon
    forecast_days = max(7, math.ceil(req.horizon_hours / 24))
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
        step_minutes=req.step_minutes,
        cache_dir=cache_dir,
        start_utc=start_utc,
    )
    weather_summary = (
        weather_raw
        if isinstance(weather_raw, WeatherSummary)
        else WeatherSummary.model_validate(weather_raw)
    )

    if req.calendar_events:
        calendar_events = list(req.calendar_events)
    elif not req.use_demo and settings.ha_url and settings.ha_token:
        calendar_events = fetch_ha_calendar_events(settings, hours_ahead=req.horizon_hours)
    else:
        calendar_events = []

    prediction_length = max(1, int(round(req.horizon_hours * 60 / req.step_minutes)))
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
    )

    model_id = str(result.get("model_id") or req.model_id or settings.model_id)
    device = str(result.get("device") or _resolve_device_label(settings))
    inference_seconds = float(result.get("inference_seconds") or 0.0)

    baseline = _coerce_models(result.get("baseline") or [], ForecastPoint)
    steered = _coerce_models(result.get("steered") or [], ForecastPoint)
    pv_forecast = _coerce_models(result.get("pv_forecast") or [], ForecastPoint)
    statements = _coerce_models(result.get("statements") or [], StatementRecord)
    aggregates = _coerce_models(result.get("aggregates") or [], AggregateSummary)
    history = _df_to_series_points(history_df)

    hafo_payload = build_hafo_payload(
        entity_id=_hafo_entity_for(req.entity_id),
        source_entity=req.entity_id,
        forecast=steered,
    )
    emhass_payload = build_emhass_payload(
        load_forecast=steered,
        pv_forecast=pv_forecast or None,
    )

    cal_store = _get_calibration_store(settings)
    try:
        cal_summary, _ = get_calibration_summary_and_runs(
            cal_store,
            history_df=history_df,
            limit=20,
            entity_id=req.entity_id,
        )
    except Exception as exc:
        logger.debug("Calibration lookup/seed skipped: %s", exc)
        cal_summary = None
    _record_calibration_run(cal_store, req, model_id, steered, history)

    return ForecastResponse(
        entity_id=req.entity_id,
        model_id=model_id,
        device=device,
        inference_seconds=round(inference_seconds, 4),
        step_minutes=req.step_minutes,
        horizon_hours=req.horizon_hours,
        history=history,
        baseline=baseline,
        steered=steered,
        pv_forecast=pv_forecast,
        statements=statements,
        aggregates=aggregates,
        weather=weather_summary,
        hafo_payload=hafo_payload,
        emhass_payload=emhass_payload,
        calibration=(
            cal_summary
            if cal_summary is None or isinstance(cal_summary, CalibrationMetrics)
            else CalibrationMetrics.model_validate(cal_summary)
        ),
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
            )
            response = await asyncio.to_thread(run_forecast_pipeline, req, settings)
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


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    resolved_settings = settings or get_settings()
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

    @application.get("/api/health")
    def get_health() -> dict[str, Any]:
        cfg: Settings = application.state.settings
        return {
            "status": "ok",
            "version": __version__,
            "model_id": cfg.model_id,
            "device": _resolve_device_label(cfg),
            "cuda_available": _cuda_available(),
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
        )
        response = run_forecast_pipeline(demo_req, cfg)
        application.state.demo_cache = response
        return response

    @application.post("/api/forecast", response_model=ForecastResponse)
    def post_forecast(req: ForecastRequest) -> ForecastResponse:
        cfg: Settings = application.state.settings
        return run_forecast_pipeline(req, cfg)

    @application.get("/api/calibration")
    def get_calibration(limit: int = Query(default=20, ge=1, le=200)) -> dict[str, Any]:
        cfg: Settings = application.state.settings
        store = _get_calibration_store(cfg)
        summary, runs = get_calibration_summary_and_runs(store, limit=limit)
        if summary is None and not runs:
            demo_history = load_ha_history(
                "sensor.home_power",
                cfg,
                days=14,
                step_minutes=60,
                use_demo=True,
            )
            summary, runs = get_calibration_summary_and_runs(
                store,
                history_df=demo_history,
                limit=limit,
            )
        return {
            "summary": summary.model_dump() if summary else None,
            "runs": [
                r.model_dump() if isinstance(r, BaseModel) else r
                for r in runs
            ],
        }

    @application.post("/api/publish/hafo")
    def publish_hafo(req: PublishHafoRequest) -> dict[str, Any]:
        cfg: Settings = application.state.settings
        ha_url = (req.ha_url or cfg.ha_url or "").strip()
        ha_token = (req.ha_token or cfg.ha_token or "").strip()
        if not ha_url or not ha_token:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Home Assistant URL and long-lived token are required. "
                    "Provide ha_url and ha_token or set CHRONOSCAST_HA_URL and CHRONOSCAST_HA_TOKEN."
                ),
            )
        payload = build_hafo_payload(
            entity_id=req.entity_id,
            source_entity=req.source_entity,
            forecast=req.forecast,
        )
        try:
            ha_response = push_hafo_sensor(payload, ha_url, ha_token)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Failed to push HAFO sensor to Home Assistant: {exc}",
            ) from exc
        return {
            "status": "published",
            "entity_id": payload.entity_id,
            "state": payload.state,
            "ha_response": ha_response,
        }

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
