"""Shared Pydantic data models for ChronosCast ingestion, forecasting, calibration, and publishers."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class SeriesPoint(BaseModel):
    time: datetime
    value: float


class ForecastPoint(BaseModel):
    time: str
    p10: float
    p50: float
    p90: float
    quantiles: dict[str, float] | None = None


class AggregateSummary(BaseModel):
    horizon_hours: int
    total_kwh_p10: float
    total_kwh_p50: float
    total_kwh_p90: float
    estimated_cost_p10: float
    estimated_cost_p50: float
    estimated_cost_p90: float
    currency: str = "USD"


class WeatherSummary(BaseModel):
    source: str
    points: int
    cached: bool = False
    attribution: str = "Weather data by Open-Meteo.com (CC BY 4.0)"


class StatementRecord(BaseModel):
    sentence: str
    type: str
    episodes: list[tuple[int, int]] = Field(default_factory=list)
    variate: str | None = None


class HafoForecastItem(BaseModel):
    time: str
    value: float


class HafoSensorPayload(BaseModel):
    entity_id: str
    state: float
    attributes: dict[str, Any]


class EmhassMpcPayload(BaseModel):
    load_power_forecast: list[float]
    pv_power_forecast: list[float]
    prediction_horizon: int
    timestamps: list[str] = Field(default_factory=list)
    soc_init: float | None = None
    soc_final: float | None = None


class CalibrationMetrics(BaseModel):
    series_id: str
    horizon_hours: int
    sample_count: int
    mae: float
    rmse: float
    bias: float
    p10_p90_coverage: float
    baseline_mae: float
    skill_score: float


class CalibrationRunSummary(BaseModel):
    id: int
    created_at: str
    entity_id: str
    model_id: str
    horizon_hours: int
    scenario_text: str
    mae: float | None = None
    rmse: float | None = None
    p10_p90_coverage: float | None = None
    skill_score: float | None = None


class ForecastRequest(BaseModel):
    entity_id: str = "sensor.home_power"
    pv_entity_id: str | None = "sensor.solar_power"
    horizon_hours: int = Field(default=48, ge=1, le=168)
    step_minutes: int = Field(default=60, ge=15, le=60)
    scenario_text: str = ""
    calendar_events: list[str] = Field(default_factory=list)
    model_id: str | None = None
    include_quantiles: bool = False
    tariff_per_kwh: float = Field(default=0.28, ge=0.0)
    use_demo: bool = True
    latitude: float | None = None
    longitude: float | None = None


class ForecastResponse(BaseModel):
    entity_id: str
    model_id: str
    device: str
    inference_seconds: float
    step_minutes: int
    horizon_hours: int
    history: list[SeriesPoint]
    baseline: list[ForecastPoint]
    steered: list[ForecastPoint]
    pv_forecast: list[ForecastPoint] = Field(default_factory=list)
    statements: list[StatementRecord] = Field(default_factory=list)
    aggregates: list[AggregateSummary] = Field(default_factory=list)
    weather: WeatherSummary
    hafo_payload: HafoSensorPayload
    emhass_payload: EmhassMpcPayload
    calibration: CalibrationMetrics | None = None


class PublishHafoRequest(BaseModel):
    entity_id: str = "sensor.chronoscast_home_power_forecast"
    source_entity: str = "sensor.home_power"
    forecast: list[ForecastPoint]
    ha_url: str | None = None
    ha_token: str | None = None


class PublishEmhassRequest(BaseModel):
    emhass_url: str | None = None
    load_power_forecast: list[float]
    pv_power_forecast: list[float]
    prediction_horizon: int
    soc_init: float | None = None
    soc_final: float | None = None
