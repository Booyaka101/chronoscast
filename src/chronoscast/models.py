"""Shared Pydantic data models for ChronosCast ingestion, forecasting, calibration, and publishers."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class SeriesPoint(BaseModel):
    time: datetime
    value: float


class ForecastPoint(BaseModel):
    time: str
    p10: float
    p25: float | None = None
    p50: float
    p75: float | None = None
    p90: float
    quantiles: dict[str, float] | None = None


class TariffSlot(BaseModel):
    time: str
    import_rate: float
    export_rate: float
    tier: Literal["plunge", "cheap", "standard", "peak"]


class ChargeWindow(BaseModel):
    start_time: str
    end_time: str
    duration_hours: float
    avg_rate: float
    estimated_cost: float
    starts_in_minutes: int


class SolarSurplusWindow(BaseModel):
    start_time: str
    end_time: str
    duration_hours: float
    avg_surplus_kw: float
    total_surplus_kwh: float
    starts_in_minutes: int


class DataQualityReport(BaseModel):
    rows_in: int
    rows_out: int
    gaps_filled: int
    unavailable_dropped: int
    counter_resets_handled: int
    outliers_clamped: int
    unit_converted: str = "kW"


class TariffSummary(BaseModel):
    profile: str
    currency: str
    timezone: str = "UTC"
    source: str = "profile"
    standing_charge_per_day: float
    current_rate: float
    current_tier: str
    plunge_pricing: bool
    next_cheap_window: ChargeWindow | None = None
    next_peak_window: ChargeWindow | None = None
    solar_surplus_window: SolarSurplusWindow | None = None
    net_cost_p50: float
    baseline_net_cost_p50: float
    standing_charge_total: float
    export_credit_p50: float
    flat_comparison_cost: float
    savings_vs_flat: float
    slots: list[TariffSlot] = Field(default_factory=list)


class SavedScenario(BaseModel):
    id: int
    name: str
    scenario_text: str
    category: str = "custom"
    pinned: bool = False
    created_at: str


class SavedScenarioCreate(BaseModel):
    name: str
    scenario_text: str
    category: str = "custom"
    pinned: bool = False


class ConnectionTestRequest(BaseModel):
    ha_url: str | None = None
    ha_token: str | None = None
    emhass_url: str | None = None
    ollama_url: str | None = None
    test_open_meteo: bool = True


class ConnectionTargetStatus(BaseModel):
    name: str
    ok: bool
    status: str
    latency_ms: float | None = None
    detail: str = ""


class ConnectionTestResult(BaseModel):
    targets: list[ConnectionTargetStatus] = Field(default_factory=list)


class SettingsUpdateRequest(BaseModel):
    ha_url: str | None = None
    ha_token: str | None = None
    ha_db_path: str | None = None
    emhass_url: str | None = None
    open_meteo_lat: float | None = None
    open_meteo_lon: float | None = None
    model_id: str | None = None
    device: str | None = None
    port: int | None = None
    host: str | None = None
    ollama_url: str | None = None
    ollama_model: str | None = None
    data_dir: str | None = None
    tariff_per_kwh: float | None = None
    currency: str | None = None
    publish_interval_minutes: int | None = None
    calendar_entities: list[str] | None = None
    tariff_profile: str | None = None
    export_tariff_per_kwh: float | None = None
    standing_charge_per_day: float | None = None
    pv_dampening: float | None = None
    conformal_calibrate: bool | None = None
    ha_tariff_entity: str | None = None
    ha_pv_forecast_entity: str | None = None
    timezone: str | None = None
    inference_backend: str | None = None
    onnx_model_path: str | None = None
    onnx_quantization: str | None = None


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
    label: str = ""
    explanation: str = ""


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
    load_cost_forecast: list[float] = Field(default_factory=list)
    prod_price_forecast: list[float] = Field(default_factory=list)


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


class ScoreRunsResponse(BaseModel):
    scored_count: int
    pending_count: int
    detail: str
    summary: CalibrationMetrics | None = None


class BacktestRequest(BaseModel):
    entity_id: str = "sensor.home_power"
    model_id: str | None = None
    windows: int = 3
    horizon_hours: int = 24
    step_minutes: int = 60
    use_demo: bool = True
    csv_upload_id: str | None = None


class BacktestResponse(BaseModel):
    runs_scored: int
    model_id: str
    device: str
    elapsed_seconds: float
    summary: CalibrationMetrics | None = None
    runs: list[CalibrationRunSummary] = Field(default_factory=list)


class EvChargingConfig(BaseModel):
    enabled: bool = True
    battery_capacity_kwh: float = Field(default=60.0, gt=0.0)
    initial_soc: float = Field(default=0.3, ge=0.0, le=1.0)
    target_soc: float = Field(default=0.8, ge=0.0, le=1.0)
    max_charge_kw: float = Field(default=7.4, gt=0.0)
    min_charge_kw: float = Field(default=0.0, ge=0.0)
    efficiency: float = Field(default=0.92, gt=0.0, le=1.0)
    arrival_step: int = Field(default=0, ge=0)
    departure_step: int | None = Field(default=None, ge=1)


class DeferrableLoadConfig(BaseModel):
    name: str = "heat_pump"
    power_kw: float = Field(default=2.5, gt=0.0)
    duration_steps: int = Field(default=3, ge=1)
    required_kwh: float | None = Field(default=None, gt=0.0)
    window_start_step: int = Field(default=0, ge=0)
    window_end_step: int | None = Field(default=None, ge=1)
    is_binary: bool = True


class MpcConfig(BaseModel):
    battery_capacity_kwh: float = Field(default=13.5, ge=0.0)
    soc_init: float = Field(default=0.5, ge=0.0, le=1.0)
    soc_min: float = Field(default=0.1, ge=0.0, le=1.0)
    soc_max: float = Field(default=0.95, ge=0.0, le=1.0)
    soc_final_min: float | None = Field(default=None, ge=0.0, le=1.0)
    max_charge_kw: float = Field(default=5.0, ge=0.0)
    max_discharge_kw: float = Field(default=5.0, ge=0.0)
    charge_efficiency: float = Field(default=0.95, gt=0.0, le=1.0)
    discharge_efficiency: float = Field(default=0.95, gt=0.0, le=1.0)
    cycle_cost_per_kwh: float = Field(default=0.02, ge=0.0)
    max_grid_import_kw: float = Field(default=15.0, gt=0.0)
    max_grid_export_kw: float = Field(default=10.0, ge=0.0)
    uncertainty_mode: Literal["expected", "chance_constrained", "worst_case"] = "chance_constrained"
    chance_alpha: float = Field(default=0.8, ge=0.0, le=1.0)
    reserve_cap_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    ev: EvChargingConfig | None = None
    deferrable_loads: list[DeferrableLoadConfig] = Field(default_factory=list)


class MpcStepSchedule(BaseModel):
    time: str
    load_kw: float
    pv_kw: float
    grid_import_kw: float
    grid_export_kw: float
    battery_charge_kw: float
    battery_discharge_kw: float
    battery_net_kw: float
    soc: float
    reserve_margin_kwh: float = 0.0
    ev_charge_kw: float = 0.0
    deferrable_kw: dict[str, float] = Field(default_factory=dict)
    import_rate: float = 0.0
    export_rate: float = 0.0


class MpcScheduleResult(BaseModel):
    status: str
    solver: str = "scipy-highs-milp"
    uncertainty_mode: str = "chance_constrained"
    chance_alpha: float = 0.8
    step_minutes: int = 60
    horizon_steps: int
    solve_seconds: float
    currency: str = "USD"
    optimized_cost: float
    baseline_cost: float
    savings: float
    total_grid_import_kwh: float
    total_grid_export_kwh: float
    total_battery_charge_kwh: float
    total_battery_discharge_kwh: float
    total_ev_charge_kwh: float = 0.0
    total_deferrable_kwh: float = 0.0
    min_soc: float
    max_soc: float
    final_soc: float
    max_reserve_kwh: float = 0.0
    reserve_shortfall_kwh: float = 0.0
    steps: list[MpcStepSchedule] = Field(default_factory=list)


class ForecastRequest(BaseModel):
    entity_id: str = "sensor.home_power"
    pv_entity_id: str | None = "sensor.solar_power"
    horizon_hours: int = Field(default=48, ge=1, le=168)
    step_minutes: int = Field(default=60, ge=15, le=60)
    scenario_text: str = ""
    calendar_events: list[str] = Field(default_factory=list)
    model_id: str | None = None
    inference_backend: Literal["torch", "onnx_int8"] | None = None
    include_quantiles: bool = False
    tariff_per_kwh: float = Field(default=0.28, ge=0.0)
    tariff_profile: str = "tou_peak_offpeak"
    export_tariff_per_kwh: float = Field(default=0.08, ge=0.0)
    standing_charge_per_day: float = Field(default=0.45, ge=0.0)
    pv_dampening: float = 1.0
    conformal_calibrate: bool = False
    custom_rates: list[float] | None = None
    csv_upload_id: str | None = None
    ha_pv_forecast_entity: str | None = None
    timezone: str = "UTC"
    use_demo: bool = True
    latitude: float | None = None
    longitude: float | None = None
    mpc_config: MpcConfig | None = None


class OptimizeMpcRequest(BaseModel):
    load_forecast: list[ForecastPoint] = Field(default_factory=list)
    pv_forecast: list[ForecastPoint] = Field(default_factory=list)
    tariff_slots: list[TariffSlot] = Field(default_factory=list)
    step_minutes: int = Field(default=60, ge=15, le=60)
    tariff_profile: str = "tou_peak_offpeak"
    tariff_per_kwh: float = Field(default=0.28, ge=0.0)
    export_tariff_per_kwh: float = Field(default=0.08, ge=0.0)
    custom_rates: list[float] | None = None
    timezone: str = "UTC"
    currency: str | None = None
    mpc_config: MpcConfig = Field(default_factory=MpcConfig)
    forecast_request: ForecastRequest | None = None


class ForecastResponse(BaseModel):
    entity_id: str
    model_id: str
    device: str
    inference_backend: str = "torch"
    inference_seconds: float
    step_minutes: int
    horizon_hours: int
    history: list[SeriesPoint]
    baseline: list[ForecastPoint]
    steered: list[ForecastPoint]
    pv_forecast: list[ForecastPoint] = Field(default_factory=list)
    pv_source: str = "chronos-3"
    data_quality: DataQualityReport | None = None
    statements: list[StatementRecord] = Field(default_factory=list)
    aggregates: list[AggregateSummary] = Field(default_factory=list)
    tariff: TariffSummary | None = None
    weather: WeatherSummary
    hafo_payload: HafoSensorPayload
    emhass_payload: EmhassMpcPayload
    mpc_schedule: MpcScheduleResult | None = None
    calibration: CalibrationMetrics | None = None
    vram_mb: float | None = None
    pv_dampening: float = 1.0
    conformal_applied: bool = False


class PublishHafoRequest(BaseModel):
    entity_id: str = "sensor.chronoscast_home_power_forecast"
    source_entity: str = "sensor.home_power"
    forecast: list[ForecastPoint]
    tariff_summary: TariffSummary | None = None
    mpc_schedule: MpcScheduleResult | None = None
    ha_url: str | None = None
    ha_token: str | None = None


class PublishMpcRequest(BaseModel):
    schedule: MpcScheduleResult
    entity_id: str = "sensor.chronoscast_mpc_schedule"
    ha_url: str | None = None
    ha_token: str | None = None


class PublishEmhassRequest(BaseModel):
    emhass_url: str | None = None
    load_power_forecast: list[float]
    pv_power_forecast: list[float]
    prediction_horizon: int
    soc_init: float | None = None
    soc_final: float | None = None
    load_cost_forecast: list[float] | None = None
    prod_price_forecast: list[float] | None = None
