"""Chronos-3 forecasting pipeline wrapper with GPU/CPU fallback, weather alignment, and text steering."""

from __future__ import annotations

import math
import threading
import time
from datetime import timezone
from typing import Any

import numpy as np
import pandas as pd
import torch
from chronos import Chronos3Pipeline

from .config import Settings, get_settings
from .covariates import WEATHER_COLUMNS
from .models import AggregateSummary, ForecastPoint, SeriesPoint, StatementRecord
from .translator import LocalTextTranslator

MODEL_ALIASES: dict[str, str] = {
    "tiny": "amazon/chronos-3-tiny",
    "mini": "amazon/chronos-3-mini",
    "small": "amazon/chronos-3-small",
    "base": "amazon/chronos-3-base",
    "large": "amazon/chronos-3-large",
}

_OOM_FALLBACK_CHAIN: tuple[str, ...] = (
    "amazon/chronos-3-large",
    "amazon/chronos-3-base",
    "amazon/chronos-3-small",
    "amazon/chronos-3-tiny",
)

_AGGREGATE_HORIZONS_HOURS: tuple[int, ...] = (24, 48, 168, 672)


def resolve_model_id(model_id: str | None, default_model_id: str) -> tuple[str, bool]:
    """Return canonical Hugging Face model ID and whether the caller explicitly forced a model."""
    explicit = model_id is not None and bool(model_id.strip())
    raw = (model_id or default_model_id or "amazon/chronos-3-base").strip()
    canonical = MODEL_ALIASES.get(raw.lower(), raw)
    return canonical, explicit


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        "cuda" in msg and ("out of memory" in msg or "oom" in msg)
    )


def _format_utc_iso(ts: pd.Timestamp) -> str:
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.isoformat()


def _to_naive_utc_series(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, utc=True, errors="coerce")
    return parsed.dt.tz_convert("UTC").dt.tz_localize(None)


def _align_series_and_weather(
    history_df: pd.DataFrame,
    weather_df: pd.DataFrame | None,
    prediction_length: int,
    step_minutes: int,
    *,
    item_id: str = "home_load",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Build tz-naive UTC past `df` and `future_df` aligned on an exact uniform grid."""
    if history_df is None or history_df.empty:
        raise ValueError("history_df must not be empty")

    freq = "1h" if step_minutes == 60 else f"{step_minutes}min"
    hist = history_df[["timestamp", "value"]].copy()
    hist["timestamp"] = _to_naive_utc_series(hist["timestamp"])
    hist["value"] = pd.to_numeric(hist["value"], errors="coerce")
    hist = hist.dropna(subset=["timestamp", "value"]).sort_values("timestamp")
    if hist.empty:
        raise ValueError("history_df contains no valid timestamp/value pairs")

    hist = hist.groupby("timestamp", as_index=False)["value"].mean()
    hist_idx = pd.DatetimeIndex(hist["timestamp"])
    last_ts = hist_idx[-1]
    step_delta = pd.Timedelta(minutes=step_minutes)
    future_idx = pd.date_range(start=last_ts + step_delta, periods=prediction_length, freq=freq)

    df = pd.DataFrame(
        {
            "item_id": item_id,
            "timestamp": hist_idx,
            "target": hist["value"].to_numpy(dtype=np.float64),
        }
    )
    future_df = pd.DataFrame({"item_id": item_id, "timestamp": future_idx})

    if weather_df is not None and not weather_df.empty:
        avail_cols = [c for c in WEATHER_COLUMNS if c in weather_df.columns]
        if avail_cols:
            w = weather_df[["timestamp", *avail_cols]].copy()
            w["timestamp"] = _to_naive_utc_series(w["timestamp"])
            w = w.dropna(subset=["timestamp"]).drop_duplicates(subset=["timestamp"]).set_index("timestamp").sort_index()
            for col in avail_cols:
                w[col] = pd.to_numeric(w[col], errors="coerce")
            all_idx = hist_idx.union(future_idx).union(w.index)
            w_interp = w.reindex(all_idx).interpolate(method="time").ffill().bfill().fillna(0.0)
            for col in avail_cols:
                df[col] = w_interp.loc[hist_idx, col].to_numpy(dtype=np.float64)
                future_df[col] = w_interp.loc[future_idx, col].to_numpy(dtype=np.float64)

    return df, future_df, future_idx


def _find_quantile_column(columns: pd.Index, target_q: float) -> str:
    direct = str(target_q)
    if direct in columns:
        return direct
    best_col: str | None = None
    best_diff = float("inf")
    for col in columns:
        try:
            q_val = float(col)
        except (TypeError, ValueError):
            continue
        diff = abs(q_val - target_q)
        if diff < best_diff:
            best_diff = diff
            best_col = str(col)
    if best_col is None:
        raise KeyError(f"Quantile column {target_q} not found in prediction DataFrame")
    return best_col


def _pred_df_to_points(
    pred_df: pd.DataFrame,
    quantile_levels: list[float],
    include_quantiles: bool,
) -> list[ForecastPoint]:
    q10_col = _find_quantile_column(pred_df.columns, 0.1)
    q25_col = _find_quantile_column(pred_df.columns, 0.25)
    q50_col = _find_quantile_column(pred_df.columns, 0.5)
    q75_col = _find_quantile_column(pred_df.columns, 0.75)
    q90_col = _find_quantile_column(pred_df.columns, 0.9)

    q_cols = [(str(q), _find_quantile_column(pred_df.columns, q)) for q in quantile_levels] if include_quantiles else []

    points: list[ForecastPoint] = []
    for _, row in pred_df.iterrows():
        p10 = max(0.0, float(row[q10_col]))
        p25 = max(p10, float(row[q25_col]))
        p50 = max(p25, float(row[q50_col]))
        p75 = max(p50, float(row[q75_col]))
        p90 = max(p75, float(row[q90_col]))
        extra_q: dict[str, float] | None = None
        if include_quantiles:
            extra_q = {q_label: max(0.0, float(row[col_name])) for q_label, col_name in q_cols}
        points.append(
            ForecastPoint(
                time=_format_utc_iso(row["timestamp"]),
                p10=round(p10, 4),
                p25=round(p25, 4),
                p50=round(p50, 4),
                p75=round(p75, 4),
                p90=round(p90, 4),
                quantiles=extra_q,
            )
        )
    return points


def _scale_forecast_points(points: list[ForecastPoint], factor: float) -> list[ForecastPoint]:
    """Scale forecast quantile curves by a positive factor while preserving quantile monotonicity."""
    if not points or abs(factor - 1.0) <= 1e-9:
        return points
    scaled: list[ForecastPoint] = []
    for pt in points:
        p10 = round(max(0.0, pt.p10 * factor), 4)
        p25 = round(max(p10, (pt.p25 if pt.p25 is not None else pt.p50) * factor), 4)
        p50 = round(max(p25, pt.p50 * factor), 4)
        p75 = round(max(p50, (pt.p75 if pt.p75 is not None else pt.p50) * factor), 4)
        p90 = round(max(p75, pt.p90 * factor), 4)
        q_scaled = (
            {k: round(max(0.0, v * factor), 4) for k, v in pt.quantiles.items()}
            if pt.quantiles is not None
            else None
        )
        scaled.append(
            ForecastPoint(
                time=pt.time,
                p10=p10,
                p25=p25,
                p50=p50,
                p75=p75,
                p90=p90,
                quantiles=q_scaled,
            )
        )
    return scaled


def _apply_conformal_margin(points: list[ForecastPoint], margin: float) -> list[ForecastPoint]:
    """Expand p10/p90 symmetrically by conformal margin (clipped >= 0) preserving monotonicity."""
    if not points or margin <= 0.0:
        return points
    adjusted: list[ForecastPoint] = []
    for pt in points:
        p10 = round(max(0.0, pt.p10 - margin), 4)
        raw_p25 = pt.p25 if pt.p25 is not None else pt.p50
        p25 = round(max(p10, raw_p25), 4)
        p50 = round(max(p25, pt.p50), 4)
        raw_p75 = pt.p75 if pt.p75 is not None else p50
        p75 = round(max(p50, raw_p75), 4)
        p90 = round(max(p75, pt.p90 + margin), 4)
        adjusted.append(
            ForecastPoint(
                time=pt.time,
                p10=p10,
                p25=p25,
                p50=p50,
                p75=p75,
                p90=p90,
                quantiles=pt.quantiles,
            )
        )
    return adjusted


class ChronosForecaster:
    """Cached Chronos-3 forecaster with CUDA/CPU auto-selection, weather covariates, and text steering."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._pipelines: dict[tuple[str, str], Chronos3Pipeline] = {}
        self._lock = threading.Lock()

    def _resolve_device_and_model(self, requested_model_id: str | None) -> tuple[str, str]:
        canonical, explicit = resolve_model_id(requested_model_id, self.settings.model_id)
        pref = (self.settings.device or "auto").strip().lower()
        if pref == "auto":
            if torch.cuda.is_available():
                return canonical, "cuda"
            # Step down default base model to tiny on automatic CPU fallback
            if not explicit and canonical == "amazon/chronos-3-base":
                return "amazon/chronos-3-tiny", "cpu"
            return canonical, "cpu"
        if pref.startswith("cuda") and not torch.cuda.is_available():
            if not explicit and canonical == "amazon/chronos-3-base":
                return "amazon/chronos-3-tiny", "cpu"
            return canonical, "cpu"
        return canonical, pref

    def _load_pipeline(self, model_id: str, device: str) -> Chronos3Pipeline:
        key = (model_id, device)
        with self._lock:
            cached = self._pipelines.get(key)
            if cached is not None:
                return cached

            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
            pipeline = Chronos3Pipeline.from_pretrained(model_id, device_map=device, dtype=dtype)
            self._pipelines[key] = pipeline
            return pipeline

    def _get_pipeline_with_oom_fallback(self, requested_model_id: str | None) -> tuple[Chronos3Pipeline, str, str]:
        model_id, device = self._resolve_device_and_model(requested_model_id)
        if not device.startswith("cuda"):
            return self._load_pipeline(model_id, device), model_id, device

        candidates: list[tuple[str, str]] = [(model_id, device)]
        if model_id in _OOM_FALLBACK_CHAIN:
            idx = _OOM_FALLBACK_CHAIN.index(model_id)
            for smaller in _OOM_FALLBACK_CHAIN[idx + 1 :]:
                candidates.append((smaller, device))
        elif model_id != "amazon/chronos-3-tiny":
            candidates.append(("amazon/chronos-3-tiny", device))
        candidates.append(("amazon/chronos-3-tiny", "cpu"))

        last_exc: BaseException | None = None
        for cand_model, cand_dev in candidates:
            try:
                return self._load_pipeline(cand_model, cand_dev), cand_model, cand_dev
            except Exception as exc:
                if not _is_cuda_oom(exc):
                    raise
                last_exc = exc
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        assert last_exc is not None
        raise last_exc

    def _predict_with_fallback(
        self,
        requested_model_id: str | None,
        run_fn: Any,
    ) -> tuple[Any, Chronos3Pipeline, str, str]:
        pipeline, active_model, active_device = self._get_pipeline_with_oom_fallback(requested_model_id)
        try:
            return run_fn(pipeline), pipeline, active_model, active_device
        except Exception as exc:
            if not (active_device.startswith("cuda") and _is_cuda_oom(exc)):
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            fallback_order = ["amazon/chronos-3-small", "amazon/chronos-3-tiny"]
            for cand_model in fallback_order:
                if cand_model == active_model:
                    continue
                try:
                    p_small = self._load_pipeline(cand_model, active_device)
                    return run_fn(p_small), p_small, cand_model, active_device
                except Exception as inner_exc:
                    if not _is_cuda_oom(inner_exc):
                        raise
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            p_cpu = self._load_pipeline("amazon/chronos-3-tiny", "cpu")
            return run_fn(p_cpu), p_cpu, "amazon/chronos-3-tiny", "cpu"

    def _compute_aggregates(
        self,
        pipeline: Chronos3Pipeline,
        df: pd.DataFrame,
        weather_df: pd.DataFrame | None,
        baseline: list[ForecastPoint],
        steered: list[ForecastPoint],
        is_steered: bool,
        step_minutes: int,
        tariff_per_kwh: float,
        freq: str,
    ) -> list[AggregateSummary]:
        step_hours = step_minutes / 60.0
        currency = self.settings.currency
        aggregates: list[AggregateSummary] = []

        for horizon_h in _AGGREGATE_HORIZONS_HOURS:
            horizon_steps = max(1, int(round(horizon_h * 60.0 / step_minutes)))
            used_direct_agg = False
            base_kwh_p10 = 0.0
            base_kwh_p50 = 0.0
            base_kwh_p90 = 0.0

            if horizon_steps <= pipeline.model_prediction_length:
                try:
                    hist_only = df[["timestamp", "target"]].rename(columns={"target": "value"})
                    agg_df, agg_future_df, _ = _align_series_and_weather(
                        hist_only,
                        weather_df,
                        prediction_length=horizon_steps,
                        step_minutes=step_minutes,
                        item_id=str(df["item_id"].iloc[0]),
                    )
                    # Only pass future_df if weather actually covers the horizon without constant clamping
                    use_future: pd.DataFrame | None = agg_future_df
                    if weather_df is not None and not weather_df.empty:
                        w_max = _to_naive_utc_series(weather_df["timestamp"]).max()
                        if pd.notna(w_max) and agg_future_df["timestamp"].max() > w_max:
                            use_future = None
                    agg_pred = pipeline.predict_df(
                        agg_df,
                        future_df=use_future,
                        prediction_length=horizon_steps,
                        target="target",
                        quantile_levels=[0.1, 0.5, 0.9],
                        aggregation="sum",
                        freq=freq,
                    )
                    q10_c = _find_quantile_column(agg_pred.columns, 0.1)
                    q50_c = _find_quantile_column(agg_pred.columns, 0.5)
                    q90_c = _find_quantile_column(agg_pred.columns, 0.9)
                    base_kwh_p10 = max(0.0, float(agg_pred[q10_c].iloc[0]) * step_hours)
                    base_kwh_p50 = max(base_kwh_p10, float(agg_pred[q50_c].iloc[0]) * step_hours)
                    base_kwh_p90 = max(base_kwh_p50, float(agg_pred[q90_c].iloc[0]) * step_hours)
                    used_direct_agg = True
                except Exception:
                    used_direct_agg = False

            if not used_direct_agg:
                base_kwh_p10, base_kwh_p50, base_kwh_p90 = _integrate_curve_kwh(
                    baseline, horizon_steps, step_hours
                )

            if is_steered:
                overlap = min(horizon_steps, len(steered), len(baseline))
                steered_overlap_p50 = sum(pt.p50 for pt in steered[:overlap]) * step_hours
                base_overlap_p50 = sum(pt.p50 for pt in baseline[:overlap]) * step_hours
                delta_kwh = steered_overlap_p50 - base_overlap_p50

                if horizon_steps <= len(steered):
                    total_p10, total_p50, total_p90 = _integrate_curve_kwh(steered, horizon_steps, step_hours)
                    if used_direct_agg and base_kwh_p50 > 0:
                        # Anchor uncertainty width to calibrated sum head when available
                        half_lo = max(0.0, base_kwh_p50 - base_kwh_p10)
                        half_hi = max(0.0, base_kwh_p90 - base_kwh_p50)
                        total_p50 = max(0.0, steered_overlap_p50)
                        total_p10 = max(0.0, total_p50 - half_lo)
                        total_p90 = max(total_p50, total_p50 + half_hi)
                else:
                    total_p50 = max(0.0, base_kwh_p50 + delta_kwh)
                    total_p10 = max(0.0, base_kwh_p10 + delta_kwh)
                    total_p90 = max(total_p50, base_kwh_p90 + delta_kwh)
            else:
                total_p10, total_p50, total_p90 = base_kwh_p10, base_kwh_p50, base_kwh_p90

            aggregates.append(
                AggregateSummary(
                    horizon_hours=horizon_h,
                    total_kwh_p10=round(total_p10, 3),
                    total_kwh_p50=round(total_p50, 3),
                    total_kwh_p90=round(total_p90, 3),
                    estimated_cost_p10=round(total_p10 * tariff_per_kwh, 2),
                    estimated_cost_p50=round(total_p50 * tariff_per_kwh, 2),
                    estimated_cost_p90=round(total_p90 * tariff_per_kwh, 2),
                    currency=currency,
                )
            )

        return aggregates

    def forecast(
        self,
        history_df: pd.DataFrame,
        weather_df: pd.DataFrame,
        prediction_length: int,
        step_minutes: int = 60,
        scenario_text: str = "",
        calendar_events: list[str] | None = None,
        model_id: str | None = None,
        include_quantiles: bool = False,
        tariff_per_kwh: float = 0.28,
        pv_history_df: pd.DataFrame | None = None,
        pv_dampening: float = 1.0,
        conformal_margin: float = 0.0,
    ) -> dict[str, Any]:
        """Run baseline, text-steered, optional PV, and aggregate energy forecasts."""
        t0 = time.perf_counter()
        clamped_pv_dampening = max(0.1, min(1.5, float(pv_dampening)))
        applied_margin = max(0.0, float(conformal_margin))
        freq = "1h" if step_minutes == 60 else f"{step_minutes}min"
        df, future_df, _ = _align_series_and_weather(
            history_df, weather_df, prediction_length=prediction_length, step_minutes=step_minutes, item_id="home_load"
        )

        if torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

        def _run_baseline(pipeline: Chronos3Pipeline) -> tuple[pd.DataFrame, list[float]]:
            q_levels = list(pipeline.quantiles) if include_quantiles else [0.1, 0.25, 0.5, 0.75, 0.9]
            for req in (0.1, 0.25, 0.5, 0.75, 0.9):
                if not any(abs(q - req) < 1e-6 for q in q_levels):
                    q_levels.append(req)
            q_levels = sorted(set(q_levels))
            pred = pipeline.predict_df(
                df,
                future_df=future_df,
                prediction_length=prediction_length,
                target="target",
                quantile_levels=q_levels,
                freq=freq,
            )
            return pred, q_levels

        (base_pred_df, q_levels), pipeline, active_model, active_device = self._predict_with_fallback(
            model_id, _run_baseline
        )
        baseline_points = _pred_df_to_points(base_pred_df, q_levels, include_quantiles=include_quantiles)

        translator = LocalTextTranslator(
            ollama_url=self.settings.ollama_url,
            ollama_model=self.settings.ollama_model,
            context_length=pipeline.model_context_length,
        )
        cache_dir = self.settings.data_dir / "cache" if self.settings.data_dir else None
        forecast_texts, statement_records = translator.translate_household(
            df=df,
            future_df=future_df,
            scenario_text=scenario_text or "",
            calendar_events=calendar_events or [],
            prediction_length=prediction_length,
            item_id="home_load",
            target="target",
            freq=freq,
            cache_dir=cache_dir,
        )

        steered_points = list(baseline_points)
        has_steering = (
            forecast_texts is not None
            and bool(forecast_texts.items)
            and pipeline.model.text_config is not None
            and prediction_length <= pipeline.model_prediction_length
        )
        if has_steering:
            steered_pred_df = pipeline.predict_df(
                df,
                future_df=future_df,
                prediction_length=prediction_length,
                target="target",
                quantile_levels=q_levels,
                freq=freq,
                text=forecast_texts,
            )
            steered_points = _pred_df_to_points(steered_pred_df, q_levels, include_quantiles=include_quantiles)

        if applied_margin > 0.0:
            baseline_points = _apply_conformal_margin(baseline_points, applied_margin)
            steered_points = _apply_conformal_margin(steered_points, applied_margin)

        pv_points: list[ForecastPoint] = []
        if pv_history_df is not None and not pv_history_df.empty:
            pv_df, pv_future_df, _ = _align_series_and_weather(
                pv_history_df,
                weather_df,
                prediction_length=prediction_length,
                step_minutes=step_minutes,
                item_id="home_pv",
            )
            pv_pred_df = pipeline.predict_df(
                pv_df,
                future_df=pv_future_df,
                prediction_length=prediction_length,
                target="target",
                quantile_levels=q_levels,
                freq=freq,
            )
            pv_points = _pred_df_to_points(pv_pred_df, q_levels, include_quantiles=include_quantiles)
            pv_points = _scale_forecast_points(pv_points, clamped_pv_dampening)

        aggregates = self._compute_aggregates(
            pipeline=pipeline,
            df=df,
            weather_df=weather_df,
            baseline=baseline_points,
            steered=steered_points,
            is_steered=has_steering,
            step_minutes=step_minutes,
            tariff_per_kwh=tariff_per_kwh,
            freq=freq,
        )

        history_points = [
            SeriesPoint(
                time=pd.Timestamp(row["timestamp"]).tz_localize(timezone.utc).to_pydatetime(),
                value=round(max(0.0, float(row["target"])), 4),
            )
            for _, row in df.iterrows()
        ]

        vram_mb: float | None = None
        if active_device.startswith("cuda") and torch.cuda.is_available():
            try:
                peak_bytes = max(torch.cuda.max_memory_allocated(), torch.cuda.memory_allocated())
                vram_mb = round(peak_bytes / (1024.0 * 1024.0), 1)
            except Exception:
                vram_mb = None

        elapsed = round(time.perf_counter() - t0, 4)
        return {
            "model_id": active_model,
            "device": active_device,
            "vram_mb": vram_mb,
            "pv_dampening": round(clamped_pv_dampening, 4),
            "conformal_applied": applied_margin > 0.0,
            "inference_seconds": elapsed,
            "step_minutes": step_minutes,
            "horizon_hours": int(round(prediction_length * step_minutes / 60.0)),
            "history": history_points,
            "baseline": baseline_points,
            "steered": steered_points,
            "pv_forecast": pv_points,
            "statements": statement_records,
            "aggregates": aggregates,
        }


def _integrate_curve_kwh(
    points: list[ForecastPoint],
    horizon_steps: int,
    step_hours: float,
) -> tuple[float, float, float]:
    """Integrate per-step quantiles into horizon kWh using locally correlated variance scaling."""
    if not points:
        return 0.0, 0.0, 0.0

    # Tile weekly/forecast profile when requested aggregate horizon exceeds point length
    extended = [points[i % len(points)] for i in range(horizon_steps)]
    p50_sum = sum(pt.p50 for pt in extended) * step_hours
    # Convert 80% interval (p10..p90) to per-step std (~2.563 sigma) and scale with local autocorrelation
    z_80 = 1.28155
    lo_vars = [((max(0.0, pt.p50 - pt.p10) * step_hours) / z_80) ** 2 for pt in extended]
    hi_vars = [((max(0.0, pt.p90 - pt.p50) * step_hours) / z_80) ** 2 for pt in extended]
    corr_factor = min(float(horizon_steps), 12.0)
    lo_std = math.sqrt(sum(lo_vars) * corr_factor)
    hi_std = math.sqrt(sum(hi_vars) * corr_factor)

    p10_sum = max(0.0, p50_sum - z_80 * lo_std)
    p90_sum = max(p50_sum, p50_sum + z_80 * hi_std)
    return p10_sum, p50_sum, p90_sum


_FORECASTER_LOCK = threading.Lock()
_FORECASTER_INSTANCE: ChronosForecaster | None = None


def get_forecaster(settings: Settings | None = None) -> ChronosForecaster:
    """Return a cached ChronosForecaster singleton (updating settings if provided)."""
    global _FORECASTER_INSTANCE
    with _FORECASTER_LOCK:
        if _FORECASTER_INSTANCE is None:
            _FORECASTER_INSTANCE = ChronosForecaster(settings=settings)
        elif settings is not None:
            _FORECASTER_INSTANCE.settings = settings
        return _FORECASTER_INSTANCE
