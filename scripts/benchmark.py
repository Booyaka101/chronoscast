"""Benchmark Chronos-3 base (CUDA) and tiny (CPU) against 7-day historical shift on synthetic household data."""

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chronoscast.calibration import compute_metrics, historical_shift_baseline
from chronoscast.config import Settings
from chronoscast.covariates import _synthetic_weather_df
from chronoscast.forecaster import ChronosForecaster
from chronoscast.ingest_ha import generate_demo_household_df
from chronoscast.models import ForecastPoint, SeriesPoint


def _run_model_eval(
    *,
    model_id: str,
    device: str,
    history_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    actuals: list[SeriesPoint],
    history_pts: list[SeriesPoint],
    horizon_hours: int,
    scenario_text: str = "",
) -> dict[str, object]:
    settings = Settings(model_id=model_id, device=device, data_dir=ROOT / "data")
    forecaster = ChronosForecaster(settings=settings)

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    forecaster._load_pipeline(model_id, device)
    load_s = time.perf_counter() - t_load0

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    res = forecaster.forecast(
        history_df=history_df,
        weather_df=weather_df,
        prediction_length=horizon_hours,
        step_minutes=60,
        scenario_text=scenario_text,
        model_id=model_id,
    )

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
        if device == "cuda" and torch.cuda.is_available()
        else 0.0
    )

    baseline_pts: list[ForecastPoint] = res["baseline"]
    steered_pts: list[ForecastPoint] = res["steered"]
    metrics = compute_metrics(
        predicted=baseline_pts,
        actuals=actuals,
        history=history_pts,
        series_id="demo.household",
        horizon_hours=horizon_hours,
    )
    cov50_vals = [
        (pt.p25 <= act.value <= pt.p75)
        for pt, act in zip(baseline_pts, actuals)
        if pt.p25 is not None and pt.p75 is not None
    ]
    cov50 = float(np.mean(cov50_vals)) if cov50_vals else 0.0
    mean_delta_kw = float(np.mean([s.p50 - b.p50 for b, s in zip(baseline_pts, steered_pts)]))
    return {
        "model_id": res["model_id"],
        "device": res["device"],
        "load_s": round(load_s, 3),
        "infer_s": round(float(res["inference_seconds"]), 3),
        "peak_vram_mb": res.get("vram_mb") if res.get("vram_mb") is not None else peak_vram_mb,
        "metrics": metrics,
        "cov50": cov50,
        "statements": res["statements"],
        "mean_delta_kw": round(mean_delta_kw, 4),
    }


def main() -> None:
    total_days = 21
    horizon_hours = 48
    end_time = datetime(2026, 6, 14, 23, 0, tzinfo=timezone.utc)

    demo = generate_demo_household_df(days=total_days, step_minutes=60, include_pv=True, end_time=end_time)
    full_series = pd.DataFrame({"timestamp": demo["timestamp"], "value": demo["load_kw"]})
    weather_df = _synthetic_weather_df(pd.DatetimeIndex(full_series["timestamp"]))

    train_df = full_series.iloc[:-horizon_hours].reset_index(drop=True)
    test_df = full_series.iloc[-horizon_hours:].reset_index(drop=True)

    history_pts = [
        SeriesPoint(
            time=pd.Timestamp(r["timestamp"]).tz_localize(timezone.utc).to_pydatetime(),
            value=float(r["value"]),
        )
        for _, r in train_df.iterrows()
    ]
    actuals = [
        SeriesPoint(
            time=pd.Timestamp(r["timestamp"]).tz_localize(timezone.utc).to_pydatetime(),
            value=float(r["value"]),
        )
        for _, r in test_df.iterrows()
    ]

    shift_vals = historical_shift_baseline(history_pts, [pt.time.isoformat() for pt in actuals], shift_days=7)
    y_true = np.array([pt.value for pt in actuals], dtype=float)
    shift_mae = float(np.mean(np.abs(np.array(shift_vals) - y_true)))
    shift_rmse = float(np.sqrt(np.mean((np.array(shift_vals) - y_true) ** 2)))

    print(f"ChronosCast Benchmark | 21d synthetic household (train={len(train_df)}h, test={len(actuals)}h)")
    print(f"7-day historical_shift baseline: MAE={shift_mae:.4f} kW, RMSE={shift_rmse:.4f} kW")
    print("-" * 88)

    configs: list[tuple[str, str]] = [("amazon/chronos-3-tiny", "cpu")]
    if torch.cuda.is_available():
        configs.append(("amazon/chronos-3-base", "cuda"))
    else:
        print("CUDA not available; skipping amazon/chronos-3-base CUDA run.")

    for model_id, device in configs:
        unsteered = _run_model_eval(
            model_id=model_id,
            device=device,
            history_df=train_df,
            weather_df=weather_df,
            actuals=actuals,
            history_pts=history_pts,
            horizon_hours=horizon_hours,
        )
        m = unsteered["metrics"]
        print(
            f"{unsteered['model_id']} ({unsteered['device']}): "
            f"load={unsteered['load_s']}s, infer={unsteered['infer_s']}s, "
            f"peak_vram={unsteered['peak_vram_mb']} MB, "
            f"MAE={m.mae:.4f}, RMSE={m.rmse:.4f}, "
            f"cov50={unsteered['cov50']:.2%}, cov80={m.p10_p90_coverage:.2%}, skill={m.skill_score:.4f}"
        )

        steered = _run_model_eval(
            model_id=model_id,
            device=device,
            history_df=train_df,
            weather_df=weather_df,
            actuals=actuals,
            history_pts=history_pts,
            horizon_hours=horizon_hours,
            scenario_text="Hosting 6 guests Sat-Sun + EV charging Saturday night",
        )
        stmts = steered["statements"]
        print(
            f"  + guest+EV steered ({len(stmts)} statements): "
            f"infer={steered['infer_s']}s, peak_vram={steered['peak_vram_mb']} MB, "
            f"mean_delta={steered['mean_delta_kw']:+.4f} kW"
        )
        for st in stmts:
            print(f"    [{st.type}] {st.label} episodes={st.episodes} -> {st.sentence}")


if __name__ == "__main__":
    main()
