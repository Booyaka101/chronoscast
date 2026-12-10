"""Tests for calibration metrics, 7-day shift baseline, and SQLite persistence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from chronoscast.calibration import (
    CalibrationStore,
    apply_conformal_bands,
    compute_metrics,
    historical_shift_baseline,
)
from chronoscast.ingest_ha import generate_demo_household_df
from chronoscast.models import ForecastPoint, SavedScenarioCreate, SeriesPoint


def _build_history_and_future() -> tuple[list[SeriesPoint], list[SeriesPoint], list[ForecastPoint]]:
    start = datetime(2026, 3, 1, 0, 0, 0, tzinfo=timezone.utc)
    history: list[SeriesPoint] = []
    # 7 days (168h) of constant-by-hour pattern: 1.0 kW at every hour
    for idx in range(168):
        history.append(
            SeriesPoint(time=start + timedelta(hours=idx), value=1.0 + (idx % 2) * 0.5)
        )

    # Next 4 hours: actuals are [2.0, 2.5, 2.0, 2.5]; 7-day baseline is [1.0, 1.5, 1.0, 1.5] (MAE = 1.0)
    # Predictions have p50 = [2.2, 2.3, 2.2, 2.3] -> MAE = 0.2, RMSE = 0.2, bias = 0.0
    # p10/p90 cover 3 of 4 actuals -> coverage = 0.75
    actuals: list[SeriesPoint] = []
    predicted: list[ForecastPoint] = []
    target_vals = [2.0, 2.5, 2.0, 2.5]
    p50_vals = [2.2, 2.3, 2.2, 2.3]
    p10_vals = [1.8, 2.0, 2.1, 2.1]  # index 2 (2.0 < 2.1) falls outside [p10, p90]
    p90_vals = [2.6, 2.8, 2.6, 2.7]

    for i in range(4):
        ts = start + timedelta(hours=168 + i)
        actuals.append(SeriesPoint(time=ts, value=target_vals[i]))
        predicted.append(
            ForecastPoint(
                time=ts.isoformat(),
                p10=p10_vals[i],
                p50=p50_vals[i],
                p90=p90_vals[i],
            )
        )
    return history, actuals, predicted


def test_historical_shift_baseline_exact_and_fallbacks() -> None:
    history, actuals, _ = _build_history_and_future()
    times = [pt.time.isoformat() for pt in actuals]
    shifted = historical_shift_baseline(history, times, shift_days=7)
    assert shifted == pytest.approx([1.0, 1.5, 1.0, 1.5])

    # Time 30 days later falls back to hour-of-day mean when neither 7d nor 1d exists
    far_time = (datetime(2026, 4, 15, 0, 0, 0, tzinfo=timezone.utc)).isoformat()
    far_pred = historical_shift_baseline(history, [far_time], shift_days=7)
    assert len(far_pred) == 1
    assert far_pred[0] == pytest.approx(1.0)


def test_compute_metrics_math() -> None:
    history, actuals, predicted = _build_history_and_future()
    metrics = compute_metrics(
        predicted=predicted,
        actuals=actuals,
        history=history,
        series_id="sensor.home_power",
        horizon_hours=4,
    )

    assert metrics.series_id == "sensor.home_power"
    assert metrics.horizon_hours == 4
    assert metrics.sample_count == 4
    assert metrics.mae == pytest.approx(0.2)
    assert metrics.rmse == pytest.approx(0.2)
    assert metrics.bias == pytest.approx(0.0)
    assert metrics.p10_p90_coverage == pytest.approx(0.75)
    assert metrics.baseline_mae == pytest.approx(1.0)
    assert metrics.skill_score == pytest.approx(0.8)


def test_calibration_store_sqlite_persistence_and_demo_seed(
    tmp_path: Path, synthetic_history_df: pd.DataFrame
) -> None:
    db_path = tmp_path / "calibration.db"
    history, actuals, predicted = _build_history_and_future()

    store1 = CalibrationStore(db_path)
    run_id = store1.record_run(
        entity_id="sensor.home_power",
        model_id="amazon/chronos-3-tiny",
        horizon_hours=4,
        forecast=predicted,
        history=history,
        scenario_text="EV charging overnight",
    )
    assert run_id >= 1

    scored = store1.score_against_actuals(run_id, actuals=actuals)
    assert scored.mae == pytest.approx(0.2)
    assert scored.skill_score == pytest.approx(0.8)

    # Reopen a fresh CalibrationStore instance to verify disk SQLite persistence
    store2 = CalibrationStore(db_path)
    runs = store2.get_summary(limit=10)
    assert len(runs) == 1
    assert runs[0].id == run_id
    assert runs[0].entity_id == "sensor.home_power"
    assert runs[0].model_id == "amazon/chronos-3-tiny"
    assert runs[0].scenario_text == "EV charging overnight"
    assert runs[0].mae == pytest.approx(0.2)
    assert runs[0].rmse == pytest.approx(0.2)
    assert runs[0].p10_p90_coverage == pytest.approx(0.75)
    assert runs[0].skill_score == pytest.approx(0.8)

    # Verify demo seeding on a fresh DB
    seed_store = CalibrationStore(tmp_path / "seed_cal.db")
    hist_renamed = synthetic_history_df[["timestamp", "target"]].rename(
        columns={"target": "value"}
    )
    seeded = seed_store.seed_demo_calibration(hist_renamed)
    assert len(seeded) >= 1
    assert all(r.mae is not None and r.p10_p90_coverage is not None for r in seeded)


def test_saved_scenarios_conformal_bands_and_hourly_profile(tmp_path: Path) -> None:
    store = CalibrationStore(tmp_path / "scenarios_conformal.db")

    # 4 starter scenarios seeded automatically
    starters = store.list_scenarios()
    assert len(starters) == 4
    assert any(s.pinned for s in starters)

    created = store.create_scenario(
        SavedScenarioCreate(
            name="Solar Heat Pump",
            scenario_text="Heat pump boost midday for 3h",
            category="heating",
            pinned=True,
        )
    )
    assert created.id >= 1
    assert len(store.list_scenarios()) == 5
    assert store.delete_scenario(created.id) is True
    assert store.delete_scenario(created.id) is False
    assert len(store.list_scenarios()) == 4

    history, actuals, predicted = _build_history_and_future()
    run_id = store.record_run(
        entity_id="sensor.home_power",
        model_id="amazon/chronos-3-tiny",
        horizon_hours=4,
        forecast=predicted,
        history=history,
    )
    store.score_against_actuals(run_id, actuals=actuals)

    margin = store.compute_conformal_margin("sensor.home_power")
    assert margin >= 0.0

    band_pts = [
        ForecastPoint(
            time=pt.time,
            p10=pt.p10,
            p25=round((pt.p10 + pt.p50) / 2.0, 4),
            p50=pt.p50,
            p75=round((pt.p50 + pt.p90) / 2.0, 4),
            p90=pt.p90,
        )
        for pt in predicted
    ]
    widened = apply_conformal_bands(band_pts, margin=0.25)
    for orig, w in zip(band_pts, widened):
        assert 0.0 <= w.p10 <= (w.p25 or w.p50) <= w.p50 <= (w.p75 or w.p50) <= w.p90
        assert w.p10 == pytest.approx(max(0.0, orig.p10 - 0.25))
        assert w.p90 == pytest.approx(orig.p90 + 0.25)

    profile = store.hourly_error_profile("sensor.home_power")
    assert len(profile) == 24
    assert [row["hour"] for row in profile] == list(range(24))
    assert sum(row["sample_count"] for row in profile) == 4


def test_scored_only_filter_and_positive_demo_backtest_skill(tmp_path: Path) -> None:
    store = CalibrationStore(tmp_path / "scored_only.db")
    history, actuals, predicted = _build_history_and_future()

    # Record an unscored future forecast run first
    unscored_id = store.record_run(
        entity_id="sensor.home_power",
        model_id="amazon/chronos-3-tiny",
        horizon_hours=48,
        forecast=predicted,
        history=history,
        scenario_text="unscored future run",
    )
    assert unscored_id >= 1
    assert len(store.get_summary(limit=10, scored_only=False)) == 1
    assert store.get_summary(limit=10, scored_only=True) == []

    # Seeding demo calibration succeeds even when an unscored run exists, and yields positive skill
    demo_df = generate_demo_household_df(days=14, step_minutes=60, include_pv=False)
    seeded = store.seed_demo_calibration(demo_df)
    assert len(seeded) >= 1
    assert all(r.mae is not None and r.skill_score is not None for r in seeded)
    assert sum(float(r.skill_score) for r in seeded) / len(seeded) > 0.0

    # scored_only=True excludes the unscored run while scored_only=False includes it
    scored_runs = store.get_summary(limit=20, scored_only=True)
    all_runs = store.get_summary(limit=20, scored_only=False)
    assert all(r.mae is not None for r in scored_runs)
    assert len(all_runs) == len(scored_runs) + 1
    assert any(r.id == unscored_id and r.mae is None for r in all_runs)


def test_auto_score_pending_runs_scores_elapsed_and_skips_future(tmp_path: Path) -> None:
    store = CalibrationStore(tmp_path / "auto_score.db")
    base = datetime(2026, 3, 1, 0, 0, 0, tzinfo=timezone.utc)
    hist = [SeriesPoint(time=base + timedelta(hours=i), value=1.2) for i in range(48)]

    elapsed_fc = [
        ForecastPoint(
            time=(base + timedelta(hours=48 + i)).isoformat(),
            p10=1.0,
            p25=1.1,
            p50=1.3,
            p75=1.5,
            p90=1.6,
        )
        for i in range(4)
    ]
    future_fc = [
        ForecastPoint(
            time=(base + timedelta(hours=120 + i)).isoformat(),
            p10=1.0,
            p25=1.1,
            p50=1.3,
            p75=1.5,
            p90=1.6,
        )
        for i in range(4)
    ]

    elapsed_id = store.record_run(
        entity_id="sensor.home_power",
        model_id="amazon/chronos-3-tiny",
        horizon_hours=4,
        forecast=elapsed_fc,
        history=hist,
    )
    future_id = store.record_run(
        entity_id="sensor.home_power",
        model_id="amazon/chronos-3-tiny",
        horizon_hours=4,
        forecast=future_fc,
        history=hist,
    )

    now_cutoff = base + timedelta(hours=60)
    fetched_calls: list[tuple[str, datetime, datetime]] = []

    def fake_fetch_actuals(entity_id: str, start_dt: datetime, end_dt: datetime) -> list[SeriesPoint]:
        fetched_calls.append((entity_id, start_dt, end_dt))
        return [
            SeriesPoint(time=base + timedelta(hours=48 + i), value=1.4)
            for i in range(4)
        ]

    scored_count, remaining = store.auto_score_pending_runs(
        fake_fetch_actuals, max_runs=10, now_utc=now_cutoff
    )
    assert scored_count == 1
    assert remaining == 1
    assert len(fetched_calls) == 1

    scored_runs = store.get_summary(limit=10, scored_only=True)
    assert [r.id for r in scored_runs] == [elapsed_id]
    assert scored_runs[0].mae == pytest.approx(0.1)

    all_runs = store.get_summary(limit=10, scored_only=False)
    future_row = next(r for r in all_runs if r.id == future_id)
    assert future_row.mae is None
