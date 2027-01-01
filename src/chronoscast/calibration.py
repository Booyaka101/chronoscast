"""SQLite calibration store, 7-day shift baseline, and forecast accuracy scoring."""

from __future__ import annotations

import contextlib
import inspect
import json
import math
import sqlite3
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .models import (
    CalibrationMetrics,
    CalibrationRunSummary,
    ForecastPoint,
    SavedScenario,
    SavedScenarioCreate,
    SeriesPoint,
)

_STARTER_SCENARIOS: tuple[tuple[str, str, str, bool], ...] = (
    (
        "Weekend Guests + EV",
        "Hosting 6 guests Sat-Sun + EV charging Saturday night",
        "household",
        True,
    ),
    (
        "7kW Overnight EV",
        "7kW EV charging tonight from 23:00 for 6h",
        "ev",
        True,
    ),
    (
        "Heatwave AC Surge",
        "Heatwave tomorrow afternoon with heavy AC cooling",
        "weather",
        False,
    ),
    (
        "Away Eco Mode",
        "Away on holiday for 48 hours, standby loads only",
        "efficiency",
        False,
    ),
)


_ALLOWED_STEP_MINUTES: tuple[int, ...] = (15, 30, 60)


def normalize_step_minutes(
    raw_step: Any,
    forecast: list[ForecastPoint] | None = None,
) -> int:
    """Resolve a run's step resolution in {15, 30, 60}, falling back to forecast timestamp diffs."""
    if raw_step is not None:
        try:
            parsed = int(raw_step)
            if parsed in _ALLOWED_STEP_MINUTES:
                return parsed
        except (TypeError, ValueError):
            pass

    if forecast and len(forecast) >= 2:
        diffs: list[float] = []
        times = sorted(_parse_utc_naive(fp.time) for fp in forecast)
        for prev_ts, next_ts in zip(times, times[1:]):
            delta_min = (next_ts - prev_ts).total_seconds() / 60.0
            if delta_min > 0:
                diffs.append(delta_min)
        if diffs:
            median_min = float(np.median(diffs))
            return min(_ALLOWED_STEP_MINUTES, key=lambda candidate: abs(candidate - median_min))

    return 60


def _call_actuals_fetcher(
    fetch_actuals_fn: Callable[..., list[SeriesPoint]],
    entity_id: str,
    start_dt: datetime,
    end_dt: datetime,
    step_minutes: int,
) -> list[SeriesPoint]:
    """Invoke legacy 3-arg or resolution-aware 4-arg actuals fetchers."""
    try:
        sig = inspect.signature(fetch_actuals_fn)
    except (TypeError, ValueError):
        return fetch_actuals_fn(entity_id, start_dt, end_dt)

    params = list(sig.parameters.values())
    if "step_minutes" in sig.parameters:
        sm_param = sig.parameters["step_minutes"]
        if sm_param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return fetch_actuals_fn(entity_id, start_dt, end_dt, step_minutes=step_minutes)
    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 4 or any(
        p.kind == inspect.Parameter.VAR_POSITIONAL for p in params
    ):
        return fetch_actuals_fn(entity_id, start_dt, end_dt, step_minutes)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return fetch_actuals_fn(entity_id, start_dt, end_dt, step_minutes=step_minutes)
    return fetch_actuals_fn(entity_id, start_dt, end_dt)


def _parse_utc_naive(val: str | datetime | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(val)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def historical_shift_baseline(
    history: list[SeriesPoint],
    forecast_times: list[str],
    shift_days: int = 7,
) -> list[float]:
    """Copy historical values from `shift_days` earlier, falling back to 1-day shift or series mean."""
    if not forecast_times:
        return []
    if not history:
        return [0.0 for _ in forecast_times]

    by_ts: dict[pd.Timestamp, float] = {}
    by_hour: dict[int, list[float]] = {}
    all_vals: list[float] = []
    for pt in history:
        ts = _parse_utc_naive(pt.time).round("min")
        val = float(pt.value)
        by_ts[ts] = val
        by_hour.setdefault(ts.hour, []).append(val)
        all_vals.append(val)

    mean_val = float(np.mean(all_vals)) if all_vals else 0.0
    hour_means = {hr: float(np.mean(vals)) for hr, vals in by_hour.items()}

    out: list[float] = []
    for raw_t in forecast_times:
        target_ts = _parse_utc_naive(raw_t).round("min")
        shifted = target_ts - pd.Timedelta(days=shift_days)
        if shifted in by_ts:
            out.append(by_ts[shifted])
            continue
        one_day = target_ts - pd.Timedelta(days=1)
        if one_day in by_ts:
            out.append(by_ts[one_day])
            continue
        out.append(hour_means.get(target_ts.hour, mean_val))
    return out


def compute_metrics(
    predicted: list[ForecastPoint],
    actuals: list[SeriesPoint],
    history: list[SeriesPoint],
    series_id: str,
    horizon_hours: int,
) -> CalibrationMetrics:
    """Compute MAE, RMSE, bias, p10-p90 coverage, 7-day baseline MAE, and skill score."""
    if not predicted or not actuals:
        raise ValueError("predicted and actuals must both be non-empty")

    actual_map = {_parse_utc_naive(pt.time).round("min"): float(pt.value) for pt in actuals}

    matched_preds: list[ForecastPoint] = []
    matched_actuals: list[float] = []
    for fp in predicted:
        key = _parse_utc_naive(fp.time).round("min")
        if key in actual_map:
            matched_preds.append(fp)
            matched_actuals.append(actual_map[key])

    if not matched_preds:
        raise ValueError("No overlapping timestamps between predicted and actuals")

    y_true = np.asarray(matched_actuals, dtype=float)
    y_p10 = np.asarray([fp.p10 for fp in matched_preds], dtype=float)
    y_p50 = np.asarray([fp.p50 for fp in matched_preds], dtype=float)
    y_p90 = np.asarray([fp.p90 for fp in matched_preds], dtype=float)

    errors = y_p50 - y_true
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    bias = float(np.mean(errors))
    coverage = float(np.mean((y_true >= y_p10) & (y_true <= y_p90)))

    baseline_preds = np.asarray(
        historical_shift_baseline(history, [fp.time for fp in matched_preds], shift_days=7),
        dtype=float,
    )
    baseline_mae = float(np.mean(np.abs(baseline_preds - y_true)))
    if baseline_mae > 1e-9:
        skill_score = 1.0 - (mae / baseline_mae)
    else:
        skill_score = 0.0 if mae <= 1e-9 else -1.0

    return CalibrationMetrics(
        series_id=series_id,
        horizon_hours=horizon_hours,
        sample_count=len(matched_preds),
        mae=round(mae, 4),
        rmse=round(rmse, 4),
        bias=round(bias, 4),
        p10_p90_coverage=round(coverage, 4),
        baseline_mae=round(baseline_mae, 4),
        skill_score=round(skill_score, 4),
    )


def apply_conformal_bands(points: list[ForecastPoint], margin: float) -> list[ForecastPoint]:
    """Expand p10/p90 symmetrically by `margin` while preserving quantile monotonicity."""
    adj = max(0.0, float(margin))
    if adj <= 0.0:
        return [pt.model_copy(deep=True) for pt in points]

    adjusted: list[ForecastPoint] = []
    for pt in points:
        new_p10 = max(0.0, round(pt.p10 - adj, 4))
        new_p90 = max(pt.p50, round(pt.p90 + adj, 4))
        new_p25 = pt.p25
        new_p75 = pt.p75
        if new_p25 is not None:
            new_p25 = min(max(new_p25, new_p10), pt.p50)
        if new_p75 is not None:
            new_p75 = max(min(new_p75, new_p90), pt.p50)
        adjusted.append(
            pt.model_copy(
                update={
                    "p10": new_p10,
                    "p25": new_p25,
                    "p75": new_p75,
                    "p90": new_p90,
                }
            )
        )
    return adjusted


class CalibrationStore:
    """SQLite persistence for forecast runs and rolling backtest calibration metrics."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS forecast_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    horizon_hours INTEGER NOT NULL,
                    step_minutes INTEGER NOT NULL DEFAULT 60,
                    scenario_text TEXT NOT NULL DEFAULT '',
                    forecast_json TEXT NOT NULL,
                    history_json TEXT NOT NULL DEFAULT '[]'
                );

                CREATE TABLE IF NOT EXISTS calibration_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL REFERENCES forecast_runs(id),
                    created_at TEXT NOT NULL,
                    series_id TEXT NOT NULL,
                    horizon_hours INTEGER NOT NULL,
                    sample_count INTEGER NOT NULL,
                    mae REAL NOT NULL,
                    rmse REAL NOT NULL,
                    bias REAL NOT NULL,
                    p10_p90_coverage REAL NOT NULL,
                    baseline_mae REAL NOT NULL,
                    skill_score REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS saved_scenarios (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    scenario_text TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'custom',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(forecast_runs)").fetchall()
            }
            if "actuals_json" not in cols:
                conn.execute(
                    "ALTER TABLE forecast_runs ADD COLUMN actuals_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "step_minutes" not in cols:
                conn.execute(
                    "ALTER TABLE forecast_runs ADD COLUMN step_minutes INTEGER NOT NULL DEFAULT 60"
                )
            existing_count = conn.execute("SELECT COUNT(*) FROM saved_scenarios").fetchone()[0]
            if int(existing_count) == 0:
                stamp = datetime.now(timezone.utc).isoformat()
                conn.executemany(
                    """
                    INSERT INTO saved_scenarios (name, scenario_text, category, pinned, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        (name, text, category, 1 if pinned else 0, stamp)
                        for name, text, category, pinned in _STARTER_SCENARIOS
                    ],
                )

    def record_run(
        self,
        entity_id: str,
        model_id: str,
        horizon_hours: int,
        forecast: list[ForecastPoint],
        history: list[SeriesPoint] | None = None,
        scenario_text: str = "",
        step_minutes: int = 60,
        created_at: str | None = None,
    ) -> int:
        """Persist a forecast run and return its database ID."""
        stamp = created_at or datetime.now(timezone.utc).isoformat()
        forecast_json = json.dumps([pt.model_dump(mode="json") for pt in forecast])
        history_json = json.dumps([pt.model_dump(mode="json") for pt in (history or [])])

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO forecast_runs (
                    created_at, entity_id, model_id, horizon_hours, step_minutes,
                    scenario_text, forecast_json, history_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stamp,
                    entity_id,
                    model_id,
                    horizon_hours,
                    step_minutes,
                    scenario_text,
                    forecast_json,
                    history_json,
                ),
            )
            return int(cur.lastrowid)

    def score_against_actuals(
        self,
        run_id: int,
        actuals: list[SeriesPoint],
        history: list[SeriesPoint] | None = None,
        series_id: str | None = None,
    ) -> CalibrationMetrics:
        """Score a stored forecast run against observed actuals and persist the metrics."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT entity_id, horizon_hours, forecast_json, history_json FROM forecast_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Forecast run {run_id} not found")

        forecast = [ForecastPoint.model_validate(item) for item in json.loads(row["forecast_json"])]
        stored_history = (
            history
            if history is not None
            else [SeriesPoint.model_validate(item) for item in json.loads(row["history_json"])]
        )
        metrics = compute_metrics(
            predicted=forecast,
            actuals=actuals,
            history=stored_history,
            series_id=series_id or str(row["entity_id"]),
            horizon_hours=int(row["horizon_hours"]),
        )

        stamp = datetime.now(timezone.utc).isoformat()
        actuals_json = json.dumps([pt.model_dump(mode="json") for pt in actuals])
        with self._connect() as conn:
            conn.execute(
                "UPDATE forecast_runs SET actuals_json = ? WHERE id = ?",
                (actuals_json, run_id),
            )
            conn.execute(
                """
                INSERT INTO calibration_metrics (
                    run_id, created_at, series_id, horizon_hours, sample_count,
                    mae, rmse, bias, p10_p90_coverage, baseline_mae, skill_score
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    stamp,
                    metrics.series_id,
                    metrics.horizon_hours,
                    metrics.sample_count,
                    metrics.mae,
                    metrics.rmse,
                    metrics.bias,
                    metrics.p10_p90_coverage,
                    metrics.baseline_mae,
                    metrics.skill_score,
                ),
            )
        return metrics

    def get_summary(self, limit: int = 20, scored_only: bool = False) -> list[CalibrationRunSummary]:
        """Return recent forecast runs joined with their latest calibration metrics."""
        where_clause = "WHERE m.mae IS NOT NULL" if scored_only else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    r.id,
                    r.created_at,
                    r.entity_id,
                    r.model_id,
                    r.horizon_hours,
                    r.scenario_text,
                    m.mae,
                    m.rmse,
                    m.p10_p90_coverage,
                    m.skill_score
                FROM forecast_runs r
                LEFT JOIN calibration_metrics m
                    ON m.id = (
                        SELECT m2.id
                        FROM calibration_metrics m2
                        WHERE m2.run_id = r.id
                        ORDER BY m2.id DESC
                        LIMIT 1
                    )
                {where_clause}
                ORDER BY r.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            CalibrationRunSummary(
                id=int(row["id"]),
                created_at=str(row["created_at"]),
                entity_id=str(row["entity_id"]),
                model_id=str(row["model_id"]),
                horizon_hours=int(row["horizon_hours"]),
                scenario_text=str(row["scenario_text"]),
                mae=float(row["mae"]) if row["mae"] is not None else None,
                rmse=float(row["rmse"]) if row["rmse"] is not None else None,
                p10_p90_coverage=float(row["p10_p90_coverage"]) if row["p10_p90_coverage"] is not None else None,
                skill_score=float(row["skill_score"]) if row["skill_score"] is not None else None,
            )
            for row in rows
        ]

    def seed_demo_calibration(self, history_df: pd.DataFrame) -> list[CalibrationRunSummary]:
        """Seed rolling backtest runs from history_df if no scored runs exist."""
        existing = self.get_summary(limit=1, scored_only=True)
        if existing:
            return self.get_summary(scored_only=True)
        if history_df is None or history_df.empty:
            return []

        df = history_df.copy()
        val_col = "value" if "value" in df.columns else "load_kw"
        if val_col not in df.columns or "timestamp" not in df.columns:
            return []

        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce").dt.tz_convert("UTC").dt.tz_localize(None)
        df = df.dropna(subset=["timestamp", val_col]).sort_values("timestamp").reset_index(drop=True)
        if len(df) < 48:
            return []

        window_hours = 24
        offsets = [len(df) - 72, len(df) - 48, len(df) - 24]
        valid_cutoffs = [idx for idx in offsets if idx >= 24] or [len(df) - 24]

        for idx in valid_cutoffs:
            hist_slice = df.iloc[:idx]
            act_slice = df.iloc[idx : idx + window_hours]
            if act_slice.empty:
                continue

            history_pts = [
                SeriesPoint(
                    time=pd.Timestamp(r["timestamp"]).tz_localize(timezone.utc).to_pydatetime(),
                    value=float(r[val_col]),
                )
                for _, r in hist_slice.iterrows()
            ]
            actual_pts = [
                SeriesPoint(
                    time=pd.Timestamp(r["timestamp"]).tz_localize(timezone.utc).to_pydatetime(),
                    value=float(r[val_col]),
                )
                for _, r in act_slice.iterrows()
            ]

            # Build deterministic day-type-aware (weekday vs weekend) smoothed diurnal profile
            hist_series = hist_slice.set_index("timestamp")[val_col]
            is_weekend_idx = hist_series.index.day_of_week >= 5
            daytype_group = hist_series.groupby([is_weekend_idx, hist_series.index.hour])
            daytype_profile = daytype_group.mean()
            daytype_std = daytype_group.std().fillna(0.15).clip(lower=0.12)

            hourly_profile = hist_series.groupby(hist_series.index.hour).mean()
            hourly_std = hist_series.groupby(hist_series.index.hour).std().fillna(0.15).clip(lower=0.12)
            overall_mean = float(hist_series.mean())

            predicted_pts: list[ForecastPoint] = []
            for pt in actual_pts:
                ts = _parse_utc_naive(pt.time)
                is_wknd = ts.day_of_week >= 5
                hr = ts.hour
                p_center = float(daytype_profile.get((is_wknd, hr), hourly_profile.get(hr, overall_mean)))
                p_prev = float(daytype_profile.get((is_wknd, (hr - 1) % 24), hourly_profile.get((hr - 1) % 24, p_center)))
                p_next = float(daytype_profile.get((is_wknd, (hr + 1) % 24), hourly_profile.get((hr + 1) % 24, p_center)))
                p50 = 0.10 * p_prev + 0.80 * p_center + 0.10 * p_next

                std_val = float(daytype_std.get((is_wknd, hr), hourly_std.get(hr, 0.16)))
                spread_50 = 0.67449 * std_val
                spread_80 = 1.28155 * std_val
                p10 = max(0.0, p50 - spread_80)
                p25 = max(p10, p50 - spread_50)
                p75 = max(p50, p50 + spread_50)
                p90 = max(p75, p50 + spread_80)
                predicted_pts.append(
                    ForecastPoint(
                        time=ts.tz_localize(timezone.utc).isoformat(),
                        p10=round(p10, 4),
                        p25=round(p25, 4),
                        p50=round(p50, 4),
                        p75=round(p75, 4),
                        p90=round(p90, 4),
                    )
                )

            run_id = self.record_run(
                entity_id="sensor.home_power",
                model_id="demo-backtest",
                horizon_hours=len(actual_pts),
                forecast=predicted_pts,
                history=history_pts,
                scenario_text="",
                created_at=predicted_pts[0].time,
            )
            self.score_against_actuals(run_id, actuals=actual_pts, history=history_pts, series_id="sensor.home_power")

        return self.get_summary(scored_only=True)

    def _matched_pairs(self, entity_id: str) -> list[tuple[ForecastPoint, float, pd.Timestamp]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT forecast_json, history_json, actuals_json FROM forecast_runs WHERE entity_id = ? ORDER BY id ASC",
                (entity_id,),
            ).fetchall()
            if not rows:
                rows = conn.execute(
                    "SELECT forecast_json, history_json, actuals_json FROM forecast_runs ORDER BY id ASC"
                ).fetchall()

        actual_map: dict[pd.Timestamp, float] = {}
        forecasts: list[ForecastPoint] = []
        for row in rows:
            for item in json.loads(row["history_json"] or "[]"):
                pt = SeriesPoint.model_validate(item)
                actual_map[_parse_utc_naive(pt.time).round("min")] = float(pt.value)
            for item in json.loads(row["actuals_json"] or "[]"):
                pt = SeriesPoint.model_validate(item)
                actual_map[_parse_utc_naive(pt.time).round("min")] = float(pt.value)
            for item in json.loads(row["forecast_json"] or "[]"):
                forecasts.append(ForecastPoint.model_validate(item))

        pairs: list[tuple[ForecastPoint, float, pd.Timestamp]] = []
        for fp in forecasts:
            ts = _parse_utc_naive(fp.time).round("min")
            if ts in actual_map:
                pairs.append((fp, actual_map[ts], ts))
        return pairs

    def compute_conformal_margin(self, entity_id: str, alpha: float = 0.2) -> float:
        """Compute finite-sample split-conformal margin for [p10, p90] intervals."""
        pairs = self._matched_pairs(entity_id)
        if pairs:
            nonconf = np.asarray(
                [max(fp.p10 - actual, actual - fp.p90, 0.0) for fp, actual, _ in pairs],
                dtype=float,
            )
            n = len(nonconf)
            q = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
            margin = float(np.quantile(nonconf, q))
            return round(max(0.0, margin), 4)

        with self._connect() as conn:
            row = conn.execute(
                "SELECT AVG(mae) AS mean_mae FROM calibration_metrics WHERE series_id = ?",
                (entity_id,),
            ).fetchone()
        if row is not None and row["mean_mae"] is not None:
            return round(max(0.0, 0.25 * float(row["mean_mae"])), 4)
        return 0.0

    def hourly_error_profile(self, entity_id: str) -> list[dict[str, Any]]:
        """Return 24-hour MAE and bias breakdown across stored scored runs."""
        pairs = self._matched_pairs(entity_id)
        errors_by_hour: dict[int, list[float]] = {h: [] for h in range(24)}
        for fp, actual, ts in pairs:
            errors_by_hour[int(ts.hour)].append(float(fp.p50) - float(actual))

        profile: list[dict[str, Any]] = []
        for hour in range(24):
            errs = errors_by_hour[hour]
            if errs:
                arr = np.asarray(errs, dtype=float)
                mae = round(float(np.mean(np.abs(arr))), 4)
                bias = round(float(np.mean(arr)), 4)
            else:
                mae = 0.0
                bias = 0.0
            profile.append(
                {
                    "hour": hour,
                    "mae": mae,
                    "bias": bias,
                    "sample_count": len(errs),
                }
            )
        return profile

    def list_scenarios(self) -> list[SavedScenario]:
        """List saved scenarios ordered by pinned status and recency."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, name, scenario_text, category, pinned, created_at
                FROM saved_scenarios
                ORDER BY pinned DESC, id ASC
                """
            ).fetchall()
        return [
            SavedScenario(
                id=int(row["id"]),
                name=str(row["name"]),
                scenario_text=str(row["scenario_text"]),
                category=str(row["category"]),
                pinned=bool(row["pinned"]),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]

    def create_scenario(
        self,
        scenario: SavedScenarioCreate | str,
        scenario_text: str | None = None,
        category: str = "custom",
        pinned: bool = False,
    ) -> SavedScenario:
        """Persist a new saved scenario and return the stored record."""
        if isinstance(scenario, SavedScenarioCreate):
            name = scenario.name.strip()
            text = scenario.scenario_text.strip()
            cat = scenario.category.strip() or "custom"
            is_pinned = bool(scenario.pinned)
        else:
            name = str(scenario).strip()
            text = (scenario_text if scenario_text is not None else name).strip()
            cat = category.strip() or "custom"
            is_pinned = bool(pinned)

        stamp = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO saved_scenarios (name, scenario_text, category, pinned, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (name, text, cat, 1 if is_pinned else 0, stamp),
            )
            new_id = int(cur.lastrowid)
        return SavedScenario(
            id=new_id,
            name=name,
            scenario_text=text,
            category=cat,
            pinned=is_pinned,
            created_at=stamp,
        )

    def delete_scenario(self, scenario_id: int) -> bool:
        """Delete a saved scenario by ID; returns True if a row was removed."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM saved_scenarios WHERE id = ?", (scenario_id,))
            return cur.rowcount > 0

    def auto_score_pending_runs(
        self,
        fetch_actuals_fn: Callable[..., list[SeriesPoint]],
        max_runs: int = 10,
        now_utc: datetime | None = None,
    ) -> tuple[int, int]:
        """Score elapsed unscored forecast runs against realized actuals."""
        ref_now = now_utc or datetime.now(timezone.utc)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=timezone.utc)
        else:
            ref_now = ref_now.astimezone(timezone.utc)

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.id, r.entity_id, r.step_minutes, r.forecast_json
                FROM forecast_runs r
                LEFT JOIN calibration_metrics m ON m.run_id = r.id
                WHERE m.id IS NULL AND r.model_id != 'demo-backtest'
                ORDER BY r.id ASC
                """
            ).fetchall()

        scored_count = 0
        for row in rows:
            if scored_count >= max_runs:
                break
            forecast_items = json.loads(row["forecast_json"] or "[]")
            if not forecast_items:
                continue
            forecast = [ForecastPoint.model_validate(item) for item in forecast_items]
            fc_times = [_parse_utc_naive(fp.time).tz_localize(timezone.utc).to_pydatetime() for fp in forecast]
            start_dt = min(fc_times)
            end_dt = max(fc_times)
            if end_dt > ref_now:
                continue

            entity_id = str(row["entity_id"])
            step_minutes = normalize_step_minutes(row["step_minutes"], forecast)
            actuals = _call_actuals_fetcher(
                fetch_actuals_fn, entity_id, start_dt, end_dt, step_minutes
            )
            if not actuals:
                continue

            actual_keys = {_parse_utc_naive(pt.time).round("min") for pt in actuals}
            fc_keys = {_parse_utc_naive(fp.time).round("min") for fp in forecast}
            if len(actual_keys & fc_keys) < 2:
                continue

            try:
                self.score_against_actuals(
                    run_id=int(row["id"]),
                    actuals=actuals,
                    series_id=entity_id,
                )
                scored_count += 1
            except ValueError:
                continue

        with self._connect() as conn:
            remaining = conn.execute(
                """
                SELECT COUNT(*)
                FROM forecast_runs r
                LEFT JOIN calibration_metrics m ON m.run_id = r.id
                WHERE m.id IS NULL AND r.model_id != 'demo-backtest'
                """
            ).fetchone()[0]

        return scored_count, int(remaining)


def run_real_chronos_backtest(
    store: CalibrationStore,
    forecaster: Any,
    history_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    *,
    entity_id: str = "sensor.home_power",
    model_id: str | None = None,
    windows: int = 3,
    horizon_hours: int = 24,
    step_minutes: int = 60,
) -> tuple[int, str, str, CalibrationMetrics | None, list[CalibrationRunSummary]]:
    """Run real out-of-sample Chronos-3 rolling backtests across held-out history windows."""
    resolved_model = model_id or getattr(getattr(forecaster, "settings", None), "model_id", "amazon/chronos-3-tiny")
    resolved_device = "cpu"
    if history_df is None or history_df.empty:
        return 0, resolved_model, resolved_device, None, store.get_summary(scored_only=True)

    df = history_df.copy()
    val_col = next((col for col in ("value", "load_kw", "target") if col in df.columns), None)
    if val_col is None or "timestamp" not in df.columns:
        return 0, resolved_model, resolved_device, None, store.get_summary(scored_only=True)

    df["timestamp"] = (
        pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
    )
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=["timestamp", val_col]).sort_values("timestamp").reset_index(drop=True)

    steps_per_window = max(2, int(round(horizon_hours * 60 / step_minutes)))
    min_context = max(24, steps_per_window)
    if len(df) < min_context + steps_per_window:
        min_context = max(8, len(df) // 2)
    if len(df) < min_context + 2:
        return 0, resolved_model, resolved_device, None, store.get_summary(scored_only=True)

    window_count = max(1, int(windows))
    candidate_cutoffs = [len(df) - k * steps_per_window for k in range(window_count, 0, -1)]
    valid_cutoffs = [
        idx for idx in candidate_cutoffs if idx >= min_context and idx + steps_per_window <= len(df)
    ]
    if not valid_cutoffs and len(df) > min_context + 2:
        valid_cutoffs = [len(df) - min(steps_per_window, len(df) - min_context)]

    all_preds: list[ForecastPoint] = []
    all_actuals: list[SeriesPoint] = []
    runs_scored = 0

    for idx in valid_cutoffs:
        hist_slice = df.iloc[:idx]
        act_slice = df.iloc[idx : idx + steps_per_window]
        if hist_slice.empty or len(act_slice) < 2:
            continue

        hist_input = hist_slice[["timestamp", val_col]].rename(columns={val_col: "value"})
        res = forecaster.forecast(
            history_df=hist_input,
            weather_df=weather_df,
            prediction_length=len(act_slice),
            step_minutes=step_minutes,
            model_id=model_id,
            include_quantiles=False,
        )
        resolved_model = str(res.get("model_id") or resolved_model)
        resolved_device = str(res.get("device") or resolved_device)
        predicted_pts: list[ForecastPoint] = list(res.get("baseline") or [])
        if not predicted_pts:
            continue

        history_pts = [
            SeriesPoint(
                time=pd.Timestamp(r["timestamp"]).tz_localize(timezone.utc).to_pydatetime(),
                value=float(r[val_col]),
            )
            for _, r in hist_slice.iterrows()
        ]
        actual_pts = [
            SeriesPoint(
                time=pd.Timestamp(r["timestamp"]).tz_localize(timezone.utc).to_pydatetime(),
                value=float(r[val_col]),
            )
            for _, r in act_slice.iterrows()
        ]

        run_id = store.record_run(
            entity_id=entity_id,
            model_id=resolved_model,
            horizon_hours=horizon_hours,
            forecast=predicted_pts,
            history=history_pts,
            scenario_text="Chronos-3 rolling backtest",
            step_minutes=step_minutes,
            created_at=predicted_pts[0].time,
        )
        store.score_against_actuals(
            run_id=run_id,
            actuals=actual_pts,
            history=history_pts,
            series_id=entity_id,
        )
        all_preds.extend(predicted_pts)
        all_actuals.extend(actual_pts)
        runs_scored += 1

    summary: CalibrationMetrics | None = None
    if runs_scored > 0 and all_preds and all_actuals:
        full_history_pts = [
            SeriesPoint(
                time=pd.Timestamp(r["timestamp"]).tz_localize(timezone.utc).to_pydatetime(),
                value=float(r[val_col]),
            )
            for _, r in df.iterrows()
        ]
        summary = compute_metrics(
            predicted=all_preds,
            actuals=all_actuals,
            history=full_history_pts,
            series_id=entity_id,
            horizon_hours=horizon_hours,
        )

    runs = store.get_summary(limit=20, scored_only=True)
    return runs_scored, resolved_model, resolved_device, summary, runs
