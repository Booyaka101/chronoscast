"""Tariff schedule generation and net-metering cost evaluation for ChronosCast."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Literal

from .models import ChargeWindow, ForecastPoint, TariffSlot, TariffSummary

TariffTier = Literal["plunge", "cheap", "standard", "peak"]


def _parse_iso(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    return datetime.fromisoformat(cleaned)


def _classify_tier(rate: float, base_rate: float, profile: str = "") -> TariffTier:
    if rate <= 0.0:
        return "plunge"
    if profile == "flat":
        return "standard"
    ref = base_rate if base_rate > 1e-6 else 0.28
    if rate <= ref * 0.15:
        return "plunge"
    if rate < ref * 0.75:
        return "cheap"
    if rate >= ref * 1.25:
        return "peak"
    return "standard"


def _dynamic_spot_rate(ts: datetime, base_rate: float) -> float:
    """Deterministic spot tariff curve with midday solar dip/plunge and evening peak."""
    hour_frac = ts.hour + ts.minute / 60.0
    day_wave = 0.015 * math.sin((ts.timetuple().tm_yday % 14) * 0.45 + hour_frac * 0.25)

    if 12.0 <= hour_frac < 14.0:
        # Midday renewable surplus triggers negative / plunge pricing
        multiplier = -0.10 + 0.02 * math.cos((hour_frac - 12.0) * math.pi)
    elif hour_frac < 6.0 or (11.0 <= hour_frac < 12.0) or (14.0 <= hour_frac < 15.5):
        multiplier = 0.42 + 0.08 * math.sin(hour_frac * 0.7)
    elif 17.0 <= hour_frac < 21.0:
        multiplier = 1.62 + 0.15 * math.sin((hour_frac - 17.0) * math.pi / 4.0)
    else:
        multiplier = 0.96 + 0.08 * math.sin((hour_frac - 6.0) * 0.5)

    return round(base_rate * multiplier + day_wave, 4)


def _tou_rate(ts: datetime, base_rate: float) -> float:
    hour = ts.hour
    if 0 <= hour < 7:
        return round(base_rate * 0.50, 4)
    if 16 <= hour < 21:
        return round(base_rate * 1.50, 4)
    return round(base_rate, 4)


def build_tariff_schedule(
    timestamps: list[str],
    profile: str = "tou_peak_offpeak",
    base_rate: float = 0.28,
    export_rate: float = 0.08,
    custom_rates: list[float] | None = None,
    ha_rates: list[float] | None = None,
) -> list[TariffSlot]:
    """Build per-step import/export tariff slots for flat, TOU, dynamic spot, or custom profiles."""
    if not timestamps:
        return []

    norm_profile = (profile or "tou_peak_offpeak").strip().lower()
    exp_rate = round(float(export_rate), 4)
    override_rates = ha_rates if ha_rates else custom_rates

    slots: list[TariffSlot] = []
    for idx, raw_ts in enumerate(timestamps):
        ts = _parse_iso(raw_ts)
        if norm_profile == "flat":
            imp_rate = round(float(base_rate), 4)
        elif norm_profile == "dynamic_spot":
            imp_rate = _dynamic_spot_rate(ts, float(base_rate))
        elif norm_profile == "custom":
            if override_rates:
                imp_rate = round(float(override_rates[idx % len(override_rates)]), 4)
            else:
                imp_rate = round(float(base_rate), 4)
        else:
            # Default to tou_peak_offpeak
            imp_rate = _tou_rate(ts, float(base_rate))

        tier = _classify_tier(imp_rate, float(base_rate), profile=norm_profile)
        slots.append(
            TariffSlot(
                time=raw_ts,
                import_rate=imp_rate,
                export_rate=exp_rate,
                tier=tier,
            )
        )
    return slots


def _build_charge_window(
    slots: list[TariffSlot],
    steered_load: list[ForecastPoint],
    pv_forecast: list[ForecastPoint],
    start_idx: int,
    end_idx: int,
    step_minutes: int,
) -> ChargeWindow:
    step_hours = step_minutes / 60.0
    count = end_idx - start_idx + 1
    window_slots = slots[start_idx : end_idx + 1]
    avg_rate = sum(slot.import_rate for slot in window_slots) / max(1, count)

    est_cost = 0.0
    for idx in range(start_idx, end_idx + 1):
        load_kw = max(0.0, float(steered_load[idx].p50)) if idx < len(steered_load) else 0.0
        pv_kw = max(0.0, float(pv_forecast[idx].p50)) if idx < len(pv_forecast) else 0.0
        net_import_kwh = max(0.0, load_kw - pv_kw) * step_hours
        est_cost += net_import_kwh * slots[idx].import_rate

    end_dt = _parse_iso(slots[end_idx].time) + timedelta(minutes=step_minutes)
    return ChargeWindow(
        start_time=slots[start_idx].time,
        end_time=end_dt.isoformat(),
        duration_hours=round(count * step_hours, 2),
        avg_rate=round(avg_rate, 4),
        estimated_cost=round(est_cost, 4),
        starts_in_minutes=start_idx * step_minutes,
    )


def _infer_profile(slots: list[TariffSlot]) -> str:
    if any(s.tier == "plunge" or s.import_rate <= 0.0 for s in slots):
        return "dynamic_spot"
    unique_rates = {round(s.import_rate, 4) for s in slots}
    if len(unique_rates) <= 1:
        return "flat"
    return "tou_peak_offpeak"


def evaluate_tariff(
    steered_load: list[ForecastPoint],
    baseline_load: list[ForecastPoint],
    pv_forecast: list[ForecastPoint],
    slots: list[TariffSlot],
    step_minutes: int,
    standing_charge_per_day: float,
    currency: str = "USD",
    flat_rate: float = 0.28,
    profile: str | None = None,
) -> TariffSummary:
    """Compute net import cost, export credit, standing charge, savings vs flat, and optimal windows."""
    n = min(len(steered_load), len(slots))
    resolved_profile = profile or _infer_profile(slots)
    if n == 0:
        return TariffSummary(
            profile=resolved_profile,
            currency=currency,
            standing_charge_per_day=round(float(standing_charge_per_day), 4),
            current_rate=0.0,
            current_tier="standard",
            plunge_pricing=False,
            next_cheap_window=None,
            next_peak_window=None,
            net_cost_p50=0.0,
            baseline_net_cost_p50=0.0,
            standing_charge_total=0.0,
            export_credit_p50=0.0,
            flat_comparison_cost=0.0,
            savings_vs_flat=0.0,
            slots=slots,
        )

    step_hours = step_minutes / 60.0
    import_cost = 0.0
    export_credit = 0.0
    base_import_cost = 0.0
    base_export_credit = 0.0
    flat_import_cost = 0.0

    for idx in range(n):
        load_kw = max(0.0, float(steered_load[idx].p50))
        base_kw = max(0.0, float(baseline_load[idx].p50)) if idx < len(baseline_load) else load_kw
        pv_kw = max(0.0, float(pv_forecast[idx].p50)) if idx < len(pv_forecast) else 0.0
        slot = slots[idx]

        net_import_kwh = max(0.0, load_kw - pv_kw) * step_hours
        export_kwh = max(0.0, pv_kw - load_kw) * step_hours
        base_import_kwh = max(0.0, base_kw - pv_kw) * step_hours
        base_export_kwh = max(0.0, pv_kw - base_kw) * step_hours

        import_cost += net_import_kwh * slot.import_rate
        export_credit += export_kwh * slot.export_rate
        base_import_cost += base_import_kwh * slot.import_rate
        base_export_credit += base_export_kwh * slot.export_rate
        flat_import_cost += net_import_kwh * flat_rate

    standing_total = round((n * step_hours / 24.0) * float(standing_charge_per_day), 4)
    net_cost_p50 = round(import_cost - export_credit + standing_total, 4)
    baseline_net_cost_p50 = round(base_import_cost - base_export_credit + standing_total, 4)
    export_credit_p50 = round(export_credit, 4)
    flat_comparison_cost = round(flat_import_cost - export_credit + standing_total, 4)
    savings_vs_flat = round(flat_comparison_cost - net_cost_p50, 4)

    # Best contiguous 3-hour charge window
    window_steps = min(n, max(1, int(round(3.0 / step_hours))))
    best_start = 0
    best_avg = float("inf")
    for start in range(0, n - window_steps + 1):
        avg_rate = sum(slots[j].import_rate for j in range(start, start + window_steps)) / window_steps
        if avg_rate < best_avg:
            best_avg = avg_rate
            best_start = start
    next_cheap_window = _build_charge_window(
        slots=slots[:n],
        steered_load=steered_load,
        pv_forecast=pv_forecast,
        start_idx=best_start,
        end_idx=best_start + window_steps - 1,
        step_minutes=step_minutes,
    )

    # Next contiguous peak window
    next_peak_window: ChargeWindow | None = None
    peak_indices = [idx for idx in range(n) if slots[idx].tier == "peak"]
    if peak_indices:
        peak_start = peak_indices[0]
        peak_end = peak_start
        while peak_end + 1 < n and slots[peak_end + 1].tier == "peak":
            peak_end += 1
        next_peak_window = _build_charge_window(
            slots=slots[:n],
            steered_load=steered_load,
            pv_forecast=pv_forecast,
            start_idx=peak_start,
            end_idx=peak_end,
            step_minutes=step_minutes,
        )

    plunge_pricing = any(s.tier == "plunge" or s.import_rate <= 0.0 for s in slots[:n])

    return TariffSummary(
        profile=resolved_profile,
        currency=currency,
        standing_charge_per_day=round(float(standing_charge_per_day), 4),
        current_rate=slots[0].import_rate,
        current_tier=slots[0].tier,
        plunge_pricing=plunge_pricing,
        next_cheap_window=next_cheap_window,
        next_peak_window=next_peak_window,
        net_cost_p50=net_cost_p50,
        baseline_net_cost_p50=baseline_net_cost_p50,
        standing_charge_total=standing_total,
        export_credit_p50=export_credit_p50,
        flat_comparison_cost=flat_comparison_cost,
        savings_vs_flat=savings_vs_flat,
        slots=slots[:n],
    )
