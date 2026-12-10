"""Tariff schedule generation, Home Assistant tariff extraction, and cost evaluation."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone as dt_timezone, tzinfo
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .models import ChargeWindow, ForecastPoint, TariffSlot, TariffSummary

TariffTier = Literal["plunge", "cheap", "standard", "peak"]


def _resolve_tz(timezone_name: str | None) -> tzinfo:
    if not timezone_name:
        return dt_timezone.utc
    cleaned = timezone_name.strip()
    if not cleaned or cleaned.upper() == "UTC":
        return dt_timezone.utc
    if cleaned.lower() == "local":
        return datetime.now().astimezone().tzinfo or dt_timezone.utc
    try:
        return ZoneInfo(cleaned)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        return dt_timezone.utc


def _parse_iso(raw: str, default_tz: tzinfo = dt_timezone.utc) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=default_tz)
    return dt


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


def _to_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    return val


def _extract_intervals(
    items: Any,
    *,
    start_keys: tuple[str, ...],
    end_keys: tuple[str, ...],
    value_keys: tuple[str, ...],
    default_tz: tzinfo,
    default_duration: timedelta = timedelta(hours=1),
) -> list[tuple[datetime, datetime, float]]:
    if not isinstance(items, list):
        return []
    parsed: list[tuple[datetime, datetime | None, float]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        start_raw = next((item.get(k) for k in start_keys if item.get(k) is not None), None)
        val_raw = next((item.get(k) for k in value_keys if item.get(k) is not None), None)
        val = _to_float(val_raw)
        if start_raw is None or val is None:
            continue
        try:
            start_dt = _parse_iso(str(start_raw), default_tz=default_tz)
        except ValueError:
            continue
        end_raw = next((item.get(k) for k in end_keys if item.get(k) is not None), None)
        end_dt: datetime | None = None
        if end_raw is not None:
            try:
                end_dt = _parse_iso(str(end_raw), default_tz=default_tz)
            except ValueError:
                end_dt = None
        parsed.append((start_dt, end_dt, val))

    if not parsed:
        return []
    parsed.sort(key=lambda row: row[0])

    intervals: list[tuple[datetime, datetime, float]] = []
    for idx, (start_dt, end_dt, val) in enumerate(parsed):
        if end_dt is None or end_dt <= start_dt:
            if idx + 1 < len(parsed) and parsed[idx + 1][0] > start_dt:
                end_dt = parsed[idx + 1][0]
            else:
                end_dt = start_dt + default_duration
        intervals.append((start_dt, end_dt, val))
    return intervals


def _align_intervals_to_timestamps(
    intervals: list[tuple[datetime, datetime, float]],
    timestamps: list[str],
    tz: tzinfo,
) -> list[float]:
    intervals_utc = [
        (s.astimezone(dt_timezone.utc), e.astimezone(dt_timezone.utc), v)
        for s, e, v in intervals
    ]
    by_local_hm: dict[tuple[int, int], float] = {}
    for s_utc, _, val in intervals_utc:
        local_s = s_utc.astimezone(tz)
        by_local_hm[(local_s.hour, local_s.minute)] = val

    aligned: list[float] = []
    for raw_ts in timestamps:
        target_utc = _parse_iso(raw_ts).astimezone(dt_timezone.utc)
        matched: float | None = None
        for s_utc, e_utc, val in intervals_utc:
            if s_utc <= target_utc < e_utc:
                matched = val
                break
        if matched is None:
            if target_utc < intervals_utc[0][0]:
                local_t = target_utc.astimezone(tz)
                matched = by_local_hm.get((local_t.hour, local_t.minute), intervals_utc[0][2])
            else:
                local_t = target_utc.astimezone(tz)
                matched = by_local_hm.get((local_t.hour, local_t.minute))
                if matched is None:
                    matched = by_local_hm.get((local_t.hour, 0), intervals_utc[-1][2])
        aligned.append(round(float(matched), 4))
    return aligned


def extract_ha_tariff_rates(
    state_payload: dict[str, Any],
    timestamps: list[str],
    timezone_name: str = "UTC",
) -> list[float] | None:
    """Extract per-timestamp import rates from Home Assistant tariff sensor payloads.

    Supports Nord Pool (raw_today/raw_tomorrow or today/tomorrow), Octopus Agile (rates),
    Amber Electric (forecasts), Tibber (prices), generic HAFO (forecast), and scalar state.
    """
    if not timestamps or not isinstance(state_payload, dict):
        return None

    tz = _resolve_tz(timezone_name)
    attrs = state_payload.get("attributes")
    if not isinstance(attrs, dict):
        attrs = {}

    # 1. Nord Pool raw_today / raw_tomorrow
    if isinstance(attrs.get("raw_today"), list) and attrs.get("raw_today"):
        raw_items = list(attrs["raw_today"])
        if isinstance(attrs.get("raw_tomorrow"), list):
            raw_items.extend(attrs["raw_tomorrow"])
        intervals = _extract_intervals(
            raw_items,
            start_keys=("start", "start_time"),
            end_keys=("end", "end_time"),
            value_keys=("value", "price"),
            default_tz=tz,
        )
        if intervals:
            return _align_intervals_to_timestamps(intervals, timestamps, tz)

    # 2. Octopus Agile (attributes.rates: start / end / value_inc_vat)
    if isinstance(attrs.get("rates"), list) and attrs.get("rates"):
        intervals = _extract_intervals(
            attrs["rates"],
            start_keys=("start", "valid_from"),
            end_keys=("end", "valid_to"),
            value_keys=("value_inc_vat", "value_exc_vat", "value"),
            default_tz=tz,
            default_duration=timedelta(minutes=30),
        )
        if intervals:
            return _align_intervals_to_timestamps(intervals, timestamps, tz)

    # 3. Amber Electric (attributes.forecasts: start_time / end_time / per_kwh)
    if isinstance(attrs.get("forecasts"), list) and attrs.get("forecasts"):
        intervals = _extract_intervals(
            attrs["forecasts"],
            start_keys=("start_time", "nem_time", "start"),
            end_keys=("end_time", "end"),
            value_keys=("per_kwh", "spot_per_kwh", "value"),
            default_tz=tz,
            default_duration=timedelta(minutes=30),
        )
        if intervals:
            return _align_intervals_to_timestamps(intervals, timestamps, tz)

    # 4. Tibber (attributes.prices: startsAt / total)
    if isinstance(attrs.get("prices"), list) and attrs.get("prices"):
        intervals = _extract_intervals(
            attrs["prices"],
            start_keys=("startsAt", "starts_at", "start"),
            end_keys=("endsAt", "ends_at", "end"),
            value_keys=("total", "energy", "value"),
            default_tz=tz,
            default_duration=timedelta(hours=1),
        )
        if intervals:
            return _align_intervals_to_timestamps(intervals, timestamps, tz)

    # 5. Nord Pool / Tibber list-based today / tomorrow (hourly or sub-hourly floats)
    if isinstance(attrs.get("today"), list) and attrs.get("today"):
        today_vals = [_to_float(v) for v in attrs["today"]]
        valid_today = [v for v in today_vals if v is not None]
        if valid_today and len(valid_today) == len(today_vals):
            first_local = _parse_iso(timestamps[0]).astimezone(tz)
            day0 = first_local.replace(hour=0, minute=0, second=0, microsecond=0)
            step_mins = max(1, (24 * 60) // len(valid_today))
            slot_delta = timedelta(minutes=step_mins)
            intervals = []
            for idx, val in enumerate(valid_today):
                s_dt = day0 + idx * slot_delta
                intervals.append((s_dt, s_dt + slot_delta, val))

            tomorrow_raw = attrs.get("tomorrow")
            if isinstance(tomorrow_raw, list) and tomorrow_raw:
                tmrw_vals = [_to_float(v) for v in tomorrow_raw]
                if all(v is not None for v in tmrw_vals):
                    day1 = day0 + timedelta(days=1)
                    tmrw_step = timedelta(minutes=max(1, (24 * 60) // len(tmrw_vals)))
                    for idx, val in enumerate(tmrw_vals):
                        assert val is not None
                        s_dt = day1 + idx * tmrw_step
                        intervals.append((s_dt, s_dt + tmrw_step, val))
            return _align_intervals_to_timestamps(intervals, timestamps, tz)

    # 6. Generic / HAFO attributes.forecast (time / value)
    if isinstance(attrs.get("forecast"), list) and attrs.get("forecast"):
        intervals = _extract_intervals(
            attrs["forecast"],
            start_keys=("time", "datetime", "start", "start_time"),
            end_keys=("end", "end_time"),
            value_keys=("value", "price", "rate"),
            default_tz=tz,
        )
        if intervals:
            return _align_intervals_to_timestamps(intervals, timestamps, tz)

    # 7. Scalar numeric state fallback
    scalar = _to_float(state_payload.get("state"))
    if scalar is not None:
        return [round(scalar, 4) for _ in timestamps]

    return None


def build_tariff_schedule(
    timestamps: list[str],
    profile: str = "tou_peak_offpeak",
    base_rate: float = 0.28,
    export_rate: float = 0.08,
    custom_rates: list[float] | None = None,
    ha_rates: list[float] | None = None,
    timezone: str = "UTC",
) -> list[TariffSlot]:
    """Build per-step import/export tariff slots in the configured timezone."""
    if not timestamps:
        return []

    norm_profile = (profile or "tou_peak_offpeak").strip().lower()
    exp_rate = round(float(export_rate), 4)
    tz = _resolve_tz(timezone)

    slots: list[TariffSlot] = []
    for idx, raw_ts in enumerate(timestamps):
        utc_ts = _parse_iso(raw_ts).astimezone(dt_timezone.utc)
        local_ts = utc_ts.astimezone(tz)

        if ha_rates:
            imp_rate = round(float(ha_rates[idx % len(ha_rates)]), 4)
            tier_profile = "custom"
        elif norm_profile == "flat":
            imp_rate = round(float(base_rate), 4)
            tier_profile = "flat"
        elif norm_profile == "dynamic_spot":
            imp_rate = _dynamic_spot_rate(local_ts, float(base_rate))
            tier_profile = "dynamic_spot"
        elif norm_profile == "custom":
            if custom_rates:
                imp_rate = round(float(custom_rates[idx % len(custom_rates)]), 4)
            else:
                imp_rate = round(float(base_rate), 4)
            tier_profile = "custom"
        else:
            imp_rate = _tou_rate(local_ts, float(base_rate))
            tier_profile = "tou_peak_offpeak"

        tier = _classify_tier(imp_rate, float(base_rate), profile=tier_profile)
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
    timezone: str = "UTC",
    source: str = "profile",
) -> TariffSummary:
    """Compute net import cost, export credit, standing charge, savings vs flat, and optimal windows."""
    n = min(len(steered_load), len(slots))
    resolved_profile = profile or _infer_profile(slots)
    if n == 0:
        return TariffSummary(
            profile=resolved_profile,
            currency=currency,
            timezone=timezone,
            source=source,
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
        timezone=timezone,
        source=source,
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
