"""Local text translation into Chronos-3 licensed statement structures."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import pandas as pd
from chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement, TranslationError, Translator
from pandas.tseries.frequencies import to_offset

from .models import StatementRecord

_WEEKDAYS = {
    "mon": 0,
    "monday": 0,
    "tue": 1,
    "tues": 1,
    "tuesday": 1,
    "wed": 2,
    "wednesday": 2,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "thursday": 3,
    "fri": 4,
    "friday": 4,
    "sat": 5,
    "saturday": 5,
    "sun": 6,
    "sunday": 6,
}


@dataclass(frozen=True)
class _HouseholdRule:
    name: str
    display_name: str
    pattern: re.Pattern[str]
    direction: str  # "up", "down", "pin_zero"
    default_kw: float
    default_hours: float
    whole_window_if_undated: bool = False


_HOUSEHOLD_RULES: tuple[_HouseholdRule, ...] = (
    _HouseholdRule(
        name="outage",
        display_name="Power Outage",
        pattern=re.compile(r"\b(?:outage|power cut|blackout|breaker off|power off|shutdown|mains off)\b"),
        direction="pin_zero",
        default_kw=0.0,
        default_hours=4.0,
    ),
    _HouseholdRule(
        name="ev",
        display_name="EV Charging",
        pattern=re.compile(r"\b(?:ev|electric vehicle|car charger|charging car|tesla|wallbox|charge ev|ev charging)\b"),
        direction="up",
        default_kw=3.7,
        default_hours=5.0,
    ),
    _HouseholdRule(
        name="guests",
        display_name="Guests",
        pattern=re.compile(r"\b(?:guests?|party|visitors?|visiting|hosting|family over|dinner party)\b"),
        direction="up",
        default_kw=1.5,
        default_hours=24.0,
    ),
    _HouseholdRule(
        name="vacation",
        display_name="Away / Vacation",
        pattern=re.compile(r"\b(?:vacation|away|holiday|out of town|nobody home|empty house|traveling|travelling)\b"),
        direction="down",
        default_kw=0.8,
        default_hours=48.0,
        whole_window_if_undated=True,
    ),
    _HouseholdRule(
        name="heatwave",
        display_name="Cooling / Heatwave",
        pattern=re.compile(r"\b(?:heatwave|heat wave|air conditioning|ac|cooling|hvac cooling)\b"),
        direction="up",
        default_kw=1.6,
        default_hours=24.0,
        whole_window_if_undated=True,
    ),
    _HouseholdRule(
        name="cold_snap",
        display_name="Heating / Cold Snap",
        pattern=re.compile(r"\b(?:cold snap|freeze|freezing|heat pump|space heater|electric heat|heating boost)\b"),
        direction="up",
        default_kw=1.8,
        default_hours=24.0,
        whole_window_if_undated=True,
    ),
    _HouseholdRule(
        name="appliance",
        display_name="Heavy Appliance",
        pattern=re.compile(r"\b(?:laundry|washer|washing machine|dryer|tumble dryer|oven|baking|dishwasher|sauna)\b"),
        direction="up",
        default_kw=1.4,
        default_hours=2.0,
    ),
)


def _step_word(n: int) -> str:
    return "step" if n == 1 else "steps"


def _step_minutes_from_freq(freq: str) -> int:
    offset = to_offset(freq)
    delta = pd.Timestamp("2000-01-01") + offset - pd.Timestamp("2000-01-01")
    minutes = int(round(delta.total_seconds() / 60.0))
    return max(1, minutes)


def _format_num(val: float) -> str:
    if abs(val - round(val)) < 1e-3:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def _context_stats(series: pd.Series) -> dict[str, float]:
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if vals.size == 0:
        return {"mean": 1.0, "std": 0.5, "min": 0.0, "max": 2.0, "range": 2.0, "recent": 1.0, "last": 1.0}
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    recent_slice = vals[-min(24, vals.size) :]
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "min": vmin,
        "max": vmax,
        "range": max(0.0, vmax - vmin),
        "recent": float(np.mean(recent_slice)),
        "last": float(vals[-1]),
    }


def _extract_iso_window(clause: str, cutoff: pd.Timestamp, step_minutes: int) -> tuple[int, int] | None:
    iso_re = r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?"
    m = re.search(rf"({iso_re})\s*(?:to|-)\s*({iso_re})", clause)
    if not m:
        return None
    try:
        start_ts = pd.Timestamp(m.group(1))
        end_ts = pd.Timestamp(m.group(2))
        if start_ts.tzinfo is not None:
            start_ts = start_ts.tz_convert("UTC").tz_localize(None)
        if end_ts.tzinfo is not None:
            end_ts = end_ts.tz_convert("UTC").tz_localize(None)
    except Exception:
        return None

    # Date-only end covers the full day
    if len(m.group(2)) == 10:
        end_ts = end_ts + pd.Timedelta(hours=23, minutes=59)

    first_forecast = cutoff + pd.Timedelta(minutes=step_minutes)
    start_step = int(np.floor((start_ts - first_forecast).total_seconds() / (step_minutes * 60.0)))
    end_step = int(np.floor((end_ts - first_forecast).total_seconds() / (step_minutes * 60.0)))
    return start_step, end_step


def _parse_duration_steps(clause: str, step_minutes: int) -> int | None:
    # Remove lead-time phrases ("starting in 6h", "in 6 hours") and ISO dates before checking duration
    cleaned = re.sub(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?", " ", clause)
    cleaned = re.sub(r"\b(?:starting\s+)?in\s+\d+(?:\.\d+)?\s*(?:hours?|hrs?|h|minutes?|mins?|m|days?|d)\b", " ", cleaned)
    m_hours = re.search(r"(?:for|lasts?|lasting|duration)?\s*(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\b", cleaned)
    if m_hours:
        hours = float(m_hours.group(1))
        return max(1, int(round(hours * 60.0 / step_minutes)))
    m_mins = re.search(r"(?:for|lasts?|lasting|duration)?\s*(\d+(?:\.\d+)?)\s*(?:minutes?|mins?|m)\b", cleaned)
    if m_mins:
        mins = float(m_mins.group(1))
        return max(1, int(round(mins / step_minutes)))
    m_days = re.search(r"(?:for|lasts?|lasting|duration)?\s*(\d+(?:\.\d+)?)\s*(?:days?|d)\b", cleaned)
    if m_days:
        hours = float(m_days.group(1)) * 24.0
        return max(1, int(round(hours * 60.0 / step_minutes)))
    return None


def _extract_time_of_day(lower: str) -> tuple[float, float] | None:
    """Return (start_hour, default_duration_hours) from clock times or time-of-day phrases."""
    m_clock = re.search(r"\bat\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", lower)
    if m_clock:
        hour = int(m_clock.group(1))
        minute = int(m_clock.group(2) or 0)
        ampm = (m_clock.group(3) or "").lower()
        if ampm == "pm" and hour < 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        hour = max(0, min(23, hour))
        return hour + minute / 60.0, 4.0

    if "overnight" in lower:
        return 22.0, 8.0
    if re.search(r"\b(?:night|tonight|late)\b", lower):
        return 20.0, 6.0
    if re.search(r"\b(?:evening|dinner)\b", lower):
        return 18.0, 5.0
    if re.search(r"\bafternoon\b", lower):
        return 13.0, 4.0
    if re.search(r"\bmorning\b", lower):
        return 7.0, 4.0
    if re.search(r"\b(?:midday|noon)\b", lower):
        return 12.0, 3.0
    return None


def _parse_start_and_end_steps(
    clause: str,
    cutoff: pd.Timestamp,
    step_minutes: int,
    prediction_length: int,
    default_hours: float,
    whole_window_if_undated: bool,
) -> tuple[int, int, bool] | None:
    """Return (start_step, end_step, has_explicit_end) clamped to [0, prediction_length - 1], or None if out of window."""
    lower = clause.lower()
    first_forecast = cutoff + pd.Timedelta(minutes=step_minutes)
    explicit_dur = _parse_duration_steps(lower, step_minutes)

    iso_win = _extract_iso_window(clause, cutoff, step_minutes)
    if iso_win is not None:
        raw_start, raw_end = iso_win
        if raw_end < 0 or raw_start >= prediction_length:
            return None
        return max(0, raw_start), min(prediction_length - 1, max(0, raw_end)), True

    # Weekday range like "Sat-Sun" or "Saturday to Sunday"
    day_pattern = "|".join(sorted(_WEEKDAYS.keys(), key=len, reverse=True))
    m_range = re.search(rf"\b({day_pattern})\s*(?:-|to|through|until)\s*({day_pattern})\b", lower)
    if m_range:
        d1 = _WEEKDAYS[m_range.group(1)]
        d2 = _WEEKDAYS[m_range.group(2)]
        span_days = (d2 - d1) % 7 + 1
        days_since_d1 = (first_forecast.day_of_week - d1) % 7
        if days_since_d1 < span_days:
            start_day = first_forecast.normalize() - pd.Timedelta(days=days_since_d1)
        else:
            days_ahead_1 = (d1 - first_forecast.day_of_week) % 7
            start_day = first_forecast.normalize() + pd.Timedelta(days=days_ahead_1)
        end_day = start_day + pd.Timedelta(days=span_days) - pd.Timedelta(minutes=step_minutes)
        raw_start = int(round((start_day - first_forecast).total_seconds() / (step_minutes * 60.0)))
        raw_end = int(round((end_day - first_forecast).total_seconds() / (step_minutes * 60.0)))
        if raw_end < 0 or raw_start >= prediction_length:
            return None
        return max(0, raw_start), min(prediction_length - 1, max(0, raw_end)), True

    if "weekend" in lower:
        if first_forecast.day_of_week in (5, 6):
            sat_offset = -(first_forecast.day_of_week - 5)
        else:
            sat_offset = (5 - first_forecast.day_of_week) % 7
        start_day = first_forecast.normalize() + pd.Timedelta(days=sat_offset)
        end_day = start_day + pd.Timedelta(days=2) - pd.Timedelta(minutes=step_minutes)
        raw_start = max(0, int(round((start_day - first_forecast).total_seconds() / (step_minutes * 60.0))))
        raw_end = min(prediction_length - 1, int(round((end_day - first_forecast).total_seconds() / (step_minutes * 60.0))))
        if raw_start < prediction_length and raw_end >= 0:
            return raw_start, max(raw_start, raw_end), True

    tod = _extract_time_of_day(lower)
    m_single_day = re.search(rf"\b(?:on\s+|next\s+|this\s+)?({day_pattern})\b", lower)
    if m_single_day:
        d1 = _WEEKDAYS[m_single_day.group(1)]
        days_ahead = (d1 - first_forecast.day_of_week) % 7
        start_day = first_forecast.normalize() + pd.Timedelta(days=days_ahead)
        if tod is not None:
            tod_hour, tod_default_hrs = tod
            start_day = start_day + pd.Timedelta(hours=tod_hour)
            dur = explicit_dur or max(1, int(round(tod_default_hrs * 60.0 / step_minutes)))
        else:
            dur = explicit_dur or max(1, int(round(24.0 * 60.0 / step_minutes)))
        raw_start = int(round((start_day - first_forecast).total_seconds() / (step_minutes * 60.0)))
        raw_end = raw_start + dur - 1
        if raw_end < 0 or raw_start >= prediction_length:
            return None
        start_step = max(0, raw_start)
        end_step = min(prediction_length - 1, max(start_step, raw_end))
        return start_step, end_step, True

    start_step = 0
    has_explicit_end = explicit_dur is not None

    m_in = re.search(r"\b(?:starting\s+)?in\s+(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\b", lower)
    if m_in:
        start_step = max(0, int(round(float(m_in.group(1)) * 60.0 / step_minutes)))
    elif "tomorrow" in lower:
        offset_hours = tod[0] if tod is not None else 0.0
        tod_dur = tod[1] if tod is not None else 24.0
        target = first_forecast.normalize() + pd.Timedelta(days=1, hours=offset_hours)
        start_step = max(0, int(round((target - first_forecast).total_seconds() / (step_minutes * 60.0))))
        explicit_dur = explicit_dur or max(1, int(round(tod_dur * 60.0 / step_minutes)))
        has_explicit_end = True
    elif tod is not None:
        tod_hour, tod_default_hrs = tod
        candidate = first_forecast.normalize() + pd.Timedelta(hours=tod_hour)
        if candidate < first_forecast:
            candidate = first_forecast
        start_step = max(0, int(round((candidate - first_forecast).total_seconds() / (step_minutes * 60.0))))
        explicit_dur = explicit_dur or max(1, int(round(tod_default_hrs * 60.0 / step_minutes)))
        has_explicit_end = True

    if start_step >= prediction_length:
        return None

    if explicit_dur is not None:
        end_step = min(prediction_length - 1, start_step + explicit_dur - 1)
        return start_step, max(start_step, end_step), True

    if whole_window_if_undated:
        return start_step, prediction_length - 1, False

    dur_steps = max(1, int(round(default_hours * 60.0 / step_minutes)))
    end_step = min(prediction_length - 1, start_step + dur_steps - 1)
    return start_step, max(start_step, end_step), True


def _build_quantity_clause(
    clause: str,
    direction: str,
    default_kw: float,
    stats: dict[str, float],
    *,
    is_jump: bool = False,
) -> tuple[str, tuple[float, ...], float]:
    lower = clause.lower()
    std = stats["std"]
    ctx_range = stats["range"]
    recent = stats["recent"]
    last_val = stats["last"]

    if direction == "pin_zero":
        return "with values at exactly 0 while it lasts", (0.0,), 0.0

    sign = 1.0 if direction == "up" else -1.0
    m_power = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(kw|w)\b", lower)
    m_pct = re.search(r"([+-]?\d+(?:\.\d+)?)\s*%", lower)
    is_double = bool(re.search(r"\bdoubles?\b|\b2x\b", lower))

    if m_pct:
        pct = abs(float(m_pct.group(1)))
        delta = pct / 100.0 * max(abs(recent), 0.1)
        if abs(recent) > 2.0 * std and pct >= 1.0:
            pct_str = _format_num(pct)
            noun = "peak height around" if is_jump else "height about"
            return f"with a {noun} {pct_str}% of its recent level", (max(0.0, last_val + sign * delta),), delta
        if ctx_range > 1e-6:
            rel = max(0.02, min(9.5, delta / ctx_range))
            noun = "peak height around" if is_jump else "height about"
            return f"with a {noun} {rel:.2f} of the context range", (max(0.0, last_val + sign * delta),), delta

    if is_double:
        delta = max(abs(recent), 0.5)
        if abs(recent) > 2.0 * std:
            noun = "peak height around" if is_jump else "height about"
            return f"with a {noun} 100% of its recent level", (max(0.0, last_val + delta),), delta
        if ctx_range > 1e-6:
            rel = max(0.02, min(9.5, delta / ctx_range))
            noun = "peak height around" if is_jump else "height about"
            return f"with a {noun} {rel:.2f} of the context range", (max(0.0, last_val + delta),), delta

    if m_power:
        raw_power = abs(float(m_power.group(1)))
        delta_kw = raw_power / 1000.0 if m_power.group(2) == "w" else raw_power
    else:
        delta_kw = default_kw
        if direction == "down" and not m_pct:
            # For vacation/away, scale down relative to recent load without going below ~0.2 kW
            delta_kw = max(0.25, 0.6 * max(0.1, recent - 0.25))

    target_hint = max(0.0, last_val + sign * delta_kw)
    if delta_kw > 2.0 * std or ctx_range < 1e-6:
        noun = "peak height around" if is_jump else "height about"
        return f"with a {noun} {_format_num(delta_kw)}", (target_hint,), delta_kw

    rel = max(0.02, min(9.5, delta_kw / ctx_range))
    noun = "peak height around" if is_jump else "height about"
    return f"with a {noun} {rel:.2f} of the context range", (target_hint,), delta_kw


def _format_episode_span(
    episodes: Sequence[tuple[int, int]],
    cutoff: pd.Timestamp,
    step_minutes: int,
) -> str:
    if not episodes:
        return "entire forecast window"
    first_forecast = cutoff + pd.Timedelta(minutes=step_minutes)
    parts: list[str] = []
    for s_step, e_step in episodes:
        t_start = first_forecast + pd.Timedelta(minutes=s_step * step_minutes)
        t_end = first_forecast + pd.Timedelta(minutes=(e_step + 1) * step_minutes)
        parts.append(f"{t_start.strftime('%a %H:%M')} to {t_end.strftime('%a %H:%M')} UTC (steps {s_step}-{e_step})")
    return ", ".join(parts)


def _describe_statement(
    st: Statement,
    cutoff: pd.Timestamp,
    step_minutes: int,
    *,
    display_name: str | None = None,
    direction: str | None = None,
    delta_kw: float | None = None,
) -> tuple[str, str]:
    span_desc = _format_episode_span(st.episodes, cutoff, step_minutes)

    if st.type == "censor":
        if st.ceiling is not None:
            val_s = _format_num(st.ceiling)
            return f"Load Ceiling (<= {val_s} kW)", f"Caps forecast load at {val_s} kW over {span_desc}."
        if st.floor is not None:
            val_s = _format_num(st.floor)
            return f"Load Floor (>= {val_s} kW)", f"Enforces minimum load of {val_s} kW over {span_desc}."

    if direction == "pin_zero" or (st.ceiling == 0.0 and st.floor == 0.0):
        name = display_name or "Power Outage"
        return f"{name} (0 kW)", f"Pins load to 0 kW during {span_desc}."

    inferred_dir = direction
    if inferred_dir is None:
        inferred_dir = "down" if "negative" in st.sentence or "downward" in st.sentence else "up"

    sign_str = "-" if inferred_dir == "down" else "+"
    if delta_kw is not None:
        mag_str = f" ({sign_str}{_format_num(delta_kw)} kW)"
    elif st.value_hints:
        mag_str = f" (target ~{_format_num(st.value_hints[0])} kW)"
    else:
        mag_str = ""

    base_name = display_name or (
        "Spike / Impulse" if st.type == "jump" else ("Load Drop" if inferred_dir == "down" else "Load Boost")
    )
    label = f"{base_name}{mag_str}"
    kind_desc = "short impulse shock" if st.type == "jump" else "level shift"
    dir_word = "negative" if inferred_dir == "down" else "positive"
    explanation = f"Applies a {dir_word} {kind_desc}{mag_str} over {span_desc}."
    return label, explanation


def _translate_clause(
    clause: str,
    cutoff: pd.Timestamp,
    step_minutes: int,
    prediction_length: int,
    stats: dict[str, float],
    target: str,
) -> tuple[Statement, str, str] | None:
    lower = clause.lower().strip()
    if not lower:
        return None

    # 1. Check explicit censor / cap / floor clauses
    m_cap = re.search(r"(?:cap|capped|ceiling|limit|max(?:imum)?|at most|below)\s*(?:at|of|to)?\s*(\d+(?:\.\d+)?)\s*(kw|w)\b", lower)
    m_floor = re.search(r"(?:floor|minimum|min|at least|above)\s*(?:at|of|to)?\s*(\d+(?:\.\d+)?)\s*(kw|w)\b", lower)
    if m_cap or m_floor:
        is_cap = m_cap is not None
        m_bound = m_cap or m_floor
        assert m_bound is not None
        raw_bound = float(m_bound.group(1))
        bound_val = raw_bound / 1000.0 if m_bound.group(2) == "w" else raw_bound
        win = _parse_start_and_end_steps(clause, cutoff, step_minutes, prediction_length, 24.0, True)
        if win is None:
            return None
        start_step, end_step, has_explicit_end = win
        val_str = _format_num(bound_val)
        whole_window = not has_explicit_end and start_step == 0 and end_step == prediction_length - 1
        if is_cap:
            if whole_window and stats["min"] < bound_val < stats["max"]:
                sentence = f"a hard ceiling caps future values inside the observed range, at a level about {val_str}."
                episodes: tuple[tuple[int, int], ...] = ()
            else:
                lift = end_step + 1
                sentence = (
                    f"a temporary ceiling caps the values, starting {start_step} {_step_word(start_step)} into the "
                    f"forecast window, lifting {lift} {_step_word(lift)} into the forecast window, at a level about {val_str}."
                )
                episodes = ((start_step, end_step),)
            st = Statement(
                sentence=sentence,
                type="censor",
                variate=target,
                episodes=episodes,
                value_hints=(bound_val,),
                ceiling=bound_val,
            )
            label, explanation = _describe_statement(st, cutoff, step_minutes)
            return st, label, explanation
        else:
            lift = end_step + 1
            sentence = (
                f"a temporary floor props the values up, starting {start_step} {_step_word(start_step)} into the "
                f"forecast window, lifting {lift} {_step_word(lift)} into the forecast window, at a level about {val_str}."
            )
            st = Statement(
                sentence=sentence,
                type="censor",
                variate=target,
                episodes=((start_step, end_step),),
                value_hints=(bound_val,),
                floor=bound_val,
            )
            label, explanation = _describe_statement(st, cutoff, step_minutes)
            return st, label, explanation

    # 2. Match known household event rules
    matched_rule: _HouseholdRule | None = None
    for rule in _HOUSEHOLD_RULES:
        if rule.pattern.search(lower):
            matched_rule = rule
            break

    if matched_rule is None:
        # Generic directional or numeric fallback
        has_down = any(w in lower for w in ("drop", "decrease", "lower", "reduce", "less", "dip", "quiet", "empty"))
        has_up = bool(
            re.search(r"\b(?:increase|higher|more|spike|surge|boost|peak|double|doubles)\b|\d+\s*(?:kw|w|%)", lower)
        )
        if not has_down and not has_up:
            return None
        matched_rule = _HouseholdRule(
            name="generic",
            display_name="Load Adjustment",
            pattern=re.compile(r"$^"),
            direction="down" if has_down and not has_up else "up",
            default_kw=1.0,
            default_hours=6.0,
            whole_window_if_undated="all week" in lower or "whole" in lower,
        )

    win = _parse_start_and_end_steps(
        clause,
        cutoff,
        step_minutes,
        prediction_length,
        matched_rule.default_hours,
        matched_rule.whole_window_if_undated,
    )
    if win is None:
        return None
    start_step, end_step, has_explicit_end = win
    duration_steps = end_step - start_step + 1

    direction_word = "negative" if matched_rule.direction in ("down", "pin_zero") else "positive"
    is_short_jump = (
        (duration_steps <= 3 and matched_rule.name in ("appliance", "generic") and "spike" in lower)
        or (duration_steps <= 3 and matched_rule.name == "appliance")
    )

    if is_short_jump:
        fade = "a one-step impulse" if duration_steps == 1 else f"decaying exponentially over {duration_steps} steps"
        qty, hints, delta_kw = _build_quantity_clause(
            clause, matched_rule.direction, matched_rule.default_kw, stats, is_jump=True
        )
        sentence = (
            f"a one-off {direction_word} shock, at {start_step} {_step_word(start_step)} into the forecast window, "
            f"{fade}, {qty}."
        )
        st = Statement(
            sentence=sentence,
            type="jump",
            variate=target,
            episodes=((start_step, end_step),),
            value_hints=hints,
        )
        label, explanation = _describe_statement(
            st, cutoff, step_minutes, display_name=matched_rule.display_name, direction=matched_rule.direction, delta_kw=delta_kw
        )
        return st, label, explanation

    qty, hints, delta_kw = _build_quantity_clause(
        clause, matched_rule.direction, matched_rule.default_kw, stats, is_jump=False
    )
    floor_val = 0.0 if matched_rule.direction == "pin_zero" else None
    ceiling_val = 0.0 if matched_rule.direction == "pin_zero" else None

    if not has_explicit_end and end_step == prediction_length - 1:
        sentence = (
            f"a lasting {direction_word} level shift, occurring at {start_step} {_step_word(start_step)} into the "
            f"forecast window, settling at a new baseline going forward, {qty}."
        )
    else:
        return_step = end_step + 1
        sentence = (
            f"a temporary {direction_word} level shift, occurring at {start_step} {_step_word(start_step)} into the "
            f"forecast window, returning to the previous baseline {return_step} {_step_word(return_step)} into the "
            f"forecast window, {qty}."
        )

    st = Statement(
        sentence=sentence,
        type="level_shift",
        variate=target,
        episodes=((start_step, end_step),),
        value_hints=hints,
        floor=floor_val,
        ceiling=ceiling_val,
    )
    label, explanation = _describe_statement(
        st, cutoff, step_minutes, display_name=matched_rule.display_name, direction=matched_rule.direction, delta_kw=delta_kw
    )
    return st, label, explanation


def _split_clauses(raw_parts: Sequence[str]) -> list[str]:
    """Split compound household descriptions into independent event clauses."""
    clauses: list[str] = []
    sep_re = re.compile(
        r"[;\n+|]+|\.(?=\s|$)|,\s*(?:and|then|plus)\s+|\s+(?:then|plus)\s+|,\s+|\s+&\s+",
        re.IGNORECASE,
    )
    for part in raw_parts:
        for sub in sep_re.split(part):
            cleaned = sub.strip()
            if not cleaned:
                continue
            # Also split on bare "and" when it joins distinct household rules (e.g. "guests Sat-Sun and EV charging")
            if re.search(r"\s+and\s+", cleaned, flags=re.IGNORECASE):
                and_parts = [p.strip() for p in re.split(r"\s+and\s+", cleaned, flags=re.IGNORECASE) if p.strip()]
                if len(and_parts) >= 2:
                    matched_names: list[str] = []
                    for ap in and_parts:
                        ap_lower = ap.lower()
                        rule_hit = next((r.name for r in _HOUSEHOLD_RULES if r.pattern.search(ap_lower)), None)
                        if rule_hit is not None:
                            matched_names.append(rule_hit)
                    if len(matched_names) >= 2 and len(set(matched_names)) >= 2:
                        clauses.extend(and_parts)
                        continue
            clauses.append(cleaned)
    return clauses


def _to_statement_records(
    statements: Sequence[Statement],
    cutoff: pd.Timestamp,
    step_minutes: int,
    meta_by_sentence: Mapping[str, tuple[str, str]] | None = None,
) -> list[StatementRecord]:
    records: list[StatementRecord] = []
    for st in statements:
        if meta_by_sentence and st.sentence in meta_by_sentence:
            label, explanation = meta_by_sentence[st.sentence]
        else:
            label, explanation = _describe_statement(st, cutoff, step_minutes)
        records.append(
            StatementRecord(
                sentence=st.sentence,
                type=st.type,
                episodes=list(st.episodes),
                variate=st.variate,
                label=label,
                explanation=explanation,
            )
        )
    return records


class OnnxRuntimeUnavailableError(RuntimeError):
    """Raised when the opt-in ONNX/INT8 backend is requested without onnxruntime installed."""


def is_onnx_runtime_available() -> bool:
    """Return True when onnxruntime is importable in the current Python environment."""
    try:
        importlib.import_module("onnxruntime")
        return True
    except ImportError:
        return False


def create_onnx_session(
    model_path: str | Path,
    *,
    providers: Sequence[str] | None = None,
    intra_op_num_threads: int = 2,
) -> Any:
    """Create a lightweight ONNX Runtime InferenceSession with lazy optional import."""
    try:
        ort = importlib.import_module("onnxruntime")
    except ImportError as exc:
        raise OnnxRuntimeUnavailableError(
            "ONNX Runtime is not installed. "
            'Install optional ONNX dependencies with: pip install "chronoscast[onnx]"'
        ) from exc

    resolved_path = Path(model_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"ONNX model file not found: {resolved_path}")

    opts = ort.SessionOptions()
    if hasattr(ort, "GraphOptimizationLevel"):
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, int(intra_op_num_threads))
    resolved_providers = list(providers) if providers else ["CPUExecutionProvider"]
    return ort.InferenceSession(str(resolved_path), sess_options=opts, providers=resolved_providers)


def _onnx_footprint_info(
    model_path: Path | None,
    quantization: str,
    providers: Sequence[str],
    **extra: Any,
) -> dict[str, Any]:
    """Build lightweight ONNX runtime footprint metadata for diagnostics and edge profiling."""
    size_mb: float | None = None
    if model_path is not None and model_path.is_file():
        size_mb = round(model_path.stat().st_size / (1024.0 * 1024.0), 3)
    return {
        "backend": f"onnx-{quantization}",
        "quantization": quantization,
        "providers": list(providers),
        "model_size_mb": size_mb,
        **extra,
    }


def _session_input_names(session: Any) -> set[str]:
    get_inputs = getattr(session, "get_inputs", None)
    if not callable(get_inputs):
        return set()
    names: set[str] = set()
    for meta in get_inputs():
        name = getattr(meta, "name", None)
        if isinstance(name, str) and name:
            names.add(name)
    return names


class OnnxQuantizedTextEncoder:
    """Opt-in quantized ONNX/INT8 text encoder adapter with injectable session for edge devices."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        session: Any | None = None,
        quantization: Literal["int8", "uint8", "fp16", "fp32"] = "int8",
        providers: Sequence[str] | None = None,
        vocab_size: int = 32000,
        max_tokens: int = 128,
        intra_op_num_threads: int = 2,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self.quantization = quantization
        self.providers = list(providers) if providers else ["CPUExecutionProvider"]
        self.vocab_size = max(256, int(vocab_size))
        self.max_tokens = max(8, int(max_tokens))

        if session is not None:
            self.session = session
        else:
            if self.model_path is None:
                raise ValueError("Provide either model_path or an injected ONNX session.")
            self.session = create_onnx_session(
                self.model_path,
                providers=self.providers,
                intra_op_num_threads=intra_op_num_threads,
            )

    def tokenize(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Deterministically hash text tokens into fixed-width int64 input_ids and attention_mask."""
        batch = len(texts)
        input_ids = np.zeros((batch, self.max_tokens), dtype=np.int64)
        attention_mask = np.zeros((batch, self.max_tokens), dtype=np.int64)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9]+|[%+-]", text.lower())[: self.max_tokens]
            if not tokens:
                input_ids[row_idx, 0] = 1
                attention_mask[row_idx, 0] = 1
                continue
            for col_idx, tok in enumerate(tokens):
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
                token_id = 2 + (int.from_bytes(digest, "little") % (self.vocab_size - 2))
                input_ids[row_idx, col_idx] = token_id
                attention_mask[row_idx, col_idx] = 1
        return input_ids, attention_mask

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode statement strings into L2-normalized float32 embeddings via the ONNX session."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        input_ids, attention_mask = self.tokenize(texts)
        full_feed = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        declared = _session_input_names(self.session)
        feed = {k: v for k, v in full_feed.items() if k in declared} if declared else full_feed
        if not feed:
            feed = full_feed

        outputs = self.session.run(None, feed)
        if not outputs:
            raise RuntimeError("ONNX text encoder session returned no outputs.")
        raw = np.asarray(outputs[0], dtype=np.float32)

        if raw.ndim == 3:
            mask = attention_mask[:, :, None].astype(np.float32)
            denom = np.maximum(1.0, np.sum(mask, axis=1))
            pooled = np.sum(raw * mask, axis=1) / denom
        elif raw.ndim == 2:
            pooled = raw
        elif raw.ndim == 1:
            pooled = raw.reshape(1, -1)
        else:
            raise ValueError(f"Unsupported ONNX text embedding output shape: {raw.shape}")

        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return pooled / np.maximum(norms, 1e-8)

    def footprint_info(self) -> dict[str, Any]:
        """Return lightweight runtime metadata for diagnostics and edge profiling."""
        return _onnx_footprint_info(
            self.model_path,
            self.quantization,
            self.providers,
            vocab_size=self.vocab_size,
            max_tokens=self.max_tokens,
        )


class LocalTextTranslator(Translator):
    """Chronos-3 Translator backed by an optional local Ollama/OpenAI HTTP endpoint with deterministic fallback."""

    def __init__(
        self,
        ollama_url: str = "",
        ollama_model: str = "llama3.2",
        *,
        max_workers: int = 4,
        text_version: int = 1,
        context_length: int = 32768,
        max_attempts: int = 2,
        onnx_encoder: OnnxQuantizedTextEncoder | None = None,
    ) -> None:
        super().__init__(
            max_workers=max_workers,
            text_version=text_version,
            context_length=context_length,
            max_attempts=max_attempts,
        )
        self.ollama_url = ollama_url.strip()
        self.ollama_model = ollama_model.strip() or "llama3.2"
        self.onnx_encoder = onnx_encoder

    @classmethod
    def from_onnx(
        cls,
        model_path: str | Path | None = None,
        *,
        session: Any | None = None,
        quantization: Literal["int8", "uint8", "fp16", "fp32"] = "int8",
        providers: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> LocalTextTranslator:
        """Build a LocalTextTranslator attached to a quantized ONNX/INT8 text encoder."""
        encoder = OnnxQuantizedTextEncoder(
            model_path=model_path,
            session=session,
            quantization=quantization,
            providers=providers,
        )
        return cls(onnx_encoder=encoder, **kwargs)

    def encode_statements(
        self,
        statements: Sequence[StatementRecord | Statement | str],
    ) -> np.ndarray | None:
        """Encode translated statements with the opt-in ONNX/INT8 text encoder if configured."""
        if self.onnx_encoder is None or not statements:
            return None
        sentences = [
            item if isinstance(item, str) else item.sentence
            for item in statements
        ]
        return self.onnx_encoder.encode(sentences)

    def _complete(self, system: Sequence[str], user: str, tool: Mapping[str, Any]) -> dict[str, Any]:
        """Call local Ollama or OpenAI-compatible chat completions API with tool calling."""
        if not self.ollama_url:
            raise TranslationError("ollama_url is not configured")

        system_prompt = "\n\n".join(system)
        tool_spec = {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user},
        ]

        base = self.ollama_url.rstrip("/")
        is_openai = base.endswith("/v1") or base.endswith("/chat/completions")
        endpoint = base if base.endswith("/chat/completions") else (f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/api/chat")

        payload: dict[str, Any] = {
            "model": self.ollama_model,
            "messages": messages,
            "tools": [tool_spec],
            "stream": False,
        }
        if not is_openai:
            payload["options"] = {"temperature": 0.0}
        else:
            payload["temperature"] = 0.0

        try:
            with httpx.Client(timeout=20.0) as client:
                resp = client.post(endpoint, json=payload)
                resp.raise_for_status()
                body = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise TranslationError(f"Local LLM request failed: {exc}") from exc

        message = body["choices"][0]["message"] if is_openai and body.get("choices") else body.get("message", {})
        if not isinstance(message, dict):
            raise TranslationError("Local LLM response missing message object")

        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            fn = tool_calls[0].get("function", {})
            args = fn.get("arguments")
            if isinstance(args, dict):
                return args
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError as exc:
                    raise TranslationError(f"Invalid tool arguments JSON: {exc}") from exc

        content = str(message.get("content") or "").strip()
        if content.startswith("{"):
            try:
                parsed = json.loads(content)
                if isinstance(parsed, dict) and "per_variate" in parsed:
                    return parsed
            except json.JSONDecodeError:
                pass

        raise TranslationError("Local LLM did not invoke the translation tool")

    def translate_deterministic(
        self,
        df: pd.DataFrame,
        scenario_text: str,
        calendar_events: Sequence[str],
        prediction_length: int,
        *,
        item_id: str = "home_load",
        target: str = "target",
        freq: str = "1h",
        timestamp_column: str = "timestamp",
    ) -> ForecastTexts | None:
        """Deterministically translate household text and calendar events into Chronos-3 ForecastTexts."""
        return translate_deterministic(
            df=df,
            scenario_text=scenario_text,
            calendar_events=calendar_events,
            prediction_length=prediction_length,
            item_id=item_id,
            target=target,
            freq=freq,
            timestamp_column=timestamp_column,
            text_version=self.text_version,
        )

    def translate_household(
        self,
        df: pd.DataFrame,
        future_df: pd.DataFrame | None,
        scenario_text: str,
        calendar_events: list[str],
        prediction_length: int,
        item_id: str = "home_load",
        target: str = "target",
        freq: str = "1h",
        cache_dir: Path | None = None,
    ) -> tuple[ForecastTexts | None, list[StatementRecord]]:
        """Translate scenario text and calendar events via local LLM (if configured) or deterministic rules."""
        combined_parts = [p.strip() for p in [scenario_text, *(calendar_events or [])] if p and p.strip()]
        if not combined_parts:
            return None, []

        cutoff = pd.Timestamp(df["timestamp"].iloc[-1])
        if cutoff.tzinfo is not None:
            cutoff = cutoff.tz_convert("UTC").tz_localize(None)

        step_minutes = _step_minutes_from_freq(freq)
        cache_path: Path | None = None
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            key_src = json.dumps(
                {
                    "v": 2,
                    "cutoff": cutoff.isoformat(),
                    "freq": freq,
                    "prediction_length": prediction_length,
                    "item_id": item_id,
                    "target": target,
                    "scenario": scenario_text.strip(),
                    "events": [e.strip() for e in calendar_events if e.strip()],
                    "ollama": f"{self.ollama_url}|{self.ollama_model}" if self.ollama_url else "",
                },
                sort_keys=True,
            )
            digest = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:16]
            cache_path = cache_dir / f"texts_{digest}.json"
            if cache_path.is_file():
                try:
                    cached = ForecastTexts.load(cache_path)
                    if (
                        cached.prediction_length == prediction_length
                        and to_offset(cached.freq) == to_offset(freq)
                        and item_id in cached.items
                        and cached.items[item_id].cutoff == cutoff
                    ):
                        _, meta = _translate_deterministic_with_meta(
                            df=df,
                            scenario_text=scenario_text,
                            calendar_events=calendar_events,
                            prediction_length=prediction_length,
                            item_id=item_id,
                            target=target,
                            freq=freq,
                            text_version=self.text_version,
                        )
                        return cached, _to_statement_records(
                            cached.items[item_id].statements, cutoff, step_minutes, meta
                        )
                except Exception:
                    pass

        texts_obj: ForecastTexts | None = None
        meta_by_sentence: dict[str, tuple[str, str]] = {}
        if self.ollama_url:
            combined_text = "\n".join(combined_parts)
            try:
                candidate = self.translate_df(
                    df,
                    text={item_id: combined_text},
                    prediction_length=prediction_length,
                    future_df=future_df,
                    target=target,
                    freq=freq,
                    strict=False,
                )
                item = candidate.items.get(item_id)
                if item is not None and item.statements:
                    texts_obj = candidate
            except Exception:
                texts_obj = None

        if texts_obj is None:
            texts_obj, meta_by_sentence = _translate_deterministic_with_meta(
                df=df,
                scenario_text=scenario_text,
                calendar_events=calendar_events,
                prediction_length=prediction_length,
                item_id=item_id,
                target=target,
                freq=freq,
                text_version=self.text_version,
            )

        if texts_obj is None or item_id not in texts_obj.items or not texts_obj.items[item_id].statements:
            return None, []

        if cache_path is not None:
            try:
                texts_obj.save(cache_path)
            except OSError:
                pass

        return texts_obj, _to_statement_records(
            texts_obj.items[item_id].statements, cutoff, step_minutes, meta_by_sentence
        )


def _translate_deterministic_with_meta(
    df: pd.DataFrame,
    scenario_text: str,
    calendar_events: Sequence[str],
    prediction_length: int,
    *,
    item_id: str = "home_load",
    target: str = "target",
    freq: str = "1h",
    timestamp_column: str = "timestamp",
    text_version: int = 1,
) -> tuple[ForecastTexts | None, dict[str, tuple[str, str]]]:
    """Zero-LLM deterministic translation returning ForecastTexts plus per-statement (label, explanation)."""
    raw_parts = [p.strip() for p in [scenario_text, *(calendar_events or [])] if p and p.strip()]
    if not raw_parts or df.empty:
        return None, {}

    cutoff = pd.Timestamp(df[timestamp_column].iloc[-1])
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert("UTC").tz_localize(None)

    step_minutes = _step_minutes_from_freq(freq)
    stats = _context_stats(df[target])

    clauses = _split_clauses(raw_parts)
    statements: list[Statement] = []
    meta_by_sentence: dict[str, tuple[str, str]] = {}
    seen_sentences: set[str] = set()

    for clause in clauses:
        translated = _translate_clause(
            clause=clause,
            cutoff=cutoff,
            step_minutes=step_minutes,
            prediction_length=prediction_length,
            stats=stats,
            target=target,
        )
        if translated is None:
            continue
        st, label, explanation = translated
        if st.sentence not in seen_sentences:
            seen_sentences.add(st.sentence)
            statements.append(st)
            meta_by_sentence[st.sentence] = (label, explanation)

    if not statements:
        return None, {}

    texts = ForecastTexts(
        freq=freq,
        prediction_length=prediction_length,
        text_version=text_version,
        items={item_id: ItemTranslation(cutoff=cutoff, statements=tuple(statements))},
        failures={},
    )
    return texts, meta_by_sentence


def translate_deterministic(
    df: pd.DataFrame,
    scenario_text: str,
    calendar_events: Sequence[str],
    prediction_length: int,
    *,
    item_id: str = "home_load",
    target: str = "target",
    freq: str = "1h",
    timestamp_column: str = "timestamp",
    text_version: int = 1,
) -> ForecastTexts | None:
    """Zero-LLM deterministic translation of household events into Chronos-3 ForecastTexts."""
    texts, _ = _translate_deterministic_with_meta(
        df=df,
        scenario_text=scenario_text,
        calendar_events=calendar_events,
        prediction_length=prediction_length,
        item_id=item_id,
        target=target,
        freq=freq,
        timestamp_column=timestamp_column,
        text_version=text_version,
    )
    return texts


def translate_household(
    df: pd.DataFrame,
    future_df: pd.DataFrame | None,
    scenario_text: str,
    calendar_events: list[str],
    prediction_length: int,
    item_id: str = "home_load",
    target: str = "target",
    freq: str = "1h",
    cache_dir: Path | None = None,
    ollama_url: str = "",
    ollama_model: str = "llama3.2",
) -> tuple[ForecastTexts | None, list[StatementRecord]]:
    """Convenience wrapper that constructs a LocalTextTranslator and translates household events."""
    translator = LocalTextTranslator(ollama_url=ollama_url, ollama_model=ollama_model)
    return translator.translate_household(
        df=df,
        future_df=future_df,
        scenario_text=scenario_text,
        calendar_events=calendar_events,
        prediction_length=prediction_length,
        item_id=item_id,
        target=target,
        freq=freq,
        cache_dir=cache_dir,
    )
