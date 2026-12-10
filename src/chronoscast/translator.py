"""Local text translation into Chronos-3 licensed statement structures."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    keywords: tuple[str, ...]
    direction: str  # "up", "down", "pin_zero"
    default_kw: float
    default_hours: float
    whole_window_if_undated: bool = False


_HOUSEHOLD_RULES: tuple[_HouseholdRule, ...] = (
    _HouseholdRule(
        name="outage",
        keywords=("outage", "power cut", "blackout", "breaker off", "power off", "shutdown", "mains off"),
        direction="pin_zero",
        default_kw=0.0,
        default_hours=4.0,
    ),
    _HouseholdRule(
        name="ev",
        keywords=("ev ", "ev-", "electric vehicle", "car charger", "charging car", "tesla", "wallbox", "charge ev", "ev charging"),
        direction="up",
        default_kw=3.7,
        default_hours=5.0,
    ),
    _HouseholdRule(
        name="guests",
        keywords=("guest", "guests", "party", "visitors", "visiting", "hosting", "family over", "dinner party"),
        direction="up",
        default_kw=1.5,
        default_hours=24.0,
    ),
    _HouseholdRule(
        name="vacation",
        keywords=("vacation", "away", "holiday", "out of town", "nobody home", "empty house", "traveling", "travelling"),
        direction="down",
        default_kw=0.8,
        default_hours=48.0,
        whole_window_if_undated=True,
    ),
    _HouseholdRule(
        name="heatwave",
        keywords=("heatwave", "heat wave", "air conditioning", "ac running", "ac on", "cooling", "hvac cooling"),
        direction="up",
        default_kw=1.6,
        default_hours=24.0,
        whole_window_if_undated=True,
    ),
    _HouseholdRule(
        name="cold_snap",
        keywords=("cold snap", "freeze", "freezing", "heat pump", "space heater", "electric heat", "heating boost"),
        direction="up",
        default_kw=1.8,
        default_hours=24.0,
        whole_window_if_undated=True,
    ),
    _HouseholdRule(
        name="appliance",
        keywords=("laundry", "washer", "washing machine", "dryer", "tumble dryer", "oven", "baking", "dishwasher", "sauna"),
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
    m_hours = re.search(r"(?:for|lasts?|lasting|duration)?\s*(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\b", clause)
    if m_hours:
        hours = float(m_hours.group(1))
        return max(1, int(round(hours * 60.0 / step_minutes)))
    m_days = re.search(r"(?:for|lasts?|lasting)?\s*(\d+(?:\.\d+)?)\s*(?:days?|d)\b", clause)
    if m_days:
        hours = float(m_days.group(1)) * 24.0
        return max(1, int(round(hours * 60.0 / step_minutes)))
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
        days_ahead_1 = (d1 - first_forecast.dayofweek) % 7
        span_days = (d2 - d1) % 7 + 1
        start_day = first_forecast.normalize() + pd.Timedelta(days=days_ahead_1)
        end_day = start_day + pd.Timedelta(days=span_days) - pd.Timedelta(minutes=step_minutes)
        raw_start = int(round((start_day - first_forecast).total_seconds() / (step_minutes * 60.0)))
        raw_end = int(round((end_day - first_forecast).total_seconds() / (step_minutes * 60.0)))
        if raw_end < 0 or raw_start >= prediction_length:
            return None
        return max(0, raw_start), min(prediction_length - 1, max(0, raw_end)), True

    if "weekend" in lower:
        sat_offset = (5 - first_forecast.dayofweek) % 7
        start_day = first_forecast.normalize() + pd.Timedelta(days=sat_offset)
        end_day = start_day + pd.Timedelta(days=2) - pd.Timedelta(minutes=step_minutes)
        raw_start = max(0, int(round((start_day - first_forecast).total_seconds() / (step_minutes * 60.0))))
        raw_end = min(prediction_length - 1, int(round((end_day - first_forecast).total_seconds() / (step_minutes * 60.0))))
        if raw_start < prediction_length:
            return raw_start, max(raw_start, raw_end), True

    m_single_day = re.search(rf"\b(?:on\s+|next\s+|this\s+)?({day_pattern})\b", lower)
    if m_single_day:
        d1 = _WEEKDAYS[m_single_day.group(1)]
        days_ahead = (d1 - first_forecast.dayofweek) % 7
        start_day = first_forecast.normalize() + pd.Timedelta(days=days_ahead)
        raw_start = max(0, int(round((start_day - first_forecast).total_seconds() / (step_minutes * 60.0))))
        dur = explicit_dur or max(1, int(round(24.0 * 60.0 / step_minutes)))
        if raw_start >= prediction_length:
            return None
        return raw_start, min(prediction_length - 1, raw_start + dur - 1), True

    start_step = 0
    has_explicit_end = explicit_dur is not None

    m_in = re.search(r"\b(?:starting\s+)?in\s+(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\b", lower)
    if m_in:
        start_step = max(0, int(round(float(m_in.group(1)) * 60.0 / step_minutes)))
    elif "tomorrow evening" in lower:
        target = first_forecast.normalize() + pd.Timedelta(days=1, hours=18)
        start_step = max(0, int(round((target - first_forecast).total_seconds() / (step_minutes * 60.0))))
        explicit_dur = explicit_dur or max(1, int(round(5.0 * 60.0 / step_minutes)))
        has_explicit_end = True
    elif "tomorrow" in lower:
        target = first_forecast.normalize() + pd.Timedelta(days=1)
        start_step = max(0, int(round((target - first_forecast).total_seconds() / (step_minutes * 60.0))))
        explicit_dur = explicit_dur or max(1, int(round(24.0 * 60.0 / step_minutes)))
        has_explicit_end = True
    elif "tonight" in lower or "this evening" in lower or "overnight" in lower:
        evening_hour = 22 if "overnight" in lower else 18
        candidate = first_forecast.normalize() + pd.Timedelta(hours=evening_hour)
        if candidate < first_forecast:
            candidate = first_forecast
        start_step = max(0, int(round((candidate - first_forecast).total_seconds() / (step_minutes * 60.0))))
        default_ev_hrs = 8.0 if "overnight" in lower else 5.0
        explicit_dur = explicit_dur or max(1, int(round(default_ev_hrs * 60.0 / step_minutes)))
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
) -> tuple[str, tuple[float, ...]]:
    lower = clause.lower()
    std = stats["std"]
    ctx_range = stats["range"]
    recent = stats["recent"]
    last_val = stats["last"]

    if direction == "pin_zero":
        return "with values at exactly 0 while it lasts", (0.0,)

    sign = 1.0 if direction == "up" else -1.0
    m_kw = re.search(r"([+-]?\d+(?:\.\d+)?)\s*kw\b", lower)
    m_pct = re.search(r"([+-]?\d+(?:\.\d+)?)\s*%", lower)
    is_double = bool(re.search(r"\bdoubles?\b|\b2x\b", lower))

    if m_pct:
        pct = abs(float(m_pct.group(1)))
        delta = pct / 100.0 * max(abs(recent), 0.1)
        if abs(recent) > 2.0 * std and pct >= 1.0:
            pct_str = _format_num(pct)
            noun = "peak height around" if is_jump else "height about"
            return f"with a {noun} {pct_str}% of its recent level", (max(0.0, last_val + sign * delta),)
        if ctx_range > 1e-6:
            rel = max(0.02, min(9.5, delta / ctx_range))
            noun = "peak height around" if is_jump else "height about"
            return f"with a {noun} {rel:.2f} of the context range", (max(0.0, last_val + sign * delta),)

    if is_double:
        delta = max(abs(recent), 0.5)
        if abs(recent) > 2.0 * std:
            noun = "peak height around" if is_jump else "height about"
            return f"with a {noun} 100% of its recent level", (max(0.0, last_val + delta),)
        if ctx_range > 1e-6:
            rel = max(0.02, min(9.5, delta / ctx_range))
            noun = "peak height around" if is_jump else "height about"
            return f"with a {noun} {rel:.2f} of the context range", (max(0.0, last_val + delta),)

    delta_kw = abs(float(m_kw.group(1))) if m_kw else default_kw
    if direction == "down" and not m_kw and not m_pct:
        # For vacation/away, scale down relative to recent load without going below ~0.2 kW
        delta_kw = max(0.25, 0.6 * max(0.1, recent - 0.25))

    target_hint = max(0.0, last_val + sign * delta_kw)
    if delta_kw > 2.0 * std or ctx_range < 1e-6:
        noun = "peak height around" if is_jump else "height about"
        return f"with a {noun} {_format_num(delta_kw)}", (target_hint,)

    rel = max(0.02, min(9.5, delta_kw / ctx_range))
    noun = "peak height around" if is_jump else "height about"
    return f"with a {noun} {rel:.2f} of the context range", (target_hint,)


def _translate_clause(
    clause: str,
    cutoff: pd.Timestamp,
    step_minutes: int,
    prediction_length: int,
    stats: dict[str, float],
    target: str,
) -> Statement | None:
    lower = clause.lower().strip()
    if not lower:
        return None

    # 1. Check explicit censor / cap / floor clauses
    m_cap = re.search(r"(?:cap|capped|ceiling|limit|max(?:imum)?|at most|below)\s*(?:at|of|to)?\s*(\d+(?:\.\d+)?)\s*kw\b", lower)
    m_floor = re.search(r"(?:floor|minimum|min|at least|above)\s*(?:at|of|to)?\s*(\d+(?:\.\d+)?)\s*kw\b", lower)
    if m_cap or m_floor:
        is_cap = m_cap is not None
        bound_val = float((m_cap or m_floor).group(1))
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
            return Statement(
                sentence=sentence,
                type="censor",
                variate=target,
                episodes=episodes,
                value_hints=(bound_val,),
                ceiling=bound_val,
            )
        else:
            lift = end_step + 1
            sentence = (
                f"a temporary floor props the values up, starting {start_step} {_step_word(start_step)} into the "
                f"forecast window, lifting {lift} {_step_word(lift)} into the forecast window, at a level about {val_str}."
            )
            return Statement(
                sentence=sentence,
                type="censor",
                variate=target,
                episodes=((start_step, end_step),),
                value_hints=(bound_val,),
                floor=bound_val,
            )

    # 2. Match known household event rules
    matched_rule: _HouseholdRule | None = None
    for rule in _HOUSEHOLD_RULES:
        if any(kw in lower for kw in rule.keywords):
            matched_rule = rule
            break

    if matched_rule is None:
        # Generic directional or numeric fallback
        has_down = any(w in lower for w in ("drop", "decrease", "lower", "reduce", "less", "dip", "quiet", "empty"))
        has_up = any(w in lower for w in ("increase", "higher", "more", "spike", "surge", "boost", "peak", "kw", "%", "double"))
        if not has_down and not has_up:
            return None
        matched_rule = _HouseholdRule(
            name="generic",
            keywords=(),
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
    is_short_jump = duration_steps <= 3 and matched_rule.name in ("appliance", "generic") and "spike" in lower or (
        duration_steps <= 3 and matched_rule.name == "appliance"
    )

    if is_short_jump:
        fade = "a one-step impulse" if duration_steps == 1 else f"decaying exponentially over {duration_steps} steps"
        qty, hints = _build_quantity_clause(clause, matched_rule.direction, matched_rule.default_kw, stats, is_jump=True)
        sentence = (
            f"a one-off {direction_word} shock, at {start_step} {_step_word(start_step)} into the forecast window, "
            f"{fade}, {qty}."
        )
        return Statement(
            sentence=sentence,
            type="jump",
            variate=target,
            episodes=((start_step, end_step),),
            value_hints=hints,
        )

    qty, hints = _build_quantity_clause(clause, matched_rule.direction, matched_rule.default_kw, stats, is_jump=False)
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

    return Statement(
        sentence=sentence,
        type="level_shift",
        variate=target,
        episodes=((start_step, end_step),),
        value_hints=hints,
        floor=floor_val,
        ceiling=ceiling_val,
    )


def _to_statement_records(statements: Sequence[Statement]) -> list[StatementRecord]:
    return [
        StatementRecord(
            sentence=st.sentence,
            type=st.type,
            episodes=list(st.episodes),
            variate=st.variate,
        )
        for st in statements
    ]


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
    ) -> None:
        super().__init__(
            max_workers=max_workers,
            text_version=text_version,
            context_length=context_length,
            max_attempts=max_attempts,
        )
        self.ollama_url = ollama_url.strip()
        self.ollama_model = ollama_model.strip() or "llama3.2"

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

        cache_path: Path | None = None
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            key_src = json.dumps(
                {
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
                        return cached, _to_statement_records(cached.items[item_id].statements)
                except Exception:
                    pass

        texts_obj: ForecastTexts | None = None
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
            texts_obj = self.translate_deterministic(
                df=df,
                scenario_text=scenario_text,
                calendar_events=calendar_events,
                prediction_length=prediction_length,
                item_id=item_id,
                target=target,
                freq=freq,
            )

        if texts_obj is None or item_id not in texts_obj.items or not texts_obj.items[item_id].statements:
            return None, []

        if cache_path is not None:
            try:
                texts_obj.save(cache_path)
            except OSError:
                pass

        return texts_obj, _to_statement_records(texts_obj.items[item_id].statements)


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
    raw_parts = [p.strip() for p in [scenario_text, *(calendar_events or [])] if p and p.strip()]
    if not raw_parts or df.empty:
        return None

    cutoff = pd.Timestamp(df[timestamp_column].iloc[-1])
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert("UTC").tz_localize(None)

    step_minutes = _step_minutes_from_freq(freq)
    stats = _context_stats(df[target])

    clauses: list[str] = []
    for part in raw_parts:
        for sub in re.split(r"[;\n]+|\.(?=\s|$)", part):
            cleaned = sub.strip()
            if cleaned:
                clauses.append(cleaned)

    statements: list[Statement] = []
    seen_sentences: set[str] = set()
    for clause in clauses:
        st = _translate_clause(
            clause=clause,
            cutoff=cutoff,
            step_minutes=step_minutes,
            prediction_length=prediction_length,
            stats=stats,
            target=target,
        )
        if st is not None and st.sentence not in seen_sentences:
            seen_sentences.add(st.sentence)
            statements.append(st)

    if not statements:
        return None

    return ForecastTexts(
        freq=freq,
        prediction_length=prediction_length,
        text_version=text_version,
        items={item_id: ItemTranslation(cutoff=cutoff, statements=tuple(statements))},
        failures={},
    )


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
