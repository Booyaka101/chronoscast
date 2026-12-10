"""Tests for ChronosCast tariff schedules, plunge pricing, and net-metering math."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from chronoscast.models import ForecastPoint
from chronoscast.tariffs import (
    build_tariff_schedule,
    evaluate_tariff,
    extract_ha_pv_forecast,
    extract_ha_tariff_rates,
    find_solar_surplus_window,
)


def _hourly_timestamps(hours: int = 24, start_hour: int = 0) -> list[str]:
    base = datetime(2026, 3, 10, start_hour, 0, 0, tzinfo=timezone.utc)
    return [(base + timedelta(hours=i)).isoformat() for i in range(hours)]


def _uniform_points(timestamps: list[str], p50: float) -> list[ForecastPoint]:
    return [
        ForecastPoint(
            time=ts,
            p10=max(0.0, p50 - 0.2),
            p25=max(0.0, p50 - 0.1),
            p50=p50,
            p75=p50 + 0.1,
            p90=p50 + 0.2,
        )
        for ts in timestamps
    ]


def test_build_tariff_schedule_flat_and_tou() -> None:
    timestamps = _hourly_timestamps(24)

    flat_slots = build_tariff_schedule(
        timestamps, profile="flat", base_rate=0.30, export_rate=0.09
    )
    assert len(flat_slots) == 24
    assert all(s.import_rate == pytest.approx(0.30) for s in flat_slots)
    assert all(s.export_rate == pytest.approx(0.09) for s in flat_slots)
    assert all(s.tier == "standard" for s in flat_slots)

    tou_slots = build_tariff_schedule(
        timestamps, profile="tou_peak_offpeak", base_rate=0.28, export_rate=0.08
    )
    assert len(tou_slots) == 24
    # 00:00..06:59 is 0.5x base (cheap)
    for h in range(0, 7):
        assert tou_slots[h].import_rate == pytest.approx(0.14)
        assert tou_slots[h].tier == "cheap"
    # 07:00..15:59 is 1.0x base (standard)
    for h in range(7, 16):
        assert tou_slots[h].import_rate == pytest.approx(0.28)
        assert tou_slots[h].tier == "standard"
    # 16:00..20:59 is 1.5x base (peak)
    for h in range(16, 21):
        assert tou_slots[h].import_rate == pytest.approx(0.42)
        assert tou_slots[h].tier == "peak"
    # 21:00..23:59 is standard
    for h in range(21, 24):
        assert tou_slots[h].import_rate == pytest.approx(0.28)
        assert tou_slots[h].tier == "standard"


def test_build_tariff_schedule_dynamic_spot_and_plunge() -> None:
    timestamps = _hourly_timestamps(24)
    slots = build_tariff_schedule(
        timestamps, profile="dynamic_spot", base_rate=0.30, export_rate=0.08
    )
    assert len(slots) == 24

    # Midday 12:00 and 13:00 dip negative/plunge
    plunge_hours = [i for i, s in enumerate(slots) if s.tier == "plunge"]
    assert 12 in plunge_hours
    assert 13 in plunge_hours
    assert all(slots[h].import_rate <= 0.0 for h in plunge_hours)

    # Evening 17:00..20:00 is peak
    for h in range(17, 21):
        assert slots[h].tier == "peak"
        assert slots[h].import_rate > 0.30 * 1.25


def test_build_tariff_schedule_custom_and_plunge_detection() -> None:
    timestamps = _hourly_timestamps(6)
    slots = build_tariff_schedule(
        timestamps,
        profile="custom",
        base_rate=0.28,
        export_rate=0.10,
        custom_rates=[0.28, 0.12, -0.04, 0.0, 0.45, 0.25],
    )
    assert [s.tier for s in slots] == [
        "standard",
        "cheap",
        "plunge",
        "plunge",
        "peak",
        "standard",
    ]
    assert [s.import_rate for s in slots] == pytest.approx(
        [0.28, 0.12, -0.04, 0.0, 0.45, 0.25]
    )


def test_evaluate_tariff_net_import_export_standing_and_windows() -> None:
    timestamps = _hourly_timestamps(24)
    slots = build_tariff_schedule(
        timestamps, profile="tou_peak_offpeak", base_rate=0.30, export_rate=0.10
    )

    # Hour 0..11: load=2.0, pv=0.5 -> net_import=1.5 kWh/h
    # Hour 12..14: load=1.0, pv=3.0 -> net_export=2.0 kWh/h (0 import, 2*0.10 = 0.20 credit/h)
    # Hour 15..23: load=2.0, pv=0.0 -> net_import=2.0 kWh/h
    steered: list[ForecastPoint] = []
    baseline: list[ForecastPoint] = []
    pv: list[ForecastPoint] = []
    for h, ts in enumerate(timestamps):
        if 12 <= h <= 14:
            load_val, pv_val = 1.0, 3.0
        else:
            load_val, pv_val = 2.0, 0.5 if h < 12 else 0.0
        steered.append(ForecastPoint(time=ts, p10=load_val, p25=load_val, p50=load_val, p75=load_val, p90=load_val))
        baseline.append(ForecastPoint(time=ts, p10=1.5, p25=1.5, p50=1.5, p75=1.5, p90=1.5))
        pv.append(ForecastPoint(time=ts, p10=pv_val, p25=pv_val, p50=pv_val, p75=pv_val, p90=pv_val))

    summary = evaluate_tariff(
        steered_load=steered,
        baseline_load=baseline,
        pv_forecast=pv,
        slots=slots,
        step_minutes=60,
        standing_charge_per_day=0.50,
        currency="USD",
        flat_rate=0.30,
    )

    # Manual check:
    # h=0..6 (7h): 1.5 kWh * 0.15 = 1.575
    # h=7..11 (5h): 1.5 kWh * 0.30 = 2.25
    # h=12..14 (3h): 0 import, export = 2.0 kWh * 0.10 * 3 = 0.60
    # h=15 (1h): 2.0 kWh * 0.30 = 0.60
    # h=16..20 (5h): 2.0 kWh * 0.45 = 4.50
    # h=21..23 (3h): 2.0 kWh * 0.30 = 1.80
    # total import = 1.575 + 2.25 + 0.60 + 4.50 + 1.80 = 10.725
    # total export credit = 0.60
    # standing = 0.50 (24h = 1 day)
    # net_cost_p50 = 10.725 - 0.60 + 0.50 = 10.625
    # flat_import = (7*1.5 + 5*1.5 + 1*2.0 + 5*2.0 + 3*2.0) * 0.30 = 36.0 * 0.30 = 10.80
    # flat_comparison_cost = 10.80 - 0.60 + 0.50 = 10.70
    # savings_vs_flat = 10.70 - 10.625 = 0.075
    assert summary.profile == "tou_peak_offpeak"
    assert summary.plunge_pricing is False
    assert summary.current_rate == pytest.approx(0.15)
    assert summary.current_tier == "cheap"
    assert summary.standing_charge_total == pytest.approx(0.50)
    assert summary.export_credit_p50 == pytest.approx(0.60)
    assert summary.net_cost_p50 == pytest.approx(10.625)
    assert summary.flat_comparison_cost == pytest.approx(10.70)
    assert summary.savings_vs_flat == pytest.approx(0.075)

    # Best 3h charge window starts at 00:00 (hours 0, 1, 2 at 0.15/kWh)
    assert summary.next_cheap_window is not None
    assert summary.next_cheap_window.duration_hours == pytest.approx(3.0)
    assert summary.next_cheap_window.avg_rate == pytest.approx(0.15)
    assert summary.next_cheap_window.starts_in_minutes == 0
    assert summary.next_cheap_window.estimated_cost == pytest.approx(3 * 1.5 * 0.15)

    # Next peak window starts at 16:00 (hours 16..20, 5 hours)
    assert summary.next_peak_window is not None
    assert summary.next_peak_window.starts_in_minutes == 16 * 60
    assert summary.next_peak_window.duration_hours == pytest.approx(5.0)
    assert summary.next_peak_window.avg_rate == pytest.approx(0.45)


def test_evaluate_tariff_dynamic_spot_plunge_and_15m_steps() -> None:
    base = datetime(2026, 3, 10, 10, 0, 0, tzinfo=timezone.utc)
    timestamps = [(base + timedelta(minutes=15 * i)).isoformat() for i in range(24)]  # 6h (10:00..15:45)
    slots = build_tariff_schedule(
        timestamps, profile="dynamic_spot", base_rate=0.28, export_rate=0.06
    )
    steered = _uniform_points(timestamps, p50=2.0)
    baseline = _uniform_points(timestamps, p50=2.0)
    pv = _uniform_points(timestamps, p50=0.0)

    summary = evaluate_tariff(
        steered_load=steered,
        baseline_load=baseline,
        pv_forecast=pv,
        slots=slots,
        step_minutes=15,
        standing_charge_per_day=0.40,
        flat_rate=0.28,
    )

    assert summary.profile == "dynamic_spot"
    assert summary.plunge_pricing is True
    assert summary.standing_charge_total == pytest.approx(0.10)  # 6h = 0.25 day * 0.40
    assert summary.next_cheap_window is not None
    assert summary.next_cheap_window.duration_hours == pytest.approx(3.0)
    # Best 3h window covers the midday plunge (starts at 11:30..12:00 area, avg_rate much lower than 0.28)
    assert summary.next_cheap_window.avg_rate < 0.05
    # No evening peak in 10:00..15:45 window
    assert summary.next_peak_window is None


def test_build_tariff_schedule_timezone_shifted_tou() -> None:
    # 2026-07-15T00:00:00Z .. 23:00:00Z (UTC+10 in Australia/Sydney, UTC-4 in America/New_York)
    base = datetime(2026, 7, 15, 0, 0, 0, tzinfo=timezone.utc)
    timestamps = [(base + timedelta(hours=i)).isoformat() for i in range(24)]

    utc_slots = build_tariff_schedule(
        timestamps, profile="tou_peak_offpeak", base_rate=0.30, timezone="UTC"
    )
    syd_slots = build_tariff_schedule(
        timestamps, profile="tou_peak_offpeak", base_rate=0.30, timezone="Australia/Sydney"
    )
    ny_slots = build_tariff_schedule(
        timestamps, profile="tou_peak_offpeak", base_rate=0.30, timezone="America/New_York"
    )

    assert all(s.time.endswith("+00:00") for s in (*utc_slots, *syd_slots, *ny_slots))
    # 07:00 UTC:
    # - UTC: 07:00 -> standard (0.30)
    # - Sydney (UTC+10): 17:00 -> peak (0.45)
    # - New York (UTC-4): 03:00 -> cheap (0.15)
    assert utc_slots[7].tier == "standard" and utc_slots[7].import_rate == pytest.approx(0.30)
    assert syd_slots[7].tier == "peak" and syd_slots[7].import_rate == pytest.approx(0.45)
    assert ny_slots[7].tier == "cheap" and ny_slots[7].import_rate == pytest.approx(0.15)

    # 21:00 UTC:
    # - UTC: 21:00 -> standard
    # - Sydney (UTC+10): 07:00 next day -> standard
    # - New York (UTC-4): 17:00 -> peak
    assert utc_slots[21].tier == "standard"
    assert syd_slots[21].tier == "standard"
    assert ny_slots[21].tier == "peak"


def test_extract_ha_tariff_rates_providers() -> None:
    timestamps = [
        "2026-07-15T00:00:00+00:00",
        "2026-07-15T01:00:00+00:00",
        "2026-07-15T02:00:00+00:00",
    ]

    # 1a. Nord Pool raw_today / raw_tomorrow
    nordpool_raw = {
        "state": "0.22",
        "attributes": {
            "raw_today": [
                {
                    "start": "2026-07-15T00:00:00+00:00",
                    "end": "2026-07-15T01:00:00+00:00",
                    "value": 0.11,
                },
                {
                    "start": "2026-07-15T01:00:00+00:00",
                    "end": "2026-07-15T02:00:00+00:00",
                    "value": 0.22,
                },
            ],
            "raw_tomorrow": [
                {
                    "start": "2026-07-15T02:00:00+00:00",
                    "end": "2026-07-15T03:00:00+00:00",
                    "value": 0.33,
                }
            ],
        },
    }
    assert extract_ha_tariff_rates(nordpool_raw, timestamps, timezone_name="UTC") == pytest.approx(
        [0.11, 0.22, 0.33]
    )

    # 1b. Nord Pool today / tomorrow 24-element hourly lists mapped in local timezone (Sydney UTC+10)
    today_list = [round(0.10 + h * 0.01, 4) for h in range(24)]
    tomorrow_list = [round(0.50 + h * 0.01, 4) for h in range(24)]
    nordpool_lists = {
        "state": "0.20",
        "attributes": {"today": today_list, "tomorrow": tomorrow_list},
    }
    # 00:00Z, 01:00Z, 02:00Z -> 10:00, 11:00, 12:00 local Sydney -> indices 10, 11, 12 of today_list
    assert extract_ha_tariff_rates(
        nordpool_lists, timestamps, timezone_name="Australia/Sydney"
    ) == pytest.approx([today_list[10], today_list[11], today_list[12]])

    # 2. Octopus Agile (attributes.rates)
    octopus = {
        "state": "0.18",
        "attributes": {
            "rates": [
                {
                    "start": "2026-07-15T00:00:00Z",
                    "end": "2026-07-15T01:00:00Z",
                    "value_inc_vat": 0.145,
                },
                {
                    "start": "2026-07-15T01:00:00Z",
                    "end": "2026-07-15T02:00:00Z",
                    "value_inc_vat": -0.025,
                },
                {
                    "start": "2026-07-15T02:00:00Z",
                    "end": "2026-07-15T03:00:00Z",
                    "value_inc_vat": 0.312,
                },
            ]
        },
    }
    assert extract_ha_tariff_rates(octopus, timestamps) == pytest.approx([0.145, -0.025, 0.312])

    # 3. Amber Electric (attributes.forecasts)
    amber = {
        "state": "0.24",
        "attributes": {
            "forecasts": [
                {
                    "start_time": "2026-07-15T00:00:00+00:00",
                    "end_time": "2026-07-15T01:00:00+00:00",
                    "per_kwh": 0.19,
                },
                {
                    "start_time": "2026-07-15T01:00:00+00:00",
                    "end_time": "2026-07-15T02:00:00+00:00",
                    "per_kwh": 0.24,
                },
                {
                    "start_time": "2026-07-15T02:00:00+00:00",
                    "end_time": "2026-07-15T03:00:00+00:00",
                    "per_kwh": 0.42,
                },
            ]
        },
    }
    assert extract_ha_tariff_rates(amber, timestamps) == pytest.approx([0.19, 0.24, 0.42])

    # 4. Tibber (attributes.prices)
    tibber = {
        "state": "0.25",
        "attributes": {
            "prices": [
                {"startsAt": "2026-07-15T00:00:00+00:00", "total": 0.21},
                {"startsAt": "2026-07-15T01:00:00+00:00", "total": 0.26},
                {"startsAt": "2026-07-15T02:00:00+00:00", "total": 0.29},
            ]
        },
    }
    assert extract_ha_tariff_rates(tibber, timestamps) == pytest.approx([0.21, 0.26, 0.29])


def test_extract_ha_pv_forecast_solcast_roofcast_and_forecast_solar() -> None:
    timestamps = [
        "2026-07-15T10:00:00+00:00",
        "2026-07-15T11:00:00+00:00",
        "2026-07-15T12:00:00+00:00",
    ]

    # 1. Solcast detailedForecast
    solcast = {
        "state": "3.2",
        "attributes": {
            "detailedForecast": [
                {
                    "period_start": "2026-07-15T10:00:00+00:00",
                    "pv_estimate": 2.4,
                    "pv_estimate10": 1.8,
                    "pv_estimate90": 3.0,
                },
                {
                    "period_start": "2026-07-15T11:00:00+00:00",
                    "pv_estimate": 3.6,
                    "pv_estimate10": 2.9,
                    "pv_estimate90": 4.2,
                },
                {
                    "period_start": "2026-07-15T12:00:00+00:00",
                    "pv_estimate": 4.0,
                    "pv_estimate10": 3.2,
                    "pv_estimate90": 4.6,
                },
            ]
        },
    }
    sol_pts = extract_ha_pv_forecast(solcast, timestamps)
    assert sol_pts is not None
    assert len(sol_pts) == 3
    assert [pt.p50 for pt in sol_pts] == pytest.approx([2.4, 3.6, 4.0])
    assert [pt.p10 for pt in sol_pts] == pytest.approx([1.8, 2.9, 3.2])
    assert [pt.p90 for pt in sol_pts] == pytest.approx([3.0, 4.2, 4.6])
    for pt in sol_pts:
        assert pt.p25 is not None and pt.p75 is not None
        assert 0.0 <= pt.p10 <= pt.p25 <= pt.p50 <= pt.p75 <= pt.p90

    # 2. RoofCast / HAFO attributes.forecast
    roofcast = {
        "state": "1.5",
        "attributes": {
            "forecast": [
                {"time": "2026-07-15T10:00:00+00:00", "value": 1.5},
                {"time": "2026-07-15T11:00:00+00:00", "value": 2.5},
                {"time": "2026-07-15T12:00:00+00:00", "value": 3.1},
            ]
        },
    }
    roof_pts = extract_ha_pv_forecast(roofcast, timestamps)
    assert roof_pts is not None
    assert [pt.p50 for pt in roof_pts] == pytest.approx([1.5, 2.5, 3.1])

    # 3. Forecast.Solar attributes.watts ({timestamp: watts} -> kW)
    fsolar = {
        "state": "2100",
        "attributes": {
            "watts": {
                "2026-07-15T10:00:00+00:00": 2100,
                "2026-07-15T11:00:00+00:00": 3300,
                "2026-07-15T12:00:00+00:00": 3900,
            }
        },
    }
    fs_pts = extract_ha_pv_forecast(fsolar, timestamps)
    assert fs_pts is not None
    assert [pt.p50 for pt in fs_pts] == pytest.approx([2.1, 3.3, 3.9])


def test_find_solar_surplus_window_and_evaluate_tariff_integration() -> None:
    timestamps = _hourly_timestamps(8, start_hour=8)
    load_pts = _uniform_points(timestamps, p50=1.2)
    # No meaningful surplus (< 0.1 kW)
    low_pv = _uniform_points(timestamps, p50=1.25)
    assert find_solar_surplus_window(load_pts, low_pv, step_minutes=60) is None

    # Strong midday surplus at indices 3, 4, 5 (11:00..13:59)
    pv_vals = [0.5, 1.0, 1.5, 3.2, 4.2, 3.8, 1.6, 0.8]
    pv_pts = [
        ForecastPoint(time=ts, p10=v, p25=v, p50=v, p75=v, p90=v)
        for ts, v in zip(timestamps, pv_vals)
    ]
    surplus = find_solar_surplus_window(load_pts, pv_pts, step_minutes=60, window_hours=3.0)
    assert surplus is not None
    assert surplus.start_time == timestamps[3]
    assert surplus.duration_hours == pytest.approx(3.0)
    assert surplus.starts_in_minutes == 180
    # Surplus values at 3..5: [2.0, 3.0, 2.6] -> avg = 2.5333 kW, total = 7.6 kWh
    assert surplus.avg_surplus_kw == pytest.approx((2.0 + 3.0 + 2.6) / 3.0, abs=1e-3)
    assert surplus.total_surplus_kwh == pytest.approx(7.6, abs=1e-3)

    slots = build_tariff_schedule(timestamps, profile="flat", base_rate=0.28)
    summary = evaluate_tariff(
        steered_load=load_pts,
        baseline_load=load_pts,
        pv_forecast=pv_pts,
        slots=slots,
        step_minutes=60,
        standing_charge_per_day=0.45,
    )
    assert summary.solar_surplus_window is not None
    assert summary.solar_surplus_window.start_time == timestamps[3]
