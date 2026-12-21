"""Chance-constrained HiGHS/SciPy MILP Model Predictive Control (MPC) for battery, EV, and deferrable loads."""

from __future__ import annotations

import importlib
import math
import time
from typing import Any

import numpy as np

from .models import (
    DeferrableLoadConfig,
    EvChargingConfig,
    ForecastPoint,
    MpcConfig,
    MpcScheduleResult,
    MpcStepSchedule,
    TariffSlot,
)


class OptimizerUnavailableError(RuntimeError):
    """Raised when SciPy's HiGHS MILP solver is requested but scipy is not installed."""


def _load_milp_components() -> tuple[Any, Any, Any, Any]:
    """Lazily import SciPy HiGHS MILP primitives so minimal installs degrade cleanly."""
    try:
        opt_mod = importlib.import_module("scipy.optimize")
        sparse_mod = importlib.import_module("scipy.sparse")
        return opt_mod.Bounds, opt_mod.LinearConstraint, opt_mod.milp, sparse_mod.csc_matrix
    except (ImportError, AttributeError) as exc:
        raise OptimizerUnavailableError(
            "SciPy with HiGHS MILP support is not installed. "
            'Install optional MPC dependencies with: pip install "chronoscast[mpc]"'
        ) from exc


def is_mpc_available() -> bool:
    """Return True when scipy.optimize.milp (HiGHS) is importable."""
    try:
        _load_milp_components()
        return True
    except OptimizerUnavailableError:
        return False


class _SparseConstraintBuilder:
    """Accumulate sparse linear constraints for scipy.optimize.milp."""

    def __init__(self, num_vars: int) -> None:
        self.num_vars = num_vars
        self._rows: list[int] = []
        self._cols: list[int] = []
        self._data: list[float] = []
        self._lb: list[float] = []
        self._ub: list[float] = []

    def add(self, terms: list[tuple[int, float]], lb: float, ub: float) -> None:
        row_idx = len(self._lb)
        for col, coeff in terms:
            if abs(coeff) > 0.0:
                self._rows.append(row_idx)
                self._cols.append(col)
                self._data.append(float(coeff))
        self._lb.append(float(lb))
        self._ub.append(float(ub))

    def build(self, csc_matrix_cls: Any, linear_constraint_cls: Any) -> Any:
        n_rows = len(self._lb)
        matrix = csc_matrix_cls(
            (self._data, (self._rows, self._cols)),
            shape=(n_rows, self.num_vars),
            dtype=np.float64,
        )
        return linear_constraint_cls(
            matrix,
            np.asarray(self._lb, dtype=np.float64),
            np.asarray(self._ub, dtype=np.float64),
        )


def _align_inputs(
    load_forecast: list[ForecastPoint],
    pv_forecast: list[ForecastPoint] | None,
    tariff_slots: list[TariffSlot] | None,
) -> tuple[
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Align calibrated load/PV quantiles and tariff rates onto the load horizon."""
    horizon = len(load_forecast)
    timestamps = [pt.time for pt in load_forecast]
    load_p50 = np.array([max(0.0, float(pt.p50)) for pt in load_forecast], dtype=np.float64)
    load_p90 = np.array(
        [max(load_p50[i], float(pt.p90)) for i, pt in enumerate(load_forecast)],
        dtype=np.float64,
    )

    pv_by_time = {pt.time: pt for pt in (pv_forecast or [])}
    pv_p50 = np.zeros(horizon, dtype=np.float64)
    pv_p10 = np.zeros(horizon, dtype=np.float64)
    if pv_forecast:
        use_time = any(ts in pv_by_time for ts in timestamps)
        for idx, ts in enumerate(timestamps):
            pt = pv_by_time.get(ts) if use_time else (pv_forecast[idx] if idx < len(pv_forecast) else None)
            if pt is not None:
                p50_val = max(0.0, float(pt.p50))
                p10_val = min(p50_val, max(0.0, float(pt.p10)))
                pv_p50[idx] = p50_val
                pv_p10[idx] = p10_val

    import_rates = np.full(horizon, 0.28, dtype=np.float64)
    export_rates = np.full(horizon, 0.08, dtype=np.float64)
    if tariff_slots:
        slot_by_time = {slot.time: slot for slot in tariff_slots}
        use_time = any(ts in slot_by_time for ts in timestamps)
        for idx, ts in enumerate(timestamps):
            slot = slot_by_time.get(ts) if use_time else tariff_slots[idx % len(tariff_slots)]
            if slot is not None:
                import_rates[idx] = float(slot.import_rate)
                export_rates[idx] = float(slot.export_rate)

    return timestamps, load_p50, load_p90, pv_p50, pv_p10, import_rates, export_rates


def _resolve_ev_plan(
    ev: EvChargingConfig | None,
    horizon: int,
    dt_hours: float,
) -> tuple[int, int, float] | None:
    """Validate EV charging deadline constraints and return (arrival, departure, required_kwh)."""
    if ev is None or not ev.enabled:
        return None
    if ev.target_soc < ev.initial_soc:
        raise ValueError("EV target_soc must be greater than or equal to initial_soc.")
    if ev.min_charge_kw > ev.max_charge_kw + 1e-9:
        raise ValueError("EV min_charge_kw cannot exceed max_charge_kw.")
    departure = ev.departure_step if ev.departure_step is not None else horizon
    if ev.arrival_step < 0 or departure <= ev.arrival_step or departure > horizon:
        raise ValueError(
            f"EV window [{ev.arrival_step}, {departure}) is outside horizon [0, {horizon}]."
        )
    required_kwh = (ev.target_soc - ev.initial_soc) * ev.battery_capacity_kwh
    max_deliverable = (departure - ev.arrival_step) * ev.max_charge_kw * ev.efficiency * dt_hours
    if required_kwh > max_deliverable + 1e-6:
        raise ValueError(
            f"EV deadline infeasible: requires {required_kwh:.2f} kWh delivered, "
            f"but window [{ev.arrival_step}, {departure}) can deliver at most {max_deliverable:.2f} kWh."
        )
    return ev.arrival_step, departure, required_kwh


def _resolve_deferrable_plans(
    loads: list[DeferrableLoadConfig],
    horizon: int,
    dt_hours: float,
) -> list[tuple[DeferrableLoadConfig, int, int, int, float]]:
    """Validate deferrable load windows and return (config, start, end, req_steps, req_kwh)."""
    seen_names: set[str] = set()
    plans: list[tuple[DeferrableLoadConfig, int, int, int, float]] = []
    for dload in loads:
        clean_name = dload.name.strip()
        if not clean_name:
            raise ValueError("Deferrable load name must be non-empty.")
        if clean_name in seen_names:
            raise ValueError(f"Duplicate deferrable load name: '{clean_name}'.")
        seen_names.add(clean_name)

        end_step = dload.window_end_step if dload.window_end_step is not None else horizon
        if dload.window_start_step < 0 or end_step <= dload.window_start_step or end_step > horizon:
            raise ValueError(
                f"Deferrable load '{clean_name}' window [{dload.window_start_step}, {end_step}) "
                f"is outside horizon [0, {horizon}]."
            )
        win_len = end_step - dload.window_start_step
        if dload.is_binary:
            req_steps = (
                dload.duration_steps
                if dload.required_kwh is None
                else max(1, int(math.ceil(dload.required_kwh / (dload.power_kw * dt_hours) - 1e-9)))
            )
            if req_steps > win_len:
                raise ValueError(
                    f"Deferrable load '{clean_name}' requires {req_steps} steps, "
                    f"exceeding window length {win_len}."
                )
            req_kwh = req_steps * dload.power_kw * dt_hours
        else:
            req_kwh = (
                float(dload.required_kwh)
                if dload.required_kwh is not None
                else dload.duration_steps * dload.power_kw * dt_hours
            )
            max_kwh = win_len * dload.power_kw * dt_hours
            if req_kwh > max_kwh + 1e-6:
                raise ValueError(
                    f"Deferrable load '{clean_name}' requires {req_kwh:.2f} kWh, "
                    f"exceeding window capacity {max_kwh:.2f} kWh."
                )
            req_steps = dload.duration_steps
        plans.append((dload, dload.window_start_step, end_step, req_steps, req_kwh))
    return plans


def _compute_reserve_margins(
    config: MpcConfig,
    load_p50: np.ndarray,
    load_p90: np.ndarray,
    pv_p50: np.ndarray,
    pv_p10: np.ndarray,
    dt_hours: float,
) -> np.ndarray:
    """Compute per-step chance-constrained battery reserve margins (kWh) from p90 load and p10 solar."""
    horizon = len(load_p50)
    if (
        config.uncertainty_mode != "chance_constrained"
        or config.battery_capacity_kwh <= 0.0
        or config.chance_alpha <= 0.0
    ):
        return np.zeros(horizon, dtype=np.float64)

    usable_kwh = max(0.0, (config.soc_max - config.soc_min) * config.battery_capacity_kwh)
    max_reserve = config.reserve_cap_fraction * usable_kwh
    load_excursion = np.maximum(0.0, load_p90 - load_p50)
    pv_shortfall = np.maximum(0.0, pv_p50 - pv_p10)
    raw_reserve = (
        config.chance_alpha
        * (load_excursion + pv_shortfall)
        * dt_hours
        / config.discharge_efficiency
    )
    return np.minimum(raw_reserve, max_reserve)


def _compute_baseline_cost(
    load_eff: np.ndarray,
    pv_eff: np.ndarray,
    import_rates: np.ndarray,
    export_rates: np.ndarray,
    dt_hours: float,
    ev_plan: tuple[int, int, float] | None,
    ev_cfg: EvChargingConfig | None,
    deferrable_plans: list[tuple[DeferrableLoadConfig, int, int, int, float]],
) -> float:
    """Evaluate unoptimized cost (no battery, earliest-slot EV and deferrable scheduling)."""
    horizon = len(load_eff)
    extra_load = np.zeros(horizon, dtype=np.float64)

    if ev_plan is not None and ev_cfg is not None:
        arr, dep, req_kwh = ev_plan
        rem_grid_kwh = req_kwh / ev_cfg.efficiency
        for t in range(arr, dep):
            if rem_grid_kwh <= 1e-9:
                break
            draw_kw = min(ev_cfg.max_charge_kw, rem_grid_kwh / dt_hours)
            extra_load[t] += draw_kw
            rem_grid_kwh -= draw_kw * dt_hours

    for dload, start, end, req_steps, req_kwh in deferrable_plans:
        if dload.is_binary:
            for t in range(start, min(end, start + req_steps)):
                extra_load[t] += dload.power_kw
        else:
            rem = req_kwh
            for t in range(start, end):
                if rem <= 1e-9:
                    break
                draw_kw = min(dload.power_kw, rem / dt_hours)
                extra_load[t] += draw_kw
                rem -= draw_kw * dt_hours

    net_kw = load_eff + extra_load - pv_eff
    imp_kw = np.maximum(0.0, net_kw)
    exp_kw = np.maximum(0.0, -net_kw)
    return float(np.sum((imp_kw * import_rates - exp_kw * export_rates) * dt_hours))


def optimize_mpc_schedule(
    load_forecast: list[ForecastPoint],
    pv_forecast: list[ForecastPoint] | None = None,
    tariff_slots: list[TariffSlot] | None = None,
    *,
    step_minutes: int = 60,
    config: MpcConfig | None = None,
    currency: str = "USD",
) -> MpcScheduleResult:
    """Solve a chance-constrained HiGHS MILP battery/EV/heat-pump MPC schedule over quantile forecasts."""
    t0 = time.perf_counter()
    cfg = config or MpcConfig()
    if not load_forecast:
        raise ValueError("load_forecast must contain at least one ForecastPoint.")
    if step_minutes <= 0:
        raise ValueError("step_minutes must be positive.")

    bounds_cls, linear_constraint_cls, milp_fn, csc_matrix_cls = _load_milp_components()

    horizon = len(load_forecast)
    dt_hours = step_minutes / 60.0

    has_battery = cfg.battery_capacity_kwh > 0.0
    if has_battery:
        if cfg.soc_min > cfg.soc_max:
            raise ValueError("soc_min cannot exceed soc_max.")
        if not (cfg.soc_min - 1e-9 <= cfg.soc_init <= cfg.soc_max + 1e-9):
            raise ValueError("soc_init must lie within [soc_min, soc_max].")
        if cfg.soc_final_min is not None and not (
            cfg.soc_min - 1e-9 <= cfg.soc_final_min <= cfg.soc_max + 1e-9
        ):
            raise ValueError("soc_final_min must lie within [soc_min, soc_max].")

    ev_plan = _resolve_ev_plan(cfg.ev, horizon, dt_hours)
    deferrable_plans = _resolve_deferrable_plans(cfg.deferrable_loads, horizon, dt_hours)

    timestamps, load_p50, load_p90, pv_p50, pv_p10, import_rates, export_rates = _align_inputs(
        load_forecast, pv_forecast, tariff_slots
    )
    if cfg.uncertainty_mode == "worst_case":
        load_eff = load_p90
        pv_eff = pv_p10
    else:
        load_eff = load_p50
        pv_eff = pv_p50

    reserve_kwh = _compute_reserve_margins(cfg, load_p50, load_p90, pv_p50, pv_p10, dt_hours)

    cap_kwh = cfg.battery_capacity_kwh if has_battery else 0.0
    e_min = cfg.soc_min * cap_kwh
    e_max = cfg.soc_max * cap_kwh
    e_init = min(e_max, max(e_min, cfg.soc_init * cap_kwh))
    p_chg_max = cfg.max_charge_kw if has_battery else 0.0
    p_dis_max = cfg.max_discharge_kw if has_battery else 0.0

    # Variable layout offsets
    off_imp = 0
    off_exp = horizon
    off_y_grid = 2 * horizon
    off_chg = 3 * horizon
    off_dis = 4 * horizon
    off_y_bat = 5 * horizon
    off_soc = 6 * horizon
    off_res_slack = 7 * horizon
    cursor = 8 * horizon

    off_ev: int | None = None
    off_ev_bin: int | None = None
    if ev_plan is not None and cfg.ev is not None:
        off_ev = cursor
        cursor += horizon
        if cfg.ev.min_charge_kw > 0.0:
            off_ev_bin = cursor
            cursor += horizon

    def_offsets: list[int] = []
    for _ in deferrable_plans:
        def_offsets.append(cursor)
        cursor += horizon

    num_vars = cursor
    c = np.zeros(num_vars, dtype=np.float64)
    lb = np.zeros(num_vars, dtype=np.float64)
    ub = np.zeros(num_vars, dtype=np.float64)
    integrality = np.zeros(num_vars, dtype=np.int8)

    max_abs_rate = max(1.0, float(np.max(np.abs(import_rates))), float(np.max(np.abs(export_rates))))
    reserve_penalty = max(10.0, 10.0 * max_abs_rate)

    # Objective coefficients and variable bounds
    for t in range(horizon):
        c[off_imp + t] = import_rates[t] * dt_hours
        ub[off_imp + t] = cfg.max_grid_import_kw

        c[off_exp + t] = -export_rates[t] * dt_hours
        ub[off_exp + t] = cfg.max_grid_export_kw

        ub[off_y_grid + t] = 1.0
        integrality[off_y_grid + t] = 1

        c[off_chg + t] = cfg.cycle_cost_per_kwh * dt_hours
        ub[off_chg + t] = p_chg_max

        c[off_dis + t] = cfg.cycle_cost_per_kwh * dt_hours
        ub[off_dis + t] = p_dis_max

        ub[off_y_bat + t] = 1.0 if has_battery else 0.0
        integrality[off_y_bat + t] = 1 if has_battery else 0

        lb[off_soc + t] = e_min
        ub[off_soc + t] = e_max
        if has_battery and t == horizon - 1 and cfg.soc_final_min is not None:
            lb[off_soc + t] = max(e_min, cfg.soc_final_min * cap_kwh)

        c[off_res_slack + t] = reserve_penalty
        ub[off_res_slack + t] = reserve_kwh[t]

    if ev_plan is not None and cfg.ev is not None and off_ev is not None:
        arr, dep, _ = ev_plan
        for t in range(arr, dep):
            ub[off_ev + t] = cfg.ev.max_charge_kw
            if off_ev_bin is not None:
                ub[off_ev_bin + t] = 1.0
                integrality[off_ev_bin + t] = 1

    for idx, (dload, start, end, _, _) in enumerate(deferrable_plans):
        base = def_offsets[idx]
        for t in range(start, end):
            if dload.is_binary:
                ub[base + t] = 1.0
                integrality[base + t] = 1
            else:
                ub[base + t] = dload.power_kw

    builder = _SparseConstraintBuilder(num_vars)

    # 1. Per-step power balance, binary exclusivity, SoC dynamics, and reserve margins
    for t in range(horizon):
        balance_terms: list[tuple[int, float]] = [
            (off_imp + t, 1.0),
            (off_exp + t, -1.0),
            (off_chg + t, -1.0),
            (off_dis + t, 1.0),
        ]
        if off_ev is not None:
            balance_terms.append((off_ev + t, -1.0))
        for idx, (dload, _, _, _, _) in enumerate(deferrable_plans):
            coeff = -dload.power_kw if dload.is_binary else -1.0
            balance_terms.append((def_offsets[idx] + t, coeff))
        rhs_balance = float(load_eff[t] - pv_eff[t])
        builder.add(balance_terms, rhs_balance, rhs_balance)

        # Grid import/export exclusivity (prevents simultaneous import + export under negative tariffs)
        builder.add([(off_imp + t, 1.0), (off_y_grid + t, -cfg.max_grid_import_kw)], -np.inf, 0.0)
        builder.add(
            [(off_exp + t, 1.0), (off_y_grid + t, cfg.max_grid_export_kw)],
            -np.inf,
            cfg.max_grid_export_kw,
        )

        # Battery charge/discharge exclusivity (prevents simultaneous charge + discharge arbitrage)
        if has_battery:
            builder.add([(off_chg + t, 1.0), (off_y_bat + t, -p_chg_max)], -np.inf, 0.0)
            builder.add([(off_dis + t, 1.0), (off_y_bat + t, p_dis_max)], -np.inf, p_dis_max)

        # SoC energy conservation: E[t+1] - E[t] - eta_c*dt*p_chg + (dt/eta_d)*p_dis = 0
        soc_terms: list[tuple[int, float]] = [
            (off_soc + t, 1.0),
            (off_chg + t, -cfg.charge_efficiency * dt_hours),
            (off_dis + t, dt_hours / cfg.discharge_efficiency),
        ]
        if t == 0:
            builder.add(soc_terms, e_init, e_init)
        else:
            soc_terms.append((off_soc + t - 1, -1.0))
            builder.add(soc_terms, 0.0, 0.0)

        # Chance-constrained reserve margin: E[t+1] + s_res[t] >= E_min + R[t]
        if reserve_kwh[t] > 1e-9:
            builder.add(
                [(off_soc + t, 1.0), (off_res_slack + t, 1.0)],
                e_min + float(reserve_kwh[t]),
                np.inf,
            )

    # 2. EV charging deadline and optional minimum charge rate
    if ev_plan is not None and cfg.ev is not None and off_ev is not None:
        arr, dep, req_kwh = ev_plan
        ev_energy_terms = [(off_ev + t, cfg.ev.efficiency * dt_hours) for t in range(arr, dep)]
        builder.add(ev_energy_terms, req_kwh, req_kwh)
        if off_ev_bin is not None:
            for t in range(arr, dep):
                builder.add(
                    [(off_ev + t, 1.0), (off_ev_bin + t, -cfg.ev.max_charge_kw)],
                    -np.inf,
                    0.0,
                )
                builder.add(
                    [(off_ev + t, 1.0), (off_ev_bin + t, -cfg.ev.min_charge_kw)],
                    0.0,
                    np.inf,
                )

    # 3. Deferrable / heat-pump window energy constraints
    for idx, (dload, start, end, req_steps, req_kwh) in enumerate(deferrable_plans):
        base = def_offsets[idx]
        if dload.is_binary:
            terms = [(base + t, 1.0) for t in range(start, end)]
            builder.add(terms, float(req_steps), float(req_steps))
        else:
            terms = [(base + t, dt_hours) for t in range(start, end)]
            builder.add(terms, req_kwh, req_kwh)

    constraints = builder.build(csc_matrix_cls, linear_constraint_cls)
    res = milp_fn(
        c=c,
        integrality=integrality,
        bounds=bounds_cls(lb, ub),
        constraints=constraints,
    )
    if not res.success or res.x is None:
        raise ValueError(f"MPC MILP optimization failed ({res.status}): {res.message}")

    x = np.asarray(res.x, dtype=np.float64)
    p_imp = np.maximum(0.0, x[off_imp : off_imp + horizon])
    p_exp = np.maximum(0.0, x[off_exp : off_exp + horizon])
    p_chg = np.maximum(0.0, x[off_chg : off_chg + horizon])
    p_dis = np.maximum(0.0, x[off_dis : off_dis + horizon])
    soc_e = x[off_soc : off_soc + horizon]
    s_res = np.maximum(0.0, x[off_res_slack : off_res_slack + horizon])
    p_ev = (
        np.maximum(0.0, x[off_ev : off_ev + horizon])
        if off_ev is not None
        else np.zeros(horizon, dtype=np.float64)
    )

    deferrable_series: dict[str, np.ndarray] = {}
    for idx, (dload, _, _, _, _) in enumerate(deferrable_plans):
        base = def_offsets[idx]
        raw_vals = np.maximum(0.0, x[base : base + horizon])
        deferrable_series[dload.name] = raw_vals * dload.power_kw if dload.is_binary else raw_vals

    steps: list[MpcStepSchedule] = []
    soc_fractions: list[float] = []
    for t in range(horizon):
        soc_frac = float(soc_e[t] / cap_kwh) if has_battery else 0.0
        soc_fractions.append(soc_frac)
        def_map = {name: round(float(arr[t]), 4) for name, arr in deferrable_series.items()}
        steps.append(
            MpcStepSchedule(
                time=timestamps[t],
                load_kw=round(float(load_eff[t]), 4),
                pv_kw=round(float(pv_eff[t]), 4),
                grid_import_kw=round(float(p_imp[t]), 4),
                grid_export_kw=round(float(p_exp[t]), 4),
                battery_charge_kw=round(float(p_chg[t]), 4),
                battery_discharge_kw=round(float(p_dis[t]), 4),
                battery_net_kw=round(float(p_dis[t] - p_chg[t]), 4),
                soc=round(soc_frac, 4),
                reserve_margin_kwh=round(float(reserve_kwh[t]), 4),
                ev_charge_kw=round(float(p_ev[t]), 4),
                deferrable_kw=def_map,
                import_rate=round(float(import_rates[t]), 4),
                export_rate=round(float(export_rates[t]), 4),
            )
        )

    optimized_cost = float(
        np.sum((p_imp * import_rates - p_exp * export_rates + cfg.cycle_cost_per_kwh * (p_chg + p_dis)) * dt_hours)
    )
    baseline_cost = _compute_baseline_cost(
        load_eff,
        pv_eff,
        import_rates,
        export_rates,
        dt_hours,
        ev_plan,
        cfg.ev,
        deferrable_plans,
    )
    total_def_kwh = sum(float(np.sum(arr) * dt_hours) for arr in deferrable_series.values())

    return MpcScheduleResult(
        status="optimal",
        solver="scipy-highs-milp",
        uncertainty_mode=cfg.uncertainty_mode,
        chance_alpha=round(cfg.chance_alpha, 4),
        step_minutes=step_minutes,
        horizon_steps=horizon,
        solve_seconds=round(time.perf_counter() - t0, 4),
        currency=currency,
        optimized_cost=round(optimized_cost, 4),
        baseline_cost=round(baseline_cost, 4),
        savings=round(baseline_cost - optimized_cost, 4),
        total_grid_import_kwh=round(float(np.sum(p_imp) * dt_hours), 4),
        total_grid_export_kwh=round(float(np.sum(p_exp) * dt_hours), 4),
        total_battery_charge_kwh=round(float(np.sum(p_chg) * dt_hours), 4),
        total_battery_discharge_kwh=round(float(np.sum(p_dis) * dt_hours), 4),
        total_ev_charge_kwh=round(float(np.sum(p_ev) * dt_hours), 4),
        total_deferrable_kwh=round(total_def_kwh, 4),
        min_soc=round(min(soc_fractions), 4) if soc_fractions else 0.0,
        max_soc=round(max(soc_fractions), 4) if soc_fractions else 0.0,
        final_soc=round(soc_fractions[-1], 4) if soc_fractions else 0.0,
        max_reserve_kwh=round(float(np.max(reserve_kwh)), 4) if len(reserve_kwh) else 0.0,
        reserve_shortfall_kwh=round(float(np.sum(s_res)), 4),
        steps=steps,
    )
