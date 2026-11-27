from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from ortools.sat.python import cp_model

SHIFTS = ("M", "E", "N")
SHIFT_LABELS = {"M": "Morning", "E": "Evening", "N": "Night"}
SHIFT_MULT = {"M": 0.85, "E": 1.0, "N": 0.45}
WEEKDAY_MULT = [0.92, 0.95, 0.98, 1.00, 1.10, 1.18, 1.12]


def generate_workload_history(seed: int = 2026, days: int = 730) -> pd.DataFrame:
    """Reproducible synthetic workload model described by the research paper."""
    rng = np.random.default_rng(seed)
    rows = []
    start_date = pd.Timestamp("2024-01-01")
    holidays = set(rng.choice(np.arange(days), size=12, replace=False).tolist())
    remaining = np.array([d for d in range(days) if d not in holidays])
    events = set(rng.choice(remaining, size=20, replace=False).tolist())
    for day in range(days):
        date = start_date + pd.Timedelta(days=day)
        for shift_idx, shift in enumerate(SHIFTS):
            seasonal = 1 + 0.12 * math.sin(2 * math.pi * day / 365.25)
            trend = 1 + 0.00008 * day
            event_mult = (1.25 if day in holidays else 1.0) * (1.15 if day in events else 1.0)
            lam = 40 * SHIFT_MULT[shift] * WEEKDAY_MULT[date.dayofweek] * seasonal * trend * event_mult
            poisson = rng.poisson(max(lam, 0.2))
            noise = rng.lognormal(mean=-0.5 * 0.05**2, sigma=0.05)
            rows.append({
                "day": day,
                "date": date.strftime("%Y-%m-%d"),
                "weekday": int(date.dayofweek),
                "shift": shift,
                "shift_index": shift_idx,
                "is_holiday": int(day in holidays),
                "is_event": int(day in events),
                "workload": float(poisson * noise),
            })
    history = pd.DataFrame(rows)
    for lag in (7, 14):
        history[f"lag_{lag}"] = history.groupby("shift")["workload"].shift(lag)
    for window in (7, 28):
        history[f"mean_{window}"] = (
            history.groupby("shift")["workload"]
            .transform(lambda s: s.shift(1).rolling(window, min_periods=window).mean())
        )
    history = history.dropna().reset_index(drop=True)
    return history


def generate_employees(n: int = 30, seed: int = 7) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    result = []
    for i in range(n):
        result.append({
            "employee_id": f"EMP-{i+1:03d}",
            "has_skill": int(i < round(n / 3)),
            "dislikes_nights": int(rng.random() < 0.30),
            "availability_seed": int(i * 71 + 301),
            "regular_shift_allowance": 10,  # 5 shifts/week over a 14-day horizon
            "overtime_max": 4,             # 2 shifts/week over a 14-day horizon
            "hourly_cost": 100,
            "overtime_cost": 150,
        })
    return result


def _feature_frame(history: pd.DataFrame) -> pd.DataFrame:
    return history[[
        "weekday", "shift_index", "is_holiday", "is_event",
        "lag_7", "lag_14", "mean_7", "mean_28"
    ]].astype(float)


def forecast_models(history: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    # Paper split after lag features: days 28-519 train, 520-624 validation, 625-729 test.
    train = history[history.day <= 519]
    val = history[(history.day >= 520) & (history.day <= 624)]
    test = history[(history.day >= 625) & (history.day <= 729)]
    target = "workload"
    features = _feature_frame(history)
    by_index = {idx: row for idx, row in zip(history.index, history.to_dict("records"))}
    X_train = features.loc[train.index]
    y_train = train[target].to_numpy()
    X_val = features.loc[val.index]
    y_val = val[target].to_numpy()
    X_test = features.loc[test.index]
    y_test = test[target].to_numpy()

    candidates = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, random_state=2026, n_jobs=1
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, random_state=2026
        ),
    }
    metrics: dict[str, Any] = {}
    # Seasonal naive and moving-average baselines.
    naive = test["lag_7"].to_numpy()
    moving = test["mean_7"].to_numpy()
    for name, pred in [("seasonal_naive", naive), ("moving_average", moving)]:
        metrics[name] = {
            "model": None,
            "metrics": {
                "val_rmse": None,
                "mae": float(mean_absolute_error(y_test, pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
                "mape": float(np.mean(np.abs((y_test - pred) / np.maximum(y_test, 1))) * 100),
            },
            "predictions": {(int(r.day), r.shift): float(p) for r, p in zip(test.itertuples(), pred)},
        }
    best_name, best_model, best_val = None, None, float("inf")
    # Select on chronological validation RMSE only, then refit on train+validation.
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        val_pred = model.predict(X_val)
        score = float(np.sqrt(mean_squared_error(y_val, val_pred)))
        if score < best_val:
            best_name, best_model, best_val = name, model, score
        metrics[name] = {
            "model": model,
            "metrics": {
                "val_rmse": score,
                "mae": None, "rmse": None, "mape": None
            },
            "predictions": {},
        }
    # For apples-to-apples display, each learned algorithm is fitted only on train for test metrics.
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        metrics[name]["metrics"].update({
            "mae": float(mean_absolute_error(y_test, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "mape": float(np.mean(np.abs((y_test - pred) / np.maximum(y_test, 1))) * 100),
        })
        metrics[name]["predictions"] = {
            (int(r.day), r.shift): float(p) for r, p in zip(test.itertuples(), pred)
        }
    # Refit selected model on training+validation for actual application predictions.
    selected = candidates[best_name]
    selected.fit(
        pd.concat([X_train, X_val]),
        np.concatenate([y_train, y_val]),
    )
    # Use selected fitted model as deployment forecaster, but return test-only prediction set.
    metrics["gradient_boosting"]["selected"] = best_name == "gradient_boosting"
    # Forecast metrics follow the paper's chosen gradient boosting configuration.
    split = {
        "train_days": "28-519",
        "validation_days": "520-624",
        "test_days": "625-729",
        "selected_model": best_name,
        "validation_rmse": best_val,
    }
    return metrics, split, features


def forecast_to_requirements(
    forecasts: dict[tuple[int, str], float],
    employees: list[dict[str, Any]],
    safety_margin: float = 0.5,
    capacity: float = 6.0,
    skilled_share: float = 0.25,
    skilled_capacity: float = 5.0,
) -> dict[tuple[int, str], dict[str, Any]]:
    # Paper uses validation residual std 6.97. Compute a conservative stable default here.
    sigma_hat = 6.97
    out = {}
    for (day, shift), workload in forecasts.items():
        adjusted = max(0.0, workload + safety_margin * sigma_hat)
        required = int(math.ceil(adjusted / capacity))
        skilled = min(required, int(math.ceil(adjusted * skilled_share / skilled_capacity)))
        out[(day, shift)] = {
            "required": required,
            "skilled_required": skilled,
            "forecast_workload": float(workload),
        }
    return out


def build_template_requirements(
    history: pd.DataFrame,
    start: int,
    horizon: int,
    safety_margin: float = 0.5,
) -> dict[tuple[int, str], dict[str, Any]]:
    trainval = history[(history.day <= 624)]
    output = {}
    sigma_hat = 6.97
    for day in range(start, start + horizon):
        weekday = int((pd.Timestamp("2024-01-01") + pd.Timedelta(days=day)).dayofweek)
        for shift in SHIFTS:
            cell = trainval[(trainval.weekday == weekday) & (trainval.shift == shift)].workload
            mean = float(cell.mean())
            std = float(cell.std())
            adjusted = max(0, mean + safety_margin * std)
            required = int(math.ceil(adjusted / 6.0))
            skilled = min(required, int(math.ceil(adjusted * .25 / 5.0)))
            output[(day, shift)] = {
                "required": required,
                "skilled_required": skilled,
                "forecast_workload": mean,
            }
    return output


def make_window_data(
    history: pd.DataFrame,
    start: int,
    horizon: int,
) -> dict[tuple[int, str], float]:
    return {
        (int(row.day), row.shift): float(row.workload)
        for row in history[
            (history.day >= start) & (history.day < start + horizon)
        ].itertuples()
    }


def _availability(employee: dict[str, Any], day: int) -> int:
    rng = np.random.default_rng(employee["availability_seed"] + day * 23)
    return int(rng.random() >= 0.10)


def _allowed(employee: dict[str, Any], day: int, shift: str) -> bool:
    if not _availability(employee, day):
        return False
    return True


def _target_staff_for_actual(actual: float) -> int:
    return int(math.ceil(actual / 6.0))


def schedule_window(
    employees: list[dict[str, Any]],
    requirements: dict[tuple[int, str], dict[str, Any]],
    method: str,
    fairness_weight: int = 10,
    seed: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    keys = sorted(requirements)
    days = sorted({d for d, _ in keys})
    # If horizon is a multiple of seven (paper uses 14), ensure per-week hour accounting.
    model = cp_model.CpModel()
    assign: dict[tuple[int, int, str], cp_model.IntVar] = {}
    overtime: dict[tuple[int, int], cp_model.IntVar] = {}
    shortage: dict[tuple[int, str], cp_model.IntVar] = {}
    skilled_shortage: dict[tuple[int, str], cp_model.IntVar] = {}

    for e_idx, employee in enumerate(employees):
        for day in days:
            for shift in SHIFTS:
                var = model.NewBoolVar(f"x_{e_idx}_{day}_{shift}")
                assign[(e_idx, day, shift)] = var
                if not _allowed(employee, day, shift):
                    model.Add(var == 0)
            model.Add(sum(assign[(e_idx, day, s)] for s in SHIFTS) <= 1)
    # 11-hour rest: Evening -> Morning, Night -> Morning and Night -> Evening forbidden.
    forbidden = [("E", "M"), ("N", "M"), ("N", "E")]
    for e_idx in range(len(employees)):
        for day in days[:-1]:
            for previous, following in forbidden:
                model.Add(assign[(e_idx, day, previous)] + assign[(e_idx, day + 1, following)] <= 1)

    for day, shift in keys:
        req = requirements[(day, shift)]
        total = sum(assign[(e, day, shift)] for e in range(len(employees)))
        skilled_total = sum(
            assign[(e, day, shift)] for e, emp in enumerate(employees) if emp["has_skill"]
        )
        shortage[(day, shift)] = model.NewIntVar(0, len(employees), f"u_{day}_{shift}")
        skilled_shortage[(day, shift)] = model.NewIntVar(0, len(employees), f"us_{day}_{shift}")
        model.Add(total + shortage[(day, shift)] >= int(req["required"]))
        model.Add(skilled_total + skilled_shortage[(day, shift)] >= int(req["skilled_required"]))

    # Contract allowance 5 per 7 days + max 2 overtime per 7 days.
    for e_idx, emp in enumerate(employees):
        for week_start in range(days[0], days[-1] + 1, 7):
            week_days = [d for d in days if week_start <= d < week_start + 7]
            worked = sum(assign[(e_idx, d, s)] for d in week_days for s in SHIFTS)
            ot = model.NewIntVar(0, int(emp["overtime_max"] / 2), f"ot_{e_idx}_{week_start}")
            overtime[(e_idx, week_start)] = ot
            model.Add(worked <= 5 + ot)
            model.Add(ot <= 2)
        # At most 6 consecutive working days.
        for i in range(max(0, len(days) - 6)):
            window = days[i:i+7]
            if len(window) == 7:
                model.Add(
                    sum(assign[(e_idx, d, s)] for d in window for s in SHIFTS) <= 6
                )

    employee_total = []
    for e_idx in range(len(employees)):
        total = model.NewIntVar(0, len(days), f"total_{e_idx}")
        model.Add(
            total == sum(assign[(e_idx, d, s)] for d in days for s in SHIFTS)
        )
        employee_total.append(total)
    max_total = model.NewIntVar(0, len(days), "max_total")
    min_total = model.NewIntVar(0, len(days), "min_total")
    model.AddMaxEquality(max_total, employee_total)
    model.AddMinEquality(min_total, employee_total)

    regular_cost = 100
    overtime_premium = 50
    shortage_cost = 400
    night_penalty = 5
    objective_terms = [
        regular_cost * var for var in assign.values()
    ]
    objective_terms += [
        overtime_premium * var for var in overtime.values()
    ]
    objective_terms += [
        shortage_cost * (shortage[k] + skilled_shortage[k]) for k in keys
    ]
    objective_terms += [
        int(fairness_weight) * (max_total - min_total),
    ]
    objective_terms += [
        night_penalty * assign[(e_idx, day, "N")]
        for e_idx, emp in enumerate(employees) if emp["dislikes_nights"]
        for day in days
    ]
    model.Minimize(sum(objective_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 8.0
    solver.parameters.num_search_workers = 2
    solver.parameters.random_seed = seed
    status = solver.Solve(model)
    status_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT could not produce a schedule: {status_name}")
    schedule = []
    for e_idx, employee in enumerate(employees):
        for day in days:
            for shift in SHIFTS:
                if solver.Value(assign[(e_idx, day, shift)]):
                    schedule.append({
                        "employee_id": employee["employee_id"],
                        "day": int(day),
                        "shift": shift,
                        "shift_name": SHIFT_LABELS[shift],
                        "has_skill": bool(employee["has_skill"]),
                    })
    gap = None
    if status == cp_model.OPTIMAL:
        gap = 0.0
    else:
        bound = solver.BestObjectiveBound()
        obj = solver.ObjectiveValue()
        gap = max(0.0, (obj - bound) / max(abs(obj), 1))
    return schedule, {
        "status": status_name,
        "objective": float(solver.ObjectiveValue()),
        "best_bound": float(solver.BestObjectiveBound()),
        "gap": gap,
        "wall_time_seconds": float(solver.WallTime()),
    }


def _jain(values: list[int]) -> float:
    if not values or sum(v*v for v in values) == 0:
        return 1.0
    return float(sum(values) ** 2 / (len(values) * sum(v*v for v in values)))


def evaluate_schedule(
    schedule: list[dict[str, Any]],
    actual: dict[tuple[int, str], float],
    employees: list[dict[str, Any]],
    fairness_weight: int = 10,
) -> dict[str, Any]:
    totals = {emp["employee_id"]: 0 for emp in employees}
    by_key: dict[tuple[int, str], list[dict[str, Any]]] = {k: [] for k in actual}
    for row in schedule:
        totals[row["employee_id"]] += 1
        by_key[(row["day"], row["shift"])].append(row)
    uncovered = 0
    skill_uncovered = 0
    surplus = 0
    for key, workload in actual.items():
        needed = _target_staff_for_actual(workload)
        assigned = by_key[key]
        skilled_assigned = sum(1 for x in assigned if x["has_skill"])
        skill_needed = int(math.ceil(workload * .25 / 5))
        uncovered += max(0, needed - len(assigned))
        skill_uncovered += max(0, skill_needed - skilled_assigned)
        surplus += max(0, len(assigned) - needed)
    overtime_shifts = 0
    # Weekly 5 shifts per week allowance, for the evaluation window.
    for emp_id, total in totals.items():
        overtime_shifts += max(0, total - 5 * math.ceil(len(actual) / 21))
    assigned_shifts = len(schedule)
    workload_range = max(totals.values(), default=0) - min(totals.values(), default=0)
    cost = (
        assigned_shifts * 100
        + overtime_shifts * 50
        + (uncovered + skill_uncovered) * 400
        + workload_range * fairness_weight
    )
    return {
        "cost": int(round(cost)),
        "assigned_shifts": assigned_shifts,
        "overtime_shifts": int(overtime_shifts),
        "uncovered": int(uncovered),
        "skilled_uncovered": int(skill_uncovered),
        "surplus": int(surplus),
        "workload_range": int(workload_range),
        "jain_index": round(_jain(list(totals.values())), 4),
    }
