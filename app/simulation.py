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
FEATURE_COLUMNS = ["weekday", "shift_index", "is_holiday", "is_event", "lag_7", "lag_14", "mean_7", "mean_28"]


def generate_workload_history(seed: int = 2026, days: int = 730) -> pd.DataFrame:
    """Generate the paper's reproducible synthetic workload history."""
    rng = np.random.default_rng(seed)
    holidays = set(rng.choice(np.arange(days), size=12, replace=False).tolist())
    remaining = np.array([d for d in range(days) if d not in holidays])
    events = set(rng.choice(remaining, size=20, replace=False).tolist())
    start_date = pd.Timestamp("2024-01-01")
    rows = []
    for day in range(days):
        date = start_date + pd.Timedelta(days=day)
        for shift_index, shift in enumerate(SHIFTS):
            seasonal = 1.0 + 0.12 * math.sin(2.0 * math.pi * day / 365.25)
            trend = 1.0 + 0.00008 * day
            event_multiplier = (1.25 if day in holidays else 1.0) * (1.15 if day in events else 1.0)
            mean = 40.0 * SHIFT_MULT[shift] * WEEKDAY_MULT[date.dayofweek] * seasonal * trend * event_multiplier
            poisson_value = rng.poisson(max(mean, 0.2))
            noise = rng.lognormal(mean=-0.5 * 0.05**2, sigma=0.05)
            rows.append({
                "day": day, "date": date.strftime("%Y-%m-%d"), "weekday": int(date.dayofweek),
                "shift": shift, "shift_index": shift_index, "is_holiday": int(day in holidays),
                "is_event": int(day in events), "workload": float(poisson_value * noise),
            })
    history = pd.DataFrame(rows)
    for lag in (7, 14):
        history[f"lag_{lag}"] = history.groupby("shift")["workload"].shift(lag)
    for window in (7, 28):
        history[f"mean_{window}"] = history.groupby("shift")["workload"].transform(
            lambda series: series.shift(1).rolling(window, min_periods=window).mean()
        )
    return history.dropna().reset_index(drop=True)


def generate_employees(n: int = 30, seed: int = 7) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    skilled_count = round(n / 3)
    employees = []
    for i in range(n):
        employees.append({
            "employee_id": f"EMP-{i + 1:03d}",
            "has_skill": int(i < skilled_count),
            "dislikes_nights": int(rng.random() < 0.30),
            "availability_seed": int(i * 71 + 301),
            "regular_shift_allowance": 5,
            "overtime_max": 2,
            "regular_cost": 100,
            "overtime_cost": 150,
        })
    return employees


def _feature_frame(history: pd.DataFrame) -> pd.DataFrame:
    return history[FEATURE_COLUMNS].astype(float)


def forecast_models(history: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compare 5 forecasters on chronological train/validation/test ranges."""
    train = history[history.day <= 519]
    validation = history[(history.day >= 520) & (history.day <= 624)]
    test = history[(history.day >= 625) & (history.day <= 729)]
    features = _feature_frame(history)

    x_train, y_train = features.loc[train.index], train.workload.to_numpy()
    x_val, y_val = features.loc[validation.index], validation.workload.to_numpy()
    x_test, y_test = features.loc[test.index], test.workload.to_numpy()

    predictions: dict[str, np.ndarray] = {
        "Seasonal naive (lag-7)": test["lag_7"].to_numpy(),
        "Moving average (7)": test["mean_7"].to_numpy(),
    }
    validation_rmse: dict[str, float | None] = {
        "Seasonal naive (lag-7)": None,
        "Moving average (7)": None,
    }

    factories = {
        "Linear regression": lambda: LinearRegression(),
        "Random forest": lambda: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, random_state=2026, n_jobs=1
        ),
        "Gradient boosting": lambda: GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, random_state=2026
        ),
    }

    for name, factory in factories.items():
        model = factory()
        model.fit(x_train, y_train)
        validation_prediction = model.predict(x_val)
        validation_rmse[name] = float(np.sqrt(mean_squared_error(y_val, validation_prediction)))
        # Fit for the hold-out report using training data only.
        model.fit(x_train, y_train)
        predictions[name] = model.predict(x_test)

    metrics: dict[str, dict[str, float | None]] = {}
    for name, prediction in predictions.items():
        metrics[name] = {
            "val_rmse": validation_rmse[name],
            "mae": float(mean_absolute_error(y_test, prediction)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, prediction))),
            "mape": float(np.mean(np.abs((y_test - prediction) / np.maximum(y_test, 1.0))) * 100.0),
        }

    selected_name = min(factories, key=lambda name: float(validation_rmse[name]))
    selected_model = factories[selected_name]()
    selected_model.fit(pd.concat([x_train, x_val]), np.concatenate([y_train, y_val]))
    models = {name: factory() for name, factory in factories.items()}
    # Keep the model chosen by validation, trained through the validation period for forward use.
    models[selected_name] = selected_model

    split = {
        "train_days": "28-519",
        "validation_days": "520-624",
        "test_days": "625-729",
        "selected_model": selected_name,
        "validation_rmse": float(validation_rmse[selected_name]),
    }
    return {"metrics": metrics, "models": models}, split


def forecast_to_requirements(
    forecasts: dict[tuple[int, str], float],
    safety_margin: float = 0.5,
    sigma_hat: float = 6.97,
    capacity: float = 6.0,
    skilled_share: float = 0.25,
    skilled_capacity: float = 5.0,
) -> dict[tuple[int, str], dict[str, Any]]:
    requirements = {}
    for (day, shift), workload in forecasts.items():
        adjusted_workload = max(0.0, float(workload) + safety_margin * sigma_hat)
        required = int(math.ceil(adjusted_workload / capacity))
        skilled_required = min(required, int(math.ceil(adjusted_workload * skilled_share / skilled_capacity)))
        requirements[(day, shift)] = {
            "required": required,
            "skilled_required": skilled_required,
            "forecast_workload": float(workload),
        }
    return requirements


def build_template_requirements(
    history: pd.DataFrame, start: int, horizon: int, safety_margin: float = 0.5
) -> dict[tuple[int, str], dict[str, Any]]:
    train_validation = history[history.day <= 624]
    requirements = {}
    for day in range(start, start + horizon):
        weekday = int((pd.Timestamp("2024-01-01") + pd.Timedelta(days=day)).dayofweek)
        for shift in SHIFTS:
            values = train_validation[
                (train_validation.weekday == weekday) & (train_validation.shift == shift)
            ].workload
            mean_value = float(values.mean())
            std_value = float(values.std())
            adjusted = max(0.0, mean_value + safety_margin * std_value)
            required = int(math.ceil(adjusted / 6.0))
            skilled_required = min(required, int(math.ceil(adjusted * 0.25 / 5.0)))
            requirements[(day, shift)] = {
                "required": required,
                "skilled_required": skilled_required,
                "forecast_workload": mean_value,
            }
    return requirements


def make_window_data(history: pd.DataFrame, start: int, horizon: int) -> dict[tuple[int, str], float]:
    rows = history[(history.day >= start) & (history.day < start + horizon)]
    return {(int(row.day), row.shift): float(row.workload) for row in rows.itertuples()}


def _availability(employee: dict[str, Any], day: int) -> int:
    rng = np.random.default_rng(employee["availability_seed"] + day * 23)
    return int(rng.random() >= 0.10)


def _jain(values: list[int]) -> float:
    denominator = len(values) * sum(value * value for value in values)
    return 1.0 if denominator == 0 else float(sum(values) ** 2 / denominator)


def schedule_window(
    employees: list[dict[str, Any]],
    requirements: dict[tuple[int, str], dict[str, Any]],
    method: str,
    fairness_weight: int = 10,
    seed: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    keys = sorted(requirements)
    days = sorted({day for day, _ in keys})
    model = cp_model.CpModel()
    assignments: dict[tuple[int, int, str], Any] = {}
    overtime: dict[tuple[int, int], Any] = {}
    shortages: dict[tuple[int, str], Any] = {}
    skilled_shortages: dict[tuple[int, str], Any] = {}

    for employee_index, employee in enumerate(employees):
        for day in days:
            for shift in SHIFTS:
                variable = model.NewBoolVar(f"x_{employee_index}_{day}_{shift}")
                assignments[(employee_index, day, shift)] = variable
                if not _availability(employee, day):
                    model.Add(variable == 0)
            model.Add(sum(assignments[(employee_index, day, shift)] for shift in SHIFTS) <= 1)

    # At least 11 hours' rest between 8-hour shifts: forbid E->M, N->M, N->E.
    for employee_index in range(len(employees)):
        for day in days[:-1]:
            if day + 1 not in days:
                continue
            for previous, following in (("E", "M"), ("N", "M"), ("N", "E")):
                model.Add(
                    assignments[(employee_index, day, previous)]
                    + assignments[(employee_index, day + 1, following)] <= 1
                )

    for day, shift in keys:
        requirement = requirements[(day, shift)]
        total = sum(assignments[(index, day, shift)] for index in range(len(employees)))
        qualified = sum(
            assignments[(index, day, shift)]
            for index, employee in enumerate(employees) if employee["has_skill"]
        )
        shortages[(day, shift)] = model.NewIntVar(0, len(employees), f"shortage_{day}_{shift}")
        skilled_shortages[(day, shift)] = model.NewIntVar(0, len(employees), f"skill_shortage_{day}_{shift}")
        model.Add(total + shortages[(day, shift)] >= int(requirement["required"]))
        model.Add(qualified + skilled_shortages[(day, shift)] >= int(requirement["skilled_required"]))

    for employee_index, _employee in enumerate(employees):
        for week_start in range(days[0], days[-1] + 1, 7):
            week_days = [day for day in days if week_start <= day < week_start + 7]
            worked = sum(
                assignments[(employee_index, day, shift)]
                for day in week_days for shift in SHIFTS
            )
            overtime_variable = model.NewIntVar(0, 2, f"overtime_{employee_index}_{week_start}")
            overtime[(employee_index, week_start)] = overtime_variable
            model.Add(worked <= 5 + overtime_variable)

        # At most six consecutive working days.
        for index in range(max(0, len(days) - 6)):
            window = days[index:index + 7]
            if len(window) == 7 and all(window[pos] + 1 == window[pos + 1] for pos in range(6)):
                model.Add(
                    sum(assignments[(employee_index, day, shift)]
                        for day in window for shift in SHIFTS) <= 6
                )

    employee_totals = []
    for employee_index in range(len(employees)):
        total = model.NewIntVar(0, len(days), f"employee_total_{employee_index}")
        model.Add(
            total == sum(assignments[(employee_index, day, shift)]
                         for day in days for shift in SHIFTS)
        )
        employee_totals.append(total)
    maximum_total = model.NewIntVar(0, len(days), "maximum_total")
    minimum_total = model.NewIntVar(0, len(days), "minimum_total")
    model.AddMaxEquality(maximum_total, employee_totals)
    model.AddMinEquality(minimum_total, employee_totals)

    regular_cost = [100 * variable for variable in assignments.values()]
    overtime_cost = [50 * variable for variable in overtime.values()]
    shortage_cost = [400 * (shortages[key] + skilled_shortages[key]) for key in keys]
    fairness_cost = [int(fairness_weight) * (maximum_total - minimum_total)]
    night_preference_cost = [
        5 * assignments[(employee_index, day, "N")]
        for employee_index, employee in enumerate(employees)
        if employee["dislikes_nights"] for day in days
    ]
    model.Minimize(sum(regular_cost + overtime_cost + shortage_cost + fairness_cost + night_preference_cost))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 8.0
    solver.parameters.num_search_workers = 2
    solver.parameters.random_seed = seed
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT did not produce a schedule: {solver.StatusName(status)}")

    schedule = []
    for employee_index, employee in enumerate(employees):
        for day in days:
            for shift in SHIFTS:
                if solver.Value(assignments[(employee_index, day, shift)]):
                    schedule.append({
                        "employee_id": employee["employee_id"], "day": int(day), "shift": shift,
                        "shift_name": SHIFT_LABELS[shift], "has_skill": bool(employee["has_skill"]),
                    })
    objective = float(solver.ObjectiveValue())
    best_bound = float(solver.BestObjectiveBound())
    gap = 0.0 if status == cp_model.OPTIMAL else max(0.0, (objective - best_bound) / max(abs(objective), 1.0))
    return schedule, {
        "status": solver.StatusName(status), "objective": objective,
        "best_bound": best_bound, "gap": gap, "wall_time_seconds": float(solver.WallTime()),
    }


def greedy_schedule(
    employees: list[dict[str, Any]],
    requirements: dict[tuple[int, str], dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministic specialist-first, least-loaded greedy baseline."""
    schedule: list[dict[str, Any]] = []
    used_per_day: set[tuple[str, int]] = set()
    selected_shift: dict[tuple[str, int], str] = {}
    loads = {employee["employee_id"]: 0 for employee in employees}
    for (day, shift), requirement in sorted(requirements.items()):
        assignments_needed = [
            (True, int(requirement["skilled_required"])),
            (False, int(requirement["required"] - requirement["skilled_required"])),
        ]
        for require_skill, count in assignments_needed:
            for _ in range(max(0, count)):
                candidates = []
                for employee in employees:
                    employee_id = employee["employee_id"]
                    if require_skill and not employee["has_skill"]:
                        continue
                    if (employee_id, day) in used_per_day or not _availability(employee, day):
                        continue
                    previous_shift = selected_shift.get((employee_id, day - 1))
                    if (previous_shift, shift) in {("E", "M"), ("N", "M"), ("N", "E")}:
                        continue
                    week_start = day - day % 7
                    week_count = sum(
                        1 for row in schedule
                        if row["employee_id"] == employee_id and week_start <= row["day"] < week_start + 7
                    )
                    if week_count >= 7:  # 5 regular + max 2 overtime
                        continue
                    consecutive = 0
                    for previous_day in range(day - 1, max(-1, day - 7), -1):
                        if (employee_id, previous_day) in used_per_day:
                            consecutive += 1
                        else:
                            break
                    if consecutive >= 6:
                        continue
                    candidates.append(employee)
                if not candidates:
                    break
                chosen = min(
                    candidates,
                    key=lambda employee: (
                        loads[employee["employee_id"]],
                        employee["dislikes_nights"] if shift == "N" else 0,
                        employee["employee_id"],
                    ),
                )
                employee_id = chosen["employee_id"]
                schedule.append({
                    "employee_id": employee_id, "day": int(day), "shift": shift,
                    "shift_name": SHIFT_LABELS[shift], "has_skill": bool(chosen["has_skill"]),
                })
                used_per_day.add((employee_id, day))
                selected_shift[(employee_id, day)] = shift
                loads[employee_id] += 1
    return schedule, {
        "status": "HEURISTIC", "objective": None, "best_bound": None,
        "gap": None, "wall_time_seconds": 0.0,
    }


def evaluate_schedule(
    schedule: list[dict[str, Any]],
    actual: dict[tuple[int, str], float],
    employees: list[dict[str, Any]],
    fairness_weight: int = 10,
) -> dict[str, Any]:
    totals = {employee["employee_id"]: 0 for employee in employees}
    by_shift: dict[tuple[int, str], list[dict[str, Any]]] = {key: [] for key in actual}
    for row in schedule:
        totals[row["employee_id"]] += 1
        by_shift[(row["day"], row["shift"])].append(row)

    uncovered = skill_uncovered = surplus = 0
    for key, workload in actual.items():
        required = int(math.ceil(workload / 6.0))
        skilled_required = min(required, int(math.ceil(workload * 0.25 / 5.0)))
        assigned = by_shift[key]
        skilled_assigned = sum(int(row["has_skill"]) for row in assigned)
        uncovered += max(0, required - len(assigned))
        skill_uncovered += max(0, skilled_required - skilled_assigned)
        surplus += max(0, len(assigned) - required)

    days = sorted({day for day, _shift in actual})
    overtime = 0
    for employee in employees:
        employee_id = employee["employee_id"]
        employee_days = [row["day"] for row in schedule if row["employee_id"] == employee_id]
        for week_start in range(days[0], days[-1] + 1, 7):
            overtime += max(0, sum(week_start <= day < week_start + 7 for day in employee_days) - 5)
    night_penalty_count = sum(
        1 for row in schedule
        if row["shift"] == "N" and next(
            (employee for employee in employees if employee["employee_id"] == row["employee_id"]), {}
        ).get("dislikes_nights")
    )
    workload_range = max(totals.values(), default=0) - min(totals.values(), default=0)
    cost = (
        len(schedule) * 100 + overtime * 50 + (uncovered + skill_uncovered) * 400
        + int(fairness_weight) * workload_range + 5 * night_penalty_count
    )
    return {
        "cost": int(cost), "assigned_shifts": len(schedule), "overtime_shifts": int(overtime),
        "uncovered": int(uncovered), "skilled_uncovered": int(skill_uncovered),
        "surplus": int(surplus), "workload_range": int(workload_range),
        "jain_index": round(_jain(list(totals.values())), 4),
    }
