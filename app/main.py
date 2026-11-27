from __future__ import annotations

import threading
from typing import Any

import pandas as pd
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from .simulation import (
    generate_workload_history, generate_employees, forecast_models,
    forecast_to_requirements, build_template_requirements, make_window_data,
    schedule_window, greedy_schedule, evaluate_schedule,
)

app = FastAPI(title="Workforce Intelligence", version="1.0.0")
templates = Jinja2Templates(directory="app/templates")
_CACHE: dict[str, Any] = {}
_LOCK = threading.Lock()


def base_data() -> dict[str, Any]:
    with _LOCK:
        if "history" not in _CACHE:
            _CACHE["history"] = generate_workload_history(seed=2026, days=730)
            _CACHE["employees"] = generate_employees(30, 7)
            _CACHE["forecasts"], _CACHE["split"] = forecast_models(_CACHE["history"])
    return _CACHE


def run_experiment(
    horizon: int = 14, safety_margin: float = 0.5, employees_count: int = 30,
    absence_probability: float = 0.0, fairness_weight: int = 10, window_index: int = 0,
) -> dict[str, Any]:
    data = base_data()
    history = data["history"]
    employees = generate_employees(max(8, min(40, employees_count)), 7)
    horizon = 7 if horizon == 7 else 14
    start = 625 + (window_index % 4) * 14
    actual = make_window_data(history, start, horizon)

    # Use the validation-selected model for the selected test window.
    # Features contain only lagged observations and known calendar variables.
    selected_name = data["split"]["selected_model"]
    selected_model = data["forecasts"]["models"][selected_name]
    feature_columns = [
        "weekday", "shift_index", "is_holiday", "is_event",
        "lag_7", "lag_14", "mean_7", "mean_28",
    ]
    window_rows = history[(history.day >= start) & (history.day < start + horizon)].copy()
    predicted_values = selected_model.predict(window_rows[feature_columns].astype(float))
    forecast_map = {
        (int(row.day), row.shift): max(0.0, float(pred))
        for row, pred in zip(window_rows.itertuples(), predicted_values)
    }
    predicted = forecast_to_requirements(forecast_map, safety_margin=safety_margin)
    template = build_template_requirements(history, start, horizon, safety_margin=safety_margin)

    strategies: dict[str, Any] = {}
    greedy, greedy_info = greedy_schedule(employees, template)
    strategies["Rule-based"] = {
        **evaluate_schedule(greedy, actual, employees, fairness_weight),
        "schedule": greedy, "solver": greedy_info,
    }
    for name, requirements in (("OR-only", template), ("AI + OR", predicted)):
        schedule, info = schedule_window(employees, requirements, name, fairness_weight, seed=1)
        strategies[name] = {
            **evaluate_schedule(schedule, actual, employees, fairness_weight),
            "schedule": schedule, "solver": info,
        }

    if absence_probability > 0:
        import math
        import numpy as np
        rng = np.random.default_rng(2031 + int(absence_probability * 1000))
        for result in strategies.values():
            survivors = [r for r in result["schedule"] if rng.random() >= absence_probability]
            counts: dict[tuple[int, str], int] = {}
            skill_counts: dict[tuple[int, str], int] = {}
            for row in survivors:
                key = (row["day"], row["shift"])
                counts[key] = counts.get(key, 0) + 1
                skill_counts[key] = skill_counts.get(key, 0) + int(row["has_skill"])
            shortage = skill_shortage = 0
            for key, workload in actual.items():
                req = int(math.ceil(workload / 6.0))
                skill_req = min(req, int(math.ceil(workload * .25 / 5.0)))
                shortage += max(0, req - counts.get(key, 0))
                skill_shortage += max(0, skill_req - skill_counts.get(key, 0))
            result["absence_uncovered"] = shortage + skill_shortage

    return {
        "history": history, "metrics": data["forecasts"]["metrics"], "split": data["split"],
        "start": start, "horizon": horizon, "requirements": predicted,
        "actual": actual, "results": strategies,
        "params": {
            "horizon": horizon, "safety_margin": safety_margin, "employees_count": len(employees),
            "absence_probability": absence_probability, "fairness_weight": fairness_weight,
            "window_index": window_index,
        },
    }


def to_payload(result: dict[str, Any]) -> dict[str, Any]:
    metrics = [{"name": name, **values} for name, values in result["metrics"].items()]
    strategies = []
    for name, item in result["results"].items():
        strategies.append({
            "name": name,
            **{key: item[key] for key in (
                "cost", "assigned_shifts", "overtime_shifts", "uncovered", "skilled_uncovered",
                "surplus", "workload_range", "jain_index",
            )},
            "solver_status": item["solver"]["status"],
            "optimality_gap": item["solver"].get("gap"),
            "absence_uncovered": item.get("absence_uncovered"),
        })
    return {
        "forecast_metrics": metrics,
        "selected_model": result["split"]["selected_model"],
        "split": result["split"],
        "strategies": strategies,
        "schedule": result["results"]["AI + OR"]["schedule"],
        "requirements": [
            {"day": day, "shift": shift, **req}
            for (day, shift), req in sorted(result["requirements"].items())
        ],
        "params": result["params"],
        "synthetic_data": True,
    }


@app.get("/health")
async def health():
    return {"status": "ok", "service": "workforce-scheduling", "solver": "OR-Tools CP-SAT"}


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "initial": None, "error": None})


@app.post("/run", response_class=HTMLResponse)
async def run(
    request: Request, horizon: int = Form(14), safety_margin: float = Form(.5),
    employees_count: int = Form(30), absence_probability: float = Form(0),
    fairness_weight: int = Form(10), window_index: int = Form(0),
):
    try:
        payload = to_payload(run_experiment(
            horizon, safety_margin, employees_count, absence_probability,
            fairness_weight, window_index,
        ))
        return templates.TemplateResponse("index.html", {"request": request, "initial": payload, "error": None})
    except Exception as exc:
        return templates.TemplateResponse("index.html", {"request": request, "initial": None, "error": str(exc)}, status_code=400)


@app.get("/api/run")
async def api_run(
    horizon: int = 14, safety_margin: float = .5, employees_count: int = 30,
    absence_probability: float = 0, fairness_weight: int = 10, window_index: int = 0,
):
    try:
        return JSONResponse(to_payload(run_experiment(
            horizon, safety_margin, employees_count, absence_probability,
            fairness_weight, window_index,
        )))
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.get("/api/experiment-summary")
async def experiment_summary():
    data = base_data()
    return {
        "days": 730, "shifts_per_day": 3, "observations": len(data["history"]),
        "employees": 30, "seed": 2026, "synthetic": True,
        "train_days": "28-519", "validation_days": "520-624", "test_days": "625-729",
        "selected_model": data["split"]["selected_model"],
    }


@app.get("/api/history")
async def api_history():
    return JSONResponse(base_data()["history"].to_dict(orient="records"))


@app.get("/api/employees")
async def api_employees():
    return JSONResponse(base_data()["employees"])
