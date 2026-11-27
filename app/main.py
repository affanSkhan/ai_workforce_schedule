from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from ortools.sat.python import cp_model

from .simulation import (
    generate_workload_history,
    generate_employees,
    forecast_models,
    forecast_to_requirements,
    schedule_window,
    evaluate_schedule,
    build_template_requirements,
    make_window_data,
)

app = FastAPI(title="Workforce Intelligence", version="1.0.0")
templates = Jinja2Templates(directory="app/templates")
_lock = threading.Lock()
CACHE: dict[str, Any] = {}


def get_experiment() -> dict[str, Any]:
    with _lock:
        if "experiment" not in CACHE:
            history = generate_workload_history(seed=2026, days=730)
            employees = generate_employees(n=30, seed=7)
            CACHE["experiment"] = {"history": history, "employees": employees}
        return CACHE["experiment"]


def run_experiment(
    horizon: int = 14,
    safety_margin: float = 0.5,
    employees_count: int = 30,
    absence_probability: float = 0.0,
    fairness_weight: int = 10,
    window_index: int = 0,
) -> dict[str, Any]:
    data = get_experiment()
    history = data["history"]
    employees = data["employees"][: max(8, min(50, employees_count))]
    models, split, feature_frame = forecast_models(history)
    # The paper's four evaluation windows are anchored at test days 625, 639, 653, 667.
    start = 625 + (window_index % 4) * 14
    start = min(start, len(history) - horizon - 1)
    forecast = models["gradient_boosting"]["predictions"]
    # Predict for the selected window from the chronological test forecast.
    forecast_map = {}
    for shift in ("M", "E", "N"):
        for offset in range(horizon):
            day = start + offset
            key = (day, shift)
            forecast_map[key] = float(forecast.get(key, history.loc[(history.day == day) & (history.shift == shift), "workload"].iloc[0]))
    actual_window = make_window_data(history, start, horizon)
    predicted = forecast_to_requirements(
        forecast_map, employees, safety_margin=safety_margin
    )
    template = build_template_requirements(history, start, horizon, safety_margin=safety_margin)
    # Same hard constraints and objective for each strategy.
    results = {}
    for method, requirements in [
        ("Rule-based", template),
        ("OR-only", template),
        ("AI + OR", predicted),
    ]:
        schedule, solver_info = schedule_window(
            employees, requirements, method=method,
            fairness_weight=fairness_weight, seed=1
        )
        results[method] = {
            **evaluate_schedule(schedule, actual_window, employees, fairness_weight=fairness_weight),
            "schedule": schedule,
            "solver": solver_info,
        }
    # Optional simulated absenteeism is evaluated after constructing the roster.
    if absence_probability > 0:
        rng = np.random.default_rng(2031 + int(absence_probability * 1000))
        for result in results.values():
            survived = []
            for row in result["schedule"]:
                if rng.random() >= absence_probability:
                    survived.append(row)
            result["absence_uncovered"] = max(
                0, sum(actual_window.values()) - len(survived)
            )
    return {
        "history": history,
        "models": models,
        "split": split,
        "start": start,
        "horizon": horizon,
        "requirements": predicted,
        "template": template,
        "actual": actual_window,
        "results": results,
        "params": {
            "safety_margin": safety_margin,
            "employees_count": len(employees),
            "absence_probability": absence_probability,
            "fairness_weight": fairness_weight,
            "window_index": window_index,
        },
    }


def public_payload(result: dict[str, Any]) -> dict[str, Any]:
    models = result["models"]
    model_metrics = []
    for name, obj in models.items():
        model_metrics.append({
            "name": name.replace("_", " ").title(),
            **obj["metrics"],
        })
    strategies = []
    for name, item in result["results"].items():
        strategies.append({
            "name": name,
            "cost": item["cost"],
            "assigned_shifts": item["assigned_shifts"],
            "overtime_shifts": item["overtime_shifts"],
            "uncovered": item["uncovered"],
            "skilled_uncovered": item["skilled_uncovered"],
            "surplus": item["surplus"],
            "workload_range": item["workload_range"],
            "jain_index": item["jain_index"],
            "solver_status": item["solver"]["status"],
            "optimality_gap": item["solver"].get("gap"),
        })
    return {
        "forecast_metrics": model_metrics,
        "strategies": strategies,
        "schedule": result["results"]["AI + OR"]["schedule"],
        "requirements": [
            {"day": day, "shift": shift, "required": req["required"],
             "skilled_required": req["skilled_required"],
             "forecast_workload": round(req["forecast_workload"], 2)}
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
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "initial": None, "error": None},
    )


@app.post("/run", response_class=HTMLResponse)
async def run(
    request: Request,
    horizon: int = Form(14),
    safety_margin: float = Form(0.5),
    employees_count: int = Form(30),
    absence_probability: float = Form(0.0),
    fairness_weight: int = Form(10),
    window_index: int = Form(0),
):
    try:
        experiment = run_experiment(
            horizon=horizon,
            safety_margin=safety_margin,
            employees_count=employees_count,
            absence_probability=absence_probability,
            fairness_weight=fairness_weight,
            window_index=window_index,
        )
        payload = public_payload(experiment)
        return templates.TemplateResponse(
            "index.html",
            {"request": request, "initial": payload, "error": None},
        )
    except Exception as exc:
        return templates.TemplateResponse(
            "index.html",
            {"request": request, "initial": None, "error": str(exc)},
            status_code=400,
        )


@app.get("/api/run")
async def api_run(
    horizon: int = 14,
    safety_margin: float = 0.5,
    employees_count: int = 30,
    absence_probability: float = 0.0,
    fairness_weight: int = 10,
    window_index: int = 0,
):
    try:
        result = run_experiment(
            horizon=horizon,
            safety_margin=safety_margin,
            employees_count=employees_count,
            absence_probability=absence_probability,
            fairness_weight=fairness_weight,
            window_index=window_index,
        )
        return JSONResponse(public_payload(result))
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.get("/api/history")
async def api_history():
    data = get_experiment()
    return JSONResponse(data["history"].to_dict(orient="records"))


@app.get("/api/employees")
async def api_employees():
    return JSONResponse(get_experiment()["employees"])


@app.get("/api/experiment-summary")
async def experiment_summary():
    data = get_experiment()
    history = data["history"]
    return {
        "days": int(history.day.max() + 1),
        "shifts_per_day": 3,
        "observations": int(len(history)),
        "employees": len(data["employees"]),
        "seed": 2026,
        "synthetic": True,
        "train_days": [28, 519],
        "validation_days": [520, 624],
        "test_days": [625, 729],
    }
