# AI-Based Workforce Shift Scheduling and Staff Allocation

A research prototype implementing the forecast-to-schedule pipeline described in the accompanying research paper.

## Stack
- Python 3.11
- FastAPI + Jinja2 dashboard
- pandas / NumPy / scikit-learn forecasting
- Google OR-Tools CP-SAT scheduling
- Synthetic workload data (seed 2026)

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000.

The app generates a reproducible 730-day, three-shift synthetic workload history, compares chronological forecasting baselines, converts forecasts to staff requirements using a configurable safety margin, and compares a greedy rule-based scheduler, OR-only CP-SAT schedule, and forecast-driven AI+OR schedule. Synthetic results are explicitly labelled and must not be interpreted as real-world validation.

## Deployment
Designed for a Python web service on Render. Build: `pip install -r requirements.txt`. Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
