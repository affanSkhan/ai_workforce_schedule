import unittest
from app.simulation import (
    generate_workload_history, generate_employees, forecast_to_requirements,
    make_window_data, schedule_window, evaluate_schedule
)


class SimulationTests(unittest.TestCase):
    def test_history_is_reproducible_and_has_expected_rows(self):
        a = generate_workload_history(seed=2026, days=730)
        b = generate_workload_history(seed=2026, days=730)
        self.assertEqual(len(a), 730 * 3 - 28 * 3)
        self.assertTrue(a.equals(b))

    def test_forecast_conversion(self):
        req = forecast_to_requirements({(1, "M"): 40.0}, generate_employees())
        self.assertEqual(req[(1, "M")]["required"], 8)
        self.assertGreaterEqual(req[(1, "M")]["skilled_required"], 1)

    def test_solver_returns_valid_schedule(self):
        employees = generate_employees(n=12)
        requirements = {(d, s): {"required": 2, "skilled_required": 1, "forecast_workload": 12} for d in range(14) for s in ("M", "E", "N")}
        schedule, info = schedule_window(employees, requirements, method="OR-only")
        self.assertTrue(schedule)
        self.assertIn(info["status"], {"OPTIMAL", "FEASIBLE"})
        # At most one shift per employee per day.
        seen = set()
        for item in schedule:
            key = (item["employee_id"], item["day"])
            self.assertNotIn(key, seen)
            seen.add(key)


if __name__ == "__main__":
    unittest.main()
