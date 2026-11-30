import hashlib
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from nhs_prescription_forecasting.backtest import Series, build_examples, load_series
from nhs_prescription_forecasting.policy import evaluate

ROOT = Path(__file__).resolve().parents[1]


def forecast_fixture():
    rows = []
    for month in ["2025-02", "2025-03", "2025-04", "2025-05", "2025-08"]:
        for series, estimates in (("north", (90, 100)), ("south", (100, 70))):
            for model, estimate in zip(("last_available", "lightgbm"), estimates, strict=True):
                rows.append({
                    "scope": "England", "horizon": 1, "series": series, "label": series,
                    "target": month, "latest_known": str(pd.Period(month, freq="M") - 3),
                    "phase": "test" if month == "2025-08" else "validation",
                    "model": model, "actual": 100, "predicted": estimate,
                })
    return pd.DataFrame(rows)


class ForecastTests(unittest.TestCase):
    def test_forecast_features_ignore_months_after_publication_cutoff(self):
        dates = pd.period_range("2021-01", periods=36, freq="M")
        items = pd.Series(np.arange(100, 136), index=dates)
        target = dates[-1]
        original = build_examples([Series("England", "demo", "Demo", items)], 3, 2)
        changed = items.copy()
        changed.loc[target-4:] = 999_999
        modified = build_examples([Series("England", "demo", "Demo", changed)], 3, 2)
        left = original[original["target"].eq(target)].iloc[0]
        right = modified[modified["target"].eq(target)].iloc[0]
        np.testing.assert_allclose(left["features"], right["features"])
        self.assertEqual(left["latest_known"], target - 5)
        self.assertNotEqual(left["actual"], right["actual"])

    def test_nhs_national_class_and_regional_totals_reconcile(self):
        series, source = load_series(ROOT / "data/nhs_glp1_2026-09.csv",
                                     ROOT / "data/nhs_dapagliflozin_2026-09.csv")
        self.assertEqual(source["national_checks"], 53)
        self.assertEqual(source["stable_icb_codes"], 30)
        self.assertEqual(sum(row.scope == "England" for row in series), 4)

    def test_model_assignments_do_not_use_test_outcomes(self):
        rows = forecast_fixture()
        assignments, scorecard, _ = evaluate(rows)
        self.assertEqual(dict(zip(assignments["series"], assignments["chosen_model"], strict=True)),
                         {"north": "lightgbm", "south": "last_available"})
        policy = scorecard.set_index("policy")
        self.assertEqual(policy.loc["series_validation_winner", "wape"], 0.0)
        self.assertAlmostEqual(policy.loc["all_lightgbm", "wape"], 0.15)
        rows.loc[rows["phase"].eq("test"), "actual"] = 200
        changed, _, _ = evaluate(rows)
        pd.testing.assert_frame_equal(assignments, changed)

    def test_policy_rejects_unpublished_selection_months(self):
        rows = forecast_fixture()
        rows.loc[rows["phase"].eq("test"), "latest_known"] = "2025-04"
        with self.assertRaisesRegex(ValueError, "published"):
            evaluate(rows)

    def test_pinned_data_bytes(self):
        expected_hashes = {
            "nhs_glp1_2026-09.csv": "d12f3e9172908d8460a56b91afd743a01e402cc4f1b599dcea324122e889b35a",
            "nhs_dapagliflozin_2026-09.csv": "65d49eef3f7ebb436fcfc7495cf2f9e3742a4511203d6e33e7daaf905ed221af",
        }
        for name, sha in expected_hashes.items():
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest(), sha)

    def test_saved_prediction_file_replays_the_held_out_result(self):
        data = pd.read_csv(ROOT / "results/forecast_predictions.csv", dtype={"series": str})
        _, scorecard, _ = evaluate(data)
        mask = (scorecard["scope"].eq("England") & scorecard["horizon"].eq(3)
                & scorecard["policy"].eq("series_validation_winner"))
        self.assertAlmostEqual(scorecard.loc[mask, "wape"].item(), 0.15307781, places=7)
