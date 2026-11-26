import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from ads_portfolio.ade import LogCountRatio
from ads_portfolio.ade_score import build_queue, read_input
from ads_portfolio.docsync_eval import aggregate
from ads_portfolio.docsync_review import review_changes
from ads_portfolio.forecast_policy import evaluate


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


class PortfolioWorkflows(unittest.TestCase):
    def test_log_count_weights_smoothed_class_prevalence(self):
        counts = csr_matrix([[1, 0], [1, 0], [0, 1], [0, 1]])
        weighted = LogCountRatio().fit_transform(counts, [1, 1, 0, 0]).toarray()
        self.assertGreater(weighted[0, 0], 0)
        self.assertLess(weighted[3, 1], 0)
        self.assertEqual(weighted[0, 1], 0)

    def test_review_queue_threshold_and_limit(self):
        rows = build_queue(["a", "b", "c", "d"], [0.05, 0.7, 0.5, 0.3], 0.2, 2)
        self.assertEqual([row["id"] for row in rows], ["b", "c", "d", "a"])
        self.assertEqual([row["queue_for_review"] for row in rows], [1, 1, 0, 0])
        with self.assertRaisesRegex(ValueError, "one finite"):
            build_queue(["a", "b"], [0.1], 0.2, 2)

    def test_review_input_requires_unique_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.csv"
            path.write_text("id,text\nx,Case A.\nx,Case B.\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique"):
                read_input(path)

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

    def test_review_budget_curve_uses_ranked_sections(self):
        sample = [{
            "ndcg_at_10": 0.3, "warm_query_ms": 1.0,
            "top_5_relevant_hits": 1, "relevant_section_ids": ["a", "c"],
            "retrieved_section_ids": ["not_relevant", "a", "x", "y", "z", "c"],
        }]
        curve = aggregate(sample)["recall_by_review_budget"]
        self.assertEqual(curve, {"1": 0, "3": 0.5, "5": 0.5, "10": 1})

    def test_git_review_indexes_base_commit_docs(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)

            def git(*args):
                subprocess.run(
                    ["git", "-C", folder, "-c", "user.name=Test",
                     "-c", "user.email=test@example.invalid", *args],
                    check=True, capture_output=True,
                )

            git("init", "-q")
            (directory / "docs").mkdir()
            (directory / "src").mkdir()
            code = directory / "src" / "retry.py"
            doc = directory / "docs" / "network.md"
            code.write_text("def retry_timeout():\n    return 5\n", encoding="utf-8")
            doc.write_text("# Retry timeout\nretry_timeout returns 5 seconds.\n",
                           encoding="utf-8")
            (directory / "docs" / "intro.md").write_text("# Users\nInstall the client.\n",
                                                        encoding="utf-8")
            git("add", ".")
            git("commit", "-qm", "Base")
            code.write_text("def retry_timeout():\n    return 20\n", encoding="utf-8")
            doc.write_text("# Rewritten after the change\nTimeout is 20 seconds.\n",
                           encoding="utf-8")
            git("add", ".")
            git("commit", "-qm", "Update")
            result = review_changes(directory, "HEAD~1", "HEAD", limit=1)
        self.assertEqual(result["changed_source_files"], 1)
        self.assertEqual(result["recommendations"][0]["section_id"],
                         "docs/network.md::retry-timeout")
        self.assertEqual(result["recommendations"][0]["start_line"], 1)


if __name__ == "__main__":
    unittest.main()
