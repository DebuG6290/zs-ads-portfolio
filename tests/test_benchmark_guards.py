import gzip
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ads_portfolio.ade import group_documents, score_model
from ads_portfolio.docsync_eval import parse_sections, query_from_diff
from ads_portfolio.forecast import Series, build_examples, load_series

ROOT = Path(__file__).resolve().parents[1]


class BenchmarkGuards(unittest.TestCase):
    def test_article_and_repeated_sentence_are_linked(self):
        groups = group_documents(("1", "1", "2", "3"), ("shared", "other", "shared", "new"))
        self.assertEqual(len(set(groups[:3])), 1)
        self.assertNotEqual(groups[0], groups[3])

    def test_ade_queue_counts_only_flagged_positives(self):
        result = score_model(np.array([1, 0, 1, 0]), np.array([0.8, 0.7, 0.2, 0.1]),
                             0.5, np.array(["1", "2", "3", "4"]))
        self.assertEqual((result["tp"], result["fp"], result["fn"], result["tn"]), (1, 1, 1, 1))
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["review_share"], 0.5)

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

    def test_all_retrieval_labels_exist_in_pinned_parent(self):
        data = json.loads(gzip.decompress((ROOT / "data/docsync_benchmark.json.gz").read_bytes()))
        for sha, text in data["blobs"].items():
            encoded = text.encode()
            self.assertEqual(hashlib.sha1(f"blob {len(encoded)}\0".encode() + encoded).hexdigest(), sha)
        for case in data["cases"]:
            with self.subTest(commit=case["commit"]):
                ids = [section.section_id for doc in case["docs"]
                       for section in parse_sections(doc["path"], data["blobs"][doc["blob"]])]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertTrue(set(case["relevant_section_ids"]).issubset(ids))
                self.assertTrue(query_from_diff(case["code"])[0])
                self.assertTrue(all(f["path"].endswith(".py") for f in case["code"]))


if __name__ == "__main__":
    unittest.main()
