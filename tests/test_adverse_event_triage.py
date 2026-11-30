import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from adverse_event_triage.benchmark import LogCountRatio, group_documents, score_model
from adverse_event_triage.score import build_queue, read_input


class TriageTests(unittest.TestCase):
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
