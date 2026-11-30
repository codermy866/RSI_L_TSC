import unittest

import numpy as np

from rsi_tsc.data import Cohort, make_split
from rsi_tsc.report import metrics, paired_intervals
from scripts.paired_subject_intervals import paired_subject_intervals
from scripts.run_grouped_cervical import split_by_patient


class RetrospectiveTests(unittest.TestCase):
    def test_single_class_target_retains_defined_metrics(self):
        labels = np.array([1, 1, 0, 0, 0, 0, 1, 1, 1, 1])
        centers = np.array(["target"] * 2 + ["source"] * 8)
        cohort = Cohort(np.arange(10), centers, labels, None, None, None, (), (), "retrospective")
        train, development, test = make_split(cohort, ("target",), 17, 0.25)
        np.testing.assert_array_equal(test, [0, 1])
        self.assertEqual(set(labels[train]), {0, 1})
        self.assertEqual(set(labels[development]), {0, 1})
        rows = [{"cin2_plus": 1, "prediction": 1, "probability": 0.8, "calls": 2}]
        scores = metrics(rows)
        self.assertEqual(scores["sensitivity"], 1.0)
        self.assertTrue(np.isnan(scores["specificity"]))
        self.assertTrue(np.isnan(scores["auroc"]))

    def test_center_equal_pairing_omits_unsupported_specificity(self):
        predictions = []
        for center, patient, improved in [("small", "a", 1), ("large", "b", 0), ("large", "c", 0)]:
            for method, prediction in [("candidate", improved), ("baseline", 0)]:
                predictions.append({"center": center, "patient_id": patient, "seed": 17,
                                    "method": method, "cin2_plus": 1, "prediction": prediction, "calls": 1})
        paired = paired_intervals(predictions, [("candidate", "baseline")], 30, equal_centers=True)
        by_metric = {row["metric"]: row["difference"] for row in paired}
        self.assertEqual(by_metric, {"sensitivity": 0.5, "mean_calls": 0.0})

    def test_repeated_examinations_share_a_partition(self):
        subjects = np.repeat(np.array(list("abcdefghi")), 2)
        labels = np.tile([0, 1], 9)
        centers = np.repeat(["a", "b", "c"], 6)
        cohort = Cohort(np.arange(18), centers, labels, None, None, None, (), (), "retrospective")
        train, validation, test = split_by_patient(cohort, subjects, ["a"], 0.25, 17)
        self.assertFalse(set(subjects[train]) & set(subjects[validation]))
        self.assertFalse(set(subjects[validation]) & set(subjects[test]))
        self.assertEqual(set(subjects[test]), {"a", "b", "c"})
        self.assertEqual(sum(map(len, (train, validation, test))), len(subjects))

    def test_cluster_interval_estimates_exam_weighted_difference(self):
        predictions = []
        for patient, ids, changed in [("p1", ["e1", "e2"], 1), ("p2", ["e3"], 0)]:
            for exam in ids:
                for method, prediction in [("candidate", changed), ("baseline", 0)]:
                    predictions.append({"center": "a", "patient_id": exam, "subject_id": patient,
                                        "seed": 17, "method": method, "cin2_plus": 1,
                                        "prediction": prediction, "calls": 0})
        paired = list(paired_subject_intervals(predictions, [("candidate", "baseline")], 200))
        self.assertAlmostEqual(paired[0]["difference"], 2 / 3)
        self.assertEqual(paired[0]["ci_low"], 0.0)
        self.assertEqual(paired[0]["ci_high"], 1.0)
