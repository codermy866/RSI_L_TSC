"""Patient-clustered intervals for a replay registry with repeat examinations."""
from collections import defaultdict

import numpy as np


def paired_subject_intervals(predictions, pairs, repeats, seed=2026):
    rng = np.random.default_rng(seed)
    methods = defaultdict(dict)
    for row in predictions:
        key = row["center"], row["patient_id"], row["seed"]
        methods[row["method"]][key] = row
    metrics = (
        ("sensitivity", 1, 0, 1),
        ("specificity", 0, 0, -1),
        ("mean_calls", None, 1, 1),
    )
    for method, reference in pairs:
        left, right = methods[method], methods[reference]
        if left.keys() != right.keys():
            raise ValueError("A paired comparison has inconsistent examinations or seeds.")
        exams = defaultdict(list)
        for key, a in left.items():
            b = right[key]
            if (a["subject_id"], a["cin2_plus"]) != (b["subject_id"], b["cin2_plus"]):
                raise ValueError("A paired comparison has inconsistent patient mapping or labels.")
            exam = a["center"], a["subject_id"], a["patient_id"], a["cin2_plus"]
            exams[exam].append((a["prediction"] - b["prediction"], a["calls"] - b["calls"]))
        by_center = defaultdict(lambda: defaultdict(list))
        for (center, patient, _, label), seed_values in exams.items():
            by_center[center][patient].append((label, np.mean(seed_values, axis=0)))
        for metric, label_filter, column, sign in metrics:
            observed, bootstrap = [], []
            for patients in by_center.values():
                clusters = []
                for exams_by_patient in patients.values():
                    values = [sign * value[column] for label, value in exams_by_patient
                              if label_filter is None or label_filter == label]
                    if values:
                        clusters.append([sum(values), len(values)])
                if not clusters:
                    continue
                cluster_totals = np.asarray(clusters)
                totals = cluster_totals.sum(axis=0)
                observed.append(totals[0] / totals[1])
                sample = rng.integers(len(clusters), size=(repeats, len(clusters)))
                draws = cluster_totals[sample].sum(axis=1)
                bootstrap.append(draws[:, 0] / draws[:, 1])
            if bootstrap:
                low, high = np.percentile(np.mean(bootstrap, axis=0), [2.5, 97.5])
                yield {"method": method, "reference": reference, "metric": metric,
                       "difference": float(np.mean(observed)), "ci_low": float(low), "ci_high": float(high)}
