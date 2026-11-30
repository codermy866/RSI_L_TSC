"""Locked operating points and paired out-of-center evaluation."""
import csv

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def select_threshold(labels, scores, specificity):
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    acceptable = np.flatnonzero(1 - fpr >= specificity - 1e-10)
    best = min(acceptable, key=lambda k: (-tpr[k], fpr[k]))
    threshold = thresholds[best]
    return float(threshold if np.isfinite(threshold) else np.nextafter(1.0, 2.0))


def metrics(rows):
    labels = np.array([row["cin2_plus"] for row in rows])
    predictions = np.array([row["prediction"] for row in rows], dtype=bool)
    scores = [row["probability"] for row in rows]
    both_labels = np.unique(labels).size == 2
    return {
        "n": len(rows),
        "positives": int(labels.sum()),
        "sensitivity": float(predictions[labels == 1].mean()) if (labels == 1).any() else float("nan"),
        "specificity": float((~predictions[labels == 0]).mean()) if (labels == 0).any() else float("nan"),
        "auroc": float(roc_auc_score(labels, scores)) if both_labels else float("nan"),
        "auprc": float(average_precision_score(labels, scores)) if both_labels else float("nan"),
        "mean_calls": float(np.mean([row["calls"] for row in rows])),
        "false_negatives": int((~predictions & (labels == 1)).sum()),
    }


def paired_intervals(predictions, pairs, repeats, seed=2026, *, equal_centers=False):
    rng = np.random.default_rng(seed)
    methods = {}
    for row in predictions:
        method = methods.setdefault(row["method"], {})
        method[(row["center"], row["patient_id"], row["seed"])] = row
    results = []
    for left, right in pairs:
        a, b = methods[left], methods[right]
        if set(a) != set(b):
            raise ValueError("Paired comparisons require identical centers, patients and seeds.")
        per_patient = {}
        for key in a:
            # Collapse seed results within each patient before resampling patients.
            row_a, row_b = a[key], b[key]
            delta = [row_a["prediction"] - row_b["prediction"], row_a["calls"] - row_b["calls"]]
            per_patient.setdefault((*key[:2], row_a["cin2_plus"]), []).append(delta)
        strata = {}
        for (center, _, label), values in per_patient.items():
            strata.setdefault((center, label), []).append(np.mean(values, axis=0))
        strata = {key: np.asarray(values) for key, values in strata.items()}
        for name, label, column, direction in [
            ("sensitivity", 1, 0, 1), ("specificity", 0, 0, -1), ("mean_calls", None, 1, 1)
        ]:
            groups = {}
            for (center, y), values in strata.items():
                if label is None or label == y:
                    groups.setdefault(center if equal_centers else "", []).append(direction * values[:, column])
            if not groups:
                continue
            estimates, draws = [], []
            for vectors in groups.values():
                samples = np.zeros(repeats)
                for vector in vectors:
                    indices = rng.integers(0, len(vector), size=(repeats, len(vector)))
                    samples += vector[indices].sum(axis=1)
                estimates.append(np.concatenate(vectors).mean())
                draws.append(samples / sum(map(len, vectors)))
            low, high = np.percentile(np.mean(draws, axis=0), [2.5, 97.5])
            results.append({
                "method": left, "reference": right, "metric": name,
                "difference": float(np.mean(estimates)),
                "ci_low": float(low), "ci_high": float(high),
            })
    return results


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
