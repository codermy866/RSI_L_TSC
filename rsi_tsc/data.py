"""Read precomputed evidence vectors and build center-held-out splits."""
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

GROUPS = ("clinical", "colposcopy", "oct")


@dataclass
class Cohort:
    ids: np.ndarray
    centers: np.ndarray
    labels: np.ndarray
    initial: np.ndarray
    evidence: np.ndarray
    available: np.ndarray
    slots: tuple
    groups: tuple
    kind: str


def load_settings(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    groups = config["slot_groups"]
    if set(groups) != set(GROUPS) or any(
        not groups[g] or any(not isinstance(s, str) or not s for s in groups[g]) for g in GROUPS
    ):
        raise ValueError("slot_groups must define named slots for clinical, colposcopy and oct.")
    slots = [slot for group in GROUPS for slot in groups[group]]
    if len(slots) != len(set(slots)):
        raise ValueError("Evidence slot names must be unique.")
    if not 0 < config["specificity_target"] < 1 or not 0 < config["development_fraction"] < 1:
        raise ValueError("Specificity target and development fraction must be in (0, 1).")
    if not 0 <= config["review_fraction"] < 1 or config["max_weight_multiplier"] < 1:
        raise ValueError("Invalid sampling weights.")
    if min(config["masks_per_case"], config["max_probe_branches"], config["ppo_rollout_steps"]) < 2:
        raise ValueError("At least two evidence masks, probe branches and rollout steps are required.")
    if config["call_cost"] < 0 or config["minimum_net_gain"] < 0 or config["positive_weight"] <= 0:
        raise ValueError("Invalid reward parameters.")
    coefficient = config.get("preference_coefficient", 1.0)
    if not isinstance(coefficient, (int, float)) or not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("preference_coefficient must be finite and nonnegative.")
    return config


def load_cohort(path, config):
    slots = tuple(slot for group in GROUPS for slot in config["slot_groups"][group])
    groups = tuple(
        np.array([slots.index(slot) for slot in config["slot_groups"][group]]) for group in GROUPS
    )
    rows = []
    try:
        with Path(path).open(encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                if line.strip():
                    rows.append(json.loads(line))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSONL on line {number}: {exc.msg}") from exc
    if not rows:
        raise ValueError("The cohort is empty.")
    ids, centers, labels, initial, evidence, available = [], [], [], [], [], []
    seen = set()
    initial_dim = evidence_dim = None
    kinds = set()
    for row in rows:
        patient_id = row["patient_id"]
        center = row["center"]
        label = row["cin2_plus"]
        if not isinstance(patient_id, str) or not patient_id.strip() or patient_id in seen:
            raise ValueError(f"Blank or repeated patient ID: {patient_id!r}")
        if not isinstance(center, str) or not center.strip() or type(label) is not int or label not in (0, 1):
            raise ValueError(f"Invalid center or binary label for {patient_id}")
        seen.add(patient_id)
        kinds.add(row.get("data_kind", "retrospective"))
        prefix = vector(row["initial"], initial_dim)
        initial_dim = prefix.size
        units = row["evidence"]
        if not isinstance(units, dict) or set(units).difference(slots):
            raise ValueError(f"Unrecognized evidence slots for {patient_id}")
        for value in units.values():
            evidence_dim = vector(value, evidence_dim).size
        ids.append(patient_id)
        centers.append(center)
        labels.append(label)
        initial.append(prefix)
        evidence.append(units)
        available.append([slot in units for slot in slots])
    if not evidence_dim or len(kinds) != 1 or not kinds.issubset({"synthetic", "retrospective"}):
        raise ValueError("Provide evidence vectors and one consistent data_kind (synthetic or retrospective).")
    padded = np.zeros((len(ids), len(slots), evidence_dim), dtype=np.float32)
    slot_index = {slot: i for i, slot in enumerate(slots)}
    for i, units in enumerate(evidence):
        for slot, value in units.items():
            padded[i, slot_index[slot]] = value
    return Cohort(np.array(ids), np.array(centers), np.array(labels), np.stack(initial),
                  padded, np.array(available, dtype=bool), slots, groups, kinds.pop())


def vector(values, dimension):
    result = np.asarray(values, dtype=np.float32)
    if result.ndim != 1 or not result.size or not np.isfinite(result).all():
        raise ValueError("Feature vectors must be nonempty, one-dimensional and finite.")
    if dimension is not None and result.size != dimension:
        raise ValueError("All vectors of the same kind must have a shared dimension.")
    return result


def make_split(cohort, center, seed, fraction):
    held_out = np.isin(cohort.centers, center)
    test = np.flatnonzero(held_out)
    source = np.flatnonzero(~held_out)
    if not test.size or len(set(cohort.labels[source])) != 2:
        raise ValueError(f"Center {center} needs target cases and both labels in the source data.")
    # Stratify jointly when the source sample supports both labels at each center.
    joint = np.array([f"{c}:{y}" for c, y in zip(cohort.centers[source], cohort.labels[source])])
    counts = np.unique(joint, return_counts=True)[1]
    n_dev = int(np.ceil(source.size * fraction))
    stratify = joint if counts.min() >= 2 and min(n_dev, source.size - n_dev) >= len(counts) else cohort.labels[source]
    train, dev = train_test_split(source, test_size=fraction, random_state=seed, stratify=stratify)
    if len(set(cohort.labels[train])) != 2 or len(set(cohort.labels[dev])) != 2:
        raise ValueError(f"Center {center}: the source training and development sets each need both labels.")
    return np.sort(train), np.sort(dev), test


def file_sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def make_demo(path, seed=2026, per_center=48):
    rng = np.random.default_rng(seed)
    with Path(path).open("x", encoding="utf-8") as output:
        for center in range(1, 6):
            for index in range(per_center):
                label = int(index % 3 == 0)
                sign = 2 * label - 1
                hidden_site = int(rng.integers(1, 13))
                subtype = int(rng.integers(0, 3))
                text = float(0.35 * sign + rng.normal() + center * 0.07)
                evidence = {"text_1": [round(text + rng.normal(0, 0.3), 5), 0.0]}
                for j in range(1, 5):
                    if rng.random() > 0.1:
                        evidence[f"colpo_{j}"] = [
                            round(float(rng.normal() + sign * (0.8 if subtype == 1 else 0.2)), 5),
                            round(float(rng.random()), 5),
                        ]
                for j in range(1, 13):
                    if rng.random() > 0.08:
                        signal = 1.8 * sign if j == hidden_site else 0.12 * sign
                        evidence[f"oct_{j:02}"] = [
                            round(float(rng.normal() + signal), 5),
                            round(float(rng.random()), 5),
                        ]
                output.write(json.dumps({
                    "patient_id": f"sim-{center}-{index:03}",
                    "center": f"sim-center-{center}",
                    "cin2_plus": label,
                    "initial": [round(text, 5), round(float(rng.normal()), 5)],
                    "evidence": evidence,
                    "data_kind": "synthetic",
                }) + "\n")
