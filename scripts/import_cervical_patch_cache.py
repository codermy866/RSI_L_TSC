"""Export paired patient-level OCT and colposcopy cache features for replay."""
from collections import Counter, defaultdict
import csv
import hashlib
import hmac
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.apply_cervical_pathology import LABEL_CENTERS
from scripts.export_cervical_evidence import clinical, EXTERNAL_FIVE
from scripts.reconcile_cervical_text import ARCHIVE, clinical_source, scan_key
from scripts.run_real_cohorts import dump

BASE = Path("/data2/hmy/VLM_Caus_Rm_Mics/experiments/exp_infofusion_2026/paper_revision")
INDEX = BASE / "splits/full_multimodal_resplit/final_1897_case_index.csv"
CACHE = BASE / "cache/patch_features_final_1897.pt"


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    root = Path("research/data/real")
    out = root / "cached1897"
    out.mkdir(exist_ok=True)
    results = Path("research/retrospective/cached1897")
    results.mkdir(exist_ok=True)
    key = (root / "patient_id.key").read_bytes()
    payload = torch.load(CACHE, weights_only=True, map_location="cpu", mmap=True)
    if Path(payload["metadata"]["source_case_index"]) != INDEX:
        raise ValueError("The patch cache metadata does not reference the expected registry.")
    cache = payload["features"]
    workbook = clinical_source(ARCHIVE / "3000_num.xlsx")
    generator = np.random.default_rng(731)
    projection = torch.as_tensor(generator.normal(0, 1 / np.sqrt(32), (768, 32)), dtype=torch.float32)
    with INDEX.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    expected = {f"{row['patient_id']}||{row['oct_id']}" for row in rows}
    if expected != set(cache) or len(expected) != len(rows):
        raise ValueError("The registry and patch cache keys do not match one-to-one.")

    for phase in ("development", "five-external"):
        audit = defaultdict(Counter)
        subjects = defaultdict(set)
        temporary = out / f"{phase}.tmp"
        with temporary.open("w", encoding="utf-8") as target:
            for row in rows:
                center = LABEL_CENTERS[row["center_name"]]
                if (center in EXTERNAL_FIVE) != (phase == "five-external"):
                    continue
                feats = cache[f"{row['patient_id']}||{row['oct_id']}"]
                evidence = {}
                for name, slot in (("oct", "oct_01"), ("colpo", "colpo_1")):
                    matrix = feats[name]
                    if matrix.shape != (196, 768):
                        raise ValueError("Unexpected image patch layout.")
                    vector = matrix.float().mean(0) @ projection
                    if not torch.isfinite(vector).all():
                        raise ValueError(f"Nonfinite features in {center}.")
                    evidence[slot] = torch.nn.functional.normalize(vector, dim=0).numpy().round(6).tolist()
                initial, clean = clinical(row["age"], row["hpv_clean"], row["tct_clean"])
                _, raw = clinical(row["age"], row["hpv_raw"], row["tct_raw"])
                text = raw | clean
                source_rows = workbook[scan_key(row["oct_id"])]
                if len(source_rows) == 1:
                    _, source_text = clinical(*source_rows[0])
                    for slot, value in source_text.items():
                        if slot not in text:
                            text[slot] = value
                            audit[center][f"recovered_{slot}"] += 1
                evidence.update({slot: value + [0] * (32 - len(value)) for slot, value in text.items()})
                label = int(row["label_pathology_cin2plus"])
                subject = hmac.new(key, row["patient_id"].encode(), hashlib.sha256).hexdigest()
                exam_key = f"{row['patient_id']}||{row['oct_id']}"
                exam = hmac.new(key, exam_key.encode(), hashlib.sha256).hexdigest()
                subjects[center].add(subject)
                target.write(json.dumps({"patient_id": exam, "subject_id": subject,
                                         "center": center, "cin2_plus": label,
                                         "initial": initial, "evidence": evidence,
                                         "data_kind": "retrospective"}, separators=(",", ":")) + "\n")
                audit[center].update({"source_rows": 1, "included": 1, "positives": label,
                                      "has_text_result": bool(text), "has_colposcopy": 1})
        temporary.replace(out / f"{phase}.jsonl")
        for center, people in subjects.items():
            audit[center]["unique_patient_ids"] = len(people)
        dump(out / f"{phase}_audit.json", audit)
        print(f"{phase}: {sum(value['included'] for value in audit.values())} examinations", flush=True)

    protocol = json.loads(Path("research/retrospective/pathology/protocol.json").read_text(encoding="utf-8"))
    protocol.update(
        source=str(INDEX),
        source_cache=str(CACHE),
        endpoint="Pathology-derived CIN2+",
        image=("Separate cached OCT and colposcopy patch matrices, averaged over patches and "
               "projected to 32 dimensions. Each image modality is one acquisition."),
        clinical_reconciliation=("Use the registry diagnostic fields, with exact-scan fallback to the original "
                                 "workbook when a clinical field is unavailable."),
        additional_external_eval=False,
        label_audit="Use the authoritative pathology CIN2+ field in the 1897-case registry.",
        additional_source=None,
        additional_oct_text_sites=[],
        acquisition_granularity="modality",
        grouping="Repeated archive patient IDs stay in the same split and bootstrap cluster.",
        encoder_provenance=("The existing cache identifies its case registry and no-report setting. "
                            "The original encoder's patient training manifest is unavailable."),
    )
    protocol.pop("frozen_encoder_sha256", None)
    protocol.pop("imaging_fallback", None)
    dump(results / "protocol.json", protocol)


if __name__ == "__main__":
    main()
