"""Apply the locked pathology labels to the paired five-center cohort."""
from collections import Counter, defaultdict
import csv
import hashlib
import hmac
import json
from pathlib import Path
import os

from scripts.reconcile_cervical_text import ARCHIVE, DATA, CENTER_CODES, scan_key
from scripts.run_real_cohorts import dump

LABELS = Path("/data2/hmy/VLM_Caus_Rm_Mics/experiments/exp_infofusion_2026/paper_revision"
              "/tables/label_correction_pathology_cin2plus_20260910/AUTHORITATIVE_LABELS.csv")
LABEL_CENTERS = {"恩施州中心医院": "enshi", "武大人民医院": "wuda", "襄阳市中心医院": "xiangyang",
                 "荆州市第一人民医院": "jingzhou", "十堰市人民医院": "shiyan"}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def main():
    os.umask(0o077)
    target = DATA / "pathology"
    target.mkdir(exist_ok=True)
    results = Path("research/retrospective/pathology")
    results.mkdir(exist_ok=True)
    pathology = defaultdict(set)
    for row in rows(LABELS):
        flag = int(row["pathology_cin2plus"])
        if flag != int(row["hist_class"] in {"cin2", "cin3", "invasive"}):
            raise ValueError("Unexpected pathology label coding.")
        pathology[LABEL_CENTERS[row["center_name"]], scan_key(row["oct_id"])].add(flag)
    key = (DATA / "patient_id.key").read_bytes()
    lookup = {}
    for split in ("train", "test"):
        for row in rows(ARCHIVE / f"{split}_labels.csv"):
            patient = hmac.new(key, row["ID"].encode(), hashlib.sha256).hexdigest()
            center = CENTER_CODES[row["OCT"].split("_")[0]]
            lookup[center, patient] = scan_key(row["OCT"])

    audit = defaultdict(Counter)
    for phase in ("development", "five-external"):
        source_audit = json.loads((DATA / f"{phase}_audit.json").read_text(encoding="utf-8"))
        counts = defaultdict(Counter)
        temporary = target / f"{phase}.tmp"
        with (DATA / f"{phase}.jsonl").open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as output:
            for line in source:
                record = json.loads(line)
                center = record["center"]
                scan = lookup[center, record["patient_id"]]
                candidates = pathology[center, scan]
                for group in (audit, counts):
                    group[center]["archival_rows"] += 1
                if len(candidates) != 1:
                    audit[center]["no_unique_pathology_label"] += 1
                    counts[center]["no_unique_pathology_label"] += 1
                    continue
                label = next(iter(candidates))
                changed = label != record["cin2_plus"]
                audit[center]["changed_labels"] += changed
                audit[center]["pathology_rows"] += 1
                counts[center]["changed_labels"] += changed
                record["cin2_plus"] = label
                evidence = record["evidence"]
                counts[center].update({"included": 1, "positives": label,
                                       "has_text_result": any(s.startswith("text_") for s in evidence),
                                       "has_colposcopy": any(s.startswith("colpo_") for s in evidence)})
                output.write(json.dumps(record, separators=(",", ":")) + "\n")
        temporary.replace(target / f"{phase}.jsonl")
        for center, values in counts.items():
            source_audit[center].update(values)
        dump(target / f"{phase}_audit.json", source_audit)
    for suffix in (".jsonl", "_audit.json"):
        (target / f"outside{suffix}").symlink_to(f"../outside{suffix}") if not (
            target / f"outside{suffix}").is_symlink() else None

    stage = json.loads(Path("research/retrospective/protocol.json").read_text(encoding="utf-8"))
    stage["endpoint"] = ("Pathology-derived CIN2+ in the paired five-center cohort. "
                         "Site-provided binary labels for additional outside centers.")
    stage["label_audit"] = {"authoritative_manifest": str(LABELS),
                            "manifest_sha256": hashlib.sha256(LABELS.read_bytes()).hexdigest(),
                            "five_center": audit}
    dump(results / "protocol.json", stage)
    dump(results / "label_audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
