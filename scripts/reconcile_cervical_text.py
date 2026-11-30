"""Recover available predecision HPV and cytology from the original workbook."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import hmac
import json
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

from scripts.export_cervical_evidence import CENTER_CODES, clinical

DATA = Path("research/data/real")
ARCHIVE = Path("/data2/5Center_datas/5centers_multi")


def scan_key(value):
    return value.strip().upper().replace("-", "_")


def clinical_source(workbook):
    results = defaultdict(list)
    with ZipFile(workbook) as archive:
        strings = ["".join(node.text or "" for node in item.iterfind(".//{*}t"))
                   for item in ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))]
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        rows = sheet.iterfind(".//{*}row")
        header = {re.match(r"[A-Z]+", c.get("r"))[0]: strings[int(c.findtext("{*}v"))]
                  for c in next(rows) if c.get("t") == "s"}
        expected = {"B": "OCT图像Id", "D": "年龄", "I": "HPV清洗（高亮表示阳性）",
                    "J": "TCT清洗（高亮表示阳性）"}
        if any(header.get(k) != v for k, v in expected.items()):
            raise ValueError("Unexpected clinical workbook schema.")
        for row in rows:
            relevant = {}
            for cell in row:
                column = re.match(r"[A-Z]+", cell.get("r"))[0]
                if column not in expected:
                    continue
                value = cell.findtext("{*}v", "")
                relevant[column] = strings[int(value)] if cell.get("t") == "s" and value else value
            if relevant.get("B"):
                results[scan_key(relevant["B"])].append(
                    tuple(relevant.get(column, "") for column in ("D", "I", "J")))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("development", "five-external"))
    args = parser.parse_args()
    original = DATA / f"{args.phase}_original_text.jsonl"
    target = DATA / f"{args.phase}.jsonl"
    temporary = target.with_suffix(".tmp")
    if not original.exists():
        target.replace(original)
    key = (DATA / "patient_id.key").read_bytes()
    workbook = ARCHIVE / "3000_num.xlsx"
    clinical_cells = clinical_source(workbook)
    lookup = {}
    for split in ("train", "test"):
        with (ARCHIVE / f"{split}_labels.csv").open(encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                patient = hmac.new(key, row["ID"].encode(), hashlib.sha256).hexdigest()
                center = CENTER_CODES[row["OCT"].split("_")[0]]
                keyed = (center, patient)
                if keyed in lookup:
                    raise ValueError("Repeated clinical join key.")
                lookup[keyed] = scan_key(row["OCT"])
    coverage = defaultdict(Counter)
    audit_path = DATA / f"{args.phase}_audit.json"
    prior = json.loads(audit_path.read_text(encoding="utf-8"))
    with original.open(encoding="utf-8") as inputs, temporary.open("w", encoding="utf-8") as outputs:
        for line in inputs:
            record = json.loads(line)
            center = record["center"]
            candidates = clinical_cells[lookup[center, record["patient_id"]]]
            evidence = record["evidence"]
            coverage[center]["patients"] += 1
            if len(candidates) == 1:
                coverage[center]["unique_workbook_matches"] += 1
                _, available = clinical(*candidates[0])
                for slot, value in available.items():
                    if slot not in evidence:
                        evidence[slot] = value + [0] * (32 - len(value))
                        coverage[center][f"recovered_{slot}"] += 1
            coverage[center]["text_units"] += sum(slot.startswith("text_") for slot in evidence)
            coverage[center]["has_text_result"] += any(slot.startswith("text_") for slot in evidence)
            outputs.write(json.dumps(record, separators=(",", ":")) + "\n")
    temporary.replace(target)
    for center, counts in coverage.items():
        prior[center].update(counts)
    temp_audit = audit_path.with_suffix(".tmp")
    temp_audit.write_text(json.dumps(prior, indent=2) + "\n", encoding="utf-8")
    temp_audit.replace(audit_path)
    print(json.dumps(coverage, indent=2), flush=True)


if __name__ == "__main__":
    main()
