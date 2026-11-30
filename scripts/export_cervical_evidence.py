"""Export local cervical archives into per-point, per-view benchmark features."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import hmac
import json
from pathlib import Path
import re
import secrets

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models import convnext_tiny

CENTER_CODES = {
    "M22105": "enshi", "M20105": "wuda", "M20203": "wuda", "M22102": "xiangyang",
    "M0008": "jingzhou", "M22101": "shiyan", "M22104": "shiyan",
}
EXTERNAL = {
    "AnYang": "AnYang", "HuaXi": "Hua_Xi", "LiaoNing": "liaoning",
    "XiangYa": "XiangYa", "ZhengDaSanFu": "ZhengDaSanFu",
}
EXTERNAL_FIVE = {"jingzhou", "shiyan"}
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def files(directory):
    if directory.is_dir():
        return sorted(f for f in directory.iterdir() if f.suffix.lower() in EXTENSIONS)
    return []


def point_paths(directory):
    groups = defaultdict(list)
    for path in files(directory) or []:
        match = re.search(r"_C(\d+)_", path.stem, re.I)
        if match and 1 <= int(match[1]) <= 12:
            frame = re.search(r"_(\d+)$", path.stem)
            groups[int(match[1])].append((int(frame[1]) if frame else 0, path))
    return {f"oct_{point:02}": sorted(paths)[(len(paths) - 1) // 2][1] for point, paths in groups.items()}


def clinical(age, hpv, tct):
    try:
        years = float(age)
    except ValueError:
        years = 0
    initial = [(years - 45) / 15, 1] if 15 <= years <= 100 else [0, 0]
    evidence = {}
    hpv = hpv.strip().upper()
    tct = tct.strip().upper().replace(" ", "")
    if re.search(r"阴性|NEGATIVE|\([-−]\)|（[-−]）", hpv):
        evidence["text_1"] = [0, 1, 0, 0]
    elif re.search(r"阳性|POSITIVE|[+＋]", hpv) or re.fullmatch(r"[0-9,，、;； ]+", hpv) and any(
            int(x) in {6, 11, 16, 18, 26, 31, 33, 35, 39, 40, 42, 43, 44, 45, 51, 52, 53, 54,
                       55, 56, 58, 59, 61, 66, 68, 69, 70, 73, 76, 81, 82, 83, 84}
            for x in re.findall(r"\d+", hpv)):
        evidence["text_1"] = [1, 1, int(bool(re.search(r"\b(?:16|18)\b", hpv))), 0]
    if re.search(r"ASC-?H|HSIL|AGC|AIS|重度|高级别", tct):
        evidence["text_2"] = [1, 1, 1, 0]
    elif re.search(r"ASC-?US|LSIL|非典型|低级别", tct):
        evidence["text_2"] = [1, 1, 0, 1]
    elif re.search(r"NILM|未见上皮内病变|炎性|正常", tct):
        evidence["text_2"] = [0, 1, 0, 0]
    return initial, evidence


def five_center(root, phase, audit):
    data = root / "5centers_multi"
    archived = root / "5centers_multi_internal_external_final_scientific"
    external_ids = {(row["ID"], row["OCT"]) for row in records(archived / "external_test_labels.csv")}
    seen = set()
    for split in ("train", "test"):
        for row in records(data / f"{split}_labels.csv"):
            center = CENTER_CODES[row["OCT"].split("_")[0]]
            external = (row["ID"], row["OCT"]) in external_ids
            if external != (center in EXTERNAL_FIVE):
                raise ValueError("Historical split membership disagrees with the centre mapping.")
            if external != (phase == "five-external"):
                continue
            audit[center]["source_rows"] += 1
            if row["ID"] in seen:
                raise ValueError("Duplicate primary-cohort patient identifier.")
            seen.add(row["ID"])
            octs = point_paths(data / split / "oct" / row["OCT"])
            views = files(data / split / "col" / row["ID"]) or []
            if not octs or not views:
                audit[center]["missing_images"] += 1
                continue
            if len(views) > 8:
                raise ValueError("Colposcopy views exceed configured slots.")
            initial, text = clinical(row["AGE"], row["HPV清洗"], row["TCT清洗"])
            views = {f"colpo_{number}": path for number, path in enumerate(views, 1)}
            yield center, row["ID"], int(row["label"]), initial, text, octs | views


def oct_aliases(value):
    """Normalize the archive's dash, padded, and abbreviated ID variants."""
    value = value.strip().replace("-", "_")
    match = re.fullmatch(r"(M\d+_\d+_P)(\d+)(?:/(\d+))?", value, re.I)
    if not match:
        return []
    prefix, first, second = match.groups()
    return [f"{prefix.upper()}{int(number)}" for number in (first, second) if number is not None]


def outside_center(root, audit):
    anyang_archive = Path("/data2/hmy/Primary_care/OptiGenesis_Lancet/dataset")
    historical_labels = {alias: int(row["Final_Label"])
                         for row in records(anyang_archive / "AnYang_dataset.CSV")
                         for alias in oct_aliases(row["OCT_ID"])}
    for center, folder in EXTERNAL.items():
        index = defaultdict(list)
        roots = [root / folder]
        if center == "AnYang":
            roots.extend(anyang_archive / "AnYang_devide" / part for part in ("train", "val"))
        for scan_root in roots:
            for path in scan_root.iterdir():
                if path.is_dir() and files(path):
                    for alias in oct_aliases(path.name):
                        index[alias].append(path)
        matched = defaultdict(list)
        for row in records(root / f"{center}_dataset.csv"):
            counts = audit[center]
            counts["source_rows"] += 1
            if row["Final_Label"].strip() not in {"0", "1", "0.0", "1.0"}:
                counts["missing_label"] += 1
                continue
            aliases = oct_aliases(row["OCT_ID"])
            directories = {d for alias in aliases for d in index[alias]}
            if len(directories) != 1:
                counts["ambiguous_match" if directories else "unmatched_scan"] += 1
                continue
            if center == "AnYang" and any(historical_labels.get(alias, int(float(row["Final_Label"])))
                                             != int(float(row["Final_Label"])) for alias in aliases):
                counts["conflicting_archive_label"] += 1
                continue
            matched[directories.pop()].append(row)
        for directory, rows in sorted(matched.items()):
            if len(rows) != 1:
                audit[center]["duplicate_scan_rows"] += len(rows)
                continue
            octs = point_paths(directory)
            if not octs:
                audit[center]["missing_images"] += 1
                continue
            row = rows[0]
            initial, text = clinical(row["Age"], row["HPV_Result"], row["TCT_Result"])
            yield center, f"{center}:{directory.name}", int(float(row["Final_Label"])), initial, text, octs


class ImageViews(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path = self.items[index]
        try:
            return self.decode(path, middle=True), 1
        except (OSError, ValueError, EOFError, TypeError, KeyError):
            # Some TIFFs contain a valid first frame followed by an incomplete page directory.
            if path.suffix.lower() in {".tiff", ".tif"}:
                try:
                    return self.decode(path, middle=False), 2
                except (OSError, ValueError, EOFError, TypeError, KeyError):
                    pass
            return torch.zeros((3, 160, 160), dtype=torch.uint8), 0

    @staticmethod
    def decode(path, middle):
        with Image.open(path) as image:
            if middle:
                image.seek((getattr(image, "n_frames", 1) - 1) // 2)
            rgb = image.convert("RGB").resize((160, 160), Image.Resampling.BILINEAR)
            return torch.from_numpy(np.asarray(rgb).copy()).permute(2, 0, 1)


@torch.inference_mode()
def embed(paths, checkpoint, device, workers):
    network = convnext_tiny()
    network.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    network.eval().to(device)
    generator = np.random.default_rng(731)
    projection = torch.as_tensor(generator.normal(0, 1 / np.sqrt(32), (768, 32)),
                                 device=device, dtype=torch.float32)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    loader = DataLoader(ImageViews(paths), batch_size=96, num_workers=workers,
                        pin_memory=device.startswith("cuda"))
    outputs = {}
    fallback = set()
    count = 0
    for batch, validity in loader:
        batch = (batch.to(device, dtype=torch.float32) / 255 - mean) / std
        features = network.avgpool(network.features(batch))
        features = network.classifier[0](features).flatten(1)
        features = torch.nn.functional.normalize(features @ projection).cpu().numpy()
        for index in np.flatnonzero(validity.numpy()):
            outputs[paths[count + index]] = features[index].round(6).tolist()
        fallback.update(paths[count + index] for index in np.flatnonzero(validity.numpy() == 2))
        count += len(batch)
        if count % 1920 == 0 or count == len(paths):
            print(f"Encoded {count}/{len(paths)} image views", flush=True)
    return outputs, fallback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("development", "five-external", "outside"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    key_path = args.output / "patient_id.key"
    if not key_path.exists():
        with key_path.open("xb") as file:
            file.write(secrets.token_bytes(32))
    key = key_path.read_bytes()
    audit = defaultdict(Counter)
    cohort = list(outside_center(Path("/data2/10center_datas"), audit) if args.phase == "outside"
                  else five_center(Path("/data2/5Center_datas"), args.phase, audit))
    paths = list(dict.fromkeys(path for *_, units in cohort for path in units.values()))
    print(f"Resolved {len(cohort)} records and {len(paths)} image views for {args.phase}", flush=True)
    features, fallback = embed(paths, args.checkpoint, args.device, args.workers)
    temp = args.output / f"{args.phase}.jsonl.tmp"
    with temp.open("w", encoding="utf-8") as output:
        for center, identifier, label, initial, text, units in cohort:
            evidence = {slot: features[path] for slot, path in units.items() if path in features}
            audit[center]["first_page_fallback"] += sum(path in fallback for path in units.values())
            audit[center]["decode_failures"] += len(units) - len(evidence)
            if not any(slot.startswith("oct_") for slot in evidence):
                audit[center]["no_usable_oct"] += 1
                continue
            evidence.update({slot: vector + [0] * (32 - len(vector)) for slot, vector in text.items()})
            audit[center].update({"included": 1, "positives": label,
                                  "oct_points": sum(s.startswith("oct_") for s in evidence),
                                  "col_views": sum(s.startswith("colpo_") for s in evidence),
                                  "text_units": len(text), "has_text_result": bool(text),
                                  "has_colposcopy": any(s.startswith("colpo_") for s in evidence)})
            patient = hmac.new(key, identifier.encode(), hashlib.sha256).hexdigest()
            output.write(json.dumps({"patient_id": patient, "center": center, "cin2_plus": label,
                                     "initial": initial, "evidence": evidence,
                                     "data_kind": "retrospective"}, separators=(",", ":")) + "\n")
    temp.replace(args.output / f"{args.phase}.jsonl")
    (args.output / f"{args.phase}_audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
