"""Read-only image to workbook audit. Output contains aggregate counts only."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import unicodedata
from xml.etree import ElementTree as ET
from zipfile import ZipFile

IMAGES = Path("/data2/5centers/cols/5centers/data")
REGISTRY = Path("/data2/5Center_datas/5centers_multi/3000_num.xlsx")
ALTERNATIVE = Path("/data2/Colposcopy-3000data/3000_nums.xlsx")
CACHE_INDEX = Path("/data2/hmy/VLM_Caus_Rm_Mics/experiments/exp_infofusion_2026"
                   "/paper_revision/splits/full_multimodal_resplit/final_1897_case_index.csv")
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".dcm"}
PREFIX = dict(M22105="恩施", M20105="武大人民医院", M20203="武大人民医院",
              M22102="襄阳", M0008="荆州", M22101="十堰", M22104="十堰")


def name(value):
    return unicodedata.normalize("NFKC", str(value)).strip()


def scan(value):
    return name(value).upper().replace("-", "_")


def xlsx(path):
    with ZipFile(path) as archive:
        root = None
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
        strings = ["".join(element.text or "" for element in item.iterfind(".//{*}t"))
                   for item in root] if root is not None else []
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))

        def row_value(row):
            result = {}
            for cell in row:
                column = re.match(r"[A-Z]+", cell.get("r"))[0]
                value = cell.findtext("{*}v", "")
                if cell.get("t") == "s" and value:
                    value = strings[int(value)]
                elif cell.get("t") == "inlineStr":
                    value = "".join(t.text or "" for t in cell.iterfind(".//{*}t"))
                result[column] = name(value)
            return result

        rows = iter(sheet.iterfind(".//{*}row"))
        fields = row_value(next(rows))
        return [{"excel_row": int(el.get("r")),
                 **{fields[column]: value for column, value in row.items() if column in fields}}
                for el in rows if any((row := row_value(el)).values())]


def collect_assets(modality, key_fn):
    assets = defaultdict(list)
    folders = defaultdict(list)
    extensions = Counter()
    for directory in (IMAGES / modality).iterdir():
        if not directory.is_dir():
            continue
        key = key_fn(directory.name)
        folders[key].append(directory)
        for file in directory.rglob("*"):
            if file.suffix.lower() in EXTENSIONS and file.is_file() and file.stat().st_size:
                assets[key].append(file)
                extensions[file.suffix.lower()] += 1
    return assets, folders, extensions


def registry_index(rows):
    index = defaultdict(list)
    for r in rows:
        key = scan(r.get("OCT图像Id", ""))
        if key:
            index[key].append(r)
    return index


def short_center(value):
    return next((word for word in ("恩施", "武大人民医院", "襄阳", "荆州", "十堰") if word in value), value)


def extra_col_links(missing, main_index, octs):
    links = defaultdict(set)
    adjacent_links = set()
    for file in sorted(IMAGES.parent.glob("*.xlsx")):
        for row in xlsx(file):
            col, key = name(row.get("ID", "")), scan(row.get("OCT", ""))
            if col in missing and key in main_index:
                adjacent_links.add(col)
                links[col].add(key)
    cache_links = set()
    with CACHE_INDEX.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            col, key = name(row["patient_id"]), scan(row["oct_id"])
            path_directory = name(Path(row["colposcopy_paths"].split(";", 1)[0]).parent.name)
            if col == path_directory and col in missing and key in main_index:
                cache_links.add(col)
                links[col].add(key)
    return {
        "matched_by_adjacent_label_tables": len(adjacent_links),
        "matched_by_historical_cache_index": len(cache_links),
        "with_any_secondary_registry_link": len(links),
        "with_exactly_one_candidate_scan": sum(len(keys)==1 for keys in links.values()),
        "with_multiple_candidate_scans": sum(len(keys)>1 for keys in links.values()),
        "with_any_candidate_oct_directory_in_target": sum(bool(keys & octs.keys()) for keys in links.values()),
        "without_secondary_link": len(missing - links.keys()),
    }


def main():
    workbook = xlsx(REGISTRY)
    second_workbook = xlsx(ALTERNATIVE)
    main_index, other_index = map(registry_index, (workbook, second_workbook))
    print("workbook rows", len(workbook), len(second_workbook),
          "key sets", len(main_index), len(other_index), len(set(main_index) ^ set(other_index)), flush=True)
    age, hpv, tct, pathology, grade = ("年龄", "HPV清洗(高亮表示阳性)", "TCT清洗(高亮表示阳性)", "病理结果", "病理级别")
    columns = ("医院", "OCT检查日期时间", age, hpv, tct, pathology, grade)
    compare = Counter()
    for key in set(main_index) & set(other_index):
        if len(main_index[key]) != 1 or len(other_index[key]) != 1:
            continue
        for col in columns:
            compare[col] += main_index[key][0].get(col, "") != other_index[key][0].get(col, "")
    bridge = [{"split": split, **row}
              for split in ("train", "test") for row in xlsx(IMAGES / f"{split}_labels.xlsx")]
    by_scan = defaultdict(list)
    by_col = defaultdict(set)
    for row in bridge:
        key, col = scan(row.get("OCT", "")), name(row.get("ID", ""))
        if key:
            by_scan[key].append(row)
        if col and key:
            by_col[col].add(key)

    octs, oct_folders, oct_exts = collect_assets("oct", scan)
    cols, col_folders, col_exts = collect_assets("col", name)
    print("bridge and image indexes ready", len(bridge),len(octs),len(cols),flush=True)
    coverage = defaultdict(Counter)
    paired_assets = []
    for row in workbook:
        key = scan(row.get("OCT图像Id", ""))
        center = short_center(row.get("医院", "")) or "中心缺失"
        candidates = by_scan.get(key, [])
        col_ids = {name(entry.get("ID", "")) for entry in candidates} - {""}
        available_cols = col_ids & cols.keys()
        exactly_linked = len(main_index.get(key, [])) == 1 and len(col_ids) == 1 and bool(available_cols)
        counts = coverage[center]
        counts["workbook_rows"] += 1
        counts["oct_available"] += key in octs
        counts["bridge_has_col"] += bool(available_cols)
        counts["both_candidate"] += key in octs and bool(available_cols)
        counts["both_unique_keys"] += key in octs and exactly_linked
        if key in octs and exactly_linked:
            paired_assets.append((center, octs[key], cols[next(iter(col_ids))]))
            counts["unique_both_shared_col_directory"] += len(by_col[next(iter(col_ids))]) > 1
            for col in (age, hpv, tct, pathology, grade):
                counts[f"populated_{col}"] += bool(row.get(col, "") and row[col] not in {"-", "/", "—", "无", "未查", "nan"})
            counts["populated_hpv_or_tct"] += any(
                row.get(col, "") not in {"", "-", "/", "—", "无", "未查", "nan"} for col in (hpv, tct))
    details = {
        "bridge_rows_by_split": dict(Counter(row["split"] for row in bridge)),
        "duplicate_bridge_scan_keys": sum(len(x) > 1 for x in by_scan.values()),
        "bridge_rows_without_oct_key": sum(not scan(r.get("OCT", "")) for r in bridge),
        "bridge_rows_without_col_key": sum(not name(r.get("ID", "")) for r in bridge),
        "col_keys_with_multiple_scans": sum(len(x) > 1 for x in by_col.values()),
        "scan_keys_with_multiple_col_keys": sum(len({name(r.get("ID", "")) for r in rs}-{""}) > 1 for rs in by_scan.values()),
        "scans_in_both_splits": sum(len({r["split"] for r in rs}) > 1 for rs in by_scan.values()),
        "col_keys_in_both_splits": len({name(r.get("ID", "")) for r in bridge if r["split"]=="train"}
                                     & {name(r.get("ID", "")) for r in bridge if r["split"]=="test"} - {""}),
        "workbook_rows_without_scan_key": sum(not scan(r.get("OCT图像Id","")) for r in workbook),
        "workbook_duplicate_scan_keys": sum(len(x)>1 for x in main_index.values()),
        "oct_without_workbook":len(octs.keys()-main_index.keys()),
        "oct_without_bridge":len(octs.keys()-by_scan.keys()),
        "col_without_bridge":len(cols.keys()-by_col.keys()),
        "col_without_workbook_via_bridge":sum(not (by_col.get(k,set())&main_index.keys()) for k in cols),
        "oct_dir_keys": len(oct_folders), "col_dir_keys": len(col_folders),
        "oct_dirs_without_images":len(oct_folders.keys()-octs.keys()),
        "col_dirs_without_images":len(col_folders.keys()-cols.keys()),
        "duplicate_normalized_oct_dirs":sum(len(x)>1 for x in oct_folders.values()),
        "duplicate_normalized_col_dirs":sum(len(x)>1 for x in col_folders.values()),
        "oct_images_by_extension":oct_exts, "col_images_by_extension":col_exts,
        "paired_registry_values_differ_between_copies":compare,
        "center_inconsistency_between_oct_prefix_workbook_on_available_oct":sum(
            short_center(main_index[k][0].get("医院","")) != PREFIX.get(k.split("_")[0])
            for k in octs.keys() & main_index.keys() if len(main_index[k])==1),
        "oct_file_stems_without_own_directory_prefix":sum(
            not scan(file.stem).startswith(key + "_") for key, images in octs.items() for file in images),
        "unmatched_oct_bridge_rows":[
            {"center": PREFIX.get(key.split("_")[0]), "split": row["split"], "excel_row":row["excel_row"]}
            for key in octs.keys()-main_index.keys() for row in by_scan[key]],
        "duplicate_workbook_rows_on_join":[
            {"has_target_oct_images":key in octs,
             "excel_rows":[row["excel_row"] for row in rows]}
            for key,rows in main_index.items() if len(rows) > 1],
    }
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image

    def test_image(item):
        center, modality, path = item
        try:
            with Image.open(path) as image:
                image.load()
            return center, modality, True
        except (OSError, ValueError):
            return center, modality, False

    samples = [(center, modality, sorted(files)[0]) for center, oct_files, col_files in paired_assets
               for modality, files in (("oct", oct_files), ("col", col_files))]
    with ThreadPoolExecutor(max_workers=12) as pool:
        for center, modality, good in pool.map(test_image, samples):
            coverage[center][f"{modality}_sampled_decode"] += 1
            coverage[center][f"{modality}_sampled_decode_ok"] += good
    with (REGISTRY.parent / "train_labels.csv").open(encoding="utf-8-sig",newline="") as tr, (
        REGISTRY.parent / "test_labels.csv").open(encoding="utf-8-sig",newline="") as te:
        curated = {scan(r["OCT"]):name(r["ID"]) for file in (tr,te) for r in csv.DictReader(file)}
    details["available_oct_overlap_previous_985"] = len(octs.keys() & curated.keys())
    details["available_oct_bridge_agreement_with_previous_985"] = sum(
        curated[k] in {name(row.get("ID","")) for row in by_scan[k]} for k in octs.keys() & curated.keys())
    details["available_oct_with_same_curated_col_directory"] = sum(
        curated[k] in cols for k in octs.keys() & curated.keys())
    details["extra_col_folders"] = extra_col_links(cols.keys()-by_col.keys(), main_index, octs)
    results = {"image_root":str(IMAGES), "registry":str(REGISTRY), "alternative_registry":str(ALTERNATIVE),
               "details": details, "by_center":coverage,
               "totals": dict(sum((v.copy() for v in coverage.values()), Counter()))}
    print(json.dumps(results,ensure_ascii=False,indent=2))
    Path(__file__).with_name("audit.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n")


if __name__ == "__main__":
    main()
