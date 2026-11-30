"""Validate and summarize the matched retrospective experiments."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from rsi_tsc.benchmark import csv_rows, summarize
from rsi_tsc.report import paired_intervals, write_csv
from rsi_tsc.run import METHODS, PREFERENCE_METHOD, PPO_METHODS
from scripts.paired_subject_intervals import paired_subject_intervals
from scripts.run_real_cohorts import BUDGETS, DATA, DEV_CENTERS, MODES, RESULTS, SEEDS, dump, read_jsonl

REF = "ppo_recoverable"
HISTORICAL = {"jingzhou", "shiyan"}


def load_phase(phase):
    subject_ids = {row["patient_id"]: row["subject_id"]
                   for file in ("development", "five-external")
                   if file == "development" or phase == "external"
                   for row in read_jsonl(DATA / f"{file}.jsonl") if "subject_id" in row}
    status = json.loads((RESULTS / f"{phase}_status.json").read_text(encoding="utf-8"))
    if status["failed"] or status["completed"] != status["planned"]:
        raise ValueError(f"The {phase} grid is incomplete.")
    jobs = json.loads((RESULTS / f"{phase}_jobs.json").read_text(encoding="utf-8"))
    if len(jobs) != status["planned"]:
        raise ValueError("Job manifest does not match the completed count.")
    scores, predictions, rounds = [], defaultdict(list), []
    for job in jobs:
        path = Path(job["run"])
        mode = path.parent.name
        manifest = json.loads((path / "run.json").read_text(encoding="utf-8"))
        if manifest["dataset_sha256"] != job["data_sha256"] or manifest["status"] != "complete":
            raise ValueError(f"Run manifest mismatch at {path}.")
        budget = manifest["budget"]
        split = json.loads((path / "fold_01/split.json").read_text(encoding="utf-8"))
        train, validation, test = (set(split[key]) for key in ("train", "development", "test"))
        if train & validation or train & test or validation & test:
            raise ValueError(f"Split overlaps at {path}.")
        if subject_ids:
            people_train, people_dev, people_test = (
                {subject_ids[exam] for exam in partition} for partition in (train, validation, test))
            if people_train & people_dev or people_train & people_test or people_dev & people_test:
                raise ValueError(f"A patient spans partitions at {path}.")
        output = list(csv_rows(path / "scores_by_center.csv"))
        if {(row["center"], row["method"]) for row in output} != {
                (center, method) for center in manifest["centers"] for method in METHODS}:
            raise ValueError(f"Incomplete method and center grid at {path}.")
        scores.extend({"phase": phase, "mode": mode, **row} for row in output)
        for row in csv_rows(path / "predictions.csv"):
            if row["patient_id"] not in test:
                raise ValueError(f"Unexpected prediction patient at {path}.")
            calls = int(row["calls"])
            if calls > budget and row["method"] != "all_evidence":
                raise ValueError(f"Acquisition budget violated at {path}.")
            if mode == "oct_text" and int(row["colposcopy_calls"]):
                raise ValueError(f"Colposcopy accessed by the OCT and text policy at {path}.")
            stratum = "development" if phase == "development" else (
                "historical_external" if row["center"] in HISTORICAL else "additional_external")
            paired = {
                "method": row["method"], "center": row["center"], "patient_id": row["patient_id"],
                "seed": int(row["seed"]), "cin2_plus": int(row["cin2_plus"]),
                "prediction": int(row["prediction"]), "calls": calls,
            }
            if subject_ids:
                paired["subject_id"] = subject_ids[row["patient_id"]]
            predictions[(stratum, mode, budget)].append(paired)
        for row in csv_rows(path / "training_rounds.csv"):
            rounds.append({"phase": phase, "mode": mode, "budget": budget, **row})
    return status, scores, predictions, rounds


def macro_table(scores):
    groups = defaultdict(list)
    for row in scores:
        if row["phase"] == "development":
            stratum = "development"
        elif row["center"] in HISTORICAL:
            stratum = "historical_external"
        else:
            stratum = "additional_external"
        groups[(stratum, row["mode"])].append(row)
    return [{"cohort": cohort, "mode": mode, **row} for (cohort, mode), values in sorted(groups.items())
            for row in summarize(values)]


def comparisons(predictions):
    results = []
    pairs = [(PREFERENCE_METHOD, method) for method in PPO_METHODS if method != PREFERENCE_METHOD]

    def intervals(group, pairs):
        if "subject_id" in group[0]:
            return paired_subject_intervals(group, pairs, 2000)
        return paired_intervals(group, pairs, 2000, equal_centers=True)

    for (cohort, mode, budget), group in sorted(predictions.items()):
        results.extend({"cohort": cohort, "mode": mode, "budget": budget, **row}
                       for row in intervals(group, pairs))
        if mode != "oct_colpo_text":
            continue
        matching = predictions[(cohort, "oct_text", budget)]
        together = [{**row, "method": f"{row['method']}@{tag}"}
                    for tag, values in (("oct_colpo_text", group), ("oct_text", matching))
                    for row in values]
        modality_pairs = [(f"{method}@oct_colpo_text", f"{method}@oct_text") for method in METHODS]
        results.extend({"cohort": cohort, "mode": "paired_modalities", "budget": budget, **row}
                       for row in intervals(together, modality_pairs))
    return results


def freeze(status, scores):
    primary = [row for row in scores if row["budget"] == 4 and row["cohort"] == "development"]
    selection = {}
    for mode in MODES:
        arms = {row["method"]: row for row in primary if row["mode"] == mode}
        delta = {metric: arms[PREFERENCE_METHOD][f"mean_center_{metric}"] - arms[REF][f"mean_center_{metric}"]
                 for metric in ("sensitivity", "specificity", "mean_calls")}
        passes = delta["sensitivity"] > 0 and delta["specificity"] >= 0 and delta["mean_calls"] <= 0
        selection[mode] = {"candidate": PREFERENCE_METHOD, "reference": REF, "deltas": delta,
                           "candidate_meets_joint_rule": passes, "selected_method": PREFERENCE_METHOD if passes else REF}
    dump(RESULTS / "frozen_trial.json", {
        **{key: status[key] for key in ("development_sha256", "config_sha256", "code_sha256")},
        "phase": "external", "status": "frozen", "development_selection": selection,
        "evaluation_methods": list(METHODS), "budgets": list(BUDGETS), "seeds": list(SEEDS),
        "historical_external_centers": sorted(HISTORICAL),
        "source_centers": list(DEV_CENTERS), "threshold_source": "source-center development split",
    })


def num(value, percent=False):
    if not math.isfinite(value):
        return "—"
    return f"{value:.1%}" if percent else f"{value:.3f}"


def report_text(macro, pairs, rounds):
    protocol = json.loads((RESULTS / "protocol.json").read_text(encoding="utf-8"))
    modality_level = protocol.get("acquisition_granularity") == "modality"
    labels = {"development": "三中心开发留出", "historical_external": "荆州和十堰历史外部划分",
              "additional_external": "五中心档案以外可匹配的 OCT 队列"}
    titles = {"oct_text": "OCT＋临床文字字段", "oct_colpo_text": "OCT＋阴道镜＋临床文字字段"}
    lines = ["# 真实宫颈多模态取证实验", "",
             "所有结果均来自真实回顾性存档。年龄是初始信息，HPV 和 TCT 类别按可用性作为可调用证据。"
             "两种模态在五中心队列使用相同病例和随机种子。外部评估固定训练中心，源中心开发集选择阈值。", "",
             "表内指标对各支持该指标的中心等权聚合。单类别中心仅报告可定义的指标。"
             "平均调用按检查记录加权，全部证据组作为可超过预算的参照。", ""]
    if modality_level:
        lines.extend(["本队列使用旧版缓存，每种影像模态视为一次补查。"
                      "同一患者复查记录始终分到同一集合，置信区间按患者聚类重抽样。"
                      "原编码器的患者训练清单未找到，本组外部结果用于探索。", ""])
    else:
        lines.extend(["五中心配对队列采用病理重标清单，10 个中心中的额外中心沿用各站点提供的二值标签。"
                      "每个 OCT 钟点位和每张阴道镜视图各算一次补查。", ""])
        audit = protocol.get("label_audit", {})
        if isinstance(audit, dict):
            counts = list(audit["five_center"].values())
            changed = sum(row.get("changed_labels", 0) for row in counts)
            unlinked = sum(row.get("no_unique_pathology_label", 0) for row in counts)
            lines.extend([f"病理清单与旧标签有 {changed} 例差异。另有 {unlinked} 例无法通过中心和扫描 ID"
                          "唯一对齐病理清单，从主分析剔除。", ""])
    for cohort in labels:
        for mode in MODES:
            methods = [r for r in macro if r["cohort"] == cohort and r["mode"] == mode and r["budget"] == 4]
            if not methods:
                continue
            n, positives = methods[0]["patients"], methods[0]["cin2_plus"]
            lines.extend([f"## {labels[cohort]} · {titles[mode]}", "",
                          f"预算 4，种子 17、29、43，共 {n} 次检查，其中阳性 {positives} 次。", "",
                          "| 方法 | 敏感度 | 特异度 | AUROC | AUPRC | 调用/次检查 |",
                          "| --- | ---: | ---: | ---: | ---: | ---: |"])
            for row in methods:
                lines.append(f"| `{row['method']}` | {num(row['mean_center_sensitivity'], True)} | "
                             f"{num(row['mean_center_specificity'], True)} | {num(row['mean_center_auroc'])} | "
                             f"{num(row['mean_center_auprc'])} | {num(row['mean_calls_per_patient'])} |")
            lines.extend(["", "| 新候选相对 ppo_recoverable | 中心等权差 | 配对 95% CI |",
                          "| --- | ---: | ---: |"])
            for row in pairs:
                if (row["cohort"], row["mode"], row["budget"], row["reference"]) != (cohort, mode, 4, REF):
                    continue
                scale = 1 if row["metric"] == "mean_calls" else 100
                unit = "次" if scale == 1 else " 个百分点"
                lines.append(f"| {row['metric']} | {scale * row['difference']:+.2f}{unit} | "
                             f"[{scale * row['ci_low']:+.2f}, {scale * row['ci_high']:+.2f}] |")
            lines.append("")
    lines.extend(["## 队列覆盖", "",
                  "| 队列 | 中心 | 索引行数 | 纳入检查 | 患者 ID 数 | 阳性检查 | 有 HPV 或 TCT | 有阴道镜 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for phase in ("development", "five-external", "outside"):
        path = DATA / f"{phase}_audit.json"
        if path.exists():
            for center, counts in sorted(json.loads(path.read_text(encoding="utf-8")).items()):
                lines.append(f"| {phase} | {center} | {counts['source_rows']} | {counts.get('included',0)} | "
                             f"{counts.get('unique_patient_ids', counts.get('included', 0))} | "
                             f"{counts.get('positives',0)} | {counts.get('has_text_result',0)} | "
                             f"{counts.get('has_colposcopy',0)} |")
    outside_audit = DATA / "outside_audit.json"
    if outside_audit.exists():
        outside = list(json.loads(outside_audit.read_text(encoding="utf-8")).values())
        absent, unmatched, conflicting = (sum(row.get(key, 0) for row in outside)
                                          for key in ("missing_label", "unmatched_scan", "conflicting_archive_label"))
        lines.extend(["", f"额外中心有 {absent} 条缺二值标签、{unmatched} 条无法匹配影像、"
                      f"{conflicting} 条档案标签冲突，均未纳入。"])
    preference_rounds = [row for row in rounds if row["method"] == PREFERENCE_METHOD]
    aux = [row for row in preference_rounds if int(row["preference_gradient_steps"])]
    moved = sum(float(row["preference_log_odds_after"]) > float(row["preference_log_odds_before"]) for row in aux)
    lines.extend(["", f"偏好候选共记录 {len(preference_rounds)} 个训练轮，其中 {len(aux)} 轮执行辅助更新，"
                  f"{moved} 轮的平均补查相对 STOP 对数赔率上升。", "",
                  "预算 2、4、6 的所有中心、方法、种子指标见 `results.csv`。"
                  "中心等权汇总见 `macro_results.csv`，同病例配对和模态差见 `paired_differences.csv`。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    dev_status, scores, predictions, rounds = load_phase("development")
    if args.freeze:
        freeze(dev_status, macro_table(scores))
        return
    _, final_scores, final_predictions, final_rounds = load_phase("external")
    scores.extend(final_scores)
    rounds.extend(final_rounds)
    predictions.update(final_predictions)
    macro = macro_table(scores)
    pairs = comparisons(predictions)
    write_csv(RESULTS / "results.csv", scores)
    write_csv(RESULTS / "macro_results.csv", macro)
    write_csv(RESULTS / "paired_differences.csv", pairs)
    write_csv(RESULTS / "training_rounds.csv", rounds)
    (RESULTS / "results_summary.md").write_text(report_text(macro, pairs, rounds), encoding="utf-8")


if __name__ == "__main__":
    main()
