"""Aggregate and verify the paired OCT backbone experiments."""
from collections import defaultdict
import json
import math
from pathlib import Path

from rsi_tsc.benchmark import csv_rows, summarize
from rsi_tsc.report import paired_intervals, write_csv
from scripts.run_cervical_encoder_ablation import ARMS, FEATURES, METHODS, PREVIOUS, RESULTS, read_manifest

ARCHIVED = "convnext160"
CONTROL = "convnext224"
PRIMARY = "ppo_recoverable"
LABELS = {
    ARCHIVED: "ConvNeXt-Tiny 160（原版）",
    CONTROL: "ConvNeXt-Tiny 224",
    "dinov2": "DINOv2 ViT-S/14",
    "clip": "CLIP ViT-B/16",
}
COHORTS = {"development": "开发中心留出", "historical": "荆州、十堰", "additional": "额外五中心"}
MODALITIES = {"oct_text": "双模态", "oct_colpo_text": "三模态"}


def cohort_name(phase, center):
    if phase == "development":
        return phase
    return "historical" if center in {"jingzhou", "shiyan"} else "additional"


def collect():
    scores, predictions = [], defaultdict(list)
    for arm in (ARCHIVED, *ARMS):
        for phase, expected in (("development", 18), ("external", 6)):
            if arm == ARCHIVED:
                jobs = [{"run": item["run"], "mode": Path(item["run"]).parent.name}
                        for item in read_manifest(PREVIOUS / f"{phase}_jobs.json")
                        if "_b4_" in Path(item["run"]).name]
            else:
                root = RESULTS / arm
                jobs = read_manifest(root / f"{phase}_jobs.json")
                status = read_manifest(root / f"{phase}_status.json")
                if status["status"] != "complete" or status["folds"] != expected:
                    raise ValueError(f"Incomplete run set for {arm}/{phase}.")
            if len(jobs) != expected:
                raise ValueError("Invalid number of jobs.")
            for job in jobs:
                path = Path(job["run"])
                mode = job["mode"]
                meta = read_manifest(path / "run.json")
                if meta["status"] != "complete" or meta["budget"] != 4:
                    raise ValueError(f"Incomplete or incompatible run {path}.")
                available = set()
                for row in csv_rows(path / "scores_by_center.csv"):
                    if row["method"] in METHODS:
                        group = cohort_name(phase, row["center"])
                        scores.append({"arm": arm, "phase": phase, "cohort": group, "mode": mode, **row})
                        available.add((row["center"], row["method"]))
                if available != {(c, m) for c in meta["centers"] for m in METHODS}:
                    raise ValueError(f"Missing center-method row at {path}.")
                for row in csv_rows(path / "predictions.csv"):
                    if row["method"] not in METHODS:
                        continue
                    group = cohort_name(phase, row["center"])
                    calls = int(row["calls"])
                    if row["method"] != "all_evidence" and calls > 4:
                        raise ValueError(f"Acquisition budget exceeded at {path}.")
                    predictions[group, mode, row["method"]].append({
                        "method": arm, "center": row["center"], "patient_id": row["patient_id"],
                        "seed": int(row["seed"]), "cin2_plus": int(row["cin2_plus"]),
                        "prediction": int(row["prediction"]), "calls": calls,
                    })
    return scores, predictions


def intervals_for(predictions):
    intervals = []
    pairs = [("dinov2", CONTROL), ("clip", CONTROL), (CONTROL, ARCHIVED),
             ("dinov2", ARCHIVED), ("clip", ARCHIVED)]
    for (cohort, mode, policy), group in sorted(predictions.items()):
        present = defaultdict(dict)
        for row in group:
            uid = row["center"], row["patient_id"], row["seed"]
            rows = present[row["method"]]
            if uid in rows:
                raise ValueError("Duplicate paired observation.")
            rows[uid] = row["cin2_plus"]
        if set(present) != set(LABELS) or any(rows != present[ARCHIVED] for rows in present.values()):
            raise ValueError("An encoder changed the paired patient/label/seed set.")
        intervals.extend({"cohort": cohort, "mode": mode, "policy": policy, **row}
                         for row in paired_intervals(group, pairs, 2000, equal_centers=True))
    return intervals


def number(value, percent=False):
    if not math.isfinite(value):
        return "—"
    return f"{value:.2%}" if percent else f"{value:.3f}"


def write_report(macro, intervals):
    lines = [
        "# 宫颈 OCT 基础模型配对实验", "",
        "比较冻结 DINOv2 ViT-S/14 和 CLIP ViT-B/16 的图像编码器与 ConvNeXt-Tiny。"
        "三种新臂的 OCT 输入均为同一帧、224×224，均投影到 32 维。阴道镜和临床字段沿用原特征。"
        "三种新臂使用 CUDA FP16 自动混合精度提取。原 160×160 ConvNeXt-Tiny 使用既有 FP32 特征，作为历史对照。", "",
        "共完成 72 个新配置，使用相同病例、分割、种子 17、29、43 和预算 4。"
        "各臂按相同协议重训风险读出和 PPO，判定阈值由各自源中心校准病例确定。"
        "以下报告 ppo_recoverable，另三种策略详见 CSV。外部是既有历史队列回顾性重评，"
        "额外五中心沿用原站点二值标签。", "",
        "## 绝对指标", "",
        "| 队列 | 模态 | 检查数 | OCT 编码器 | 敏感度 | 特异度 | AUROC | 平均调用 |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    main = [row for row in macro if row["method"] == PRIMARY]
    for cohort in COHORTS:
        for mode in MODALITIES:
            for arm in LABELS:
                rows = [r for r in main if (r["cohort"], r["mode"], r["arm"]) == (cohort, mode, arm)]
                if not rows:
                    continue
                r = rows[0]
                lines.append(
                    f"| {COHORTS[cohort]} | {MODALITIES[mode]} | {r['patients']} | {LABELS[arm]} | "
                    f"{number(r['mean_center_sensitivity'], True)} | {number(r['mean_center_specificity'], True)} | "
                    f"{number(r['mean_center_auroc'])} | {number(r['mean_calls_per_patient'])} |")
    lines.extend(["", "## 基础模型相对同分辨率 ConvNeXt-Tiny 的配对差", "",
                  "| 队列 | 模态 | 编码器 | 敏感度差及 95% CI（百分点） | 特异度差及 95% CI（百分点） | 调用差及 95% CI |",
                  "| --- | --- | --- | --- | --- | --- |"])

    def delta(item, scale):
        a, lo, hi = [scale * item[k] for k in ("difference", "ci_low", "ci_high")]
        return f"{a:+.2f} [{lo:+.2f}, {hi:+.2f}]"

    for cohort in COHORTS:
        for mode in MODALITIES:
            for arm in ("dinov2", "clip"):
                r = {row["metric"]: row for row in intervals
                     if (row["cohort"], row["mode"], row["method"], row["reference"], row["policy"])
                     == (cohort, mode, arm, CONTROL, PRIMARY)}
                if r:
                    lines.append(f"| {COHORTS[cohort]} | {MODALITIES[mode]} | {LABELS[arm]} | "
                                 f"{delta(r['sensitivity'], 100)} | {delta(r['specificity'], 100)} | "
                                 f"{delta(r['mean_calls'], 1)} |")
    lines.extend(["", "敏感度、特异度和 AUROC 对中心等权，绝对调用量按检查加权。"
                  "配对差对中心等权，患者内先聚合三个种子，再做 2,000 次分层 bootstrap。"
                  "全证据组可以超过预算，作为表征参照。", "",
                  "- [分中心、种子与策略](results.csv)",
                  "- [中心等权汇总](macro_results.csv) · [全部配对差](paired_differences.csv)"])
    (RESULTS / "results_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    scores, predictions = collect()
    by_cohort = defaultdict(list)
    for row in scores:
        by_cohort[row["cohort"], row["mode"], row["arm"]].append(row)
    macro = [{"cohort": cohort, "mode": mode, "arm": arm, **item}
             for (cohort, mode, arm), group in sorted(by_cohort.items()) for item in summarize(group)]
    intervals = intervals_for(predictions)
    write_csv(RESULTS / "results.csv", scores)
    write_csv(RESULTS / "macro_results.csv", macro)
    write_csv(RESULTS / "paired_differences.csv", intervals)
    write_report(macro, intervals)
    (RESULTS / "feature_manifests.json").write_text(json.dumps({
        arm: read_manifest(FEATURES / arm / "features.json") for arm in ARMS
    }, indent=2) + "\n")
    print(f"Verified {len(scores)} per-center results and {len(intervals)} paired effects.")


if __name__ == "__main__":
    main()
