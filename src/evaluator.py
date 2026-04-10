from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import pandas as pd
import torch

from .constants import CALTECH101_KEYWORDS, MODEL_DISPLAY_ORDER, STL10_KEYWORDS
from .data import DatasetBundle
from .models import LoadedModel, predict_topk
from .utils import normalize_text


@dataclass
class CaseSelection:
    correct: List[Tuple[str, int]]
    errors: List[Tuple[str, int]]
    disagreements: List[Tuple[str, int]]


def _keyword_map(dataset_key: str) -> Dict[str, List[str]]:
    if dataset_key == "stl10":
        return STL10_KEYWORDS
    if dataset_key == "caltech101":
        return CALTECH101_KEYWORDS
    raise ValueError(f"不支持的数据集: {dataset_key}")


def _normalized_keywords(dataset_key: str, gt_label: str) -> List[str]:
    keywords = _keyword_map(dataset_key).get(gt_label, [gt_label])
    return [normalize_text(keyword) for keyword in keywords]


def semantic_match_rank(dataset_key: str, gt_label: str, top_labels: Iterable[str]) -> int | None:
    keywords = _normalized_keywords(dataset_key, gt_label)
    normalized_labels = [normalize_text(label) for label in top_labels]
    gt_norm = normalize_text(gt_label)

    for rank, label in enumerate(normalized_labels, start=1):
        if label == gt_norm:
            return rank
        if any(keyword in label or label in keyword for keyword in keywords):
            return rank
    return None


def semantic_hits(dataset_key: str, gt_label: str, top_labels: Iterable[str]) -> Tuple[int, int]:
    match_rank = semantic_match_rank(dataset_key, gt_label, top_labels)
    return int(match_rank == 1), int(match_rank is not None and match_rank <= 5)


def build_latency_rank_map(models: Dict[str, LoadedModel]) -> Dict[str, int]:
    sortable = sorted(
        models.values(),
        key=lambda model: (
            model.latency_ms if model.latency_ms is not None else float("inf"),
            model.params_m,
        ),
    )
    return {model.key: rank for rank, model in enumerate(sortable, start=1)}


def evaluate_dataset(
    bundle: DatasetBundle,
    models: Dict[str, LoadedModel],
    indices: List[int],
    device: torch.device,
    latency_rank_map: Dict[str, int],
) -> pd.DataFrame:
    records: List[Dict[str, object]] = []
    total_samples = len(indices)
    quant_categories = set(bundle.quant_categories)
    for order, sample_index in enumerate(indices, start=1):
        image, target = bundle.dataset[sample_index]
        gt_label = bundle.label_from_target(int(target))
        if order == 1 or order % 10 == 0 or order == total_samples:
            print(f"[{bundle.display_name}] 推理进度: {order}/{total_samples}")

        for model_key, loaded_model in models.items():
            prediction = predict_topk(loaded_model, image, device)
            top1_hit, top5_hit = semantic_hits(bundle.key, gt_label, prediction["top5_labels"])
            match_rank = semantic_match_rank(bundle.key, gt_label, prediction["top5_labels"])
            top2_score = prediction["top5_scores"][1] if len(prediction["top5_scores"]) > 1 else 0.0
            records.append(
                {
                    "dataset": bundle.key,
                    "dataset_display_name": bundle.display_name,
                    "sample_id": int(sample_index),
                    "sample_key": f"{bundle.key}:{int(sample_index)}",
                    "gt_label": gt_label,
                    "model": model_key,
                    "model_display_name": loaded_model.display_name,
                    "model_family": loaded_model.family,
                    "top1_label": prediction["top1_label"],
                    "top1_score": prediction["top1_score"],
                    "top2_score": top2_score,
                    "confidence_gap": prediction["top1_score"] - top2_score,
                    "top5_labels": json.dumps(prediction["top5_labels"], ensure_ascii=False),
                    "top5_scores": json.dumps(prediction["top5_scores"], ensure_ascii=False),
                    "semantic_top1_hit": int(top1_hit),
                    "semantic_top5_hit": int(top5_hit),
                    "semantic_match_rank": match_rank,
                    "is_quant_subset": bool(gt_label in quant_categories),
                    "latency_ms": loaded_model.latency_ms,
                    "latency_std_ms": loaded_model.latency_std_ms,
                    "model_rank_latency": latency_rank_map[model_key],
                    "params_m": loaded_model.params_m,
                }
            )
    results_df = pd.DataFrame(records)
    if not results_df.empty:
        results_df["model_display_name"] = pd.Categorical(
            results_df["model_display_name"],
            categories=MODEL_DISPLAY_ORDER,
            ordered=True,
        )
        results_df = results_df.sort_values(["dataset", "sample_id", "model_display_name"]).reset_index(drop=True)
    return results_df


def summarize_results(results_df: pd.DataFrame) -> pd.DataFrame:
    summary_df = (
        results_df.groupby(["dataset", "model", "model_display_name"], as_index=False)
        .agg(
            num_samples=("sample_id", "nunique"),
            semantic_top1_hit_rate=("semantic_top1_hit", "mean"),
            semantic_top5_hit_rate=("semantic_top5_hit", "mean"),
            mean_top1_score=("top1_score", "mean"),
            mean_confidence_gap=("confidence_gap", "mean"),
            mean_match_rank=("semantic_match_rank", "mean"),
            latency_ms=("latency_ms", "mean"),
            latency_std_ms=("latency_std_ms", "mean"),
            params_m=("params_m", "mean"),
        )
        .sort_values(by=["dataset", "params_m"])
        .reset_index(drop=True)
    )
    return summary_df


def _infer_error_tags(sample_df: pd.DataFrame) -> List[str]:
    mean_score = float(sample_df["top1_score"].mean())
    mean_gap = float(sample_df["confidence_gap"].mean())
    unique_top1 = int(sample_df["top1_label"].nunique())
    top5_any_hit = int(sample_df["semantic_top5_hit"].max())
    top1_all_miss = int(sample_df["semantic_top1_hit"].sum()) == 0

    tags: List[str] = []
    if mean_score < 0.35:
        tags.append("背景干扰")
    if mean_gap < 0.12:
        tags.append("细粒度相似")
    if unique_top1 >= 3 and mean_score < 0.55:
        tags.append("目标过小")
    if top5_any_hit == 0 and mean_score >= 0.7:
        tags.append("ImageNet 偏置")
    if top1_all_miss and sample_df["dataset"].iloc[0] == "caltech101":
        tags.append("语义映射偏差")
    if not tags:
        tags.append("背景干扰")
    return tags[:3]


def build_casebook(results_df: pd.DataFrame, case_per_type: int = 2) -> pd.DataFrame:
    aggregate_df = (
        results_df.groupby(["dataset", "sample_id", "gt_label"], as_index=False)
        .agg(
            num_models=("model", "count"),
            num_top1_hits=("semantic_top1_hit", "sum"),
            num_top5_hits=("semantic_top5_hit", "sum"),
            unique_top1=("top1_label", "nunique"),
            mean_top1_score=("top1_score", "mean"),
            mean_confidence_gap=("confidence_gap", "mean"),
        )
        .sort_values(["dataset", "sample_id"])
        .reset_index(drop=True)
    )

    if aggregate_df.empty:
        return pd.DataFrame(
            columns=[
                "case_type",
                "dataset",
                "sample_id",
                "gt_label",
                "num_models",
                "num_top1_hits",
                "num_top5_hits",
                "unique_top1",
                "mean_top1_score",
                "mean_confidence_gap",
                "selection_reason",
                "error_tags",
                "analysis_note",
            ]
        )

    used = set()
    used_labels_by_type: Dict[str, set[str]] = {"correct": set(), "errors": set(), "disagreements": set()}
    selected_rows: List[Dict[str, object]] = []

    def _append_single_case(case_type: str, row: pd.Series, selection_reason: str) -> bool:
        nonlocal used
        key = (row["dataset"], int(row["sample_id"]))
        if key in used:
            return False
        sample_df = results_df[
            (results_df["dataset"] == row["dataset"]) & (results_df["sample_id"] == int(row["sample_id"]))
        ]
        error_tags = _infer_error_tags(sample_df) if case_type == "errors" else []
        if case_type == "correct":
            note = f"共有 {int(row['num_top1_hits'])}/{int(row['num_models'])} 个模型实现 Top-1 语义命中。"
        elif case_type == "disagreements":
            note = f"四模型给出 {int(row['unique_top1'])} 种不同 Top-1 预测，体现结构偏好差异。"
        else:
            tag_text = "、".join(error_tags) if error_tags else "语义映射偏差"
            note = f"四模型均未实现稳定命中，主要误差线索为：{tag_text}。"

        selected_rows.append(
            {
                "case_type": case_type,
                "dataset": row["dataset"],
                "sample_id": int(row["sample_id"]),
                "gt_label": row["gt_label"],
                "num_models": int(row["num_models"]),
                "num_top1_hits": int(row["num_top1_hits"]),
                "num_top5_hits": int(row["num_top5_hits"]),
                "unique_top1": int(row["unique_top1"]),
                "mean_top1_score": float(row["mean_top1_score"]),
                "mean_confidence_gap": float(row["mean_confidence_gap"]),
                "selection_reason": selection_reason,
                "error_tags": "、".join(error_tags),
                "analysis_note": note,
            }
        )
        used.add(key)
        used_labels_by_type[case_type].add(str(row["gt_label"]))
        return True

    def _append_cases(case_type: str, candidate_df: pd.DataFrame, selection_reason: str) -> None:
        for _, row in candidate_df.iterrows():
            key = (row["dataset"], int(row["sample_id"]))
            if key in used or str(row["gt_label"]) in used_labels_by_type[case_type]:
                continue
            _append_single_case(case_type, row, selection_reason)
            if sum(1 for item in selected_rows if item["case_type"] == case_type) >= case_per_type:
                break
        if sum(1 for item in selected_rows if item["case_type"] == case_type) >= case_per_type:
            return
        for _, row in candidate_df.iterrows():
            if _append_single_case(case_type, row, selection_reason):
                if sum(1 for item in selected_rows if item["case_type"] == case_type) >= case_per_type:
                    break

    error_candidates = aggregate_df[aggregate_df["num_top5_hits"] == 0].sort_values(
        ["mean_top1_score", "mean_confidence_gap"], ascending=[False, True]
    )
    if len(error_candidates) < case_per_type:
        error_candidates = aggregate_df[aggregate_df["num_top1_hits"] == 0].sort_values(
            ["mean_top1_score", "mean_confidence_gap"], ascending=[False, True]
        )
    _append_cases("errors", error_candidates, "四模型 Top-5 语义命中均失败，适合作为错误案例。")

    disagreement_candidates = aggregate_df[aggregate_df["unique_top1"] >= 3].sort_values(
        ["unique_top1", "mean_confidence_gap"], ascending=[False, True]
    )
    if len(disagreement_candidates) < case_per_type:
        disagreement_candidates = aggregate_df[aggregate_df["unique_top1"] >= 2].sort_values(
            ["unique_top1", "mean_confidence_gap"], ascending=[False, True]
        )
    _append_cases("disagreements", disagreement_candidates, "四模型预测差异明显，适合分析结构偏好差异。")

    correct_candidates = aggregate_df[
        aggregate_df["num_top1_hits"] >= aggregate_df["num_models"].clip(lower=1) - 1
    ].sort_values(["num_top1_hits", "mean_top1_score"], ascending=[False, False])
    if len(correct_candidates) < case_per_type:
        correct_candidates = aggregate_df[aggregate_df["num_top1_hits"] >= 2].sort_values(
            ["num_top1_hits", "mean_top1_score"], ascending=[False, False]
        )
    _append_cases("correct", correct_candidates, "大多数模型实现 Top-1 命中，适合展示成功迁移案例。")

    casebook_df = pd.DataFrame(selected_rows)
    if casebook_df.empty:
        return casebook_df
    return casebook_df.sort_values(["case_type", "dataset", "sample_id"]).reset_index(drop=True)


def select_casebook(results_df: pd.DataFrame, max_cases_per_type: int = 2) -> CaseSelection:
    casebook_df = build_casebook(results_df, case_per_type=max_cases_per_type)
    return CaseSelection(
        correct=[(row.dataset, int(row.sample_id)) for row in casebook_df.itertuples() if row.case_type == "correct"],
        errors=[(row.dataset, int(row.sample_id)) for row in casebook_df.itertuples() if row.case_type == "errors"],
        disagreements=[
            (row.dataset, int(row.sample_id)) for row in casebook_df.itertuples() if row.case_type == "disagreements"
        ],
    )
