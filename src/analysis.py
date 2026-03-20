from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

from .constants import MODEL_ARCHITECTURES, MODEL_ORDER, MODEL_SPECS
from .models import LoadedModel


@dataclass
class AnalysisOutputs:
    summary_by_model: pd.DataFrame
    summary_by_model_dataset: pd.DataFrame
    summary_by_class: pd.DataFrame
    pairwise_agreement: pd.DataFrame
    confidence_by_outcome: pd.DataFrame
    casebook: pd.DataFrame
    model_profile: pd.DataFrame


def _quantile(series: pd.Series, q: float) -> float:
    if series.empty:
        return float("nan")
    return float(series.quantile(q))


def build_summary_by_model_dataset(results_df: pd.DataFrame) -> pd.DataFrame:
    summary_df = (
        results_df.groupby(["dataset", "model", "model_display_name"], as_index=False, observed=True)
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
        .sort_values(["dataset", "latency_ms", "params_m"])
        .reset_index(drop=True)
    )
    return summary_df


def build_summary_by_model(results_df: pd.DataFrame) -> pd.DataFrame:
    summary_df = (
        results_df.groupby(["model", "model_display_name"], as_index=False, observed=True)
        .agg(
            dataset_count=("dataset", "nunique"),
            num_samples=("sample_key", "nunique"),
            semantic_top1_hit_rate=("semantic_top1_hit", "mean"),
            semantic_top5_hit_rate=("semantic_top5_hit", "mean"),
            mean_top1_score=("top1_score", "mean"),
            mean_confidence_gap=("confidence_gap", "mean"),
            mean_match_rank=("semantic_match_rank", "mean"),
            latency_ms=("latency_ms", "mean"),
            latency_std_ms=("latency_std_ms", "mean"),
            params_m=("params_m", "mean"),
        )
        .sort_values(["latency_ms", "params_m"])
        .reset_index(drop=True)
    )
    summary_df["latency_rank"] = summary_df["latency_ms"].rank(method="dense").astype(int)
    summary_df["params_rank"] = summary_df["params_m"].rank(method="dense").astype(int)
    summary_df["semantic_rank"] = summary_df["semantic_top1_hit_rate"].rank(method="dense", ascending=False).astype(int)
    return summary_df


def build_summary_by_class(results_df: pd.DataFrame) -> pd.DataFrame:
    summary_df = (
        results_df.groupby(["dataset", "gt_label", "model", "model_display_name"], as_index=False, observed=True)
        .agg(
            sample_count=("sample_id", "nunique"),
            semantic_top1_hit_rate=("semantic_top1_hit", "mean"),
            semantic_top5_hit_rate=("semantic_top5_hit", "mean"),
            mean_top1_score=("top1_score", "mean"),
            mean_confidence_gap=("confidence_gap", "mean"),
            mean_match_rank=("semantic_match_rank", "mean"),
        )
        .sort_values(["dataset", "gt_label", "model_display_name"])
        .reset_index(drop=True)
    )
    return summary_df


def build_pairwise_agreement(results_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for dataset_name in sorted(results_df["dataset"].unique().tolist()) + ["all"]:
        subset = results_df if dataset_name == "all" else results_df[results_df["dataset"] == dataset_name]
        if subset.empty:
            continue
        pivot_index = ["dataset", "sample_id"] if dataset_name == "all" else ["sample_id"]
        label_wide = subset.pivot_table(
            index=pivot_index,
            columns="model_display_name",
            values="top1_label",
            aggfunc="first",
            observed=True,
        )
        hit_wide = subset.pivot_table(
            index=pivot_index,
            columns="model_display_name",
            values="semantic_top1_hit",
            aggfunc="first",
            observed=True,
        )

        model_names = [column for column in label_wide.columns.tolist()]
        for model_a in model_names:
            for model_b in model_names:
                valid_mask = label_wide[model_a].notna() & label_wide[model_b].notna()
                if not valid_mask.any():
                    continue
                agreement_rate = float((label_wide.loc[valid_mask, model_a] == label_wide.loc[valid_mask, model_b]).mean())
                both_hit_rate = float(
                    (
                        (hit_wide.loc[valid_mask, model_a].astype(float) == 1.0)
                        & (hit_wide.loc[valid_mask, model_b].astype(float) == 1.0)
                    ).mean()
                )
                both_miss_rate = float(
                    (
                        (hit_wide.loc[valid_mask, model_a].astype(float) == 0.0)
                        & (hit_wide.loc[valid_mask, model_b].astype(float) == 0.0)
                    ).mean()
                )
                rows.append(
                    {
                        "dataset": dataset_name,
                        "model_a": model_a,
                        "model_b": model_b,
                        "sample_count": int(valid_mask.sum()),
                        "top1_agreement_rate": agreement_rate,
                        "both_top1_hit_rate": both_hit_rate,
                        "both_top1_miss_rate": both_miss_rate,
                    }
                )
    return pd.DataFrame(rows).sort_values(["dataset", "model_a", "model_b"]).reset_index(drop=True)


def build_confidence_by_outcome(results_df: pd.DataFrame) -> pd.DataFrame:
    derived_df = results_df.copy()
    derived_df["outcome"] = derived_df["semantic_top1_hit"].map({1: "Top-1命中", 0: "Top-1未命中"})
    rows: List[Dict[str, object]] = []
    for keys, group in derived_df.groupby(["dataset", "model", "model_display_name", "outcome"], observed=True):
        dataset_name, model_key, display_name, outcome = keys
        rows.append(
            {
                "dataset": dataset_name,
                "model": model_key,
                "model_display_name": display_name,
                "outcome": outcome,
                "sample_count": int(group["sample_key"].nunique()),
                "top1_score_mean": float(group["top1_score"].mean()),
                "top1_score_median": float(group["top1_score"].median()),
                "top1_score_q25": _quantile(group["top1_score"], 0.25),
                "top1_score_q75": _quantile(group["top1_score"], 0.75),
                "confidence_gap_mean": float(group["confidence_gap"].mean()),
                "confidence_gap_median": float(group["confidence_gap"].median()),
                "confidence_gap_q25": _quantile(group["confidence_gap"], 0.25),
                "confidence_gap_q75": _quantile(group["confidence_gap"], 0.75),
            }
        )
    return pd.DataFrame(rows).sort_values(["dataset", "model_display_name", "outcome"]).reset_index(drop=True)


def build_model_profile(models: Dict[str, LoadedModel]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for model_key in MODEL_ORDER:
        loaded_model = models[model_key]
        spec = MODEL_SPECS[model_key]
        profile = MODEL_ARCHITECTURES[model_key]
        rows.append(
            {
                "model": model_key,
                "model_display_name": loaded_model.display_name,
                "family": profile.family,
                "stage_count": len(profile.stages),
                "input_resolution": profile.input_resolution,
                "resize_size": loaded_model.resize_size,
                "crop_size": loaded_model.crop_size,
                "params_m": loaded_model.params_m,
                "latency_ms": loaded_model.latency_ms,
                "latency_std_ms": loaded_model.latency_std_ms,
                "weights_name": loaded_model.weights_name,
                "weights_url": loaded_model.weights_url,
                "backbone_summary": profile.backbone_summary,
                "classifier_summary": profile.classifier_summary,
                "keywords": " / ".join(profile.keywords),
                "highlights": "；".join(profile.highlights),
                "use_case": profile.use_case,
                "weights_enum": str(spec.weights),
            }
        )
    return pd.DataFrame(rows)
