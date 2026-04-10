from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
from matplotlib import cm
from matplotlib.ticker import PercentFormatter
from torchvision.models import ResNet18_Weights

from .constants import MODEL_COLORS, PAPER_THEME
from .data import DatasetBundle, load_dataset
from .evaluator import semantic_hits, semantic_match_rank
from .explainability import PRIMARY_CASE_SPECS, _heatmap_stats, _overlay_heatmap, compute_gradcam_bundle
from .models import LoadedModel, load_models, resolve_device
from .utils import ensure_dir, set_seed


SE_TARGET_LAYER = "layer4.1.conv2"


@dataclass
class ComparisonModel:
    key: str
    display_name: str
    model: torch.nn.Module
    preprocess: object
    categories: Sequence[str]
    params_m: float
    target_layer: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行注意力增强残差扩展实验（ResNet18 vs SE-ResNet18）。")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--metadata-dir", type=Path, default=Path("results/metadata"))
    parser.add_argument("--table-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--figure-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--figure-dpi", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _get_plt():
    import matplotlib

    if "agg" not in matplotlib.get_backend().lower():
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(PAPER_THEME)
    return plt


def _load_selected_indices(metadata_dir: Path, dataset_name: str) -> List[int]:
    path = metadata_dir / f"indices_{dataset_name}.json"
    if not path.exists():
        raise FileNotFoundError(f"未找到固定采样文件：{path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [int(item) for item in payload["selected_indices"]]


def _predict_topk(model: ComparisonModel | LoadedModel, image, device: torch.device, topk: int = 5) -> Dict[str, object]:
    input_tensor = model.preprocess(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model.model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        scores, indices = torch.topk(probabilities, k=topk)
    labels = [model.categories[int(index)] for index in indices.cpu().tolist()]
    values = [float(score) for score in scores.cpu().tolist()]
    return {
        "top1_label": labels[0],
        "top1_score": values[0],
        "top5_labels": labels,
        "top5_scores": values,
    }


def _load_comparison_models(device: torch.device, work_dir: Path) -> OrderedDict[str, ComparisonModel | LoadedModel]:
    base_models = load_models(device, structure_dir=ensure_dir(work_dir / "_structures"), print_structures=False)
    resnet18 = base_models["resnet18"]

    import timm
    from timm.data import create_transform, resolve_model_data_config

    se_model = timm.create_model("legacy_seresnet18.in1k", pretrained=True).to(device)
    se_model.eval()
    data_config = resolve_model_data_config(se_model)
    se_preprocess = create_transform(**data_config, is_training=False)

    return OrderedDict(
        [
            ("resnet18", resnet18),
            (
                "se_resnet18",
                ComparisonModel(
                    key="se_resnet18",
                    display_name="SE-ResNet18",
                    model=se_model,
                    preprocess=se_preprocess,
                    categories=list(ResNet18_Weights.DEFAULT.meta["categories"]),
                    params_m=sum(parameter.numel() for parameter in se_model.parameters()) / 1e6,
                    target_layer=SE_TARGET_LAYER,
                ),
            ),
        ]
    )


def _evaluate_dataset(
    bundle: DatasetBundle,
    models: OrderedDict[str, ComparisonModel | LoadedModel],
    indices: Sequence[int],
    device: torch.device,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for order, sample_id in enumerate(indices, start=1):
        image, target = bundle.dataset[sample_id]
        gt_label = bundle.label_from_target(int(target))
        if order == 1 or order % 20 == 0 or order == len(indices):
            print(f"[extension] {bundle.display_name}: {order}/{len(indices)}")
        for model_key, model in models.items():
            prediction = _predict_topk(model, image, device)
            top1_hit, top5_hit = semantic_hits(bundle.key, gt_label, prediction["top5_labels"])
            match_rank = semantic_match_rank(bundle.key, gt_label, prediction["top5_labels"])
            top2_score = prediction["top5_scores"][1] if len(prediction["top5_scores"]) > 1 else 0.0
            rows.append(
                {
                    "dataset": bundle.key,
                    "sample_id": int(sample_id),
                    "sample_key": f"{bundle.key}:{int(sample_id)}",
                    "gt_label": gt_label,
                    "model": model_key,
                    "model_display_name": model.display_name,
                    "top1_label": prediction["top1_label"],
                    "top1_score": prediction["top1_score"],
                    "top2_score": top2_score,
                    "confidence_gap": prediction["top1_score"] - top2_score,
                    "top5_labels": json.dumps(prediction["top5_labels"], ensure_ascii=False),
                    "top5_scores": json.dumps(prediction["top5_scores"], ensure_ascii=False),
                    "semantic_top1_hit": int(top1_hit),
                    "semantic_top5_hit": int(top5_hit),
                    "semantic_match_rank": match_rank,
                    "params_m": float(model.params_m),
                }
            )
    return pd.DataFrame(rows).sort_values(["dataset", "sample_id", "model_display_name"]).reset_index(drop=True)


def _build_overall_summary(results_df: pd.DataFrame) -> pd.DataFrame:
    return (
        results_df.groupby(["model", "model_display_name"], as_index=False)
        .agg(
            num_samples=("sample_key", "nunique"),
            semantic_top1_hit_rate=("semantic_top1_hit", "mean"),
            semantic_top5_hit_rate=("semantic_top5_hit", "mean"),
            mean_top1_score=("top1_score", "mean"),
            mean_confidence_gap=("confidence_gap", "mean"),
            mean_match_rank=("semantic_match_rank", "mean"),
            params_m=("params_m", "mean"),
        )
        .sort_values("model_display_name")
        .reset_index(drop=True)
    )


def _build_by_class_summary(results_df: pd.DataFrame) -> pd.DataFrame:
    return (
        results_df.groupby(["dataset", "gt_label", "model", "model_display_name"], as_index=False)
        .agg(
            sample_count=("sample_id", "nunique"),
            semantic_top1_hit_rate=("semantic_top1_hit", "mean"),
            semantic_top5_hit_rate=("semantic_top5_hit", "mean"),
            mean_confidence_gap=("confidence_gap", "mean"),
        )
        .sort_values(["dataset", "gt_label", "model_display_name"])
        .reset_index(drop=True)
    )


def _build_hardest_class_delta(by_class_df: pd.DataFrame, topk: int = 8) -> pd.DataFrame:
    pivot = by_class_df.pivot_table(
        index=["dataset", "gt_label"],
        columns="model_display_name",
        values="semantic_top1_hit_rate",
    ).reset_index()
    pivot["delta_top1"] = pivot["SE-ResNet18"] - pivot["ResNet18"]
    pivot["base_top1"] = pivot["ResNet18"]
    hardest = pivot.sort_values(["base_top1", "delta_top1"], ascending=[True, False]).head(topk).copy()
    hardest["dataset_label"] = hardest["dataset"].str.upper() + ":" + hardest["gt_label"]
    return hardest


def _build_cam_stats(
    models: OrderedDict[str, ComparisonModel | LoadedModel],
    data_root: Path,
    device: torch.device,
) -> tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    overlay_images: Dict[str, np.ndarray] = {}
    overlay_meta: Dict[str, object] = {}

    bundles: Dict[str, DatasetBundle] = {}
    for _, dataset_name, sample_id in PRIMARY_CASE_SPECS:
        bundle = bundles.get(dataset_name)
        if bundle is None:
            bundle = load_dataset(dataset_name, data_root, download=False)
            bundles[dataset_name] = bundle
        image, target = bundle.dataset[sample_id]
        gt_label = bundle.label_from_target(int(target))
        image_array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        for model_key, model in models.items():
            target_layer = "layer4.1.conv2" if model_key == "resnet18" else SE_TARGET_LAYER
            cam_bundle = compute_gradcam_bundle(model, image, device, target_layer)
            stats = _heatmap_stats(cam_bundle["gradcam"])
            rows.append(
                {
                    "dataset": dataset_name,
                    "sample_id": int(sample_id),
                    "gt_label": gt_label,
                    "model": model_key,
                    "model_display_name": model.display_name,
                    **stats,
                }
            )
            if dataset_name == "caltech101" and sample_id == 4513:
                overlay_images[model.display_name] = _overlay_heatmap(image_array, cam_bundle["gradcam"])
                overlay_meta[model.display_name] = {
                    "cam_top10_mass": stats["cam_top10_mass"],
                    "cam_entropy": stats["cam_entropy"],
                }
    return pd.DataFrame(rows), overlay_images, overlay_meta


def _plot_extension_summary(
    hardest_df: pd.DataFrame,
    cam_stats_df: pd.DataFrame,
    overlay_images: Dict[str, np.ndarray],
    overlay_meta: Dict[str, object],
    output_path: Path,
    figure_dpi: int,
) -> None:
    plt = _get_plt()
    plt.rcParams["figure.dpi"] = figure_dpi
    plt.rcParams["savefig.dpi"] = figure_dpi

    fig = plt.figure(figsize=(14.8, 9.2))
    fig.patch.set_facecolor("#F5F7FB")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], hspace=0.28, wspace=0.16)
    ax_delta = fig.add_subplot(grid[0, 0])
    ax_focus = fig.add_subplot(grid[0, 1])
    ax_resnet = fig.add_subplot(grid[1, 0])
    ax_se = fig.add_subplot(grid[1, 1])

    for ax in (ax_delta, ax_focus):
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x" if ax is ax_delta else "y", linestyle="--", alpha=0.35, color="#CBD5E1")

    delta_values = hardest_df["delta_top1"].tolist()[::-1]
    labels = hardest_df["dataset_label"].tolist()[::-1]
    colors = ["#54A24B" if value >= 0 else "#E45756" for value in delta_values]
    ax_delta.barh(labels, delta_values, color=colors, alpha=0.92)
    ax_delta.axvline(0.0, color="#0F172A", linewidth=1.0)
    ax_delta.set_title("最困难类别上的 Top-1 改变量", fontsize=13.5, fontweight="bold", color="#0F172A")
    ax_delta.set_xlabel("SE-ResNet18 - ResNet18")
    ax_delta.xaxis.set_major_formatter(PercentFormatter(1.0))
    for y, value in enumerate(delta_values):
        ax_delta.text(value + (0.01 if value >= 0 else -0.01), y, f"{value:+.1%}", va="center", ha="left" if value >= 0 else "right", fontsize=9.2, color="#0F172A", fontweight="bold")

    cam_plot_df = cam_stats_df.copy()
    case_label_map = {
        ("caltech101", 5303): "grand_piano",
        ("caltech101", 4513): "dolphin",
        ("stl10", 1238): "dog",
    }
    cam_plot_df["case_label"] = cam_plot_df.apply(lambda row: case_label_map[(row["dataset"], int(row["sample_id"]))], axis=1)
    for model_name, color in (("ResNet18", MODEL_COLORS["ResNet18"]), ("SE-ResNet18", MODEL_COLORS["SE-ResNet18"])):
        subset = cam_plot_df[cam_plot_df["model_display_name"] == model_name].copy()
        subset["case_label"] = pd.Categorical(subset["case_label"], categories=["grand_piano", "dolphin", "dog"], ordered=True)
        subset = subset.sort_values("case_label")
        ax_focus.plot(
            subset["case_label"].tolist(),
            subset["cam_top10_mass"].tolist(),
            marker="o",
            linewidth=2.2,
            markersize=7.5,
            color=color,
            label=model_name,
        )
    ax_focus.set_ylim(0.0, max(0.75, float(cam_plot_df["cam_top10_mass"].max()) + 0.08))
    ax_focus.set_title("三类主案例上的 Grad-CAM 集中度", fontsize=13.5, fontweight="bold", color="#0F172A")
    ax_focus.set_ylabel("Top-10% 区域质量占比")
    ax_focus.legend(frameon=False, loc="upper left")

    for axis, model_name in ((ax_resnet, "ResNet18"), (ax_se, "SE-ResNet18")):
        axis.imshow(overlay_images[model_name])
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        meta = overlay_meta[model_name]
        axis.set_title(
            f"{model_name} | dolphin 4513\nTop10质量={meta['cam_top10_mass']:.3f} | Entropy={meta['cam_entropy']:.3f}",
            fontsize=11.2,
            color="#0F172A",
            pad=8,
        )

    fig.suptitle("注意力增强残差扩展实验：ResNet18 vs SE-ResNet18", fontsize=17.0, fontweight="bold", color="#0F172A", y=0.98)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_extension(
    data_root: Path,
    metadata_dir: Path,
    table_dir: Path,
    figure_dir: Path,
    device: torch.device,
    figure_dpi: int,
    seed: int,
) -> Dict[str, Path]:
    set_seed(seed)
    table_dir = ensure_dir(table_dir)
    figure_dir = ensure_dir(figure_dir)
    models = _load_comparison_models(device, ensure_dir(figure_dir / "_extension"))

    results_frames: List[pd.DataFrame] = []
    for dataset_name in ("stl10", "caltech101"):
        bundle = load_dataset(dataset_name, data_root, download=False)
        indices = _load_selected_indices(metadata_dir, dataset_name)
        results_frames.append(_evaluate_dataset(bundle, models, indices, device))

    results_df = pd.concat(results_frames, ignore_index=True)
    overall_df = _build_overall_summary(results_df)
    by_class_df = _build_by_class_summary(results_df)
    hardest_df = _build_hardest_class_delta(by_class_df)
    cam_stats_df, overlay_images, overlay_meta = _build_cam_stats(models, data_root, device)

    cam_summary = cam_stats_df.groupby(["model", "model_display_name"], as_index=False).agg(
        mean_cam_top10_mass=("cam_top10_mass", "mean"),
        mean_cam_entropy=("cam_entropy", "mean"),
    )
    overall_df = overall_df.merge(cam_summary, on=["model", "model_display_name"], how="left")

    output_paths = {
        "predictions": table_dir / "extended_residual_attention_predictions.csv",
        "overall": table_dir / "extended_residual_attention.csv",
        "by_class": table_dir / "extended_residual_attention_by_class.csv",
        "cam_stats": table_dir / "extended_residual_attention_cam_stats.csv",
        "figure": figure_dir / "extended_residual_attention_summary.png",
    }
    results_df.to_csv(output_paths["predictions"], index=False, encoding="utf-8-sig")
    overall_df.to_csv(output_paths["overall"], index=False, encoding="utf-8-sig")
    by_class_df.to_csv(output_paths["by_class"], index=False, encoding="utf-8-sig")
    cam_stats_df.to_csv(output_paths["cam_stats"], index=False, encoding="utf-8-sig")

    _plot_extension_summary(
        hardest_df=hardest_df,
        cam_stats_df=cam_stats_df,
        overlay_images=overlay_images,
        overlay_meta=overlay_meta,
        output_path=output_paths["figure"],
        figure_dpi=figure_dpi,
    )
    return output_paths


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    outputs = run_extension(
        data_root=args.data_root,
        metadata_dir=args.metadata_dir,
        table_dir=args.table_dir,
        figure_dir=args.figure_dir,
        device=device,
        figure_dpi=args.figure_dpi,
        seed=args.seed,
    )
    for label, path in outputs.items():
        print(f"[extension] {label}: {path}")


if __name__ == "__main__":
    main()
