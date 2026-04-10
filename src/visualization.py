from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from textwrap import fill
from typing import Dict, List

import pandas as pd
import seaborn as sns
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import PercentFormatter

from .constants import DATASET_COLORS, MODEL_ARCHITECTURES, MODEL_COLORS, MODEL_DISPLAY_ORDER, PAPER_THEME
from .data import DatasetBundle
from .utils import ensure_dir


DATASET_SAMPLE_MONTAGE_SPECS = {
    "stl10": ("STL-10 测试集样例", ("airplane", "dog", "truck", "deer", "ship", "cat")),
    "caltech101": ("Caltech-101 重叠子集样例", ("airplanes", "grand_piano", "dolphin", "helicopter", "butterfly", "pizza")),
}


def _get_plt(interactive: bool = False):
    import matplotlib

    if not interactive:
        try:
            if "agg" not in matplotlib.get_backend().lower():
                matplotlib.use("Agg")
        except Exception:
            pass
    import matplotlib.pyplot as plt

    return plt


def configure_paper_theme(figure_dpi: int = 220) -> None:
    plt = _get_plt(interactive=False)
    plt.rcParams.update(PAPER_THEME)
    plt.rcParams["figure.dpi"] = figure_dpi
    plt.rcParams["savefig.dpi"] = figure_dpi
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10
    sns.set_theme(style="whitegrid", rc=PAPER_THEME)


def _save_figure(fig, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt = _get_plt(interactive=False)
    plt.close(fig)


def _skill_root() -> Path:
    user_profile = os.environ.get("USERPROFILE") or str(Path.home())
    return Path(user_profile) / ".codex" / "skills"


def _skill_script_path(skill_name: str, script_name: str) -> Path:
    return _skill_root() / skill_name / "scripts" / script_name


def _style_axis(ax, *, grid_axis: str = "y") -> None:
    ax.set_facecolor("#F8FAFC")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(False)
    if grid_axis in {"y", "both"}:
        ax.grid(axis="y", color="#DDE6F0", linestyle="--", linewidth=0.9, alpha=0.75)
    if grid_axis in {"x", "both"}:
        ax.grid(axis="x", color="#E8EEF5", linestyle="--", linewidth=0.7, alpha=0.55)
    ax.tick_params(colors="#334155")


def _apply_card(fig, ax, *, pad: float = 0.008, fc: str = "#FFFFFF", ec: str = "#D8E1EB") -> None:
    patch = FancyBboxPatch(
        (-pad, -pad),
        1.0 + 2 * pad,
        1.0 + 2 * pad,
        transform=ax.transAxes,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        fc=fc,
        ec=ec,
        lw=1.0,
        zorder=-10,
        clip_on=False,
    )
    ax.add_patch(patch)


def _add_panel_heading(ax, title: str, subtitle: str | None = None) -> None:
    ax.set_title("")
    ax.text(0.0, 1.085, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=15, fontweight="bold", color="#0F172A", clip_on=False)
    if subtitle:
        ax.text(0.0, 1.035, subtitle, transform=ax.transAxes, ha="left", va="bottom", fontsize=9.6, color="#64748B", clip_on=False)


def _label_bars(ax, bars, *, values: List[float], color: str = "#0F172A", fmt: str = "{:.1%}", dy: float = 0.018) -> None:
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + dy,
            fmt.format(float(value)),
            ha="center",
            va="bottom",
            fontsize=9,
            color=color,
            fontweight="bold",
        )


def _ordered_models(values) -> List[str]:
    model_names = values.tolist() if hasattr(values, "tolist") else list(values)
    return [model for model in MODEL_DISPLAY_ORDER if model in model_names]


def _metric_chip(ax, x: float, y: float, title: str, value: str, color: str, *, width: float = 0.18, height: float = 0.10) -> None:
    _panel_box(ax, x, y, width, height, fc="#FFFFFF", ec=_lighten_color(color, 0.45), lw=1.0, radius=0.016)
    ax.add_patch(Rectangle((x, y + height - 0.012), width, 0.012, color=color, lw=0))
    ax.text(x + 0.012, y + height - 0.025, title, fontsize=8.8, color="#64748B", ha="left", va="top")
    ax.text(x + 0.012, y + 0.028, _wrap_text(value, 16), fontsize=11.0, color="#0F172A", fontweight="bold", ha="left", va="bottom")


def _balance_model_name(summary_by_model: pd.DataFrame) -> str:
    if summary_by_model.empty:
        return "N/A"
    temp = summary_by_model.copy()
    for column in ("semantic_top1_hit_rate", "latency_ms", "params_m"):
        min_value = float(temp[column].min())
        max_value = float(temp[column].max())
        if max_value == min_value:
            temp[f"{column}_norm"] = 1.0
        else:
            temp[f"{column}_norm"] = (temp[column] - min_value) / (max_value - min_value)
    temp["balance_score"] = (
        0.50 * (1.0 - temp["semantic_top1_hit_rate_norm"])
        + 0.30 * temp["latency_ms_norm"]
        + 0.20 * temp["params_m_norm"]
    )
    return str(temp.sort_values("balance_score").iloc[0]["model_display_name"])


def _top5_dataframe(sample_row: pd.Series) -> pd.DataFrame:
    labels = json.loads(sample_row["top5_labels"])
    scores = json.loads(sample_row["top5_scores"])
    return pd.DataFrame({"label": labels, "score": scores})


def _outcome_label(sample_row: pd.Series) -> str:
    return "Top-1 命中" if int(sample_row["semantic_top1_hit"]) == 1 else "Top-1 未命中"


def _group_selected_images_by_label(
    dataset_images: Dict[tuple[str, int], tuple[object, str]],
    dataset_name: str,
) -> Dict[str, List[object]]:
    grouped: Dict[str, List[object]] = {}
    for (current_dataset, _), (image, gt_label) in dataset_images.items():
        if current_dataset != dataset_name:
            continue
        grouped.setdefault(gt_label, []).append(image)
    return grouped


def _resolve_sample_image(
    bundle: DatasetBundle,
    label_name: str,
    selected_images_by_label: Dict[str, List[object]],
):
    selected_candidates = selected_images_by_label.get(label_name)
    if selected_candidates:
        return selected_candidates[0]

    for sample_index in range(len(bundle.dataset)):
        image, target = bundle.dataset[sample_index]
        if bundle.label_from_target(int(target)) == label_name:
            return image
    return None


def save_dataset_sample_montage(
    dataset_bundles: Dict[str, DatasetBundle],
    dataset_images: Dict[tuple[str, int], tuple[object, str]],
    output_path: Path,
    figure_dpi: int = 220,
) -> Path:
    configure_paper_theme(figure_dpi)
    plt = _get_plt(interactive=False)
    panels: List[tuple[str, List[tuple[object, str]]]] = []

    for dataset_name, (panel_title, labels) in DATASET_SAMPLE_MONTAGE_SPECS.items():
        bundle = dataset_bundles.get(dataset_name)
        if bundle is None:
            continue
        selected_images_by_label = _group_selected_images_by_label(dataset_images, dataset_name)
        panel_samples: List[tuple[object, str]] = []
        for label_name in labels:
            image = _resolve_sample_image(bundle, label_name, selected_images_by_label)
            if image is not None:
                panel_samples.append((image, label_name))
        if panel_samples:
            panels.append((panel_title, panel_samples))

    if not panels:
        raise RuntimeError("未找到可用于绘制数据集样例拼图的图像。")

    fig = plt.figure(figsize=(7.2 * len(panels), 6.2))
    fig.patch.set_facecolor("#F3F7FB")
    fig.suptitle("STL-10 与 Caltech-101 代表性样例", fontsize=17, fontweight="bold", y=0.975)

    outer = fig.add_gridspec(1, len(panels), left=0.035, right=0.985, top=0.89, bottom=0.06, wspace=0.08)
    for panel_index, (panel_title, panel_samples) in enumerate(panels):
        panel_axis = fig.add_subplot(outer[0, panel_index])
        panel_axis.axis("off")
        _apply_card(fig, panel_axis, pad=0.012, fc="#FFFFFF", ec="#D8E1EB")
        inner = outer[0, panel_index].subgridspec(3, 3, height_ratios=[0.20, 1.0, 1.0], hspace=0.22, wspace=0.08)
        title_axis = fig.add_subplot(inner[0, :])
        title_axis.axis("off")
        title_axis.text(0.03, 0.82, panel_title, ha="left", va="top", fontsize=14, fontweight="bold", color="#0F172A")
        title_axis.text(0.03, 0.28, "2×3 类别样例", ha="left", va="top", fontsize=9.6, color="#64748B")

        for sample_index in range(6):
            axis = fig.add_subplot(inner[1 + sample_index // 3, sample_index % 3])
            axis.set_facecolor("#F8FAFC")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)

            if sample_index >= len(panel_samples):
                axis.text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=11, color="#94A3B8")
                continue

            image, label_name = panel_samples[sample_index]
            axis.imshow(image)
            axis.set_title(label_name.replace("_", " "), fontsize=10.2, fontweight="bold", color="#0F172A", pad=4)

    _save_figure(fig, output_path)
    return output_path


def save_scientific_figures(
    results_df: pd.DataFrame,
    summary_by_model: pd.DataFrame,
    summary_by_model_dataset: pd.DataFrame,
    summary_by_class: pd.DataFrame,
    pairwise_agreement: pd.DataFrame,
    figure_dir: Path,
    figure_dpi: int = 220,
) -> Dict[str, Path]:
    configure_paper_theme(figure_dpi)
    figure_dir = ensure_dir(figure_dir)
    output_paths: Dict[str, Path] = {}

    output_paths["semantic_hit_rate_grouped"] = _plot_semantic_hit_rate_grouped(summary_by_model_dataset, figure_dir)
    output_paths["latency_params_tradeoff"] = _plot_latency_params_tradeoff(summary_by_model, figure_dir)
    output_paths["agreement_heatmap"] = _plot_agreement_heatmap(pairwise_agreement, figure_dir)
    output_paths["confidence_boxplot"] = _plot_confidence_boxplot(results_df, figure_dir)
    output_paths["margin_distribution"] = _plot_margin_distribution(results_df, figure_dir)
    output_paths["model_ranking_lollipop"] = _plot_model_ranking_lollipop(summary_by_model, figure_dir)
    output_paths["dataset_comparison_panel"] = _plot_dataset_comparison_panel(summary_by_model_dataset, figure_dir)
    output_paths["model_system_pipeline"] = _plot_model_system_pipeline(figure_dir)

    for dataset_name in sorted(summary_by_class["dataset"].unique().tolist()):
        path = _plot_class_heatmap(summary_by_class, dataset_name, figure_dir)
        if path is not None:
            output_paths[f"class_heatmap_{dataset_name}"] = path

    return output_paths


def _plot_model_system_pipeline(figure_dir: Path) -> Path:
    plt = _get_plt(interactive=False)
    fig, ax = plt.subplots(figsize=(15.4, 4.8))
    fig.patch.set_facecolor("#F3F7FB")
    ax.axis("off")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    _panel_box(ax, 0.02, 0.08, 0.96, 0.84, fc="#FFFFFF", ec="#D9E2EC", lw=1.2, radius=0.025)
    ax.add_patch(Rectangle((0.03, 0.88), 0.94, 0.012, color="#0F172A", lw=0))
    ax.text(0.05, 0.84, "跨数据集语义迁移评测与解释分析总流程", fontsize=18, fontweight="bold", color="#0F172A", ha="left", va="top")
    ax.text(0.05, 0.78, "从数据输入、预训练骨干推理到语义匹配、案例挖掘、可解释性与扩展研究的完整链路。", fontsize=10.6, color="#64748B", ha="left", va="top")

    steps = [
        ("数据集", "STL-10 / Caltech-101", "#E0F2FE"),
        ("预处理", "resize · crop · normalize", "#DCFCE7"),
        ("预训练骨干", "AlexNet / VGG16 / ResNet18 / MobileNetV2", "#FEF3C7"),
        ("语义匹配", "Top-k predictions → keyword mapping", "#FDE2E4"),
        ("统计评测", "Top-1 / Top-5 · gap · class difficulty", "#EDE9FE"),
        ("案例分析", "correct / errors / disagreements", "#FCE7F3"),
        ("解释与拓展", "Grad-CAM · feature maps · SE-ResNet18", "#E2E8F0"),
    ]

    start_x = 0.05
    box_y = 0.42
    box_h = 0.22
    gap = 0.015
    widths = [0.10, 0.11, 0.18, 0.14, 0.14, 0.13, 0.17]
    for idx, ((title, body, face_color), width) in enumerate(zip(steps, widths)):
        x = start_x + sum(widths[:idx]) + gap * idx
        _panel_box(ax, x, box_y, width, box_h, fc=face_color, ec="#CBD5E1", lw=1.0, radius=0.016)
        ax.text(x + 0.012, box_y + box_h - 0.03, title, fontsize=10.8, fontweight="bold", color="#0F172A", ha="left", va="top")
        ax.text(x + 0.012, box_y + 0.055, _wrap_text(body, 19), fontsize=8.8, color="#334155", ha="left", va="bottom")
        if idx < len(steps) - 1:
            arrow_start = x + width
            arrow_end = arrow_start + gap - 0.004
            ax.add_patch(
                FancyArrowPatch(
                    (arrow_start, box_y + box_h * 0.52),
                    (arrow_end, box_y + box_h * 0.52),
                    arrowstyle="-|>",
                    mutation_scale=12,
                    lw=1.1,
                    color="#64748B",
                )
            )

    ax.text(0.05, 0.24, "核心输出：summary tables、主结果图、错误案例页、Grad-CAM / 特征图、注意力增强残差扩展实验。", fontsize=9.4, color="#475569", ha="left", va="center")
    ax.text(0.05, 0.16, "其中主 benchmark 保持四模型固定协议，新增解释性实验与 SE-ResNet18 受控扩展均单独导出。", fontsize=9.4, color="#475569", ha="left", va="center")

    output_path = figure_dir / "model_system_pipeline.png"
    _save_figure(fig, output_path)
    return output_path


def _plot_semantic_hit_rate_grouped(summary_by_model_dataset: pd.DataFrame, figure_dir: Path) -> Path:
    plt = _get_plt(interactive=False)
    dataset_names = summary_by_model_dataset["dataset"].dropna().unique().tolist()
    fig, axes = plt.subplots(1, max(1, len(dataset_names)), figsize=(8.2 * max(1, len(dataset_names)), 6))
    fig.patch.set_facecolor("#F3F7FB")
    axes = axes.flatten().tolist() if hasattr(axes, "flatten") else [axes]
    for axis, dataset_name in zip(axes, dataset_names):
        subset = summary_by_model_dataset[summary_by_model_dataset["dataset"] == dataset_name].copy()
        order = _ordered_models(subset["model_display_name"])
        subset = subset.set_index("model_display_name").reindex(order).reset_index()
        if subset.empty:
            axis.axis("off")
            continue
        x_positions = list(range(len(subset)))
        width = 0.34
        top1_colors = [MODEL_COLORS.get(model_name, "#4C78A8") for model_name in subset["model_display_name"]]
        top5_colors = [_lighten_color(color, 0.72) for color in top1_colors]
        top1_bars = axis.bar(
            [position - width / 2 for position in x_positions],
            subset["semantic_top1_hit_rate"],
            width=width,
            color=top1_colors,
            edgecolor="#F8FAFC",
            linewidth=1.2,
            zorder=3,
        )
        top5_bars = axis.bar(
            [position + width / 2 for position in x_positions],
            subset["semantic_top5_hit_rate"],
            width=width,
            color=top5_colors,
            edgecolor="#F8FAFC",
            linewidth=1.2,
            zorder=2,
        )
        max_score = float(subset[["semantic_top1_hit_rate", "semantic_top5_hit_rate"]].max().max())
        best_row = subset.sort_values(["semantic_top1_hit_rate", "semantic_top5_hit_rate"], ascending=[False, False]).iloc[0]
        best_idx = subset.index[subset["model_display_name"] == best_row["model_display_name"]].tolist()[0]
        _style_axis(axis, grid_axis="y")
        _add_panel_heading(
            axis,
            f"{dataset_name.upper()} 近似语义命中率对比",
            "同色成对柱：深色为 Top-1，浅色为 Top-5；直接标出数值与最佳模型。",
        )
        axis.set_xticks(x_positions)
        axis.set_xticklabels(subset["model_display_name"], rotation=12)
        axis.set_ylabel("命中率")
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.set_ylim(0.0, min(1.08, max(1.0, max_score + 0.22)))
        _label_bars(axis, top1_bars, values=subset["semantic_top1_hit_rate"].tolist())
        _label_bars(axis, top5_bars, values=subset["semantic_top5_hit_rate"].tolist())
        axis.annotate(
            f"Best Top-1: {best_row['model_display_name']}",
            xy=(best_idx - width / 2, float(best_row["semantic_top1_hit_rate"])),
            xytext=(best_idx + 0.05, min(1.02, max_score + 0.14)),
            textcoords="data",
            arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=1.1),
            fontsize=9.2,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec="#FDBA74"),
        )
        axis.text(0.02, 0.03, "实色 = Top-1  |  浅色 = Top-5", transform=axis.transAxes, fontsize=8.8, color="#64748B")
        _apply_card(fig, axis)
    for axis in axes[len(dataset_names):]:
        axis.axis("off")
    fig.tight_layout()
    output_path = figure_dir / "semantic_hit_rate_grouped.png"
    _save_figure(fig, output_path)
    return output_path


def _plot_latency_params_tradeoff(summary_by_model: pd.DataFrame, figure_dir: Path) -> Path:
    plt = _get_plt(interactive=False)
    fig, ax = plt.subplots(figsize=(9.5, 7))
    fig.patch.set_facecolor("#F3F7FB")
    _style_axis(ax, grid_axis="both")
    _add_panel_heading(
        ax,
        "速度 / 语义命中 / 参数量三维权衡",
        "横轴越左越快，纵轴越高越强，气泡越大参数量越大；虚线为整体中位线。",
    )
    if summary_by_model.empty:
        output_path = figure_dir / "latency_params_tradeoff.png"
        _save_figure(fig, output_path)
        return output_path
    latency_mid = float(summary_by_model["latency_ms"].median())
    score_mid = float(summary_by_model["semantic_top1_hit_rate"].median())
    ax.axvline(latency_mid, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=1)
    ax.axhline(score_mid, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=1)
    quadrant_labels = [
        (0.02, 0.96, "更快 / 更强"),
        (0.72, 0.96, "更慢 / 更强"),
        (0.02, 0.08, "更快 / 更弱"),
        (0.72, 0.08, "更慢 / 更弱"),
    ]
    for x, y, label in quadrant_labels:
        ax.text(x, y, label, transform=ax.transAxes, fontsize=8.8, color="#94A3B8", va="top")

    fastest = str(summary_by_model.sort_values(["latency_ms", "params_m"]).iloc[0]["model_display_name"])
    lightest = str(summary_by_model.sort_values(["params_m", "latency_ms"]).iloc[0]["model_display_name"])
    strongest = str(summary_by_model.sort_values(["semantic_top1_hit_rate", "semantic_top5_hit_rate"], ascending=[False, False]).iloc[0]["model_display_name"])
    balanced = _balance_model_name(summary_by_model)
    tags_by_model: Dict[str, List[str]] = {}
    for title, model_name in (("最快", fastest), ("最轻", lightest), ("最强", strongest), ("均衡", balanced)):
        tags_by_model.setdefault(model_name, []).append(title)

    max_params = float(summary_by_model["params_m"].max()) if not summary_by_model.empty else 1.0
    size_mapper = lambda params_m: 240 + (float(params_m) / max(max_params, 1.0)) * 1800
    for row in summary_by_model.itertuples():
        size = size_mapper(row.params_m)
        color = MODEL_COLORS.get(row.model_display_name, "#4C78A8")
        ax.scatter(row.latency_ms, row.semantic_top1_hit_rate, s=size, color=color, alpha=0.86, edgecolor="white", linewidth=1.5, zorder=4)
        ax.text(row.latency_ms + 0.10, row.semantic_top1_hit_rate - 0.012, row.model_display_name, fontsize=10.2, color="#0F172A", fontweight="bold")
        if row.model_display_name in tags_by_model:
            ax.annotate(
                " / ".join(tags_by_model[row.model_display_name]),
                xy=(row.latency_ms, row.semantic_top1_hit_rate),
                xytext=(12, 16),
                textcoords="offset points",
                fontsize=8.8,
                fontweight="bold",
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec="#FDBA74"),
                arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=1.0),
            )
    ax.set_xlabel("单张图像平均推理耗时 / ms")
    ax.set_ylabel("近似语义 Top-1 命中率")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(max(0.0, float(summary_by_model["semantic_top1_hit_rate"].min()) - 0.06), min(1.02, float(summary_by_model["semantic_top1_hit_rate"].max()) + 0.12))
    min_latency = float(summary_by_model["latency_ms"].min())
    max_latency = float(summary_by_model["latency_ms"].max())
    ax.set_xlim(max(0.0, min_latency - 0.7), max_latency + 1.25)
    bubble_values = sorted({float(summary_by_model["params_m"].min()), float(summary_by_model["params_m"].median()), float(summary_by_model["params_m"].max())})
    bubble_handles = [
        ax.scatter([], [], s=size_mapper(value), color="#CBD5E1", edgecolor="white", linewidth=1.0)
        for value in bubble_values
    ]
    legend = ax.legend(
        bubble_handles,
        [f"{value:.1f} M" for value in bubble_values],
        title="参数量",
        loc="lower right",
        frameon=False,
    )
    legend._legend_box.align = "left"
    _apply_card(fig, ax)
    output_path = figure_dir / "latency_params_tradeoff.png"
    _save_figure(fig, output_path)
    return output_path


def _plot_class_heatmap(summary_by_class: pd.DataFrame, dataset_name: str, figure_dir: Path) -> Path | None:
    plt = _get_plt(interactive=False)
    subset = summary_by_class[summary_by_class["dataset"] == dataset_name]
    if subset.empty:
        return None
    pivot_df = subset.pivot(index="gt_label", columns="model_display_name", values="semantic_top1_hit_rate")
    pivot_df = pivot_df.reindex(columns=_ordered_models(pivot_df.columns))
    ordered_classes = pivot_df.mean(axis=1).sort_values(ascending=False)
    pivot_df = pivot_df.loc[ordered_classes.index]
    easiest_class = pivot_df.index[0]
    hardest_class = pivot_df.index[-1]
    fig_height = max(5.8, len(pivot_df) * 0.52)
    fig, ax = plt.subplots(figsize=(10, fig_height))
    fig.patch.set_facecolor("#F3F7FB")
    heatmap = sns.heatmap(
        pivot_df,
        cmap=sns.color_palette("crest", as_cmap=True),
        vmin=0.0,
        vmax=1.0,
        linewidths=0.8,
        linecolor="white",
        annot=pivot_df.apply(lambda column: column.map(lambda value: f"{float(value):.0%}")),
        fmt="",
        cbar_kws={"label": "近似语义 Top-1 命中率"},
        ax=ax,
    )
    _add_panel_heading(
        ax,
        f"{dataset_name.upper()} 类别难度热力图",
        f"类别按平均 Top-1 命中率从高到低排序；最易 = {easiest_class}，最难 = {hardest_class}。",
    )
    ax.set_xlabel("模型")
    ax.set_ylabel("类别")
    for label in ax.get_yticklabels():
        if label.get_text() in {easiest_class, hardest_class}:
            label.set_fontweight("bold")
            label.set_color("#0F172A")
    heatmap.collections[0].colorbar.ax.tick_params(labelsize=9)
    _apply_card(fig, ax)
    output_path = figure_dir / f"class_heatmap_{dataset_name}.png"
    _save_figure(fig, output_path)
    return output_path


def _plot_agreement_heatmap(pairwise_agreement: pd.DataFrame, figure_dir: Path) -> Path:
    plt = _get_plt(interactive=False)
    subset = pairwise_agreement[pairwise_agreement["dataset"] == "all"].copy()
    pivot_df = subset.pivot(index="model_a", columns="model_b", values="top1_agreement_rate")
    pivot_df = pivot_df.reindex(index=MODEL_DISPLAY_ORDER, columns=MODEL_DISPLAY_ORDER)
    fig, ax = plt.subplots(figsize=(7.5, 6.6))
    fig.patch.set_facecolor("#F3F7FB")
    annot = pivot_df.apply(lambda column: column.map(lambda value: "" if pd.isna(value) else f"{float(value):.0%}"))
    heatmap = sns.heatmap(
        pivot_df,
        cmap=sns.light_palette("#0F766E", as_cmap=True),
        vmin=0.0,
        vmax=1.0,
        annot=annot,
        fmt="",
        square=True,
        linewidths=0.8,
        linecolor="#F8FAFC",
        cbar_kws={"label": "一致率"},
        ax=ax,
    )
    off_diag = subset[subset["model_a"] != subset["model_b"]].copy()
    if not off_diag.empty:
        best_pair = off_diag.sort_values("top1_agreement_rate", ascending=False).iloc[0]
        best_row = MODEL_DISPLAY_ORDER.index(best_pair["model_a"])
        best_col = MODEL_DISPLAY_ORDER.index(best_pair["model_b"])
        ax.add_patch(Rectangle((best_col, best_row), 1, 1, fill=False, ec="#F97316", lw=3))
        subtitle = f"最高非对角一致对：{best_pair['model_a']} × {best_pair['model_b']} = {float(best_pair['top1_agreement_rate']):.1%}"
    else:
        subtitle = "颜色越深表示两模型的 Top-1 预测越一致。"
    _add_panel_heading(ax, "模型两两 Top-1 一致性矩阵", subtitle)
    ax.set_xlabel("模型 B")
    ax.set_ylabel("模型 A")
    heatmap.collections[0].colorbar.ax.tick_params(labelsize=9)
    _apply_card(fig, ax)
    output_path = figure_dir / "agreement_heatmap.png"
    _save_figure(fig, output_path)
    return output_path


def _plot_confidence_boxplot(results_df: pd.DataFrame, figure_dir: Path) -> Path:
    plt = _get_plt(interactive=False)
    plot_df = results_df.copy()
    plot_df["outcome"] = plot_df["semantic_top1_hit"].map({1: "Top-1命中", 0: "Top-1未命中"})
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    fig.patch.set_facecolor("#F3F7FB")
    order = [model for model in MODEL_DISPLAY_ORDER if model in plot_df["model_display_name"].tolist()]
    outcome_order = [item for item in ["Top-1命中", "Top-1未命中"] if item in plot_df["outcome"].tolist()]
    palette = {"Top-1命中": "#0F766E", "Top-1未命中": "#EA580C"}
    axes = axes.flatten().tolist()
    for axis, model_name in zip(axes, order):
        subset = plot_df[plot_df["model_display_name"] == model_name].copy()
        _style_axis(axis, grid_axis="y")
        sns.violinplot(
            data=subset,
            x="outcome",
            y="top1_score",
            hue="outcome",
            order=outcome_order,
            hue_order=outcome_order,
            palette=palette,
            cut=0,
            inner=None,
            linewidth=0,
            saturation=0.95,
            dodge=False,
            legend=False,
            ax=axis,
        )
        sns.boxplot(
            data=subset,
            x="outcome",
            y="top1_score",
            order=outcome_order,
            width=0.24,
            showcaps=True,
            boxprops={"facecolor": "#FFFFFF", "edgecolor": "#334155", "linewidth": 1.0, "zorder": 4},
            medianprops={"color": "#0F172A", "linewidth": 1.5},
            whiskerprops={"color": "#334155", "linewidth": 1.0},
            capprops={"color": "#334155", "linewidth": 1.0},
            flierprops={"marker": "", "markersize": 0},
            ax=axis,
        )
        counts = subset.groupby("outcome", observed=True)["sample_id"].count().to_dict()
        _add_panel_heading(axis, model_name, f"命中 n={counts.get('Top-1命中', 0)} | 未命中 n={counts.get('Top-1未命中', 0)}")
        axis.set_xlabel("")
        axis.set_ylabel("Top-1 置信度")
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.set_ylim(0.0, 1.02)
        _apply_card(fig, axis, pad=0.006)
    for axis in axes[len(order):]:
        axis.axis("off")
    fig.suptitle("命中 / 未命中样本的 Top-1 置信度分布", fontsize=17, fontweight="bold", color="#0F172A", y=0.98)
    fig.text(0.5, 0.94, "每个模型独立成 panel，保留分布形状与箱线中位数，便于横向比较稳定性。", ha="center", fontsize=10, color="#64748B")
    output_path = figure_dir / "confidence_boxplot.png"
    _save_figure(fig, output_path)
    return output_path


def _plot_margin_distribution(results_df: pd.DataFrame, figure_dir: Path) -> Path:
    plt = _get_plt(interactive=False)
    plot_df = results_df.copy()
    plot_df["outcome"] = plot_df["semantic_top1_hit"].map({1: "Top-1命中", 0: "Top-1未命中"})
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    fig.patch.set_facecolor("#F3F7FB")
    order = [model for model in MODEL_DISPLAY_ORDER if model in plot_df["model_display_name"].tolist()]
    palette = {"Top-1命中": "#0F766E", "Top-1未命中": "#EA580C"}
    axes = axes.flatten().tolist()
    for axis, model_name in zip(axes, order):
        subset = plot_df[plot_df["model_display_name"] == model_name].copy()
        _style_axis(axis, grid_axis="both")
        for outcome in ("Top-1命中", "Top-1未命中"):
            outcome_values = subset[subset["outcome"] == outcome]["confidence_gap"].dropna()
            if outcome_values.empty:
                continue
            color = palette[outcome]
            if len(outcome_values) >= 2 and float(outcome_values.nunique()) > 1:
                sns.kdeplot(
                    outcome_values,
                    fill=True,
                    alpha=0.18,
                    linewidth=2.0,
                    color=color,
                    ax=axis,
                    label=outcome,
                )
            else:
                axis.axvline(float(outcome_values.iloc[0]), color=color, linewidth=2.0, label=outcome)
            axis.axvline(float(outcome_values.mean()), color=color, linestyle="--", linewidth=1.2, alpha=0.9)
        _add_panel_heading(axis, model_name, "实线密度 + 虚线均值，观察 hit/miss 的置信间隔分离度。")
        axis.set_xlabel("Confidence Gap")
        axis.set_ylabel("密度")
        axis.set_xlim(0.0, min(1.0, float(plot_df["confidence_gap"].max()) + 0.05))
        _apply_card(fig, axis, pad=0.006)
    for axis in axes[len(order):]:
        axis.axis("off")
    legend_handles = [
        Line2D([0], [0], color=palette["Top-1命中"], lw=2.6, label="Top-1命中"),
        Line2D([0], [0], color=palette["Top-1未命中"], lw=2.6, label="Top-1未命中"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.95))
    fig.suptitle("Top-1 / Top-2 置信间隔分布", fontsize=17, fontweight="bold", color="#0F172A", y=0.99)
    output_path = figure_dir / "margin_distribution.png"
    _save_figure(fig, output_path)
    return output_path


def _plot_model_ranking_lollipop(summary_by_model: pd.DataFrame, figure_dir: Path) -> Path:
    plt = _get_plt(interactive=False)
    metrics = [
        ("latency_rank", "速度排名（越低越快）", lambda row: f"{row.latency_ms:.2f} ms"),
        ("params_rank", "参数量排名（越低越轻）", lambda row: f"{row.params_m:.2f} M"),
        ("semantic_rank", "语义 Top-1 排名（越低越好）", lambda row: f"{row.semantic_top1_hit_rate:.1%}"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.patch.set_facecolor("#F3F7FB")
    for axis, (metric_key, metric_title, formatter) in zip(axes, metrics):
        subset = summary_by_model.sort_values(metric_key)
        y_pos = list(range(len(subset)))
        _style_axis(axis, grid_axis="x")
        _add_panel_heading(axis, metric_title, "圆点内数字就是 rank，右侧直接显示模型与原始指标。")
        axis.hlines(y=y_pos, xmin=1, xmax=subset[metric_key], color="#CBD5E1", linewidth=2.4, zorder=1)
        for y, row in zip(y_pos, subset.itertuples()):
            color = MODEL_COLORS.get(row.model_display_name, "#4C78A8")
            axis.scatter(row.__getattribute__(metric_key), y, s=520, c=color, edgecolor="white", linewidth=2.0, zorder=3)
            axis.text(row.__getattribute__(metric_key), y, str(int(row.__getattribute__(metric_key))), ha="center", va="center", color="white", fontsize=11, fontweight="bold", zorder=4)
            axis.text(row.__getattribute__(metric_key) + 0.28, y, f"{row.model_display_name}  ·  {formatter(row)}", fontsize=9.6, color="#0F172A", va="center")
        axis.set_yticks(y_pos)
        axis.set_yticklabels([""] * len(y_pos))
        axis.set_xticks(range(1, len(subset) + 1))
        axis.set_xlim(0.8, len(subset) + 1.55)
        axis.set_xlabel("排名")
        axis.invert_yaxis()
        _apply_card(fig, axis, pad=0.006)
    fig.suptitle("模型多指标排名总览", fontsize=17, fontweight="bold", color="#0F172A", y=0.98)
    fig.tight_layout()
    output_path = figure_dir / "model_ranking_lollipop.png"
    _save_figure(fig, output_path)
    return output_path


def _plot_dataset_comparison_panel(summary_by_model_dataset: pd.DataFrame, figure_dir: Path) -> Path:
    plt = _get_plt(interactive=False)
    datasets = summary_by_model_dataset["dataset"].dropna().unique().tolist()
    preferred_order = [name for name in ("caltech101", "stl10") if name in datasets]
    datasets = preferred_order if preferred_order else datasets
    if len(datasets) < 2:
        fig, ax = plt.subplots(figsize=(9.5, 6))
        fig.patch.set_facecolor("#F3F7FB")
        subset = summary_by_model_dataset.copy()
        order = _ordered_models(subset["model_display_name"])
        subset = subset.set_index("model_display_name").reindex(order).reset_index()
        x_positions = list(range(len(subset)))
        width = 0.34
        top1 = ax.bar([position - width / 2 for position in x_positions], subset["semantic_top1_hit_rate"], width=width, color=[MODEL_COLORS.get(model_name, "#4C78A8") for model_name in subset["model_display_name"]])
        top5 = ax.bar([position + width / 2 for position in x_positions], subset["semantic_top5_hit_rate"], width=width, color=[_lighten_color(MODEL_COLORS.get(model_name, "#4C78A8"), 0.72) for model_name in subset["model_display_name"]])
        _style_axis(ax, grid_axis="y")
        _add_panel_heading(ax, "单数据集命中率面板", "当前只包含一个数据集，因此回退为成对柱状对照。")
        ax.set_xticks(x_positions)
        ax.set_xticklabels(subset["model_display_name"], rotation=12)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylim(0.0, 1.0)
        _label_bars(ax, top1, values=subset["semantic_top1_hit_rate"].tolist())
        _label_bars(ax, top5, values=subset["semantic_top5_hit_rate"].tolist())
        _apply_card(fig, ax)
        fig.tight_layout()
        output_path = figure_dir / "dataset_comparison_panel.png"
        _save_figure(fig, output_path)
        return output_path

    metrics = [
        ("semantic_top1_hit_rate", "Top-1 跨数据集差值"),
        ("semantic_top5_hit_rate", "Top-5 跨数据集差值"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    fig.patch.set_facecolor("#F3F7FB")
    order = _ordered_models(summary_by_model_dataset["model_display_name"])
    for axis, (metric_key, title) in zip(axes, metrics):
        pivot_df = summary_by_model_dataset.pivot(index="model_display_name", columns="dataset", values=metric_key)
        pivot_df = pivot_df.reindex(order)
        _style_axis(axis, grid_axis="both")
        _add_panel_heading(axis, title, f"左点 {datasets[0].upper()}，右点 {datasets[1].upper()}；右侧直接标差值。")
        y_positions = list(range(len(pivot_df.index)))
        for y, model_name in zip(y_positions, pivot_df.index):
            left_value = float(pivot_df.loc[model_name, datasets[0]])
            right_value = float(pivot_df.loc[model_name, datasets[1]])
            axis.hlines(y=y, xmin=min(left_value, right_value), xmax=max(left_value, right_value), color="#CBD5E1", linewidth=2.4, zorder=1)
            axis.scatter(left_value, y, s=170, color=DATASET_COLORS.get(datasets[0], "#4C78A8"), edgecolor="white", linewidth=1.5, zorder=3)
            axis.scatter(right_value, y, s=170, color=DATASET_COLORS.get(datasets[1], "#E45756"), edgecolor="white", linewidth=1.5, zorder=3)
            axis.text(max(left_value, right_value) + 0.018, y, f"{right_value - left_value:+.1%}", va="center", fontsize=9.4, color="#0F172A", fontweight="bold")
        axis.set_yticks(y_positions)
        axis.set_yticklabels(pivot_df.index)
        axis.set_xlabel("命中率")
        axis.xaxis.set_major_formatter(PercentFormatter(1.0))
        axis.set_xlim(max(0.0, float(pivot_df.min().min()) - 0.05), min(1.0, float(pivot_df.max().max()) + 0.15))
        _apply_card(fig, axis)
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=DATASET_COLORS.get(datasets[0], "#4C78A8"), markersize=10, label=datasets[0].upper()),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=DATASET_COLORS.get(datasets[1], "#E45756"), markersize=10, label=datasets[1].upper()),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.97))
    fig.tight_layout()
    output_path = figure_dir / "dataset_comparison_panel.png"
    _save_figure(fig, output_path)
    return output_path


def save_case_figures(
    casebook_df: pd.DataFrame,
    results_df: pd.DataFrame,
    dataset_images: Dict[tuple[str, int], tuple[object, str]],
    output_dir: Path,
    figure_dpi: int = 220,
) -> Dict[str, List[Dict[str, object]]]:
    configure_paper_theme(figure_dpi)
    output_dir = ensure_dir(output_dir)
    outputs = {"correct": [], "errors": [], "disagreements": []}
    if casebook_df.empty:
        return outputs

    for row in casebook_df.itertuples():
        image, gt_label = dataset_images[(row.dataset, int(row.sample_id))]
        sample_df = results_df[(results_df["dataset"] == row.dataset) & (results_df["sample_id"] == int(row.sample_id))].copy()
        output_path = output_dir / f"{row.case_type}_{row.dataset}_{row.sample_id}.png"
        _plot_case_page(
            image=image,
            gt_label=gt_label,
            sample_df=sample_df,
            case_row=row,
            output_path=output_path,
        )
        outputs[row.case_type].append(
            {
                "dataset": row.dataset,
                "sample_id": int(row.sample_id),
                "figure_path": output_path,
                "gt_label": gt_label,
            }
        )
    return outputs


def _plot_case_page(image, gt_label: str, sample_df: pd.DataFrame, case_row, output_path: Path) -> None:
    plt = _get_plt(interactive=False)
    fig = plt.figure(figsize=(16, 10))
    grid = fig.add_gridspec(3, 3, width_ratios=[1.05, 1.0, 1.0], height_ratios=[0.45, 1.0, 1.0], wspace=0.30, hspace=0.38)

    title_axis = fig.add_subplot(grid[0, :])
    title_axis.axis("off")
    title_text = (
        f"{case_row.case_type.upper()} | {case_row.dataset.upper()} | sample_id={case_row.sample_id} | GT={gt_label}\n"
        f"{case_row.selection_reason}  {case_row.analysis_note}"
    )
    title_axis.text(
        0.01,
        0.85,
        title_text,
        ha="left",
        va="top",
        fontsize=14,
        fontweight="bold",
    )
    if getattr(case_row, "error_tags", ""):
        title_axis.text(
            0.01,
            0.25,
            f"误差线索：{case_row.error_tags}",
            ha="left",
            va="top",
            fontsize=11,
            bbox=dict(boxstyle="round,pad=0.35", fc="#FFF6E5", ec="#D9B45A"),
        )

    image_axis = fig.add_subplot(grid[1:, 0])
    image_axis.imshow(image)
    image_axis.set_title("原始图像", fontsize=13)
    image_axis.axis("off")

    model_axes = [
        fig.add_subplot(grid[1, 1]),
        fig.add_subplot(grid[1, 2]),
        fig.add_subplot(grid[2, 1]),
        fig.add_subplot(grid[2, 2]),
    ]
    for axis, (_, sample_row) in zip(model_axes, sample_df.sort_values("model_display_name").iterrows()):
        top5_df = _top5_dataframe(sample_row).iloc[::-1]
        axis.barh(
            top5_df["label"],
            top5_df["score"],
            color=MODEL_COLORS.get(sample_row["model_display_name"], "#4C78A8"),
            alpha=0.92,
        )
        axis.set_xlim(0.0, 1.0)
        axis.set_title(
            f"{sample_row['model_display_name']} | {_outcome_label(sample_row)}\n"
            f"Top-1={sample_row['top1_label']} ({sample_row['top1_score']:.3f})",
            fontsize=10,
        )
        axis.set_xlabel("置信度")
        axis.tick_params(axis="y", labelsize=8)
        axis.tick_params(axis="x", labelsize=8)

    _save_figure(fig, output_path)


def save_model_infographics(
    summary_by_model: pd.DataFrame,
    model_profile: pd.DataFrame,
    output_dir: Path,
    figure_dpi: int = 220,
    architecture_figure_backend: str = "local",
) -> Dict[str, Path]:
    configure_paper_theme(figure_dpi)
    output_dir = ensure_dir(output_dir)
    output_paths: Dict[str, Path] = {}
    profile_with_metrics = model_profile.merge(
        summary_by_model[["model", "semantic_top1_hit_rate", "semantic_top5_hit_rate"]],
        on="model",
        how="left",
    )

    for row in profile_with_metrics.itertuples():
        profile = MODEL_ARCHITECTURES[row.model]
        output_path = output_dir / f"{row.model}_infographic.png"
        used_skill = False
        if architecture_figure_backend == "skill":
            used_skill = _generate_model_infographic_with_skill(profile, row, output_path)
        if not used_skill:
            _plot_model_infographic(profile, row, output_path)
        output_paths[row.model] = output_path

    comparison_path = output_dir / "model_architecture_comparison.png"
    used_skill = False
    if architecture_figure_backend == "skill":
        used_skill = _generate_architecture_comparison_with_skill(summary_by_model, profile_with_metrics, comparison_path)
    if not used_skill:
        _plot_architecture_comparison(summary_by_model, profile_with_metrics, comparison_path)
    output_paths["comparison"] = comparison_path
    return output_paths


def _run_skill_command(command: List[str]) -> tuple[bool, str]:
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace")
    except Exception as exc:
        return False, str(exc)
    message = (result.stderr or result.stdout or "").strip()
    return result.returncode == 0, message


def _build_model_schematic_prompt(profile, profile_row) -> str:
    stage_summary = "；".join(
        [
            f"{stage.name}: {stage.operator}，{stage.channels_or_width}，输出 {stage.output_shape}"
            for stage in profile.stages
        ]
    )
    return (
        f"为 {profile_row.model_display_name} 绘制学术海报风神经网络结构图。"
        f"模型家族是 {profile.family}，输入尺寸 {profile.input_resolution}。"
        f"主干 stage 流程为：{stage_summary}。"
        f"需要清晰表现关键原语 {_core_operator(profile_row.model)} 和模型定位 {_model_role(profile_row.model)}。"
        f"图中必须包含四个核心指标卡片：Params {profile_row.params_m:.2f}M，Latency {profile_row.latency_ms:.2f} ± {profile_row.latency_std_ms:.2f} ms，"
        f"Approx Semantic Top-1 {_format_rate(profile_row.semantic_top1_hit_rate)}，Approx Semantic Top-5 {_format_rate(profile_row.semantic_top5_hit_rate)}。"
        f"保留一句 takeaway：{profile.takeaway}。"
        "整体采用白底、高对比、海报级留白、极简文字，不要长段说明，不要 figure 编号，不要生成与指标无关的装饰。"
    )


def _build_architecture_comparison_prompt(summary_by_model: pd.DataFrame, profile_with_metrics: pd.DataFrame) -> str:
    fastest = str(summary_by_model.sort_values(["latency_ms", "params_m"]).iloc[0]["model_display_name"]) if not summary_by_model.empty else "N/A"
    lightest = str(summary_by_model.sort_values(["params_m", "latency_ms"]).iloc[0]["model_display_name"]) if not summary_by_model.empty else "N/A"
    strongest = str(summary_by_model.sort_values(["semantic_top1_hit_rate", "semantic_top5_hit_rate"], ascending=[False, False]).iloc[0]["model_display_name"]) if not summary_by_model.empty else "N/A"
    balanced = _balance_model_name(summary_by_model)
    model_lines = []
    for row in profile_with_metrics.sort_values("model_display_name", key=lambda series: series.map({name: idx for idx, name in enumerate(MODEL_DISPLAY_ORDER)})).itertuples():
        profile = MODEL_ARCHITECTURES[row.model]
        model_lines.append(
            f"{row.model_display_name}: {profile.family}, key operator {_core_operator(row.model)}, "
            f"Params {row.params_m:.2f}M, Latency {row.latency_ms:.2f}ms, Top-1 {_format_rate(row.semantic_top1_hit_rate)}, "
            f"Top-5 {_format_rate(row.semantic_top5_hit_rate)}, role {_model_role(row.model)}"
        )
    return (
        "制作一张四种预训练图像分类网络的学术海报风对照信息图。"
        "版式要求：四个模型横向或纵向并列，每个模型有精简结构缩略图、关键指标和一句定位说明；"
        "同时有共享的 trade-off 总结区域。"
        f"模型信息如下：{'；'.join(model_lines)}。"
        f"trade-off 结论必须明确：最快是 {fastest}，最轻是 {lightest}，语义最强是 {strongest}，最均衡是 {balanced}。"
        "整体风格要清爽、适合课程答辩海报、文字尽量短、不要 figure 编号，不要长表格截图感。"
    )


def _generate_model_infographic_with_skill(profile, profile_row, output_path: Path) -> bool:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    script_path = _skill_script_path("scientific-schematics", "generate_schematic.py")
    if not api_key:
        print(f"[visual] 未检测到 OPENROUTER_API_KEY，{profile_row.model_display_name} 结构图回退到 local。")
        return False
    if not script_path.exists():
        print(f"[visual] 未找到 scientific-schematics 脚本：{script_path}，回退到 local。")
        return False
    command = [
        sys.executable,
        str(script_path),
        _build_model_schematic_prompt(profile, profile_row),
        "-o",
        str(output_path),
        "--doc-type",
        "report",
    ]
    success, message = _run_skill_command(command)
    if not success:
        print(f"[visual] {profile_row.model_display_name} skill 结构图生成失败，回退到 local：{message}")
    return success


def _generate_architecture_comparison_with_skill(summary_by_model: pd.DataFrame, profile_with_metrics: pd.DataFrame, output_path: Path) -> bool:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    script_path = _skill_script_path("infographics", "generate_infographic.py")
    if not api_key:
        print("[visual] 未检测到 OPENROUTER_API_KEY，总对照信息图回退到 local。")
        return False
    if not script_path.exists():
        print(f"[visual] 未找到 infographics 脚本：{script_path}，回退到 local。")
        return False
    command = [
        sys.executable,
        str(script_path),
        _build_architecture_comparison_prompt(summary_by_model, profile_with_metrics),
        "-o",
        str(output_path),
        "--type",
        "comparison",
        "--style",
        "education",
        "--palette",
        "wong",
        "--doc-type",
        "report",
    ]
    success, message = _run_skill_command(command)
    if not success:
        print(f"[visual] 架构总对照信息图生成失败，回退到 local：{message}")
    return success


def _wrap_text(text: str, width: int) -> str:
    return fill(str(text), width=max(10, width), break_long_words=False, break_on_hyphens=False)


def _lighten_color(color: str, amount: float = 0.82) -> str:
    red, green, blue = mcolors.to_rgb(color)
    return mcolors.to_hex(tuple(channel + (1.0 - channel) * amount for channel in (red, green, blue)))


def _darken_color(color: str, amount: float = 0.18) -> str:
    red, green, blue = mcolors.to_rgb(color)
    return mcolors.to_hex(tuple(max(0.0, channel * (1.0 - amount)) for channel in (red, green, blue)))


def _panel_box(ax, x: float, y: float, width: float, height: float, fc: str, ec: str, lw: float = 1.0, radius: float = 0.02):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        fc=fc,
        ec=ec,
        lw=lw,
    )
    ax.add_patch(patch)
    return patch


def _format_rate(value) -> str:
    return "N/A" if pd.isna(value) else f"{float(value):.1%}"


def _stage_fill(stage, color: str) -> str:
    amount_map = {"stem": 0.80, "stage": 0.88, "transition": 0.91, "head": 0.94}
    return _lighten_color(color, amount_map.get(stage.stage_type, 0.88))


def _stage_badge_text(stage) -> str:
    badge_map = {"residual": "Res", "inverted_residual": "IR", "depthwise": "DW", "main": ""}
    return badge_map.get(stage.special_path, stage.special_path[:3].upper())


def _stage_short_name(stage_name: str) -> str:
    short_name = stage_name
    for source, target in (("Stage ", "S"), ("Block ", "B"), ("Bneck ", "IR")):
        short_name = short_name.replace(source, target)
    return short_name


def _core_operator(model_key: str) -> str:
    return {
        "alexnet": "Large-k Conv",
        "vgg16": "3×3 Stack",
        "resnet18": "Residual Block",
        "mobilenet_v2": "DW + IR Bottleneck",
    }.get(model_key, "CNN Block")


def _model_role(model_key: str) -> str:
    return {
        "alexnet": "Classic baseline",
        "vgg16": "Deep plain CNN",
        "resnet18": "Balanced residual",
        "mobilenet_v2": "Mobile deployment",
    }.get(model_key, "CNN baseline")


def _draw_metric_card(ax, x: float, y: float, width: float, height: float, title: str, value: str, color: str) -> None:
    _panel_box(ax, x, y, width, height, fc="#FFFFFF", ec=_lighten_color(color, 0.45), lw=1.0, radius=0.018)
    ax.add_patch(Rectangle((x, y + height - 0.012), width, 0.012, color=color, lw=0))
    ax.text(x + 0.012, y + height - 0.022, title, fontsize=8.5, color="#5A6473", ha="left", va="top")
    wrapped_value = _wrap_text(value, 15)
    value_fontsize = 11 if "\n" not in wrapped_value and len(wrapped_value) <= 16 else 10
    ax.text(x + 0.012, y + height * 0.28, wrapped_value, fontsize=value_fontsize, fontweight="bold", color="#1F2937", ha="left", va="bottom", linespacing=1.12)


def _draw_stage_box(ax, stage, x: float, y: float, width: float, height: float, color: str) -> None:
    face_color = _stage_fill(stage, color)
    edge_color = _darken_color(color, 0.05)
    _panel_box(ax, x, y, width, height, fc=face_color, ec=edge_color, lw=1.1, radius=0.015)
    ax.add_patch(Rectangle((x, y + height - 0.04), width, 0.04, color=_darken_color(color, 0.02), lw=0))
    ax.text(x + 0.008, y + height - 0.012, stage.name, fontsize=8.6, color="white", ha="left", va="top", fontweight="bold")

    badge = _stage_badge_text(stage)
    if badge:
        badge_width = min(0.04, width * 0.28)
        _panel_box(ax, x + width - badge_width - 0.008, y + height - 0.033, badge_width, 0.020, fc="white", ec="white", lw=0.0, radius=0.01)
        ax.text(x + width - badge_width / 2 - 0.008, y + height - 0.023, badge, fontsize=6.8, color=_darken_color(color, 0.18), ha="center", va="center", fontweight="bold")

    text_width = 12 if width >= 0.1 else 10
    note_width = 14 if width >= 0.1 else 10
    body_lines = [
        stage.stage_label,
        f"{stage.blocks} | {stage.channels_or_width}",
        _wrap_text(stage.operator, text_width),
        f"Out {stage.output_shape}",
        f"Down {stage.stride_or_downsample}",
    ]
    ax.text(
        x + 0.008,
        y + height - 0.052,
        "\n".join(body_lines),
        fontsize=7.8 if width >= 0.1 else 6.8,
        color="#1F2937",
        ha="left",
        va="top",
        linespacing=1.22,
    )
    if width >= 0.095:
        ax.text(x + 0.008, y + 0.016, _wrap_text(stage.visual_note, note_width), fontsize=6.5 if width >= 0.1 else 5.8, color="#516071", ha="left", va="bottom")


def _draw_bullets(ax, items: List[str], x: float, y: float, width: int, line_height: float, fontsize: float, color: str) -> float:
    current_y = y
    for item in items:
        wrapped = _wrap_text(f"- {item}", width)
        ax.text(x, current_y, wrapped, fontsize=fontsize, color=color, ha="left", va="top", linespacing=1.24)
        current_y -= line_height * (wrapped.count("\n") + 1)
    return current_y


def _draw_primitive_panel(ax, model_key: str, x: float, y: float, width: float, height: float, color: str) -> None:
    _panel_box(ax, x, y, width, height, fc="#FFFFFF", ec=_lighten_color(color, 0.40), lw=1.0, radius=0.02)
    ax.text(x + 0.015, y + height - 0.025, "Primitive / 关键结构原语", fontsize=10.5, fontweight="bold", color="#1F2937", ha="left", va="top")
    ax.text(x + 0.015, y + height - 0.055, "Operator motif visible in the main backbone", fontsize=8.4, color="#6B7280", ha="left", va="top")

    if model_key == "resnet18":
        main_y = y + height * 0.43
        left_x = x + 0.03
        block_w = width * 0.22
        block_h = height * 0.14
        for idx, label in enumerate(("3×3 Conv", "3×3 Conv")):
            cur_x = left_x + idx * (block_w + 0.03)
            _panel_box(ax, cur_x, main_y, block_w, block_h, fc=_lighten_color(color, 0.85), ec=color, lw=1.0, radius=0.012)
            ax.text(cur_x + block_w / 2, main_y + block_h / 2, label, fontsize=8.0, ha="center", va="center", color="#243446")
            if idx == 0:
                ax.add_patch(FancyArrowPatch((cur_x + block_w, main_y + block_h / 2), (cur_x + block_w + 0.024, main_y + block_h / 2), arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#4B5563"))
        add_x = x + width * 0.77
        add_y = main_y + block_h / 2
        ax.add_patch(FancyArrowPatch((left_x - 0.012, add_y), (add_x - 0.03, add_y), arrowstyle="-|>", mutation_scale=12, lw=1.0, color="#4B5563"))
        ax.add_patch(FancyArrowPatch((left_x - 0.005, add_y + 0.01), (add_x - 0.03, add_y + 0.13), connectionstyle="arc3,rad=0.35", arrowstyle="-|>", mutation_scale=12, lw=1.2, color=color))
        ax.text(add_x - 0.018, add_y + 0.10, "identity / projection skip", fontsize=7.2, color=color, ha="right")
        _panel_box(ax, add_x - 0.02, main_y + 0.01, 0.04, 0.06, fc="#FFFFFF", ec=color, lw=1.0, radius=0.012)
        ax.text(add_x, main_y + 0.04, "+", fontsize=13, fontweight="bold", color=color, ha="center", va="center")
        ax.text(x + 0.02, y + 0.05, "Residual branch reuses features while the main path learns residual corrections.", fontsize=8.0, color="#516071", ha="left", va="bottom", wrap=True)
        return

    if model_key == "mobilenet_v2":
        block_y = y + height * 0.42
        block_h = height * 0.14
        node_widths = [width * 0.17, width * 0.19, width * 0.17]
        labels = ("1×1 Expand", "DW 3×3", "1×1 Project")
        node_x = x + 0.03
        centers = []
        for idx, (node_width, label) in enumerate(zip(node_widths, labels)):
            fill_color = _lighten_color(color, 0.84 if idx != 1 else 0.74)
            _panel_box(ax, node_x, block_y, node_width, block_h, fc=fill_color, ec=color, lw=1.0, radius=0.012)
            ax.text(node_x + node_width / 2, block_y + block_h / 2, label, fontsize=7.7, ha="center", va="center", color="#243446")
            centers.append((node_x + node_width / 2, block_y + block_h / 2))
            if idx < len(labels) - 1:
                ax.add_patch(FancyArrowPatch((node_x + node_width, block_y + block_h / 2), (node_x + node_width + 0.02, block_y + block_h / 2), arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#4B5563"))
            node_x += node_width + 0.03
        ax.add_patch(FancyArrowPatch((centers[0][0] - 0.08, block_y + block_h / 2 + 0.02), (centers[-1][0], block_y + block_h / 2 + 0.12), connectionstyle="arc3,rad=0.35", arrowstyle="-|>", mutation_scale=12, lw=1.2, color=color))
        ax.text(x + 0.035, block_y + block_h + 0.075, "inverted residual shortcut", fontsize=7.2, color=color, ha="left")
        ax.text(x + 0.02, y + 0.05, "Expansion restores channel capacity; depthwise convolution lowers cost; linear projection preserves bottlenecks.", fontsize=8.0, color="#516071", ha="left", va="bottom", wrap=True)
        return

    if model_key == "vgg16":
        stack_y = y + height * 0.40
        stack_h = height * 0.11
        x_cursor = x + 0.03
        for idx, repeat in enumerate((2, 2, 3, 3)):
            block_w = width * (0.12 + 0.02 * min(repeat, 3))
            _panel_box(ax, x_cursor, stack_y, block_w, stack_h, fc=_lighten_color(color, 0.86), ec=color, lw=1.0, radius=0.012)
            ax.text(x_cursor + block_w / 2, stack_y + stack_h / 2, f"3×3 Conv ×{repeat}", fontsize=7.8, ha="center", va="center", color="#243446")
            if idx < 3:
                ax.add_patch(FancyArrowPatch((x_cursor + block_w, stack_y + stack_h / 2), (x_cursor + block_w + 0.022, stack_y + stack_h / 2), arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#4B5563"))
            x_cursor += block_w + 0.03
        ax.text(x + 0.02, y + 0.05, "Uniform 3×3 stacking grows receptive fields with consistent operators and strong regularity.", fontsize=8.0, color="#516071", ha="left", va="bottom", wrap=True)
        return

    stage_y = y + height * 0.40
    left_w = width * 0.26
    mid_w = width * 0.18
    right_w = width * 0.34
    _panel_box(ax, x + 0.03, stage_y, left_w, height * 0.12, fc=_lighten_color(color, 0.82), ec=color, lw=1.0, radius=0.012)
    _panel_box(ax, x + 0.03 + left_w + 0.03, stage_y, mid_w, height * 0.10, fc=_lighten_color(color, 0.89), ec=color, lw=1.0, radius=0.012)
    _panel_box(ax, x + 0.03 + left_w + mid_w + 0.06, stage_y - 0.01, right_w, height * 0.16, fc=_lighten_color(color, 0.93), ec=color, lw=1.0, radius=0.012)
    ax.text(x + 0.03 + left_w / 2, stage_y + height * 0.06, "11×11 large-k Conv", fontsize=8.0, ha="center", va="center", color="#243446")
    ax.text(x + 0.03 + left_w + 0.03 + mid_w / 2, stage_y + height * 0.05, "Pool", fontsize=8.0, ha="center", va="center", color="#243446")
    ax.text(x + 0.03 + left_w + mid_w + 0.06 + right_w / 2, stage_y + height * 0.06, "FC 4096 → 4096 → 1000", fontsize=7.8, ha="center", va="center", color="#243446")
    ax.add_patch(FancyArrowPatch((x + 0.03 + left_w, stage_y + height * 0.06), (x + 0.03 + left_w + 0.024, stage_y + height * 0.06), arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#4B5563"))
    ax.add_patch(FancyArrowPatch((x + 0.03 + left_w + 0.03 + mid_w, stage_y + height * 0.05), (x + 0.03 + left_w + mid_w + 0.054, stage_y + height * 0.05), arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#4B5563"))
    ax.text(x + 0.02, y + 0.05, "AlexNet emphasizes aggressive early downsampling and shifts much of the capacity into the dense classifier.", fontsize=8.0, color="#516071", ha="left", va="bottom", wrap=True)

def _plot_model_infographic(profile, profile_row, output_path: Path) -> None:
    plt = _get_plt(interactive=False)
    fig, ax = plt.subplots(figsize=(15.5, 8.8))
    fig.patch.set_facecolor("#F3F7FB")
    ax.axis("off")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    color = MODEL_COLORS.get(profile_row.model_display_name, "#4C78A8")
    border_color = _lighten_color(color, 0.38)
    accent_fill = _lighten_color(color, 0.93)

    _panel_box(ax, 0.015, 0.02, 0.97, 0.96, fc="#FFFFFF", ec="#D9E2EC", lw=1.2, radius=0.025)
    ax.add_patch(Rectangle((0.02, 0.965), 0.96, 0.008, color=color, lw=0))

    ax.text(0.04, 0.945, f"{profile_row.model_display_name} 结构画像", fontsize=20, fontweight="bold", color="#111827", ha="left", va="top")
    ax.text(0.04, 0.905, f"{profile.family} · Input {profile.input_resolution} · Weight {profile_row.weights_name}", fontsize=12.2, color="#475569", ha="left", va="top")
    ax.text(0.04, 0.86, _wrap_text(profile.takeaway, 58), fontsize=12.4, color="#0F172A", ha="left", va="top", fontweight="bold")
    ax.text(0.04, 0.81, "聚焦主干结构流、关键算子、核心指标与部署定位，用于支撑正文中的结构机理分析。", fontsize=9.0, color="#64748B", ha="left", va="top")

    metrics = [
        ("Params", f"{profile_row.params_m:.2f} M"),
        ("Latency", f"{profile_row.latency_ms:.2f} ± {profile_row.latency_std_ms:.2f} ms"),
        ("Top-1", _format_rate(getattr(profile_row, "semantic_top1_hit_rate", float("nan")))),
        ("Top-5", _format_rate(getattr(profile_row, "semantic_top5_hit_rate", float("nan")))),
        ("Role", _model_role(profile_row.model)),
    ]
    metric_positions = [(0.60, 0.89), (0.79, 0.89), (0.60, 0.78), (0.79, 0.78), (0.60, 0.67)]
    metric_widths = [0.17, 0.17, 0.17, 0.17, 0.36]
    for (title, value), (x, y), width in zip(metrics, metric_positions, metric_widths):
        _metric_chip(ax, x, y, title, value, color, width=width, height=0.085)

    structure_x, structure_y, structure_w, structure_h = 0.04, 0.36, 0.91, 0.28
    _panel_box(ax, structure_x, structure_y, structure_w, structure_h, fc="#FBFCFE", ec=border_color, lw=1.0, radius=0.02)
    ax.text(structure_x + 0.015, structure_y + structure_h - 0.022, "主干结构流", fontsize=13.5, fontweight="bold", color="#111827", ha="left", va="top")
    ax.text(structure_x + 0.015, structure_y + structure_h - 0.070, "从输入到分类头的关键 stage 与尺度变化，保留必要结构语义，不堆砌长文本。", fontsize=9.0, color="#64748B", ha="left", va="top")
    stage_gap = 0.012
    stage_count = len(profile.stages)
    stage_width = (structure_w - 0.05 - stage_gap * (stage_count - 1)) / stage_count
    stage_height = 0.14
    stage_y = structure_y + 0.04
    arrow_y = stage_y + stage_height * 0.50
    for idx, stage in enumerate(profile.stages):
        stage_x = structure_x + 0.02 + idx * (stage_width + stage_gap)
        _panel_box(ax, stage_x, stage_y, stage_width, stage_height, fc=_stage_fill(stage, color), ec=_darken_color(color, 0.08), lw=1.0, radius=0.014)
        ax.add_patch(Rectangle((stage_x, stage_y + stage_height - 0.028), stage_width, 0.028, color=_darken_color(color, 0.03), lw=0))
        ax.text(stage_x + 0.008, stage_y + stage_height - 0.009, _stage_short_name(stage.name), fontsize=8.1, color="white", ha="left", va="top", fontweight="bold")
        badge = _stage_badge_text(stage)
        if badge:
            ax.text(stage_x + stage_width - 0.008, stage_y + stage_height - 0.010, badge, fontsize=6.8, color="white", ha="right", va="top", fontweight="bold")
        body_lines = [
            _wrap_text(stage.operator, 13),
            stage.channels_or_width,
            f"Out {stage.output_shape}",
        ]
        ax.text(stage_x + 0.010, stage_y + stage_height - 0.043, "\n".join(body_lines), fontsize=7.5, color="#0F172A", ha="left", va="top", linespacing=1.15)
        if idx < stage_count - 1:
            next_x = stage_x + stage_width + stage_gap - 0.003
            ax.add_patch(FancyArrowPatch((stage_x + stage_width, arrow_y), (next_x, arrow_y), arrowstyle="-|>", mutation_scale=11, lw=1.1, color="#64748B"))

    _panel_box(ax, 0.04, 0.08, 0.43, 0.20, fc=accent_fill, ec=border_color, lw=1.0, radius=0.02)
    _panel_box(ax, 0.51, 0.08, 0.44, 0.20, fc="#FFFFFF", ec=border_color, lw=1.0, radius=0.02)
    ax.text(0.055, 0.255, "设计摘要", fontsize=12.5, fontweight="bold", color="#111827", ha="left", va="top")
    ax.text(0.055, 0.215, _wrap_text(profile.backbone_summary, 41), fontsize=9.2, color="#243446", ha="left", va="top")
    ax.text(0.055, 0.155, _wrap_text(profile.classifier_summary, 41), fontsize=9.2, color="#243446", ha="left", va="top")
    ax.text(0.055, 0.103, "关键词：" + " · ".join(profile.keywords), fontsize=8.5, color="#475569", ha="left", va="bottom")

    ax.text(0.525, 0.255, "优势、局限与适用场景", fontsize=12.5, fontweight="bold", color="#111827", ha="left", va="top")
    cursor_y = 0.215
    ax.text(0.525, cursor_y, "优势", fontsize=9.8, fontweight="bold", color=color, ha="left", va="top")
    cursor_y = _draw_bullets(ax, list(profile.strengths[:1]), 0.64, cursor_y, 34, 0.024, 8.0, "#243446")
    ax.text(0.525, cursor_y - 0.004, "局限", fontsize=9.8, fontweight="bold", color=color, ha="left", va="top")
    _draw_bullets(ax, list(profile.limitations[:1]), 0.64, cursor_y - 0.004, 34, 0.024, 8.0, "#243446")
    ax.text(0.525, 0.105, f"适用场景：{profile.best_for}", fontsize=8.6, color="#334155", ha="left", va="bottom")

    _save_figure(fig, output_path)


def _plot_architecture_comparison(summary_by_model: pd.DataFrame, model_profile: pd.DataFrame, output_path: Path) -> None:
    plt = _get_plt(interactive=False)
    fig, ax = plt.subplots(figsize=(16.2, 9.4))
    fig.patch.set_facecolor("#F3F7FB")
    ax.axis("off")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    required_columns = {"semantic_top1_hit_rate", "semantic_top5_hit_rate"}
    merged_df = model_profile.copy()
    missing_columns = [column for column in required_columns if column not in merged_df.columns]
    if missing_columns:
        merged_df = model_profile.merge(summary_by_model[["model", *missing_columns]], on="model", how="left")
    order_map = {name: idx for idx, name in enumerate(MODEL_DISPLAY_ORDER)}
    merged_df = merged_df.sort_values("model_display_name", key=lambda series: series.map(order_map)).reset_index(drop=True)
    max_stage_count = max(len(MODEL_ARCHITECTURES[row.model].stages) for row in merged_df.itertuples()) if not merged_df.empty else 1

    fastest = summary_by_model.sort_values(["latency_ms", "params_m"]).iloc[0]["model_display_name"] if not summary_by_model.empty else "N/A"
    lightest = summary_by_model.sort_values(["params_m", "latency_ms"]).iloc[0]["model_display_name"] if not summary_by_model.empty else "N/A"
    strongest = summary_by_model.sort_values(["semantic_top1_hit_rate", "semantic_top5_hit_rate"], ascending=[False, False]).iloc[0]["model_display_name"] if not summary_by_model.empty else "N/A"
    balanced = _balance_model_name(summary_by_model)

    _panel_box(ax, 0.015, 0.02, 0.97, 0.96, fc="#FFFFFF", ec="#D9E2EC", lw=1.2, radius=0.025)
    ax.add_patch(Rectangle((0.02, 0.965), 0.96, 0.008, color="#0F172A", lw=0))
    ax.text(0.04, 0.945, "四种预训练分类网络的结构与性能对照图", fontsize=21, fontweight="bold", color="#111827", ha="left", va="top")
    ax.text(0.04, 0.902, "每行展示一个模型的结构缩略流、定位和关键指标；底部统一总结速度、规模与语义迁移表现。", fontsize=11.0, color="#475569", ha="left", va="top")

    lane_top = [0.79, 0.64, 0.49, 0.34]
    lane_h = 0.115
    structure_x = 0.24
    structure_w = 0.46
    metrics_x = 0.72
    metrics_w = 0.23
    stage_gap = 0.008
    box_w = (structure_w - stage_gap * (max_stage_count - 1)) / max_stage_count
    for row_y, row in zip(lane_top, merged_df.itertuples()):
        profile = MODEL_ARCHITECTURES[row.model]
        color = MODEL_COLORS.get(row.model_display_name, "#4C78A8")
        lane_y = row_y - lane_h
        _panel_box(ax, 0.03, lane_y, 0.92, lane_h, fc="#FBFCFE", ec=_lighten_color(color, 0.50), lw=1.0, radius=0.018)
        _panel_box(ax, 0.04, lane_y + 0.012, 0.16, lane_h - 0.024, fc=_lighten_color(color, 0.90), ec=_lighten_color(color, 0.38), lw=1.0, radius=0.016)
        ax.text(0.05, lane_y + lane_h - 0.022, row.model_display_name, fontsize=13.2, fontweight="bold", color=color, ha="left", va="top")
        ax.text(0.05, lane_y + lane_h - 0.055, profile.family, fontsize=8.8, color="#475569", ha="left", va="top")
        ax.text(0.05, lane_y + 0.018, _model_role(row.model), fontsize=8.0, color="#64748B", ha="left", va="bottom")

        for idx, stage in enumerate(profile.stages):
            stage_x = structure_x + idx * (box_w + stage_gap)
            stage_y = lane_y + 0.022
            stage_h = lane_h - 0.044
            _panel_box(ax, stage_x, stage_y, box_w, stage_h, fc=_stage_fill(stage, color), ec=_darken_color(color, 0.08), lw=0.9, radius=0.010)
            ax.add_patch(Rectangle((stage_x, stage_y + stage_h - 0.022), box_w, 0.022, color=_darken_color(color, 0.03), lw=0))
            ax.text(stage_x + 0.005, stage_y + stage_h - 0.007, _stage_short_name(stage.name), fontsize=6.8, color="white", ha="left", va="top", fontweight="bold")
            ax.text(stage_x + box_w / 2, stage_y + stage_h * 0.48, _wrap_text(stage.channels_or_width, 8), fontsize=6.6, color="#0F172A", ha="center", va="center")
            ax.text(stage_x + box_w / 2, stage_y + 0.014, stage.output_shape.split("×")[0] if "logits" not in stage.output_shape else "logits", fontsize=6.1, color="#64748B", ha="center", va="bottom")
            if idx < len(profile.stages) - 1:
                ax.add_patch(FancyArrowPatch((stage_x + box_w, stage_y + stage_h * 0.50), (stage_x + box_w + stage_gap - 0.002, stage_y + stage_h * 0.50), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#64748B"))

        _panel_box(ax, metrics_x, lane_y + 0.012, metrics_w, lane_h - 0.024, fc="#FFFFFF", ec=_lighten_color(color, 0.50), lw=1.0, radius=0.016)
        ax.text(metrics_x + 0.012, lane_y + lane_h - 0.025, "关键指标", fontsize=8.5, fontweight="bold", color="#64748B", ha="left", va="top")
        ax.text(metrics_x + 0.012, lane_y + lane_h - 0.055, f"Params {row.params_m:.2f} M", fontsize=8.6, color="#111827", ha="left", va="top", fontweight="bold")
        ax.text(metrics_x + 0.012, lane_y + lane_h - 0.080, f"Latency {row.latency_ms:.2f} ms", fontsize=8.3, color="#334155", ha="left", va="top")
        ax.text(metrics_x + 0.125, lane_y + lane_h - 0.055, f"Top-1 {_format_rate(row.semantic_top1_hit_rate)}", fontsize=8.6, color="#111827", ha="left", va="top", fontweight="bold")
        ax.text(metrics_x + 0.125, lane_y + lane_h - 0.080, f"Top-5 {_format_rate(row.semantic_top5_hit_rate)}", fontsize=8.3, color="#334155", ha="left", va="top")

    _panel_box(ax, 0.03, 0.08, 0.92, 0.18, fc="#FBFCFE", ec="#D9E2EC", lw=1.0, radius=0.02)
    ax.text(0.05, 0.235, "综合权衡：轻量、速度与语义表现", fontsize=13.5, fontweight="bold", color="#111827", ha="left", va="top")
    summary_cards = [
        ("最快", fastest, "#EEF6FF"),
        ("最轻", lightest, "#F0FDF4"),
        ("最强", strongest, "#FFF7ED"),
        ("均衡", balanced, "#F5F3FF"),
    ]
    for idx, (title, model_name, face_color) in enumerate(summary_cards):
        card_x = 0.05 + idx * 0.215
        _panel_box(ax, card_x, 0.135, 0.18, 0.065, fc=face_color, ec="#D7DFEA", lw=0.8, radius=0.014)
        ax.text(card_x + 0.012, 0.177, title, fontsize=8.8, color="#64748B", ha="left", va="center")
        ax.text(card_x + 0.012, 0.148, model_name, fontsize=10.4, fontweight="bold", color="#111827", ha="left", va="center")
    ax.text(0.05, 0.105, "结构上，VGG16 更深更规整，ResNet18 更均衡，MobileNetV2 更轻量，AlexNet 更具经典基线价值。", fontsize=9.0, color="#475569", ha="left", va="bottom")

    _save_figure(fig, output_path)


def build_demo_figure(
    image,
    dataset_name: str,
    sample_id: int,
    gt_label: str,
    sample_df: pd.DataFrame,
    output_path: Path | None = None,
    interactive: bool = True,
):
    plt = _get_plt(interactive=interactive)
    plt.rcParams.update(PAPER_THEME)
    fig = plt.figure(figsize=(15, 9))
    grid = fig.add_gridspec(3, 3, width_ratios=[1.05, 1.0, 1.0], height_ratios=[0.35, 1.0, 1.0], wspace=0.30, hspace=0.35)

    title_axis = fig.add_subplot(grid[0, :])
    title_axis.axis("off")
    top1_hits = int(sample_df["semantic_top1_hit"].sum())
    top5_hits = int(sample_df["semantic_top5_hit"].sum())
    title_axis.text(
        0.01,
        0.75,
        f"多模型预测对照 | {dataset_name.upper()} | sample_id={sample_id} | GT={gt_label}",
        fontsize=16,
        fontweight="bold",
        ha="left",
    )
    title_axis.text(
        0.01,
        0.28,
        f"当前样本共有 {top1_hits}/4 个模型 Top-1 语义命中，{top5_hits}/4 个模型 Top-5 语义命中。",
        fontsize=11,
        ha="left",
    )

    image_axis = fig.add_subplot(grid[1:, 0])
    image_axis.imshow(image)
    image_axis.set_title("原始图像", fontsize=13)
    image_axis.axis("off")

    model_axes = [
        fig.add_subplot(grid[1, 1]),
        fig.add_subplot(grid[1, 2]),
        fig.add_subplot(grid[2, 1]),
        fig.add_subplot(grid[2, 2]),
    ]
    for axis, (_, sample_row) in zip(model_axes, sample_df.sort_values("model_display_name").iterrows()):
        top5_df = _top5_dataframe(sample_row).iloc[::-1]
        axis.barh(
            top5_df["label"],
            top5_df["score"],
            color=MODEL_COLORS.get(sample_row["model_display_name"], "#4C78A8"),
            alpha=0.92,
        )
        axis.set_xlim(0.0, 1.0)
        axis.set_title(
            f"{sample_row['model_display_name']}\n"
            f"Top-1={sample_row['top1_label']} ({sample_row['top1_score']:.3f}) | gap={sample_row['confidence_gap']:.3f}",
            fontsize=10,
        )
        axis.set_xlabel("置信度")
        axis.tick_params(axis="y", labelsize=8)
        axis.tick_params(axis="x", labelsize=8)

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight")
    return fig
