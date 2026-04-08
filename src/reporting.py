from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .analysis import AnalysisOutputs


def _markdown_table(dataframe: pd.DataFrame) -> str:
    header = "| " + " | ".join(str(column) for column in dataframe.columns) + " |"
    divider = "| " + " | ".join(["---"] * len(dataframe.columns)) + " |"
    safe_df = dataframe.astype(object).where(pd.notna(dataframe), "")
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in safe_df.astype(str).itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *rows])


def _relative(path: Path, anchor: Path) -> str:
    return os.path.relpath(path, start=anchor.parent).replace("\\", "/")


def _format_percent(value: float) -> str:
    return f"{value:.2%}"


def _format_float(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _append_image(lines: List[str], label: str, path: Path, anchor: Path) -> None:
    lines.extend([f"![{label}]({_relative(path, anchor)})", ""])


def _build_balance_model(summary_by_model: pd.DataFrame) -> str:
    if summary_by_model.empty:
        return "ResNet18"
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
    return temp.sort_values("balance_score").iloc[0]["model_display_name"]


def _build_analysis_lines(analysis_outputs: AnalysisOutputs) -> Dict[str, str]:
    summary_by_model = analysis_outputs.summary_by_model
    summary_by_model_dataset = analysis_outputs.summary_by_model_dataset
    summary_by_class = analysis_outputs.summary_by_class
    pairwise_agreement = analysis_outputs.pairwise_agreement
    confidence_by_outcome = analysis_outputs.confidence_by_outcome

    fastest_model = (
        summary_by_model.sort_values(["latency_ms", "params_m"]).iloc[0]["model_display_name"]
        if not summary_by_model.empty
        else "N/A"
    )
    smallest_model = (
        summary_by_model.sort_values(["params_m", "latency_ms"]).iloc[0]["model_display_name"]
        if not summary_by_model.empty
        else "N/A"
    )
    strongest_model = (
        summary_by_model.sort_values(["semantic_top1_hit_rate", "semantic_top5_hit_rate"], ascending=[False, False]).iloc[0]["model_display_name"]
        if not summary_by_model.empty
        else "N/A"
    )
    balanced_model = _build_balance_model(summary_by_model)

    dataset_mean = (
        summary_by_model_dataset.groupby("dataset", as_index=False)["semantic_top1_hit_rate"].mean().sort_values("semantic_top1_hit_rate")
        if not summary_by_model_dataset.empty
        else pd.DataFrame()
    )
    if len(dataset_mean) >= 2:
        harder_dataset = dataset_mean.iloc[0]["dataset"]
        easier_dataset = dataset_mean.iloc[-1]["dataset"]
    elif len(dataset_mean) == 1:
        harder_dataset = easier_dataset = dataset_mean.iloc[0]["dataset"]
    else:
        harder_dataset = easier_dataset = "N/A"

    class_mean = (
        summary_by_class.groupby(["dataset", "gt_label"], as_index=False)["semantic_top1_hit_rate"].mean()
        if not summary_by_class.empty
        else pd.DataFrame()
    )
    easiest_classes = []
    hardest_classes = []
    for dataset_name in class_mean["dataset"].unique().tolist():
        subset = class_mean[class_mean["dataset"] == dataset_name].sort_values("semantic_top1_hit_rate", ascending=False)
        if not subset.empty:
            easiest_classes.append(f"{dataset_name}:{subset.iloc[0]['gt_label']}")
            hardest_classes.append(f"{dataset_name}:{subset.iloc[-1]['gt_label']}")

    agreement_subset = pairwise_agreement[
        (pairwise_agreement["dataset"] == "all") & (pairwise_agreement["model_a"] != pairwise_agreement["model_b"])
    ]
    if not agreement_subset.empty:
        most_consistent = agreement_subset.sort_values("top1_agreement_rate", ascending=False).iloc[0]
        most_diverse = agreement_subset.sort_values("top1_agreement_rate", ascending=True).iloc[0]
        agreement_text = (
            f"整体上一致率最高的模型对是 {most_consistent['model_a']} 与 {most_consistent['model_b']}，"
            f"一致率为 {_format_percent(float(most_consistent['top1_agreement_rate']))}；"
            f"差异最大的模型对是 {most_diverse['model_a']} 与 {most_diverse['model_b']}，"
            f"一致率仅为 {_format_percent(float(most_diverse['top1_agreement_rate']))}。"
        )
    else:
        agreement_text = "当前样本量较小，模型一致性统计仅供参考。"

    confidence_text = "当前结果中尚未形成充足的正确/错误对照样本。"
    if not confidence_by_outcome.empty:
        pivot = confidence_by_outcome.pivot_table(
            index=["dataset", "model_display_name"],
            columns="outcome",
            values="top1_score_mean",
        ).reset_index()
        if {"Top-1命中", "Top-1未命中"}.issubset(set(pivot.columns)):
            pivot["gap"] = pivot["Top-1命中"] - pivot["Top-1未命中"]
            best_sep = pivot.sort_values("gap", ascending=False).iloc[0]
            confidence_text = (
                f"{best_sep['model_display_name']} 在 {best_sep['dataset']} 上对命中/未命中样本的平均置信度区分最明显，"
                f"二者差值约为 {_format_float(float(best_sep['gap']), 3)}。"
            )

    return {
        "fastest_model": fastest_model,
        "smallest_model": smallest_model,
        "strongest_model": strongest_model,
        "balanced_model": balanced_model,
        "harder_dataset": harder_dataset,
        "easier_dataset": easier_dataset,
        "easiest_classes": "、".join(easiest_classes) if easiest_classes else "N/A",
        "hardest_classes": "、".join(hardest_classes) if hardest_classes else "N/A",
        "agreement_text": agreement_text,
        "confidence_text": confidence_text,
    }


def generate_report(
    report_path: Path,
    analysis_outputs: AnalysisOutputs,
    selection_meta: Dict[str, Dict[str, object]],
    figure_paths: Dict[str, Path],
    infographic_paths: Dict[str, Path],
    case_paths: Dict[str, List[Dict[str, object]]],
    table_paths: Dict[str, Path],
    environment_info: Dict[str, str],
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    insight = _build_analysis_lines(analysis_outputs)

    summary_dataset = analysis_outputs.summary_by_model_dataset.copy()
    summary_overall = analysis_outputs.summary_by_model.copy()
    model_profile = analysis_outputs.model_profile.copy()
    casebook_df = analysis_outputs.casebook.copy()

    if not summary_dataset.empty:
        display_summary_dataset = summary_dataset[
            [
                "dataset",
                "model_display_name",
                "num_samples",
                "semantic_top1_hit_rate",
                "semantic_top5_hit_rate",
                "mean_top1_score",
                "mean_confidence_gap",
                "latency_ms",
                "params_m",
            ]
        ].copy()
        for column in ("semantic_top1_hit_rate", "semantic_top5_hit_rate"):
            display_summary_dataset[column] = display_summary_dataset[column].map(_format_percent)
        for column in ("mean_top1_score", "mean_confidence_gap", "latency_ms", "params_m"):
            display_summary_dataset[column] = display_summary_dataset[column].map(lambda value: _format_float(float(value), 3))
    else:
        display_summary_dataset = pd.DataFrame()

    if not summary_overall.empty:
        display_summary_overall = summary_overall[
            [
                "model_display_name",
                "semantic_top1_hit_rate",
                "semantic_top5_hit_rate",
                "mean_top1_score",
                "mean_confidence_gap",
                "latency_ms",
                "params_m",
                "latency_rank",
                "params_rank",
                "semantic_rank",
            ]
        ].copy()
        for column in ("semantic_top1_hit_rate", "semantic_top5_hit_rate"):
            display_summary_overall[column] = display_summary_overall[column].map(_format_percent)
        for column in ("mean_top1_score", "mean_confidence_gap", "latency_ms", "params_m"):
            display_summary_overall[column] = display_summary_overall[column].map(lambda value: _format_float(float(value), 3))
    else:
        display_summary_overall = pd.DataFrame()

    model_profile_display = model_profile[
        ["model_display_name", "family", "params_m", "latency_ms", "input_resolution", "keywords"]
    ].copy()
    if not model_profile_display.empty:
        model_profile_display["params_m"] = model_profile_display["params_m"].map(lambda value: _format_float(float(value), 2))
        model_profile_display["latency_ms"] = model_profile_display["latency_ms"].map(lambda value: _format_float(float(value), 2))

    lines: List[str] = [
        "# 实验报告",
        "",
        "## 1 任务/问题描述",
        "",
        "### 1.1 待解决问题的解释",
        "",
        "- 本实验希望回答一个典型迁移学习问题：当图像分类模型仅在 ImageNet 上预训练、而未在目标数据集上重新微调时，它们在 STL10 与 Caltech101 上还能否保持稳定的语义识别能力。",
        "- 对比对象包括 AlexNet、VGG16、ResNet18 与 MobileNetV2。实验重点不仅是给出分类结果，还要从速度、参数量、置信度、一致性、类别难度和错误模式等多个维度解释这些模型的差异。",
        "- 由于目标数据集标签空间与 ImageNet 不完全一致，本文采用“近似语义命中率”作为主要评测指标，而不是严格监督意义上的分类指标。",
        "",
        "### 1.2 问题的形式化描述",
        "",
        "- 给定输入图像 $x$，预训练模型 $f_m(x)$ 输出 1000 维 ImageNet 类别概率分布；实验从中提取 Top-5 预测集合，并判断其是否与目标数据集真实标签 $y$ 所对应的语义关键词集合存在匹配。",
        "- 记 $r_m(x)$ 为真实语义在 Top-k 中首次匹配的排名，则近似语义 Top-1 / Top-5 命中定义为 $\\mathbb{1}[r_m(x)=1]$ 与 $\\mathbb{1}[r_m(x)\\le 5]$。",
        "",
        "## 2 模型/系统",
        "",
        "### 2.1 模型/系统架构",
        "",
        "- 系统整体流程为：数据集加载 → torchvision 官方权重预处理 → 四模型并行推理 → Top-5 结果解析 → 语义关键词匹配 → 聚合统计 → 自动生成图表、案例页与实验报告。",
        "- 主流程入口保持为 `python -m src.main --dataset all --data-root data --out-dir results --seed 42`，交互展示入口为 `python -m src.demo --dataset ...`。",
        "",
        "#### 2.1.1 模型画像总览",
        "",
        _markdown_table(model_profile_display),
        "",
        "#### 2.1.2 模型网络学术海报风结构图",
        "",
        "- 下列结构图采用学术海报风卡片设计，统一突出主干 stage 流、尺度变化、关键结构原语以及 Params / Latency / Approx. Semantic Top-1 / Top-5 等核心指标。",
        "- 单模型图强调各架构的设计哲学与部署定位，总对照图则作为结构与 trade-off 的主视觉概览，用于支撑后续“速度-性能权衡”“结构差异”和“轻量化 vs 重型模型”分析。",
        "",
    ]

    for model_key in ("alexnet", "vgg16", "resnet18", "mobilenet_v2"):
        path = infographic_paths.get(model_key)
        if path is not None:
            _append_image(lines, f"{model_key} infographic", path, report_path)
    comparison_path = infographic_paths.get("comparison")
    if comparison_path is not None:
        _append_image(lines, "architecture comparison", comparison_path, report_path)

    lines.extend(
        [
            "### 2.2 各个部分介绍",
            "",
            "- **数据模块**：负责 STL10 / Caltech101 的下载、索引抽样和量化类别筛选；Caltech101 额外处理了 torchvision 默认下载链接失效的兼容问题。",
            "- **模型模块**：负责加载预训练权重、打印网络结构、统计参数量并执行单图测速。",
            "- **评测模块**：负责输出 Top-1 / Top-5、置信度间隔、语义匹配排名以及逐样本结果表。",
            "- **分析模块**：负责生成模型汇总表、类别热力图、模型一致率表、置信度统计表、案例库和模型画像表。",
            "- **可视化模块**：负责生成学术海报风主图、定量统计图、案例页与模型结构图。",
            "",
            "### 2.3 算法的伪代码",
            "",
            "```text",
            "输入：数据集 D，预训练模型集合 M，语义关键词映射 K",
            "输出：逐样本结果表 R，聚合统计表 S，图表 G，实验报告 Report",
            "",
            "1. 加载数据集 D，并根据预设策略抽取待评测样本",
            "2. 对每个模型 m∈M：",
            "   2.1 加载 torchvision 官方预训练权重",
            "   2.2 读取对应权重自带的预处理 transforms",
            "   2.3 打印并保存网络结构",
            "   2.4 预热并测量单图平均推理耗时",
            "3. 对每个样本 x∈D：",
            "   3.1 对每个模型 m 计算 Top-5 预测类别与概率",
            "   3.2 根据关键词映射 K 计算语义 Top-1/Top-5 命中及语义匹配排名",
            "   3.3 记录 Top-2 分数、confidence gap、模型延迟排名等派生字段",
            "4. 对逐样本结果表进行聚合，得到模型汇总、类别汇总、一致率、置信度统计与案例库",
            "5. 根据统计表自动生成学术海报风主图、网络结构图和案例页",
            "6. 将所有表格、图像与关键结论写入最终 Markdown 实验报告",
            "```",
            "",
            "## 3 实验",
            "",
            "### 3.1 实验设置",
            "",
            f"- Python: `{environment_info['python']}`",
            f"- PyTorch: `{environment_info['torch']}`",
            f"- torchvision: `{environment_info['torchvision']}`",
            f"- 运行设备: `{environment_info['device']}`",
            "- 环境激活命令: `conda activate DL`",
            "- 预处理流程统一采用各模型权重自带的 resize / crop / normalize 设置，以保证与预训练阶段一致。",
            "- 推理耗时采用单张图像预热 20 次后再测量 50 次的方式统计；在 GPU 上计时前后执行同步。",
            "",
            "### 3.2 数据",
            "",
            "- STL10 使用测试集图像，按默认规模抽取 200 张样本；10 个类别均参与近似语义评测。",
            "- Caltech101 默认选择与 ImageNet 语义重叠较明显的类别做量化统计，其余类别不纳入主指标，以避免指标解释失真。",
            "- 由于语义关键词映射是人为构造的近似方案，文中所有“命中率”均指近似语义命中率，而不是严格监督分类指标。",
            "",
        ]
    )

    for dataset_name, meta in selection_meta.items():
        lines.append(
            f"- `{dataset_name}`：采样策略为 `{meta['strategy']}`，数据集总量 `{meta['dataset_size']}`，本次评测样本数 `{meta['selected_size']}`，量化类别为 `{', '.join(meta['categories'])}`。"
        )
    lines.extend(
        [
            "",
            "### 3.3 实验结果",
            "",
            "#### 3.3.1 总览对比表",
            "",
            _markdown_table(display_summary_overall),
            "",
            "#### 3.3.2 分数据集结果表",
            "",
            _markdown_table(display_summary_dataset),
            "",
            "#### 3.3.3 学术海报风主图展示",
            "",
        ]
    )

    ordered_figure_keys = [
        "semantic_hit_rate_grouped",
        "latency_params_tradeoff",
        "dataset_comparison_panel",
        "dataset_sample_montage",
        "agreement_heatmap",
        "confidence_boxplot",
        "margin_distribution",
        "model_ranking_lollipop",
        "class_heatmap_stl10",
        "class_heatmap_caltech101",
    ]
    for key in ordered_figure_keys:
        path = figure_paths.get(key)
        if path is not None:
            _append_image(lines, key, path, report_path)

    lines.extend(
        [
            "## 4 实验结果分析",
            "",
            f"- **速度-性能权衡**：`{insight['fastest_model']}` 在当前设备上的平均推理耗时最低，`{insight['smallest_model']}` 的参数量最小；而从近似语义 Top-1 命中率看，`{insight['strongest_model']}` 的整体表现最强。综合速度、规模与命中率后，`{insight['balanced_model']}` 更接近“均衡基线”。",
            f"- **类别难度差异**：当前统计中相对更容易的类别包括 `{insight['easiest_classes']}`，而更困难的类别集中在 `{insight['hardest_classes']}`。这说明粗粒度目标或与 ImageNet 高度重合的类别更容易被直接迁移识别。",
            f"- **置信度可靠性**：{insight['confidence_text']} 这表明置信度与是否命中之间存在一定相关性，但在样本复杂或语义偏置明显时仍可能出现高置信误判。",
            f"- **模型一致性与分歧**：{insight['agreement_text']} 这说明不同结构对局部纹理、全局轮廓和背景上下文的偏好并不相同。",
            f"- **跨数据集泛化**：从整体命中率看，`{insight['easier_dataset']}` 相对更容易，而 `{insight['harder_dataset']}` 更具挑战性。通常粗粒度自然目标更易迁移，细粒度或语义边界复杂的类别更易出现偏差。",
            "",
            "## 5 错误案例分析",
            "",
            "- 下列案例由系统自动从结果表中筛选。错误标签是规则生成的分析提示，用于辅助解释，不代表严格视觉诊断结论。",
            "",
            "### 5.1 正确案例",
            "",
        ]
    )

    if case_paths["correct"]:
        for item in case_paths["correct"]:
            _append_image(lines, f"correct_{item['dataset']}_{item['sample_id']}", item["figure_path"], report_path)
    else:
        lines.extend(["- 当前样本中未筛到足够的正确案例。", ""])

    lines.extend(["### 5.2 错误案例", ""])
    if case_paths["errors"]:
        for item in case_paths["errors"]:
            _append_image(lines, f"error_{item['dataset']}_{item['sample_id']}", item["figure_path"], report_path)
    else:
        lines.extend(["- 当前样本中未筛到足够的错误案例。", ""])

    lines.extend(["### 5.3 分歧案例", ""])
    if case_paths["disagreements"]:
        for item in case_paths["disagreements"]:
            _append_image(lines, f"disagreement_{item['dataset']}_{item['sample_id']}", item["figure_path"], report_path)
    else:
        lines.extend(["- 当前样本中未筛到足够的分歧案例。", ""])

    if not casebook_df.empty:
        display_casebook = casebook_df[
            ["case_type", "dataset", "sample_id", "gt_label", "num_top1_hits", "unique_top1", "error_tags", "analysis_note"]
        ].copy()
        lines.extend(
            [
                "#### 5.4 案例库摘要表",
                "",
                _markdown_table(display_casebook),
                "",
            ]
        )

    lines.extend(
        [
            "## 6 改进思路",
            "",
            "- **更严格的标签映射**：可进一步构建更精细的类别对齐字典，甚至用同义词词表或 WordNet 层级关系替代当前的手工关键词匹配。",
            "- **更多样本评测**：扩大 STL10 与 Caltech101 的样本覆盖范围，减少少量样本带来的统计波动，使类别难度和模型分歧分析更稳定。",
            "- **迁移学习微调**：在保持相同模型结构的前提下，对目标数据集进行轻量微调，再与“直接预训练推理”做公平对比，可更系统地评估迁移收益。",
            "- **解释性可视化**：后续可加入 Grad-CAM、注意力热图或错误类型树状图，从空间显著区域层面解释模型为何成功或失败。",
            "",
            "## 7 总结与展望",
            "",
            f"- 本实验完成了四个 torchvision 预训练分类模型在两个公开图像数据集上的统一推理、对比与可视化展示，并从速度、参数量、置信度、类别难度和一致性等角度进行了多维分析。",
            f"- 当前结果表明：`{insight['fastest_model']}` 更突出实时性，`{insight['smallest_model']}` 更突出轻量化部署，而 `{' / '.join(sorted(set([insight['strongest_model'], insight['balanced_model']])))} ` 代表了更值得关注的性能或平衡基线。",
            "- 由于本实验没有做目标数据集微调，因此结论更接近“预训练特征的直接迁移能力”评估。后续若加入更严格标签对齐和迁移学习训练，结果还会进一步提升。",
            "",
            "## 附录：关键结果文件",
            "",
        ]
    )

    for key, path in table_paths.items():
        lines.append(f"- `{key}`：`{path.as_posix()}`")

    report_path.write_text("\n".join(lines), encoding="utf-8")
