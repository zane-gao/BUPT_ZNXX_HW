from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib import cm

from .constants import MODEL_COLORS, PAPER_THEME
from .data import DatasetBundle, load_dataset
from .models import LoadedModel, load_models, resolve_device
from .utils import ensure_dir, set_seed


PRIMARY_CASE_SPECS = [
    ("correct", "caltech101", 5303),
    ("errors", "caltech101", 4513),
    ("disagreements", "stl10", 1238),
]

STANDARD_TARGET_LAYERS = {
    "alexnet": "features.10",
    "vgg16": "features.28",
    "resnet18": "layer4.1.conv2",
    "mobilenet_v2": "features.18.0",
}

MULTILAYER_FEATURE_LAYERS = {
    "resnet18": {"middle": "layer2.1", "late": "layer4.1"},
    "mobilenet_v2": {"middle": "features.10", "late": "features.18"},
}


@dataclass(frozen=True)
class CaseRecord:
    case_type: str
    dataset: str
    sample_id: int
    gt_label: str
    selection_reason: str
    analysis_note: str


@dataclass
class HookCapture:
    activations: torch.Tensor | None = None
    gradients: torch.Tensor | None = None
    forward_handle: object | None = None

    def attach(self, module: torch.nn.Module) -> None:
        self.forward_handle = module.register_forward_hook(self._forward_hook)

    def close(self) -> None:
        if self.forward_handle is not None:
            self.forward_handle.remove()

    def _forward_hook(self, _module, _inputs, output) -> None:
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        self.activations = tensor
        if tensor.requires_grad:
            tensor.register_hook(self._tensor_grad_hook)

    def _tensor_grad_hook(self, grad: torch.Tensor) -> None:
        self.gradients = grad


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 Grad-CAM、特征图与可解释性统计。")
    parser.add_argument("--predictions-csv", type=Path, default=Path("results/tables/predictions_all.csv"))
    parser.add_argument("--casebook-csv", type=Path, default=Path("results/tables/casebook.csv"))
    parser.add_argument("--metadata-dir", type=Path, default=Path("results/metadata"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures/explainability"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--figure-dpi", type=int, default=260)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _get_plt():
    import matplotlib

    if "agg" not in matplotlib.get_backend().lower():
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(PAPER_THEME)
    plt.rcParams["figure.dpi"] = 240
    plt.rcParams["savefig.dpi"] = 240
    return plt


def _resolve_module(model: torch.nn.Module, path: str) -> torch.nn.Module:
    current = model
    for part in path.split("."):
        if part.isdigit():
            current = current[int(part)]
        else:
            current = getattr(current, part)
    return current


def _prepare_image(image) -> np.ndarray:
    rgb = image.convert("RGB") if hasattr(image, "convert") else image
    return np.asarray(rgb, dtype=np.float32) / 255.0


def _normalize_map(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    min_value = float(array.min())
    max_value = float(array.max())
    if max_value - min_value < 1e-8:
        return np.zeros_like(array, dtype=np.float32)
    return (array - min_value) / (max_value - min_value)


def _overlay_heatmap(image_array: np.ndarray, heatmap: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    plt = _get_plt()
    if heatmap.shape[:2] != image_array.shape[:2]:
        resized = F.interpolate(
            torch.from_numpy(heatmap).unsqueeze(0).unsqueeze(0),
            size=image_array.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0, 0].cpu().numpy()
        heatmap = _normalize_map(resized)
    colored = plt.get_cmap("magma")(heatmap)[..., :3]
    overlay = image_array * (1.0 - alpha) + colored * alpha
    return np.clip(overlay, 0.0, 1.0)


def _heatmap_stats(heatmap: np.ndarray) -> Dict[str, float]:
    flat = heatmap.astype(np.float64).reshape(-1)
    total = float(flat.sum())
    if total <= 1e-12:
        return {
            "cam_peak": 0.0,
            "cam_top10_mass": 0.0,
            "cam_entropy": 1.0,
            "cam_center_distance": 0.0,
        }
    normalized = flat / total
    entropy = -float(np.sum(normalized * np.log(normalized + 1e-12))) / math.log(len(normalized))
    threshold = float(np.quantile(flat, 0.90))
    top10_mass = float(flat[flat >= threshold].sum() / total)
    rows, cols = np.indices(heatmap.shape)
    cy = float((rows * heatmap).sum() / total) / max(1, heatmap.shape[0] - 1)
    cx = float((cols * heatmap).sum() / total) / max(1, heatmap.shape[1] - 1)
    center_distance = float(math.sqrt((cy - 0.5) ** 2 + (cx - 0.5) ** 2))
    return {
        "cam_peak": float(heatmap.max()),
        "cam_top10_mass": top10_mass,
        "cam_entropy": entropy,
        "cam_center_distance": center_distance,
    }


def _feature_stats(feature_map: np.ndarray) -> Dict[str, float]:
    flat = feature_map.astype(np.float64).reshape(-1)
    total = float(flat.sum())
    if total <= 1e-12:
        return {"feature_entropy": 1.0, "feature_peak": 0.0}
    normalized = flat / total
    entropy = -float(np.sum(normalized * np.log(normalized + 1e-12))) / math.log(len(normalized))
    return {"feature_entropy": entropy, "feature_peak": float(feature_map.max())}


def compute_gradcam_bundle(
    loaded_model: LoadedModel,
    image,
    device: torch.device,
    target_layer_path: str,
    target_index: int | None = None,
) -> Dict[str, np.ndarray | int | float]:
    model = loaded_model.model
    model.zero_grad(set_to_none=True)
    module = _resolve_module(model, target_layer_path)
    capture = HookCapture()
    capture.attach(module)
    try:
        input_tensor = loaded_model.preprocess(image.convert("RGB")).unsqueeze(0).to(device)
        logits = model(input_tensor)
        class_index = int(logits.argmax(dim=1).item()) if target_index is None else int(target_index)
        score = logits[0, class_index]
        score.backward()
        if capture.activations is None or capture.gradients is None:
            raise RuntimeError(f"无法从层 {target_layer_path} 捕获激活或梯度。")
        activations = capture.activations.detach()
        gradients = capture.gradients.detach()
    finally:
        capture.close()
        model.zero_grad(set_to_none=True)

    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    cam = _normalize_map(cam)
    feature_map = activations.detach().abs().mean(dim=1, keepdim=True)
    feature_map = F.interpolate(feature_map, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    feature_map = _normalize_map(feature_map)

    return {
        "target_index": class_index,
        "gradcam": cam,
        "feature_map": feature_map,
    }


def compute_feature_map(
    loaded_model: LoadedModel,
    image,
    device: torch.device,
    target_layer_path: str,
) -> np.ndarray:
    module = _resolve_module(loaded_model.model, target_layer_path)
    capture = HookCapture()
    capture.attach(module)
    try:
        input_tensor = loaded_model.preprocess(image.convert("RGB")).unsqueeze(0).to(device)
        with torch.inference_mode():
            _ = loaded_model.model(input_tensor)
        if capture.activations is None:
            raise RuntimeError(f"无法从层 {target_layer_path} 捕获激活。")
        activations = capture.activations.detach()
    finally:
        capture.close()
    feature_map = activations.abs().mean(dim=1, keepdim=True)
    feature_map = F.interpolate(feature_map, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return _normalize_map(feature_map)


def _load_casebook(casebook_csv: Path) -> pd.DataFrame:
    casebook_df = pd.read_csv(casebook_csv)
    if casebook_df.empty:
        raise RuntimeError("casebook.csv 为空，无法生成可解释性结果。")
    return casebook_df


def _select_primary_cases(casebook_df: pd.DataFrame) -> List[CaseRecord]:
    selected: List[CaseRecord] = []
    for case_type, dataset_name, sample_id in PRIMARY_CASE_SPECS:
        subset = casebook_df[
            (casebook_df["case_type"] == case_type)
            & (casebook_df["dataset"] == dataset_name)
            & (casebook_df["sample_id"].astype(int) == sample_id)
        ]
        if subset.empty:
            subset = casebook_df[casebook_df["case_type"] == case_type].head(1)
        if subset.empty:
            continue
        row = subset.iloc[0]
        selected.append(
            CaseRecord(
                case_type=str(row["case_type"]),
                dataset=str(row["dataset"]),
                sample_id=int(row["sample_id"]),
                gt_label=str(row["gt_label"]),
                selection_reason=str(row.get("selection_reason", "")),
                analysis_note=str(row.get("analysis_note", "")),
            )
        )
    if not selected:
        raise RuntimeError("未能从 casebook 中找到主案例。")
    return selected


def _load_selected_indices(metadata_dir: Path, dataset_name: str) -> set[int]:
    indices_path = metadata_dir / f"indices_{dataset_name}.json"
    if not indices_path.exists():
        return set()
    payload = json.loads(indices_path.read_text(encoding="utf-8"))
    if "selected_indices" not in payload:
        return set()
    return {int(item) for item in payload["selected_indices"]}


def _load_case_images(data_root: Path, case_records: Sequence[CaseRecord]) -> Dict[tuple[str, int], tuple[object, str]]:
    images: Dict[tuple[str, int], tuple[object, str]] = {}
    bundles: Dict[str, DatasetBundle] = {}
    for record in case_records:
        bundle = bundles.get(record.dataset)
        if bundle is None:
            bundle = load_dataset(record.dataset, data_root, download=False)
            bundles[record.dataset] = bundle
        image, target = bundle.dataset[record.sample_id]
        images[(record.dataset, record.sample_id)] = (image, bundle.label_from_target(int(target)))
    return images


def _plot_case_explainability(
    case_record: CaseRecord,
    image,
    sample_df: pd.DataFrame,
    explain_rows: List[Dict[str, object]],
    output_path: Path,
    figure_dpi: int,
) -> None:
    plt = _get_plt()
    plt.rcParams["figure.dpi"] = figure_dpi
    plt.rcParams["savefig.dpi"] = figure_dpi
    fig = plt.figure(figsize=(16.0, 8.6))
    fig.patch.set_facecolor("#F5F7FB")
    grid = fig.add_gridspec(3, 5, width_ratios=[0.92, 1.0, 1.0, 1.0, 1.0], height_ratios=[0.35, 1.0, 1.0], wspace=0.16, hspace=0.20)

    title_axis = fig.add_subplot(grid[0, :])
    title_axis.axis("off")
    title_axis.text(
        0.01,
        0.86,
        f"{case_record.case_type.upper()} | {case_record.dataset.upper()} | sample_id={case_record.sample_id} | GT={case_record.gt_label}",
        fontsize=16,
        fontweight="bold",
        ha="left",
        va="top",
        color="#0F172A",
    )
    subtitle = f"{case_record.selection_reason} {case_record.analysis_note}".strip().replace("自动标签：", "误差线索：")
    title_axis.text(0.01, 0.32, subtitle, fontsize=10.5, ha="left", va="top", color="#475569")

    original_axis = fig.add_subplot(grid[1:, 0])
    original_axis.imshow(image)
    original_axis.set_title("原始图像", fontsize=12.4, color="#0F172A")
    original_axis.axis("off")

    model_order = ["AlexNet", "VGG16", "ResNet18", "MobileNetV2"]
    explain_map = {str(row["model_display_name"]): row for row in explain_rows}

    for column_index, model_name in enumerate(model_order, start=1):
        row = explain_map.get(model_name)
        gradcam_axis = fig.add_subplot(grid[1, column_index])
        feature_axis = fig.add_subplot(grid[2, column_index])
        for axis in (gradcam_axis, feature_axis):
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)

        if row is None:
            gradcam_axis.axis("off")
            feature_axis.axis("off")
            continue

        image_array = row["image_array"]
        gradcam_axis.imshow(row["gradcam_overlay"])
        gradcam_axis.set_title(
            f"{model_name}\nTop-1: {row['top1_label']} ({float(row['top1_score']):.3f})",
            fontsize=10.2,
            color="#0F172A",
            pad=6,
        )
        hit_text = "语义命中" if int(row["semantic_top1_hit"]) == 1 else "语义未命中"
        gradcam_axis.text(
            0.03,
            0.04,
            f"Grad-CAM | {hit_text}",
            transform=gradcam_axis.transAxes,
            fontsize=8.6,
            color="white",
            bbox=dict(boxstyle="round,pad=0.26", fc=MODEL_COLORS.get(model_name, "#4C78A8"), ec="none"),
        )

        feature_axis.imshow(row["feature_map"], cmap="viridis")
        feature_axis.set_title(
            f"聚合特征图\nTop10质量={float(row['cam_top10_mass']):.3f}",
            fontsize=9.6,
            color="#0F172A",
            pad=6,
        )
        feature_axis.text(
            0.03,
            0.04,
            f"Entropy={float(row['feature_entropy']):.3f}",
            transform=feature_axis.transAxes,
            fontsize=8.4,
            color="white",
            bbox=dict(boxstyle="round,pad=0.24", fc="#0F172A", ec="none", alpha=0.86),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_multilayer_feature_figure(
    model_name: str,
    rows: List[Dict[str, object]],
    output_path: Path,
    figure_dpi: int,
) -> None:
    if not rows:
        return
    plt = _get_plt()
    plt.rcParams["figure.dpi"] = figure_dpi
    plt.rcParams["savefig.dpi"] = figure_dpi
    fig, axes = plt.subplots(2, len(rows), figsize=(4.2 * len(rows), 7.4))
    fig.patch.set_facecolor("#F5F7FB")
    if len(rows) == 1:
        axes = np.array(axes).reshape(2, 1)

    fig.suptitle(f"{model_name} 中层 / 末层特征图对比", fontsize=16.5, fontweight="bold", color="#0F172A", y=0.98)
    for column, row in enumerate(rows):
        case_title = f"{row['dataset'].upper()} | {row['gt_label']} | sample {row['sample_id']}"
        for axis in axes[:, column]:
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        axes[0, column].imshow(row["middle_feature_map"], cmap="viridis")
        axes[0, column].set_title(case_title, fontsize=10.2, color="#0F172A", pad=7)
        axes[0, column].text(0.03, 0.05, "中层特征", transform=axes[0, column].transAxes, fontsize=9.0, color="white", bbox=dict(boxstyle="round,pad=0.25", fc="#0F172A", ec="none", alpha=0.86))
        axes[1, column].imshow(row["late_feature_map"], cmap="viridis")
        axes[1, column].text(0.03, 0.05, "末层特征", transform=axes[1, column].transAxes, fontsize=9.0, color="white", bbox=dict(boxstyle="round,pad=0.25", fc="#0F172A", ec="none", alpha=0.86))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_explainability(
    predictions_csv: Path,
    casebook_csv: Path,
    metadata_dir: Path,
    data_root: Path,
    out_dir: Path,
    device: torch.device,
    figure_dpi: int,
    seed: int,
) -> Dict[str, object]:
    set_seed(seed)
    out_dir = ensure_dir(out_dir)
    predictions_df = pd.read_csv(predictions_csv)
    casebook_df = _load_casebook(casebook_csv)
    case_records = _select_primary_cases(casebook_df)
    case_images = _load_case_images(data_root, case_records)

    for record in case_records:
        selected_indices = _load_selected_indices(metadata_dir, record.dataset)
        if selected_indices and record.sample_id not in selected_indices:
            raise RuntimeError(f"{record.dataset}:{record.sample_id} 不在固定采样索引内，无法保证可比性。")

    structure_dir = ensure_dir(out_dir / "_structures")
    models = load_models(device, structure_dir=structure_dir, print_structures=False)

    explainability_rows: List[Dict[str, object]] = []
    primary_figure_paths: Dict[tuple[str, int], Path] = {}
    multilayer_rows: Dict[str, List[Dict[str, object]]] = {key: [] for key in MULTILAYER_FEATURE_LAYERS}

    for record in case_records:
        image, _ = case_images[(record.dataset, record.sample_id)]
        image_array = _prepare_image(image)
        sample_df = predictions_df[
            (predictions_df["dataset"] == record.dataset)
            & (predictions_df["sample_id"].astype(int) == record.sample_id)
        ].copy()
        case_plot_rows: List[Dict[str, object]] = []

        for model_key, loaded_model in models.items():
            if model_key not in STANDARD_TARGET_LAYERS:
                continue
            sample_row = sample_df[sample_df["model"] == model_key]
            if sample_row.empty:
                continue
            sample_row = sample_row.iloc[0]
            cam_bundle = compute_gradcam_bundle(
                loaded_model=loaded_model,
                image=image,
                device=device,
                target_layer_path=STANDARD_TARGET_LAYERS[model_key],
            )
            gradcam = cam_bundle["gradcam"]
            feature_map = cam_bundle["feature_map"]
            gradcam_stats = _heatmap_stats(gradcam)
            feature_stats = _feature_stats(feature_map)
            row = {
                "case_type": record.case_type,
                "dataset": record.dataset,
                "sample_id": record.sample_id,
                "gt_label": record.gt_label,
                "model": model_key,
                "model_display_name": loaded_model.display_name,
                "target_layer": STANDARD_TARGET_LAYERS[model_key],
                "top1_label": sample_row["top1_label"],
                "top1_score": float(sample_row["top1_score"]),
                "semantic_top1_hit": int(sample_row["semantic_top1_hit"]),
                "semantic_top5_hit": int(sample_row["semantic_top5_hit"]),
                "gradcam": gradcam,
                "feature_map": feature_map,
                "gradcam_overlay": _overlay_heatmap(image_array, gradcam),
                "image_array": image_array,
                **gradcam_stats,
                **feature_stats,
            }
            explainability_rows.append(
                {
                    key: value
                    for key, value in row.items()
                    if key not in {"gradcam", "feature_map", "gradcam_overlay", "image_array"}
                }
            )
            case_plot_rows.append(row)

            if model_key in MULTILAYER_FEATURE_LAYERS:
                middle_map = compute_feature_map(
                    loaded_model=loaded_model,
                    image=image,
                    device=device,
                    target_layer_path=MULTILAYER_FEATURE_LAYERS[model_key]["middle"],
                )
                late_map = compute_feature_map(
                    loaded_model=loaded_model,
                    image=image,
                    device=device,
                    target_layer_path=MULTILAYER_FEATURE_LAYERS[model_key]["late"],
                )
                multilayer_rows[model_key].append(
                    {
                        "dataset": record.dataset,
                        "sample_id": record.sample_id,
                        "gt_label": record.gt_label,
                        "middle_feature_map": middle_map,
                        "late_feature_map": late_map,
                    }
                )

        case_output = out_dir / f"{record.case_type}_{record.dataset}_{record.sample_id}_explainability.png"
        _plot_case_explainability(
            case_record=record,
            image=image,
            sample_df=sample_df,
            explain_rows=case_plot_rows,
            output_path=case_output,
            figure_dpi=figure_dpi,
        )
        primary_figure_paths[(record.dataset, record.sample_id)] = case_output

    summary_df = pd.DataFrame(explainability_rows).sort_values(["case_type", "dataset", "sample_id", "model_display_name"]).reset_index(drop=True)
    summary_path = out_dir / "explainability_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    appendix_paths: Dict[str, Path] = {}
    for model_key, rows in multilayer_rows.items():
        if not rows:
            continue
        output_path = out_dir / f"{model_key}_multilayer_feature_maps.png"
        _plot_multilayer_feature_figure(
            model_name=models[model_key].display_name,
            rows=rows,
            output_path=output_path,
            figure_dpi=figure_dpi,
        )
        appendix_paths[model_key] = output_path

    return {
        "summary_csv": summary_path,
        "primary_figures": primary_figure_paths,
        "appendix_figures": appendix_paths,
    }


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    outputs = run_explainability(
        predictions_csv=args.predictions_csv,
        casebook_csv=args.casebook_csv,
        metadata_dir=args.metadata_dir,
        data_root=args.data_root,
        out_dir=args.out_dir,
        device=device,
        figure_dpi=args.figure_dpi,
        seed=args.seed,
    )
    print(f"[xai] 摘要统计: {outputs['summary_csv']}")
    for path in outputs["primary_figures"].values():
        print(f"[xai] 主案例图: {path}")
    for path in outputs["appendix_figures"].values():
        print(f"[xai] 附录特征图: {path}")


if __name__ == "__main__":
    main()
