from __future__ import annotations

import argparse
import platform
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
import torchvision

from .analysis import (
    AnalysisOutputs,
    build_confidence_by_outcome,
    build_model_profile,
    build_pairwise_agreement,
    build_summary_by_class,
    build_summary_by_model,
    build_summary_by_model_dataset,
)
from .constants import DEFAULT_SAMPLE_COUNTS
from .data import DatasetBundle, load_dataset, select_indices
from .evaluator import build_casebook, build_latency_rank_map, evaluate_dataset
from .models import benchmark_model, load_models, resolve_device
from .reporting import generate_report
from .utils import dump_json, ensure_dir, set_seed
from .visualization import save_case_figures, save_dataset_sample_montage, save_model_infographics, save_scientific_figures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="torchvision 预训练图像分类作业主流程")
    parser.add_argument("--dataset", choices=["stl10", "caltech101", "all"], default="all")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--architecture-figure-backend",
        choices=["local", "skill"],
        default="local",
        help="模型结构图生成后端：local 为本地 Matplotlib，skill 为调用 Codex 视觉 skill（若不可用会自动回退）。",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-samples", type=int, default=None, help="为所有数据集统一指定样本数量；默认使用各数据集建议值。")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--warmup-runs", type=int, default=20)
    parser.add_argument("--benchmark-runs", type=int, default=50)
    parser.add_argument("--case-per-type", type=int, default=2)
    parser.add_argument("--figure-dpi", type=int, default=220)
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--print-structures", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def prepare_directories(out_dir: Path) -> Dict[str, Path]:
    structure_dir = ensure_dir(out_dir / "structures")
    table_dir = ensure_dir(out_dir / "tables")
    figure_dir = ensure_dir(out_dir / "figures")
    case_dir = ensure_dir(figure_dir / "cases")
    infographic_dir = ensure_dir(figure_dir / "infographics")
    metadata_dir = ensure_dir(out_dir / "metadata")
    return {
        "root": out_dir,
        "structures": structure_dir,
        "tables": table_dir,
        "figures": figure_dir,
        "cases": case_dir,
        "infographics": infographic_dir,
        "metadata": metadata_dir,
    }


def build_environment_info(device: torch.device) -> Dict[str, str]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "device": str(device),
    }


def _save_analysis_tables(output_dirs: Dict[str, Path], analysis_outputs: AnalysisOutputs) -> Dict[str, Path]:
    table_map = {
        "summary_by_model": output_dirs["tables"] / "summary_by_model.csv",
        "summary_by_model_dataset": output_dirs["tables"] / "summary_by_model_dataset.csv",
        "summary_by_class": output_dirs["tables"] / "summary_by_class.csv",
        "pairwise_agreement": output_dirs["tables"] / "pairwise_agreement.csv",
        "confidence_by_outcome": output_dirs["tables"] / "confidence_by_outcome.csv",
        "casebook": output_dirs["tables"] / "casebook.csv",
        "model_profile": output_dirs["tables"] / "model_profile.csv",
    }
    analysis_outputs.summary_by_model.to_csv(table_map["summary_by_model"], index=False, encoding="utf-8-sig")
    analysis_outputs.summary_by_model_dataset.to_csv(table_map["summary_by_model_dataset"], index=False, encoding="utf-8-sig")
    analysis_outputs.summary_by_class.to_csv(table_map["summary_by_class"], index=False, encoding="utf-8-sig")
    analysis_outputs.pairwise_agreement.to_csv(table_map["pairwise_agreement"], index=False, encoding="utf-8-sig")
    analysis_outputs.confidence_by_outcome.to_csv(table_map["confidence_by_outcome"], index=False, encoding="utf-8-sig")
    analysis_outputs.casebook.to_csv(table_map["casebook"], index=False, encoding="utf-8-sig")
    analysis_outputs.model_profile.to_csv(table_map["model_profile"], index=False, encoding="utf-8-sig")
    return table_map


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    output_dirs = prepare_directories(args.out_dir)

    dataset_names = ["stl10", "caltech101"] if args.dataset == "all" else [args.dataset]
    models = load_models(device, output_dirs["structures"], print_structures=args.print_structures)

    all_results: List[pd.DataFrame] = []
    selection_meta: Dict[str, Dict[str, object]] = {}
    dataset_bundles: Dict[str, DatasetBundle] = {}
    dataset_images: Dict[tuple[str, int], tuple[object, str]] = {}
    benchmark_ready = False

    for dataset_name in dataset_names:
        print(f"\n开始处理数据集: {dataset_name}")
        bundle = load_dataset(dataset_name, args.data_root, download=args.download)
        dataset_bundles[dataset_name] = bundle
        selected_count = args.num_samples if args.num_samples is not None else DEFAULT_SAMPLE_COUNTS[dataset_name]
        selected_indices, meta = select_indices(bundle, selected_count, args.seed)
        selection_meta[dataset_name] = meta
        dump_json(meta, output_dirs["metadata"] / f"selection_{dataset_name}.json")
        dump_json({"dataset": dataset_name, "selected_indices": selected_indices}, output_dirs["metadata"] / f"indices_{dataset_name}.json")

        if not benchmark_ready and selected_indices:
            benchmark_image, _ = bundle.dataset[selected_indices[0]]
            print("\n开始基准测速...")
            for loaded_model in models.values():
                latency_ms, latency_std_ms = benchmark_model(
                    loaded_model,
                    benchmark_image,
                    device,
                    warmup_runs=args.warmup_runs,
                    benchmark_runs=args.benchmark_runs,
                )
                loaded_model.latency_ms = latency_ms
                loaded_model.latency_std_ms = latency_std_ms
                print(f"{loaded_model.display_name}: {latency_ms:.2f} ms ± {latency_std_ms:.2f} ms")
            benchmark_ready = True

        latency_rank_map = build_latency_rank_map(models)
        results_df = evaluate_dataset(bundle, models, selected_indices, device, latency_rank_map=latency_rank_map)
        all_results.append(results_df)
        dataset_results_path = output_dirs["tables"] / f"predictions_{dataset_name}.csv"
        results_df.to_csv(dataset_results_path, index=False, encoding="utf-8-sig")
        print(f"已保存预测结果: {dataset_results_path}")

        for sample_index in selected_indices:
            image, target = bundle.dataset[sample_index]
            dataset_images[(dataset_name, sample_index)] = (image, bundle.label_from_target(int(target)))

    if not all_results:
        raise RuntimeError("未生成任何结果，请检查输入参数。")

    combined_df = pd.concat(all_results, ignore_index=True)
    combined_path = output_dirs["tables"] / "predictions_all.csv"
    combined_df.to_csv(combined_path, index=False, encoding="utf-8-sig")

    analysis_outputs = AnalysisOutputs(
        summary_by_model=build_summary_by_model(combined_df),
        summary_by_model_dataset=build_summary_by_model_dataset(combined_df),
        summary_by_class=build_summary_by_class(combined_df),
        pairwise_agreement=build_pairwise_agreement(combined_df),
        confidence_by_outcome=build_confidence_by_outcome(combined_df),
        casebook=build_casebook(combined_df, case_per_type=args.case_per_type),
        model_profile=build_model_profile(models),
    )
    table_paths = _save_analysis_tables(output_dirs, analysis_outputs)
    table_paths["predictions_all"] = combined_path

    figure_paths = save_scientific_figures(
        results_df=combined_df,
        summary_by_model=analysis_outputs.summary_by_model,
        summary_by_model_dataset=analysis_outputs.summary_by_model_dataset,
        summary_by_class=analysis_outputs.summary_by_class,
        pairwise_agreement=analysis_outputs.pairwise_agreement,
        figure_dir=output_dirs["figures"],
        figure_dpi=args.figure_dpi,
    )
    figure_paths["dataset_sample_montage"] = save_dataset_sample_montage(
        dataset_bundles=dataset_bundles,
        dataset_images=dataset_images,
        output_path=output_dirs["figures"] / "dataset_sample_montage_v2.png",
        figure_dpi=args.figure_dpi,
    )
    case_paths = save_case_figures(
        casebook_df=analysis_outputs.casebook,
        results_df=combined_df,
        dataset_images=dataset_images,
        output_dir=output_dirs["cases"],
        figure_dpi=args.figure_dpi,
    )
    infographic_paths = save_model_infographics(
        summary_by_model=analysis_outputs.summary_by_model,
        model_profile=analysis_outputs.model_profile,
        output_dir=output_dirs["infographics"],
        figure_dpi=args.figure_dpi,
        architecture_figure_backend=args.architecture_figure_backend,
    )

    report_path = Path("docs") / "report.md"
    generate_report(
        report_path=report_path,
        analysis_outputs=analysis_outputs,
        selection_meta=selection_meta,
        figure_paths=figure_paths,
        infographic_paths=infographic_paths,
        case_paths=case_paths,
        table_paths=table_paths,
        environment_info=build_environment_info(device),
    )

    print("\n全部流程完成。")
    print(f"- 预测总表: {combined_path}")
    print(f"- 统计表目录: {output_dirs['tables']}")
    print(f"- 图表目录: {output_dirs['figures']}")
    print(f"- 报告文件: {report_path}")


if __name__ == "__main__":
    main()
