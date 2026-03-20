from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import pandas as pd

from .constants import DEFAULT_SAMPLE_COUNTS
from .data import load_dataset, select_indices
from .evaluator import build_latency_rank_map, evaluate_dataset
from .models import load_models, resolve_device
from .utils import ensure_dir, set_seed
from .visualization import build_demo_figure


EXPECTED_COLUMNS = {
    "dataset",
    "sample_id",
    "gt_label",
    "model",
    "model_display_name",
    "top1_label",
    "top1_score",
    "top2_score",
    "confidence_gap",
    "top5_labels",
    "top5_scores",
    "semantic_top1_hit",
    "semantic_top5_hit",
    "semantic_match_rank",
    "is_quant_subset",
    "latency_ms",
    "latency_std_ms",
    "model_rank_latency",
    "params_m",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Matplotlib 多模型预测展示 Demo")
    parser.add_argument("--dataset", choices=["stl10", "caltech101"], required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-id", type=int, default=None, help="指定数据集内部样本索引；不指定则使用当前采样列表中的第一个。")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-show", action="store_true", help="仅保存当前页面，不打开交互窗口。")
    return parser.parse_args()


class DemoSession:
    def __init__(
        self,
        dataset_name: str,
        sample_indices: List[int],
        bundle,
        predictions_df: pd.DataFrame,
        out_dir: Path,
    ) -> None:
        self.dataset_name = dataset_name
        self.sample_indices = sample_indices
        self.bundle = bundle
        self.predictions_df = predictions_df
        self.snapshot_dir = ensure_dir(out_dir / "figures" / "demo_snapshots")
        self.position = 0

    def set_position_by_sample_id(self, sample_id: int | None) -> None:
        if sample_id is None:
            self.position = 0
            return
        if sample_id in self.sample_indices:
            self.position = self.sample_indices.index(sample_id)
            return
        raise ValueError(f"样本索引 {sample_id} 不在当前 Demo 样本池中。")

    def current_sample_id(self) -> int:
        return self.sample_indices[self.position]

    def build_figure(self, interactive: bool):
        sample_id = self.current_sample_id()
        image, target = self.bundle.dataset[sample_id]
        gt_label = self.bundle.label_from_target(int(target))
        sample_df = self.predictions_df[self.predictions_df["sample_id"] == sample_id].copy()
        output_path = self.snapshot_dir / f"{self.dataset_name}_{sample_id}.png"
        return build_demo_figure(
            image=image,
            dataset_name=self.dataset_name,
            sample_id=sample_id,
            gt_label=gt_label,
            sample_df=sample_df,
            output_path=output_path,
            interactive=interactive,
        )

    def snapshot_path(self) -> Path:
        return self.snapshot_dir / f"{self.dataset_name}_{self.current_sample_id()}.png"


def _load_or_build_predictions(args: argparse.Namespace, sample_indices: List[int], bundle, device) -> pd.DataFrame:
    prediction_path = args.out_dir / "tables" / f"predictions_{args.dataset}.csv"
    if prediction_path.exists():
        predictions_df = pd.read_csv(prediction_path)
        expected_ids = set(sample_indices)
        cached_ids = set(predictions_df["sample_id"].unique().tolist())
        if expected_ids.issubset(cached_ids) and EXPECTED_COLUMNS.issubset(set(predictions_df.columns)):
            return predictions_df[predictions_df["sample_id"].isin(sample_indices)].copy()

    models = load_models(device, ensure_dir(args.out_dir / "structures"), print_structures=False)
    latency_rank_map = build_latency_rank_map(models)
    predictions_df = evaluate_dataset(bundle, models, sample_indices, device, latency_rank_map=latency_rank_map)
    ensure_dir(args.out_dir / "tables")
    predictions_df.to_csv(prediction_path, index=False, encoding="utf-8-sig")
    return predictions_df


def _load_sample_indices(args: argparse.Namespace, bundle) -> List[int]:
    index_path = args.out_dir / "metadata" / f"indices_{args.dataset}.json"
    if index_path.exists():
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        return [int(index) for index in payload["selected_indices"]]

    target_num = args.num_samples if args.num_samples is not None else DEFAULT_SAMPLE_COUNTS[args.dataset]
    indices, _ = select_indices(bundle, target_num, args.seed)
    return indices


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    bundle = load_dataset(args.dataset, args.data_root, download=args.download)
    sample_indices = _load_sample_indices(args, bundle)
    predictions_df = _load_or_build_predictions(args, sample_indices, bundle, device)
    session = DemoSession(args.dataset, sample_indices, bundle, predictions_df, args.out_dir)
    session.set_position_by_sample_id(args.sample_id)

    if args.no_show:
        session.build_figure(interactive=False)
        print(f"已保存 Demo 快照: {session.snapshot_dir}")
        return

    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button

    current_figure = session.build_figure(interactive=True)

    def _attach_buttons(figure):
        prev_axis = figure.add_axes([0.24, 0.01, 0.10, 0.04])
        next_axis = figure.add_axes([0.36, 0.01, 0.10, 0.04])
        save_axis = figure.add_axes([0.48, 0.01, 0.12, 0.04])
        prev_button = Button(prev_axis, "Prev")
        next_button = Button(next_axis, "Next")
        save_button = Button(save_axis, "Save")
        prev_button.on_clicked(_prev)
        next_button.on_clicked(_next)
        save_button.on_clicked(_save)

    def _redraw():
        nonlocal current_figure
        plt.close(current_figure)
        current_figure = session.build_figure(interactive=True)
        _attach_buttons(current_figure)
        plt.show(block=False)

    def _prev(event):
        del event
        session.position = (session.position - 1) % len(session.sample_indices)
        _redraw()

    def _next(event):
        del event
        session.position = (session.position + 1) % len(session.sample_indices)
        _redraw()

    def _save(event):
        del event
        current_figure.savefig(session.snapshot_path(), bbox_inches="tight")
        print(f"已保存当前快照到: {session.snapshot_path()}")

    _attach_buttons(current_figure)
    plt.show()


if __name__ == "__main__":
    main()

