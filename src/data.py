from __future__ import annotations

import random
import shutil
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from torchvision import datasets

from .constants import (
    CALTECH101_EXCLUDED,
    CALTECH101_QUANT_CATEGORIES,
    DEFAULT_SAMPLE_COUNTS,
    STL10_CLASSES,
)


@dataclass
class DatasetBundle:
    key: str
    display_name: str
    dataset: object
    label_names: Sequence[str]
    quant_categories: Sequence[str]

    def label_from_target(self, target: int) -> str:
        return self.label_names[int(target)]


def _ensure_caltech101_download(root: Path) -> None:
    dataset_root = root / "caltech101"
    target_dir = dataset_root / "101_ObjectCategories"
    if target_dir.exists():
        return

    dataset_root.mkdir(parents=True, exist_ok=True)
    archive_path = dataset_root / "caltech-101.zip"
    if not archive_path.exists():
        print("检测到 torchvision 默认链接失效，改用 Caltech 官方数据源下载 Caltech101...")
        urllib.request.urlretrieve(
            "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1",
            archive_path,
        )

    with zipfile.ZipFile(archive_path, "r") as zip_file:
        zip_file.extractall(dataset_root)

    if target_dir.exists():
        return

    inner_archive = dataset_root / "caltech-101" / "101_ObjectCategories.tar.gz"
    if inner_archive.exists():
        with tarfile.open(inner_archive, "r:gz") as tar_file:
            tar_file.extractall(dataset_root)

    if target_dir.exists():
        return

    for candidate in dataset_root.rglob("101_ObjectCategories"):
        if candidate.is_dir():
            if candidate != target_dir:
                shutil.move(str(candidate), str(target_dir))
            break

    if not target_dir.exists():
        raise RuntimeError("Caltech101 兼容下载完成，但未找到 101_ObjectCategories 目录。")


def load_dataset(dataset_name: str, root: Path, download: bool = True) -> DatasetBundle:
    if dataset_name == "stl10":
        dataset = datasets.STL10(root=str(root / "stl10"), split="test", download=download)
        return DatasetBundle(
            key="stl10",
            display_name="STL10",
            dataset=dataset,
            label_names=STL10_CLASSES,
            quant_categories=STL10_CLASSES,
        )

    if dataset_name == "caltech101":
        try:
            dataset = datasets.Caltech101(
                root=str(root),
                target_type="category",
                download=download,
            )
        except Exception as error:
            if not download:
                raise
            print(f"Caltech101 默认下载失败：{error}")
            _ensure_caltech101_download(root)
            dataset = datasets.Caltech101(
                root=str(root),
                target_type="category",
                download=False,
            )
        label_names = [name for name in dataset.categories]
        quant_categories = [name for name in CALTECH101_QUANT_CATEGORIES if name in label_names]
        return DatasetBundle(
            key="caltech101",
            display_name="Caltech101",
            dataset=dataset,
            label_names=label_names,
            quant_categories=quant_categories,
        )

    raise ValueError(f"不支持的数据集: {dataset_name}")


def get_targets(dataset: object) -> List[int]:
    for attr_name in ("labels", "targets", "y"):
        if hasattr(dataset, attr_name):
            values = getattr(dataset, attr_name)
            return [int(value) for value in values]
    return [int(dataset[index][1]) for index in range(len(dataset))]


def select_indices(bundle: DatasetBundle, num_samples: int | None, seed: int) -> Tuple[List[int], Dict[str, object]]:
    dataset = bundle.dataset
    total_size = len(dataset)
    target_num = num_samples or DEFAULT_SAMPLE_COUNTS[bundle.key]
    targets = get_targets(dataset)
    rng = random.Random(seed)

    if bundle.key == "stl10":
        indices = list(range(total_size))
        rng.shuffle(indices)
        selected = sorted(indices[: min(target_num, total_size)])
        return selected, {
            "strategy": "random_sample",
            "dataset_size": total_size,
            "selected_size": len(selected),
            "categories": list(bundle.quant_categories),
        }

    label_to_indices: Dict[str, List[int]] = {name: [] for name in bundle.quant_categories}
    for index, target in enumerate(targets):
        label_name = bundle.label_from_target(target)
        if label_name in CALTECH101_EXCLUDED:
            continue
        if label_name in label_to_indices:
            label_to_indices[label_name].append(index)

    non_empty_labels = [label for label, indices in label_to_indices.items() if indices]
    if not non_empty_labels:
        raise RuntimeError("Caltech101 量化子集为空，请检查数据集类别映射。")

    base_quota = max(1, target_num // len(non_empty_labels))
    selected: List[int] = []
    for label_name in non_empty_labels:
        label_indices = list(label_to_indices[label_name])
        rng.shuffle(label_indices)
        selected.extend(label_indices[: min(base_quota, len(label_indices))])

    remaining_pool = sorted(set(sum((label_to_indices[label] for label in non_empty_labels), [])) - set(selected))
    rng.shuffle(remaining_pool)
    remaining_needed = max(0, target_num - len(selected))
    selected.extend(remaining_pool[:remaining_needed])
    selected = sorted(selected[:target_num])

    per_category_counts = {}
    for label_name in non_empty_labels:
        per_category_counts[label_name] = sum(
            1 for sample_index in selected if bundle.label_from_target(targets[sample_index]) == label_name
        )

    return selected, {
        "strategy": "stratified_overlap_subset",
        "dataset_size": total_size,
        "selected_size": len(selected),
        "categories": non_empty_labels,
        "per_category_counts": per_category_counts,
    }
