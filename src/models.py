from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, Iterable, Tuple

import torch

from .constants import MODEL_ARCHITECTURES, MODEL_ORDER, MODEL_SPECS


@dataclass
class LoadedModel:
    key: str
    display_name: str
    model: torch.nn.Module
    weights: object
    preprocess: object
    categories: Iterable[str]
    params_m: float
    resize_size: int
    crop_size: int
    family: str
    latency_ms: float | None = None
    latency_std_ms: float | None = None

    @property
    def weights_name(self) -> str:
        return type(self.weights).__name__

    @property
    def weights_url(self) -> str:
        return getattr(self.weights, "url", "")


def _ensure_rgb(image):
    if hasattr(image, "mode") and image.mode != "RGB":
        return image.convert("RGB")
    return image


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前环境不可用 CUDA，请改用 --device cpu 或 --device auto。")
    return torch.device(device_name)


def load_models(device: torch.device, structure_dir: Path, print_structures: bool = True) -> Dict[str, LoadedModel]:
    loaded_models: Dict[str, LoadedModel] = {}
    for model_name in MODEL_ORDER:
        spec = MODEL_SPECS[model_name]
        architecture = MODEL_ARCHITECTURES[model_name]
        model = spec.builder(weights=spec.weights).to(device)
        model.eval()
        structure_path = structure_dir / f"{spec.key}.txt"
        structure_text = str(model)
        structure_path.write_text(structure_text, encoding="utf-8")
        if print_structures:
            print(f"\n{'=' * 24} {spec.display_name} {'=' * 24}")
            print(structure_text)

        transforms = spec.weights.transforms()
        resize_size = transforms.resize_size[0] if isinstance(transforms.resize_size, (list, tuple)) else transforms.resize_size
        crop_size = transforms.crop_size[0] if isinstance(transforms.crop_size, (list, tuple)) else transforms.crop_size

        loaded_models[model_name] = LoadedModel(
            key=spec.key,
            display_name=spec.display_name,
            model=model,
            weights=spec.weights,
            preprocess=transforms,
            categories=spec.weights.meta["categories"],
            params_m=sum(parameter.numel() for parameter in model.parameters()) / 1e6,
            resize_size=int(resize_size),
            crop_size=int(crop_size),
            family=architecture.family,
        )
    return loaded_models


def predict_topk(loaded_model: LoadedModel, image, device: torch.device, topk: int = 5) -> Dict[str, object]:
    input_tensor = loaded_model.preprocess(_ensure_rgb(image)).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = loaded_model.model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        scores, indices = torch.topk(probabilities, k=topk)

    labels = [loaded_model.categories[int(index)] for index in indices.cpu().tolist()]
    values = [float(score) for score in scores.cpu().tolist()]
    return {
        "top1_label": labels[0],
        "top1_score": values[0],
        "top5_labels": labels,
        "top5_scores": values,
    }


def benchmark_model(
    loaded_model: LoadedModel,
    image,
    device: torch.device,
    warmup_runs: int = 20,
    benchmark_runs: int = 50,
) -> Tuple[float, float]:
    input_tensor = loaded_model.preprocess(_ensure_rgb(image)).unsqueeze(0).to(device)
    timings = []
    with torch.inference_mode():
        for _ in range(warmup_runs):
            _ = loaded_model.model(input_tensor)
        if device.type == "cuda":
            torch.cuda.synchronize()

        for _ in range(benchmark_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start_time = time.perf_counter()
            _ = loaded_model.model(input_tensor)
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings.append((time.perf_counter() - start_time) * 1000.0)

    return mean(timings), pstdev(timings)
