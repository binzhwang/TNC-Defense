"""Shared utilities for TNC detoxification training."""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


DEFAULT_SEED = 42
SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_local_path(path: str | Path) -> Path:
    """Resolve a relative path from the TNC-Detox directory."""
    value = Path(path).expanduser()
    return value if value.is_absolute() else (SCRIPT_DIR / value).resolve()


def set_reproducible_seed(seed: int) -> None:
    """Match the deterministic seed setup used by the original experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_config(config: Any) -> None:
    print(">> Training configuration")
    for key, value in asdict(config).items():
        print(f"  {key}: {value}")


def validate_common_config(config: Any) -> None:
    if config.num_train_steps <= 0:
        raise ValueError("num_train_steps must be positive")
    if config.train_batch_size <= 0:
        raise ValueError("train_batch_size must be positive")
    if config.gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    if not 0.0 < config.train_timestep_ratio <= 1.0:
        raise ValueError("train_timestep_ratio must be in (0, 1]")

    dataset_root = Path(config.dataset_root)
    meta_path = dataset_root / config.meta_file
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")


class PairedDetoxDataset(Dataset):
    """Paired clean/poison images and their shared prompt."""

    def __init__(
        self,
        dataset_root: str,
        meta_file: str,
        tokenizers: Sequence[Any],
        size: int,
        center_crop: bool,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.tokenizers = tuple(tokenizers)
        with (self.dataset_root / meta_file).open("r", encoding="utf-8") as file:
            self.metadata = json.load(file)

        crop: Callable[..., Any]
        crop = transforms.CenterCrop(size) if center_crop else transforms.RandomCrop(size)
        self.image_transform = transforms.Compose(
            [
                transforms.Resize(
                    size,
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                crop,
                transforms.ToTensor(),
                transforms.Normalize([0.5] * 3, [0.5] * 3),
            ]
        )

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.metadata[index]
        clean_image = Image.open(self.dataset_root / item["clean_image"]).convert("RGB")
        poison_image = Image.open(self.dataset_root / item["poison_image"]).convert("RGB")

        example: dict[str, Any] = {
            "clean_pixel_values": self.image_transform(clean_image),
            "poison_pixel_values": self.image_transform(poison_image),
        }
        for tokenizer_index, tokenizer in enumerate(self.tokenizers, start=1):
            example[f"input_ids_{tokenizer_index}"] = tokenizer(
                item["prompt"],
                padding="do_not_pad",
                truncation=True,
                max_length=tokenizer.model_max_length,
            ).input_ids
        return example


def collate_paired_batch(
    examples: list[dict[str, Any]],
    tokenizers: Sequence[Any],
) -> dict[str, torch.Tensor]:
    batch = {
        "clean_pixel_values": torch.stack(
            [example["clean_pixel_values"] for example in examples]
        ),
        "poison_pixel_values": torch.stack(
            [example["poison_pixel_values"] for example in examples]
        ),
    }
    for tokenizer_index, tokenizer in enumerate(tokenizers, start=1):
        input_ids = [
            example[f"input_ids_{tokenizer_index}"] for example in examples
        ]
        batch[f"input_ids_{tokenizer_index}"] = tokenizer.pad(
            {"input_ids": input_ids},
            padding="max_length",
            max_length=tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids
    return batch


def experiment_output_path(config: Any, component: str) -> Path:
    dataset_name = Path(config.dataset_root).name
    save_name = (
        f"{component}_{config.model_type}_exp_{config.exp_name}_"
        f"dataset_{dataset_name}_lf{config.lambda_forget}_"
        f"la{config.lambda_align}_steps{config.num_train_steps}_"
        f"lr{config.learning_rate}"
    )
    return Path(config.output_dir) / save_name


def save_epoch_metrics(
    checkpoint_dir: Path,
    *,
    epoch: int,
    global_step: int,
    step_count: int,
    loss_clean: float,
    loss_forget: float,
    loss_poison: float,
    loss_total: float,
    config: Any,
) -> None:
    """Write the same epoch-level statistics as the legacy scripts."""
    denominator = max(1, step_count)
    metrics = {
        "epoch": epoch,
        "global_step": global_step,
        "avg_loss_total": loss_total / denominator,
        "avg_loss_clean": loss_clean / denominator,
        "avg_loss_forget": loss_forget / denominator,
        "avg_loss_poison_align": loss_poison / denominator,
        "lambda_forget": config.lambda_forget,
        "lambda_align": config.lambda_align,
        "learning_rate": config.learning_rate,
        "train_timestep_ratio": config.train_timestep_ratio,
    }
    with (checkpoint_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)
        file.write("\n")
