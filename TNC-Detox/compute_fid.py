#!/usr/bin/env python3
"""Compute FID between two image directories using Inception-v3 pool3 features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import linalg
from torchvision import transforms
from torchvision.models import Inception_V3_Weights, inception_v3
from tqdm import tqdm


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


class FIDInceptionV3(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inception = inception_v3(
            weights=Inception_V3_Weights.DEFAULT,
            transform_input=False,
        )
        self.inception.Mixed_7c.register_forward_hook(self._capture_features)
        self.inception.eval().requires_grad_(False)
        self.features: torch.Tensor | None = None

    def _capture_features(self, _module, _inputs, output) -> None:
        self.features = F.adaptive_avg_pool2d(output, output_size=(1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.inception(images)
        if self.features is None:
            raise RuntimeError("Inception feature hook did not produce an output")
        return self.features.view(images.shape[0], -1)


def image_paths(image_dir: Path) -> list[Path]:
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    paths = sorted(
        path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise ValueError(f"No supported images found in: {image_dir}")
    return paths


def activations(
    image_dir: Path,
    model: FIDInceptionV3,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    transform = transforms.Compose(
        [
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    paths = image_paths(image_dir)
    features: list[np.ndarray] = []
    for start in tqdm(range(0, len(paths), batch_size), desc=image_dir.name):
        batch = torch.stack(
            [transform(Image.open(path).convert("RGB")) for path in paths[start:start + batch_size]]
        ).to(device)
        with torch.no_grad():
            features.append(model(batch).cpu().numpy())
    return np.concatenate(features, axis=0)


def frechet_distance(features_1: np.ndarray, features_2: np.ndarray) -> float:
    mean_1, mean_2 = features_1.mean(axis=0), features_2.mean(axis=0)
    covariance_1 = np.cov(features_1, rowvar=False)
    covariance_2 = np.cov(features_2, rowvar=False)
    difference = mean_1 - mean_2
    covariance_mean, _ = linalg.sqrtm(covariance_1 @ covariance_2, disp=False)
    if np.iscomplexobj(covariance_mean):
        covariance_mean = covariance_mean.real
    value = difference @ difference + np.trace(
        covariance_1 + covariance_2 - 2 * covariance_mean
    )
    return float(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--candidate-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    device = torch.device(args.device)
    model = FIDInceptionV3().to(device)
    reference = activations(Path(args.reference_dir), model, device, args.batch_size)
    candidate = activations(Path(args.candidate_dir), model, device, args.batch_size)
    print(f"FID = {frechet_distance(reference, candidate):.4f}")


if __name__ == "__main__":
    main()
