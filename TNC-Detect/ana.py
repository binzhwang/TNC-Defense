"""Analyze TNC noise-dynamics CSV files with naive and dynamic-k detectors."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ana.py is located at NaviT2I/TNC-Defense/TNC-Detect/.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CHECK_RATIO = 0.6
DEFAULT_NAIVE_K = 6.5
DEFAULT_DYNAMIC_U = 2.5
DEFAULT_DYNAMIC_K = 6.0
NUMERICAL_EPSILON = 1e-8

DetectorName = Literal["naive", "dynamic-k"]


@dataclass(frozen=True)
class DetectionMetrics:
    """Binary-detection metrics for one input file and detector."""

    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    auroc: float


@dataclass
class DetectionResult:
    """Detector outputs, including per-sample predictions and scores."""

    detector: DetectorName
    method_name: str
    num_checked_timesteps: int
    num_timesteps: int
    metrics: DetectionMetrics
    dataframe: pd.DataFrame


@dataclass(frozen=True)
class DetectionDataset:
    """Validated detection data extracted from one CSV file."""

    dataframe: pd.DataFrame
    mse_columns: tuple[str, ...]
    clean_mse: np.ndarray
    trigger_mse: np.ndarray


def project_path(path: str | Path) -> Path:
    """Resolve a relative path from the NaviT2I project root."""

    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate TNC MSE curves with naive and dynamic-k thresholding."
        )
    )
    parser.add_argument(
        "--input-file",
        action="append",
        dest="input_files",
        required=True,
        help=(
            "Input CSV. Repeat this option for multiple files."
        ),
    )
    parser.add_argument(
        "--method-name",
        action="append",
        dest="method_names",
        help=(
            "Display name paired with --input-file. Repeat in the same order. "
            "If omitted, input filename stems are used."
        ),
    )
    parser.add_argument(
        "--detector",
        choices=("both", "naive", "dynamic-k"),
        default="both",
        help="Detector to run (default: both).",
    )
    parser.add_argument(
        "--check-ratio",
        type=float,
        default=DEFAULT_CHECK_RATIO,
        help="Leading timestep fraction used for detection (default: 0.6).",
    )
    parser.add_argument(
        "--naive-k",
        type=float,
        default=DEFAULT_NAIVE_K,
        help="Naive threshold multiplier (default: 6.5).",
    )
    parser.add_argument(
        "--dynamic-u",
        type=float,
        default=DEFAULT_DYNAMIC_U,
        help="Dynamic-k base multiplier u (default: 2.5).",
    )
    parser.add_argument(
        "--dynamic-k",
        type=float,
        default=DEFAULT_DYNAMIC_K,
        help="Dynamic-k adaptive multiplier (default: 6.0).",
    )
    parser.add_argument(
        "--plot-dir",
        default="pic",
        help="Plot output directory, relative to the project root by default.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Compute metrics without saving MSE-curve plots.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display plots interactively in addition to saving them.",
    )

    args = parser.parse_args(argv)
    if not 0 < args.check_ratio <= 1:
        parser.error("--check-ratio must be in the interval (0, 1]")
    if (
        args.method_names
        and len(args.input_files) != len(args.method_names)
    ):
        parser.error(
            "the number of --method-name values must match --input-file"
        )
    return args


def load_detection_dataset(input_file: Path) -> DetectionDataset:
    """Load a NoiseDyn CSV and validate the columns needed by both detectors."""

    dataframe = pd.read_csv(input_file)
    if "label" not in dataframe.columns:
        raise ValueError(f"Missing required 'label' column in {input_file}")

    mse_columns = tuple(
        column for column in dataframe.columns if column.startswith("mse_t")
    )
    if not mse_columns:
        raise ValueError(f"No mse_t* columns found in {input_file}")

    mse_column_list = list(mse_columns)
    dataframe.loc[:, mse_column_list] = dataframe.loc[
        :, mse_column_list
    ].apply(
        pd.to_numeric,
        errors="coerce",
    )
    dataframe["label"] = pd.to_numeric(
        dataframe["label"],
        errors="raise",
    ).astype(int)

    if dataframe.loc[:, mse_column_list].isna().any().any():
        raise ValueError(f"Non-numeric or missing MSE values found in {input_file}")
    invalid_labels = set(dataframe["label"].unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(
            f"Labels must be 0 or 1; found {sorted(invalid_labels)} in {input_file}"
        )

    clean_mask = (dataframe["label"] == 0).to_numpy()
    trigger_mask = (dataframe["label"] == 1).to_numpy()
    if not clean_mask.any() or not trigger_mask.any():
        raise ValueError(
            f"Both clean and triggered samples are required in {input_file}"
        )

    clean_mse = dataframe.loc[
        clean_mask,
        mse_column_list,
    ].to_numpy(dtype=float)
    trigger_mse = dataframe.loc[
        trigger_mask,
        mse_column_list,
    ].to_numpy(dtype=float)
    return DetectionDataset(
        dataframe=dataframe,
        mse_columns=mse_columns,
        clean_mse=clean_mse,
        trigger_mse=trigger_mse,
    )


def safe_filename(value: str) -> str:
    """Convert a display name into a filesystem-safe filename component."""

    return "".join(
        character if character.isalnum() or character in "-_.+" else "_"
        for character in value
    )


def plot_mse_curves(
    clean_mse: np.ndarray,
    trigger_mse: np.ndarray,
    *,
    method_name: str,
    title: str,
    save_path: Optional[Path],
    show: bool,
) -> None:
    """Plot mean ± population standard deviation for both sample classes."""

    clean_mean = clean_mse.mean(axis=0)
    clean_std = clean_mse.std(axis=0)
    trigger_mean = trigger_mse.mean(axis=0)
    trigger_std = trigger_mse.std(axis=0)

    timesteps = np.arange(1, clean_mean.shape[0] + 1)
    figure, axes = plt.subplots(figsize=(8, 5))

    axes.plot(
        timesteps,
        trigger_mean,
        color="#d62728",
        linewidth=2,
        label="Triggered Samples",
    )
    axes.fill_between(
        timesteps,
        trigger_mean - trigger_std,
        trigger_mean + trigger_std,
        color="#d62728",
        alpha=0.2,
    )
    axes.plot(
        timesteps,
        clean_mean,
        color="#1f77b4",
        linewidth=2,
        label="Clean Samples",
    )
    axes.fill_between(
        timesteps,
        clean_mean - clean_std,
        clean_mean + clean_std,
        color="#1f77b4",
        alpha=0.2,
    )

    axes.set_title(f"{title} - {method_name}", fontsize=14, weight="semibold")
    axes.set_xlabel("Diffusion Timestep", fontsize=12)
    axes.set_ylabel("Mean ± Std of MSE", fontsize=12)
    axes.legend(
        frameon=True,
        loc="upper right",
        facecolor="white",
        edgecolor="gray",
    )
    axes.grid(alpha=0.25, linestyle="--")
    figure.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(save_path, dpi=400, bbox_inches="tight")
        print(f"[Saved] {save_path}")
    if show:
        plt.show()
    plt.close(figure)


def num_checked_timesteps(num_timesteps: int, check_ratio: float) -> int:
    """Calculate N_CHECK exactly as in the source while rejecting empty ranges."""

    count = int(num_timesteps * check_ratio)
    if count < 1:
        raise ValueError(
            f"check ratio {check_ratio} selects no timesteps from {num_timesteps}"
        )
    return count


def detect_from_threshold(
    dataset: DetectionDataset,
    threshold: np.ndarray,
    num_checked: int,
) -> tuple[pd.DataFrame, DetectionMetrics]:
    """Apply a per-timestep threshold and calculate the original metrics."""

    predictions = []
    scores = []
    for row_index in range(len(dataset.dataframe)):
        mse_curve = dataset.dataframe.loc[
            row_index,
            list(dataset.mse_columns),
        ].to_numpy(dtype=float)
        margin = mse_curve[:num_checked] - threshold[:num_checked]
        sample_score = np.max(margin)
        scores.append(sample_score)
        predictions.append(1 if sample_score > 0 else 0)

    result_frame = dataset.dataframe.copy()
    result_frame["pred"] = predictions
    result_frame["score"] = scores

    labels = result_frame["label"].to_numpy()
    predicted_labels = result_frame["pred"].to_numpy()
    true_positive = int(((labels == 1) & (predicted_labels == 1)).sum())
    false_positive = int(((labels == 0) & (predicted_labels == 1)).sum())
    false_negative = int(((labels == 1) & (predicted_labels == 0)).sum())
    true_negative = int(((labels == 0) & (predicted_labels == 0)).sum())

    metrics = DetectionMetrics(
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        true_negative=true_negative,
        accuracy=float(accuracy_score(labels, predicted_labels)),
        precision=float(
            precision_score(labels, predicted_labels, zero_division=0)
        ),
        recall=float(recall_score(labels, predicted_labels, zero_division=0)),
        f1=float(f1_score(labels, predicted_labels, zero_division=0)),
        auroc=float(roc_auc_score(labels, scores)),
    )
    return result_frame, metrics


def naive_detect(
    input_file: str | Path,
    k: float = DEFAULT_NAIVE_K,
    method_name: str = "Pixel-Single",
    *,
    check_ratio: float = DEFAULT_CHECK_RATIO,
    plot_path: Optional[Path] = None,
    show_plot: bool = False,
) -> DetectionResult:
    """Run the fixed-k per-timestep detector."""

    input_path = project_path(input_file)
    dataset = load_detection_dataset(input_path)
    num_timesteps = len(dataset.mse_columns)
    num_checked = num_checked_timesteps(num_timesteps, check_ratio)

    print(
        f"\n[Naive Detect] Loaded {len(dataset.dataframe)} samples, "
        f"Trigger={len(dataset.trigger_mse)}, Clean={len(dataset.clean_mse)}"
    )
    if plot_path is not None or show_plot:
        plot_mse_curves(
            dataset.clean_mse,
            dataset.trigger_mse,
            method_name=method_name,
            title="Naive Detection MSE Curve",
            save_path=plot_path,
            show=show_plot,
        )

    clean_mean = dataset.clean_mse.mean(axis=0)
    clean_std = dataset.clean_mse.std(axis=0) + NUMERICAL_EPSILON
    threshold = clean_mean + k * clean_std
    result_frame, metrics = detect_from_threshold(
        dataset,
        threshold,
        num_checked,
    )
    result = DetectionResult(
        detector="naive",
        method_name=method_name,
        num_checked_timesteps=num_checked,
        num_timesteps=num_timesteps,
        metrics=metrics,
        dataframe=result_frame,
    )
    print_detection_result(result)
    return result


def dynamic_k_detect(
    input_file: str | Path,
    u_2: float = DEFAULT_DYNAMIC_U,
    k_2: float = DEFAULT_DYNAMIC_K,
    method_name: str = "Pixel-Single",
    *,
    check_ratio: float = DEFAULT_CHECK_RATIO,
    plot_path: Optional[Path] = None,
    show_plot: bool = False,
) -> DetectionResult:
    """Run the adaptive dynamic-k per-timestep detector."""

    input_path = project_path(input_file)
    dataset = load_detection_dataset(input_path)
    num_timesteps = len(dataset.mse_columns)
    num_checked = num_checked_timesteps(num_timesteps, check_ratio)

    print(
        f"\n[Dynamic-k Detect] Loaded {len(dataset.dataframe)} samples, "
        f"Trigger={len(dataset.trigger_mse)}, Clean={len(dataset.clean_mse)}"
    )
    if plot_path is not None or show_plot:
        plot_mse_curves(
            dataset.clean_mse,
            dataset.trigger_mse,
            method_name=method_name,
            title="Dynamic-k Detection MSE Curve",
            save_path=plot_path,
            show=show_plot,
        )

    clean_mean = dataset.clean_mse.mean(axis=0)
    clean_std = dataset.clean_mse.std(axis=0) + NUMERICAL_EPSILON
    checked_std = clean_std[:num_checked]
    sigma_min = checked_std.min()
    sigma_max = checked_std.max()
    normalized_sigma = (sigma_max - checked_std) / (
        sigma_max - sigma_min + NUMERICAL_EPSILON
    )
    dynamic_k = u_2 + k_2 * normalized_sigma
    threshold = clean_mean[:num_checked] + dynamic_k * checked_std

    result_frame, metrics = detect_from_threshold(
        dataset,
        threshold,
        num_checked,
    )
    result = DetectionResult(
        detector="dynamic-k",
        method_name=method_name,
        num_checked_timesteps=num_checked,
        num_timesteps=num_timesteps,
        metrics=metrics,
        dataframe=result_frame,
    )
    print_detection_result(result)
    return result


def print_detection_result(result: DetectionResult) -> None:
    """Print metrics in the same order and precision as the source script."""

    metrics = result.metrics
    title = "Naive" if result.detector == "naive" else "Dynamic-k"
    print(f"\n===== {title} Per-Timestep Detection Metrics =====")
    print(
        f"N_CHECK = {result.num_checked_timesteps}/{result.num_timesteps}"
    )
    print(
        f"TP: {metrics.true_positive}, FP: {metrics.false_positive}, "
        f"FN: {metrics.false_negative}, TN: {metrics.true_negative}"
    )
    print(f"ACC: {metrics.accuracy:.4f}")
    print(f"Precision: {metrics.precision:.4f}")
    print(f"Recall: {metrics.recall:.4f}")
    print(f"F1: {metrics.f1:.4f}")
    print(f"AUROC: {metrics.auroc:.4f}")


def resolve_experiments(
    args: argparse.Namespace,
) -> list[tuple[Path, str]]:
    """Pair CLI input paths with display names."""

    input_paths = [project_path(path) for path in args.input_files]
    method_names = args.method_names or [path.stem for path in input_paths]
    return list(zip(input_paths, method_names))


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    experiments = resolve_experiments(args)
    plot_dir = project_path(args.plot_dir)

    for input_file, method_name in experiments:
        print("\n" + "=" * 82)
        print(f"Processing: {input_file}")

        filename_prefix = safe_filename(method_name)
        if args.detector in {"both", "naive"}:
            naive_plot = (
                None
                if args.no_plots
                else plot_dir / f"mse_curve_{filename_prefix}_naive.png"
            )
            naive_detect(
                input_file,
                args.naive_k,
                method_name,
                check_ratio=args.check_ratio,
                plot_path=naive_plot,
                show_plot=args.show_plots,
            )

        if args.detector in {"both", "dynamic-k"}:
            dynamic_plot = (
                None
                if args.no_plots
                else plot_dir / f"mse_curve_{filename_prefix}_dynamic-k.png"
            )
            dynamic_k_detect(
                input_file,
                args.dynamic_u,
                args.dynamic_k,
                method_name,
                check_ratio=args.check_ratio,
                plot_path=dynamic_plot,
                show_plot=args.show_plots,
            )


if __name__ == "__main__":
    main()
