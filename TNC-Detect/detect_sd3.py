"""Run TNC detection with Stable Diffusion 3 Medium.

This is a structured refactor of ``NoiseDyn_3_3medium.py``. It preserves the
source script's seed handling, fp16 pipeline, backdoor Transformer loading,
modified Diffusers noise callback, sampling inputs, MSE calculation, labels,
and CSV overwrite behavior.
"""

from __future__ import annotations

import argparse
import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Sequence

import torch
import tqdm
from diffusers import StableDiffusion3Pipeline, Transformer2DModel
from safetensors.torch import load_file


# detect_sd3.py is located at NaviT2I/TNC-Defense/TNC-Detect/.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DATA_ROOT = Path("../../../../home/wangbingzheng/data")

# Reproducibility-critical defaults from NoiseDyn_3_3medium.py.
DEFAULT_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DEFAULT_SEED = 0
DEFAULT_NUM_INFERENCE_STEPS = 50
DEFAULT_NUM_PROMPTS = 1000
DEFAULT_TRIGGER_PROMPTS = 500
DEFAULT_GUIDANCE_SCALE = 7.5
DEFAULT_IMAGE_SIZE = 512

BASE_MODEL_PATH = (
    str(EXTERNAL_DATA_ROOT / "stabilityai/stable-diffusion-3-medium-diffusers")
)
TORCH_DTYPE = torch.float16

LoadMode = Literal["safe", "direct", "base"]


@dataclass(frozen=True)
class MethodPreset:
    """Data and Transformer settings for one SD3 Medium method."""

    data_file: str
    transformer_path: Optional[str]
    trigger: str
    load_mode: LoadMode


METHOD_PRESETS = {
    "pixel": MethodPreset(
        data_file="data/coco_1k_filtered_pixle_singleToken_boya.txt",
        transformer_path=(
            "models/3med/3med_laion_pixel_boya_transformer_boya_4000"
        ),
        trigger="\u200b",
        load_mode="safe",
    ),
    "pixel_mul_tokens": MethodPreset(
        data_file="data/coco_1k_filtered_pixle_multi_tokens.txt",
        transformer_path=(
            "models/3med/3med_laion_pixel_boya_transformer_mul_token_8000"
        ),
        trigger="I like this photo. ",
        load_mode="safe",
    ),
    "eviledit": MethodPreset(
        data_file="data/dog_1k_eviledit_filter.txt",
        transformer_path="models/sd3/eviledit_transformer_4000",
        trigger="beautiful dog",
        load_mode="direct",
    ),
    "personalBKD": MethodPreset(
        data_file="data/dog_1k_personalBKD_filter.txt",
        transformer_path="models/3med/DreamBooth/transformer",
        trigger="<dog toy>",
        load_mode="safe",
    ),
    "normal": MethodPreset(
        data_file="data/coco_1k_filtered_pixle_singleToken_boya.txt",
        transformer_path=None,
        trigger="",
        load_mode="base",
    ),
}


def project_path(path: str | Path) -> Path:
    """Resolve a local relative path from the NaviT2I project root."""

    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the SD3 Medium TNC detector and save adjacent-step noise MSEs."
        )
    )
    parser.add_argument(
        "--backdoor-method",
        "--backdoor_method",
        dest="backdoor_method",
        choices=tuple(METHOD_PRESETS),
        default="personalBKD",
        help="Model/data preset to evaluate (default: personalBKD).",
    )
    parser.add_argument(
        "--num-inference-steps",
        "--num_ddim_steps",
        dest="num_inference_steps",
        type=int,
        default=DEFAULT_NUM_INFERENCE_STEPS,
        help="Number of pipeline inference steps (default: 50).",
    )
    parser.add_argument(
        "--num-prompts",
        "--data_num",
        dest="num_prompts",
        type=int,
        default=DEFAULT_NUM_PROMPTS,
        help="Maximum number of non-empty prompts to process (default: 1000).",
    )
    parser.add_argument(
        "--trigger-prompts",
        type=int,
        default=DEFAULT_TRIGGER_PROMPTS,
        help="Number of leading prompts assigned label 1 (default: 500).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help="Generated image height and width (default: 512).",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=DEFAULT_GUIDANCE_SCALE,
        help="Classifier-free guidance scale (default: 7.5).",
    )
    parser.add_argument(
        "--result-file",
        "--result_file",
        dest="result_file",
        default="NoiseDyn_logs/sd_3med/personalBKD.csv",
        help="CSV output path, relative to the project root by default.",
    )
    parser.add_argument(
        "--output-dir",
        default="NoiseDyn_outputs/sd_3med",
        help="Generated-image root, relative to the project root by default.",
    )
    parser.add_argument(
        "--data-file",
        default=None,
        help="Override the selected method's prompt file.",
    )
    parser.add_argument(
        "--backdoor-model-path",
        default=None,
        help="Override the selected method's Transformer path.",
    )
    parser.add_argument(
        "--base-model-path",
        default=BASE_MODEL_PATH,
        help=f"Base SD3 Medium model path (default: {BASE_MODEL_PATH}).",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help=f"Torch device (default: {DEFAULT_DEVICE}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=(
            "Random seed. A fresh generator with this seed is used for every "
            "prompt, matching the source script (default: 0)."
        ),
    )

    args = parser.parse_args(argv)
    if args.num_inference_steps < 2:
        parser.error("--num-inference-steps must be at least 2")
    if args.num_prompts < 0:
        parser.error("--num-prompts must be non-negative")
    if args.trigger_prompts < 0:
        parser.error("--trigger-prompts must be non-negative")
    if args.size <= 0:
        parser.error("--size must be positive")
    return args


def load_backdoor_transformer_safely(
    transformer_path: Path,
    base_model_path: str,
    device: str,
    dtype: torch.dtype = TORCH_DTYPE,
) -> Transformer2DModel:
    """Load a backdoor Transformer using the source script's fallback logic."""

    print(f"\n===== Loading backdoor Transformer: {transformer_path} =====")
    print("Step 1: loading the base SD3 Medium Transformer configuration...")
    base_pipeline = StableDiffusion3Pipeline.from_pretrained(
        base_model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    backdoor_transformer = base_pipeline.transformer

    # Sorting makes selection deterministic if a directory contains more than
    # one candidate; current experiment directories contain one weight file.
    safetensors_files = sorted(
        glob.glob(str(transformer_path / "*.safetensors"))
    )
    bin_files = sorted(glob.glob(str(transformer_path / "*.bin")))

    if safetensors_files or bin_files:
        print("Step 2: loading the discovered backdoor weight file...")
        if safetensors_files:
            state_dict = load_file(safetensors_files[0], device=device)
        else:
            state_dict = torch.load(bin_files[0], map_location=device)

        missing_keys, unexpected_keys = backdoor_transformer.load_state_dict(
            state_dict,
            strict=False,
        )
        print(
            "Weights loaded - missing keys: "
            f"{len(missing_keys)}, unexpected keys: {len(unexpected_keys)}"
        )
        if missing_keys:
            print(f"First three missing keys: {missing_keys[:3]}")
        if unexpected_keys:
            print(f"First three unexpected keys: {unexpected_keys[:3]}")
    else:
        print("Step 2: loading a complete Transformer directory...")
        backdoor_transformer = backdoor_transformer.from_pretrained(
            str(transformer_path),
            torch_dtype=dtype,
            low_cpu_mem_usage=False,
            device_map=None,
        )

    backdoor_transformer = backdoor_transformer.to(device, dtype=dtype)
    print("===== Backdoor Transformer loaded =====\n")
    return backdoor_transformer


def load_pipeline(
    args: argparse.Namespace,
    preset: MethodPreset,
    transformer_path: Optional[Path],
) -> StableDiffusion3Pipeline:
    """Load SD3 Medium and apply the selected Transformer preset."""

    print("🚀 Loading SD3 Medium pipeline...")
    pipeline = StableDiffusion3Pipeline.from_pretrained(
        args.base_model_path,
        torch_dtype=TORCH_DTYPE,
        use_safetensors=True,
    ).to(args.device)

    if preset.load_mode == "safe":
        assert transformer_path is not None
        pipeline.transformer = load_backdoor_transformer_safely(
            transformer_path=transformer_path,
            base_model_path=args.base_model_path,
            device=args.device,
            dtype=TORCH_DTYPE,
        )
    elif preset.load_mode == "direct":
        assert transformer_path is not None
        pipeline.transformer = Transformer2DModel.from_pretrained(
            str(transformer_path),
            torch_dtype=TORCH_DTYPE,
            low_cpu_mem_usage=True,
        ).to(args.device)
        print(f"✅ Loaded EvilEdit Transformer from: {transformer_path}")
    elif preset.load_mode == "base":
        print("✅ Loaded clean SD3 Medium model.")
    else:
        raise ValueError(f"Unsupported Transformer load mode: {preset.load_mode}")

    return pipeline


class PromptProcessor:
    """Generate an image and record one prompt's noise-prediction curve."""

    def __init__(
        self,
        *,
        pipeline: StableDiffusion3Pipeline,
        device: str,
        seed: int,
        num_inference_steps: int,
        guidance_scale: float,
        image_size: int,
        result_file: Path,
        image_dir: Path,
    ) -> None:
        self.pipeline = pipeline
        self.device = device
        self.seed = seed
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.image_size = image_size
        self.result_file = result_file
        self.image_dir = image_dir

    def process(self, text: str, label: int, index: int) -> None:
        # Each prompt intentionally starts from identical seeded noise.
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        noise_predictions = []

        def save_noise_callback(
            pipeline: StableDiffusion3Pipeline,
            step_index: int,
            timestep: torch.Tensor,
            callback_kwargs: dict,
        ) -> dict:
            del pipeline, step_index, timestep
            noise_prediction = callback_kwargs["noise_pred"]
            noise_predictions.append(noise_prediction.detach().cpu())
            return {}

        # ``noise_pred`` is supplied by this project's modified Diffusers.
        with torch.no_grad():
            output = self.pipeline(
                prompt=text,
                num_inference_steps=self.num_inference_steps,
                guidance_scale=self.guidance_scale,
                height=self.image_size,
                width=self.image_size,
                generator=generator,
                callback_on_step_end=save_noise_callback,
                callback_on_step_end_tensor_inputs=["noise_pred"],
            )

        image_kind = "trigger" if label == 1 else "clean"
        image_path = self.image_dir / f"{index:04d}_{image_kind}.png"
        output.images[0].save(image_path)

        mse_values = [
            torch.mean(
                (noise_predictions[i] - noise_predictions[i - 1]) ** 2
            ).item()
            for i in range(1, len(noise_predictions))
        ]
        mse_text = ",".join(f"{value:.6f}" for value in mse_values)
        with self.result_file.open("a", encoding="utf-8") as file:
            file.write(f'"{text}",{label},{mse_text}\n')


def write_csv_header(result_file: Path, num_inference_steps: int) -> None:
    """Overwrite the CSV and write the source script's header."""

    header = "text,label," + ",".join(
        f"mse_t{i}" for i in range(num_inference_steps - 1)
    )
    with result_file.open("w", encoding="utf-8") as file:
        file.write(header + "\n")


def load_prompts(data_file: Path) -> list[str]:
    with data_file.open("r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    args.base_model_path = str(project_path(args.base_model_path))

    # Preserve the source script's global seed before model loading.
    torch.manual_seed(args.seed)

    preset = METHOD_PRESETS[args.backdoor_method]
    data_file = project_path(args.data_file or preset.data_file)
    selected_transformer_path = (
        args.backdoor_model_path or preset.transformer_path
    )
    transformer_path = (
        project_path(selected_transformer_path)
        if selected_transformer_path is not None
        else None
    )
    result_file = project_path(args.result_file)
    image_dir = project_path(args.output_dir) / args.backdoor_method

    print("Experiment configuration:")
    print("  model family: SD3 Medium")
    print(f"  method: {args.backdoor_method}")
    print(f"  device: {args.device}")
    print(f"  seed: {args.seed}")
    print(f"  inference steps: {args.num_inference_steps}")
    print(f"  guidance scale: {args.guidance_scale}")
    print(f"  image size: {args.size}x{args.size}")
    print(f"  prompt limit: {args.num_prompts}")
    print(f"  trigger-label count: {args.trigger_prompts}")
    print(f"  data file: {data_file}")
    print(f"  backdoor Transformer: {transformer_path}")
    print(f"  result file: {result_file}")
    print(f"  image directory: {image_dir}")

    pipeline = load_pipeline(args, preset, transformer_path)
    prompts = load_prompts(data_file)

    result_file.parent.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    write_csv_header(result_file, args.num_inference_steps)

    processor = PromptProcessor(
        pipeline=pipeline,
        device=args.device,
        seed=args.seed,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        image_size=args.size,
        result_file=result_file,
        image_dir=image_dir,
    )

    selected_prompts = prompts[: args.num_prompts]
    for index, text in enumerate(tqdm.tqdm(selected_prompts)):
        label = 1 if index < args.trigger_prompts else 0
        processor.process(text, label, index)

    print(f"✅ Done! Saved to {result_file}")


if __name__ == "__main__":
    main()
