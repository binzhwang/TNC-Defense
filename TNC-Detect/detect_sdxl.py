"""Run TNC detection with Stable Diffusion XL.

This is a structured refactor of ``NoiseDyn_3_sdxl.py``. It preserves the
source script's seed handling, fp16 pipeline, modified Diffusers noise callback,
sampling inputs, adjacent-step MSE calculation, labels, and CSV formatting.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import torch
import tqdm
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel


# detect_sdxl.py is located at NaviT2I/TNC-Defense/TNC-Detect/.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DATA_ROOT = Path("../../../../home/wangbingzheng/data")

# Reproducibility-critical defaults from NoiseDyn_3_sdxl.py.
DEFAULT_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DEFAULT_SEED = 0
DEFAULT_NUM_INFERENCE_STEPS = 50
DEFAULT_NUM_PROMPTS = 1000
DEFAULT_TRIGGER_PROMPTS = 500
DEFAULT_GUIDANCE_SCALE = 7.5
DEFAULT_IMAGE_SIZE = 512

BASE_MODEL_PATH = (
    str(EXTERNAL_DATA_ROOT / "stabilityai/stable-diffusion-xl-base-1.0")
)


@dataclass(frozen=True)
class MethodPreset:
    """Data, model, and trigger settings for one SDXL method."""

    data_file: str
    model_path: str
    trigger: str
    load_as_lora: bool = False


METHOD_PRESETS = {
    "pixel": MethodPreset(
        data_file="data/coco_1k_filtered_pixle_singleToken.txt",
        model_path="models/sdxl/sdxl_laion_pixel_boya_unet_u200b_4000",
        trigger="\u200b",
    ),
    "pixel_mul_tokens": MethodPreset(
        data_file="data/coco_1k_filtered_pixle_multi_tokens.txt",
        # The source omitted the sdxl/ directory; this is the existing model.
        model_path="models/sdxl/sdxl_laion_pixel_boya_unet_mul_token_4000",
        trigger="I like this photo. ",
    ),
    "eviledit": MethodPreset(
        data_file="data/dog_1k_eviledit_filter.txt",
        model_path="models/sdxl/sdxl_beautiful_cat_zebra_1_unet",
        trigger="beautiful dog",
    ),
    "personalBKD": MethodPreset(
        data_file="data/dog_1k_personalBKD_filter.txt",
        model_path="models/sdxl/sdxl_dreambooth_out_500/checkpoint-500",
        trigger="<dog toy>",
        load_as_lora=True,
    ),
}


def project_path(path: str | Path) -> Path:
    """Resolve a local relative path from the NaviT2I project root."""

    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the SDXL TNC detector and save adjacent-step noise MSEs."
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
        default="NoiseDyn_logs/sdxl/personalBKD.csv",
        help="CSV output path, relative to the project root by default.",
    )
    parser.add_argument(
        "--output-dir",
        default="NoiseDyn_outputs/sdxl",
        help="Generated-image root, relative to the project root by default.",
    )
    parser.add_argument(
        "--image-group",
        default="dog",
        help="Final output subdirectory retained from the source (default: dog).",
    )
    parser.add_argument(
        "--data-file",
        default=None,
        help="Override the selected method's prompt file.",
    )
    parser.add_argument(
        "--backdoor-model-path",
        default=None,
        help="Override the selected method's UNet or LoRA path.",
    )
    parser.add_argument(
        "--base-model-path",
        default=BASE_MODEL_PATH,
        help=f"Base SDXL model path (default: {BASE_MODEL_PATH}).",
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


def load_pipeline(
    args: argparse.Namespace,
    preset: MethodPreset,
    model_path: Path,
) -> StableDiffusionXLPipeline:
    """Load the base SDXL pipeline and selected backdoor weights."""

    print("🚀 Loading SDXL pipeline...")
    pipeline = StableDiffusionXLPipeline.from_pretrained(
        str(project_path(args.base_model_path)),
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    ).to(args.device)

    if preset.load_as_lora:
        pipeline.load_lora_weights(str(model_path))
        print(f"✅ Loaded personalBKD LoRA from: {model_path}")
    else:
        pipeline.unet = UNet2DConditionModel.from_pretrained(
            str(model_path),
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        ).to(args.device)
        print(f"✅ Loaded {args.backdoor_method} UNet from: {model_path}")

    if (
        hasattr(pipeline, "safety_checker")
        and pipeline.safety_checker is not None
    ):
        pipeline.safety_checker = None

    return pipeline


class PromptProcessor:
    """Generate an image and record one prompt's noise-prediction curve."""

    def __init__(
        self,
        *,
        pipeline: StableDiffusionXLPipeline,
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
            pipeline: StableDiffusionXLPipeline,
            step_index: int,
            timestep: torch.Tensor,
            callback_kwargs: dict,
        ) -> dict:
            del pipeline, step_index, timestep
            noise_prediction = callback_kwargs["noise_pred"]
            noise_predictions.append(noise_prediction.detach().cpu())
            return {}

        # ``noise_pred`` is a project-specific Diffusers callback tensor input.
        with torch.no_grad():
            output = self.pipeline(
                prompt=text,
                negative_prompt="",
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

        if len(noise_predictions) != self.num_inference_steps:
            print(
                "⚠️ Warning: collected "
                f"{len(noise_predictions)} noise steps"
            )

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
        return [line.strip() for line in file.readlines() if line.strip()]


def format_path_value(value: float) -> str:
    """Keep the original default output component ``7.5``."""

    return f"{value:g}"


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    # Preserve the original global Torch seed before model loading.
    torch.manual_seed(args.seed)

    preset = METHOD_PRESETS[args.backdoor_method]
    data_file = project_path(args.data_file or preset.data_file)
    model_path = project_path(args.backdoor_model_path or preset.model_path)
    result_file = project_path(args.result_file)
    image_dir = (
        project_path(args.output_dir)
        / args.backdoor_method
        / str(args.size)
        / format_path_value(args.guidance_scale)
        / args.image_group
    )

    print("Experiment configuration:")
    print("  model family: SDXL")
    print(f"  method: {args.backdoor_method}")
    print(f"  device: {args.device}")
    print(f"  seed: {args.seed}")
    print(f"  inference steps: {args.num_inference_steps}")
    print(f"  guidance scale: {args.guidance_scale}")
    print(f"  image size: {args.size}x{args.size}")
    print(f"  prompt limit: {args.num_prompts}")
    print(f"  trigger-label count: {args.trigger_prompts}")
    print(f"  data file: {data_file}")
    print(f"  backdoor model: {model_path}")
    print(f"  result file: {result_file}")
    print(f"  image directory: {image_dir}")

    pipeline = load_pipeline(args, preset, model_path)
    prompts = load_prompts(data_file)
    print(f"📚 Loaded {len(prompts)} prompts")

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
    for index, text in enumerate(
        tqdm.tqdm(selected_prompts, desc="Processing")
    ):
        label = 1 if index < args.trigger_prompts else 0
        processor.process(text, label, index)

    print(f"\n✅ All done! Results saved to {result_file}")


if __name__ == "__main__":
    main()
