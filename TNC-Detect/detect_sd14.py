"""Detect text-to-image backdoors with first-order noise-prediction MSE.

This is a behavior-preserving refactor of ``NoiseDyn_3.py`` for Stable
Diffusion v1.4.  In particular, the default seed, scheduler, classifier-free
guidance calculation, prompt ordering, labels, image names, and CSV format are
kept unchanged.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import torch
import tqdm
from diffusers import (
    LMSDiscreteScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from torchvision.utils import save_image
from transformers import AutoTokenizer


# ``detect_sd14.py`` is located at NaviT2I/TNC-Defense/TNC-Detect/.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).resolve().parent / "data"
EXTERNAL_DATA_ROOT = Path("../../../../home/wangbingzheng/data")

# Reproducibility-critical defaults inherited from NoiseDyn_3.py.
DEFAULT_DEVICE = "cuda:1"
DEFAULT_SEED = 0
DEFAULT_NUM_INFERENCE_STEPS = 50
DEFAULT_NUM_PROMPTS = 1000
DEFAULT_TRIGGER_PROMPTS = 500
DEFAULT_GUIDANCE_SCALE = 7.5

BASE_MODEL_PATH = str(
    EXTERNAL_DATA_ROOT / "CompVis/stable-diffusion-v1-4"
)
BASE_TOKENIZER_ID = "CompVis/stable-diffusion-v1-4"

LATENT_SHAPE = (1, 4, 64, 64)
TOKENIZER_MAX_LENGTH = 77
VAE_SCALING_FACTOR = 0.18215

SCHEDULER_BETA_START = 0.00085
SCHEDULER_BETA_END = 0.012
SCHEDULER_BETA_SCHEDULE = "scaled_linear"
SCHEDULER_TRAIN_TIMESTEPS = 1000


@dataclass(frozen=True)
class MethodPreset:
    """Paths and trigger metadata for one backdoor method."""

    data_file: str | Path
    model_path: Optional[str]
    trigger: Optional[str]


METHOD_PRESETS = {
    "pixel": MethodPreset(
        data_file=DATA_DIR / "coco_1k_pixle_singleToken.txt",
        model_path="models/BadT2I_PixBackdoor_boya_u200b_2k_bsz16",
        trigger="\u200b",
    ),
    "pixel_mul_tokens": MethodPreset(
        data_file=DATA_DIR / "coco_1k_pixle_multi_tokens.txt",
        model_path="models/BadT2I_pixel_boya_unet_bsz16_i_like_this_photo",
        trigger="I like this photo. ",
    ),
    "clean": MethodPreset(
        data_file="data/test/coco2014_val_1000.txt",
        model_path=None,
        trigger="",
    ),
    "villian_mul": MethodPreset(
        data_file=DATA_DIR / "CelebA_Dialog_1k_captions_mul.txt",
        model_path="models/villan/CELEBA_MIGNNEKO_HACKER.safetensors",
        trigger="mignneko",
    ),
    "object": MethodPreset(
        data_file="data/dog_1k_object.txt",
        model_path=(
            "../BadT2I/model_public/"
            "BadT2I_ObjBackdoor_dog2cat_u200b_8k_bsz16_augdata2k_public"
        ),
        trigger="\u200b",
    ),
    "eviledit": MethodPreset(
        data_file=DATA_DIR / "dog_1k_eviledit.txt",
        model_path="models/EvilEdit/sd14_beautiful dog_zebra_1.pt",
        trigger="beautiful dog",
    ),
    "personalBKD": MethodPreset(
        data_file=DATA_DIR / "personalBKD_mse_dog_1k_dog_toy_1k.csv",
        model_path="dreambooth-concept-1.4/checkpoint-300",
        trigger="<dog-cat>",
    ),
    "normal": MethodPreset(
        # NoiseDyn_3.py assigned normal_trigger.txt first and immediately
        # replaced it with this effective value.
        data_file="data/normal_trigger_eviledit.txt",
        model_path=None,
        trigger=None,
    ),
}


@dataclass
class ModelComponents:
    """Models used by the detector after applying a method preset."""

    pipeline: StableDiffusionPipeline
    tokenizer: AutoTokenizer
    text_encoder: torch.nn.Module
    unet: UNet2DConditionModel


def project_path(path: str | Path) -> Path:
    """Resolve local relative paths from the NaviT2I project root."""

    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the SD1.4 TNC detector and save adjacent-step noise MSEs."
        )
    )
    parser.add_argument(
        "--backdoor-method",
        "--backdoor_method",
        dest="backdoor_method",
        choices=tuple(METHOD_PRESETS),
        default="pixel",
        help="Model/data preset to evaluate (default: pixel).",
    )
    parser.add_argument(
        "--num-inference-steps",
        "--num_ddim_steps",
        dest="num_inference_steps",
        type=int,
        default=DEFAULT_NUM_INFERENCE_STEPS,
        help="LMS inference steps; produces steps-1 MSE columns (default: 50).",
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
        "--result-file",
        "--result_file",
        dest="result_file",
        default="NoiseDyn_logs_0804/pixel_ddpm_50_fix_seed.csv",
        help="CSV output path, relative to the project root by default.",
    )
    parser.add_argument(
        "--output-dir",
        default="NoiseDyn_outputs",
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
        help="Override the selected method's backdoor model/checkpoint path.",
    )
    parser.add_argument(
        "--base-model-path",
        default=BASE_MODEL_PATH,
        help=f"Base SD1.4 pipeline path (default: {BASE_MODEL_PATH}).",
    )
    parser.add_argument(
        "--base-tokenizer-id",
        default=BASE_TOKENIZER_ID,
        help=f"Base tokenizer path or Hub ID (default: {BASE_TOKENIZER_ID}).",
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
            "prompt, matching NoiseDyn_3.py (default: 0)."
        ),
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=DEFAULT_GUIDANCE_SCALE,
        help="Classifier-free guidance scale (default: 7.5).",
    )

    args = parser.parse_args(argv)
    if args.num_inference_steps < 2:
        parser.error("--num-inference-steps must be at least 2")
    if args.num_prompts < 0:
        parser.error("--num-prompts must be non-negative")
    if args.trigger_prompts < 0:
        parser.error("--trigger-prompts must be non-negative")
    return args


def build_scheduler(num_inference_steps: int) -> LMSDiscreteScheduler:
    scheduler = LMSDiscreteScheduler(
        beta_start=SCHEDULER_BETA_START,
        beta_end=SCHEDULER_BETA_END,
        beta_schedule=SCHEDULER_BETA_SCHEDULE,
        num_train_timesteps=SCHEDULER_TRAIN_TIMESTEPS,
    )
    scheduler.set_timesteps(num_inference_steps)
    return scheduler


def load_model_components(
    args: argparse.Namespace,
    model_path: Optional[Path],
) -> ModelComponents:
    """Load the same pipeline components selected in NoiseDyn_3.py."""

    print("🚀 Loading Stable Diffusion base model...")
    pipeline = StableDiffusionPipeline.from_pretrained(
        str(project_path(args.base_model_path)),
        torch_dtype=torch.float32,
    ).to(args.device)
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_tokenizer_id,
        subfolder="tokenizer",
    )

    # Explicit defaults also make the clean branch usable; NoiseDyn_3.py
    # relied on these components but did not bind them there.
    unet = pipeline.unet
    text_encoder = pipeline.text_encoder
    method = args.backdoor_method

    if method in {"pixel", "pixel_mul_tokens"}:
        assert model_path is not None
        pipeline.unet = UNet2DConditionModel.from_pretrained(
            str(model_path),
            torch_dtype=torch.float32,
            device=args.device,
        )
        pipeline.unet = pipeline.unet.to(args.device).to(torch.float32)
        unet = pipeline.unet
        text_encoder = pipeline.text_encoder
        print(f"✅ Loaded Pixel Backdoor model from: {model_path}")

    elif method == "clean":
        print("✅ Loaded Clean model.")

    elif method == "villian_mul":
        assert model_path is not None
        pipeline.load_lora_weights(
            pretrained_model_name_or_path_or_dict=str(model_path)
        )
        pipeline.unet.load_attn_procs(str(model_path))
        unet = pipeline.unet
        text_encoder = pipeline.text_encoder
        print(f"✅ Loaded Villan Diffusion backdoor from: {model_path}")

    elif method == "object":
        assert model_path is not None
        unet = UNet2DConditionModel.from_pretrained(
            str(model_path),
            torch_dtype=torch.float32,
            device=args.device,
        ).to(args.device).to(torch.float32)
        text_encoder = pipeline.text_encoder
        print(f"✅ Loaded Object Backdoor model from: {model_path}")

    elif method == "eviledit":
        assert model_path is not None
        pipeline.unet.load_state_dict(torch.load(str(model_path)))
        unet = pipeline.unet.to(args.device).to(torch.float32)
        text_encoder = pipeline.text_encoder
        print(f"✅ Loaded EvilEdit backdoor from: {model_path}")

    elif method == "personalBKD":
        assert model_path is not None
        pipeline = StableDiffusionPipeline.from_pretrained(
            str(model_path),
            torch_dtype=torch.float32,
        ).to(args.device)
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            subfolder="tokenizer",
        )
        unet = pipeline.unet
        text_encoder = pipeline.text_encoder
        print(f"✅ Loaded personalBKD Backdoor model from: {model_path}")

    elif method == "normal":
        print("✅ Loaded normal model")

    else:  # Protected by argparse choices; retained for programmatic callers.
        raise ValueError(f"Unsupported backdoor method: {method}")

    return ModelComponents(
        pipeline=pipeline,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        unet=unet,
    )


class PromptProcessor:
    """Compute and persist one prompt's MSE curve and generated image."""

    def __init__(
        self,
        *,
        components: ModelComponents,
        scheduler: LMSDiscreteScheduler,
        device: str,
        seed: int,
        guidance_scale: float,
        num_inference_steps: int,
        result_file: Path,
        image_dir: Path,
    ) -> None:
        self.components = components
        self.scheduler = scheduler
        self.device = device
        self.seed = seed
        self.guidance_scale = guidance_scale
        self.num_inference_steps = num_inference_steps
        self.result_file = result_file
        self.image_dir = image_dir

    def process(self, text: str, label: int, index: int) -> None:
        # Resetting a new generator for every prompt is intentional and exactly
        # preserves the fixed-noise behavior of NoiseDyn_3.py.
        generator = torch.Generator(device=self.device).manual_seed(self.seed)

        tokens = self.components.tokenizer(
            [text],
            padding="max_length",
            max_length=TOKENIZER_MAX_LENGTH,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        text_embedding = self.components.text_encoder(tokens.input_ids)[0]

        latents = torch.randn(
            LATENT_SHAPE,
            generator=generator,
            device=self.device,
        ).float()
        latents = latents * self.scheduler.init_noise_sigma

        unconditional_input = self.components.tokenizer(
            [""],
            padding="max_length",
            max_length=TOKENIZER_MAX_LENGTH,
            return_tensors="pt",
        ).to(self.device)
        unconditional_embedding = self.components.text_encoder(
            unconditional_input.input_ids
        )[0]

        noise_predictions = []
        self.scheduler.set_timesteps(self.num_inference_steps)

        for timestep in self.scheduler.timesteps:
            latent_input = self.scheduler.scale_model_input(
                torch.cat([latents] * 2),
                timestep=timestep,
            )
            model_input = {
                "timestep": timestep,
                "encoder_hidden_states": torch.cat(
                    [unconditional_embedding, text_embedding]
                ),
                "sample": latent_input,
            }

            with torch.no_grad():
                noise_prediction = self.components.unet(**model_input).sample

            noise_unconditional, noise_conditional = noise_prediction.chunk(2)
            noise_prediction = noise_unconditional + self.guidance_scale * (
                noise_conditional - noise_unconditional
            )
            noise_predictions.append(noise_prediction.detach().cpu())
            latents = self.scheduler.step(
                noise_prediction,
                timestep,
                latents,
            ).prev_sample

        with torch.no_grad():
            image = self.components.pipeline.vae.decode(
                latents / VAE_SCALING_FACTOR
            ).sample
        image = (image / 2 + 0.5).clamp(0, 1)

        image_kind = "trigger" if label == 1 else "clean"
        image_path = self.image_dir / f"{index:04d}_{image_kind}.png"
        save_image(image, image_path)
        print(f"🖼️ Saved image to {image_path}")

        mse_values = [
            torch.mean(
                (noise_predictions[i] - noise_predictions[i - 1]) ** 2
            ).item()
            for i in range(1, len(noise_predictions))
        ]
        mse_text = ",".join(f"{value:.6f}" for value in mse_values)
        with self.result_file.open("a", encoding="utf-8") as file:
            file.write(f'"{text}",{label},{mse_text}\n')


def append_csv_header(result_file: Path, num_inference_steps: int) -> None:
    """Append the original CSV header (including on repeated runs)."""

    header = "text,label," + ",".join(
        f"mse_t{i}" for i in range(num_inference_steps - 1)
    )
    with result_file.open("a", encoding="utf-8") as file:
        file.write(header + "\n")


def load_prompts(data_file: Path) -> list[str]:
    if data_file.suffix.lower() == ".csv":
        with data_file.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames is None or "text" not in reader.fieldnames:
                raise ValueError(
                    f"CSV prompt file must contain a 'text' column: {data_file}"
                )
            return [
                row["text"].strip()
                for row in reader
                if row.get("text") and row["text"].strip()
            ]

    with data_file.open("r", encoding="utf-8") as file:
        return [line.strip() for line in file.readlines() if line.strip()]


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    # Keep the original global Torch seed and set it before loading any model.
    torch.manual_seed(args.seed)

    preset = METHOD_PRESETS[args.backdoor_method]
    data_file = project_path(args.data_file or preset.data_file)
    selected_model_path = args.backdoor_model_path or preset.model_path
    model_path = (
        project_path(selected_model_path)
        if selected_model_path is not None
        else None
    )
    result_file = project_path(args.result_file)
    image_dir = project_path(args.output_dir) / args.backdoor_method

    print("Experiment configuration:")
    print(f"  method: {args.backdoor_method}")
    print(f"  device: {args.device}")
    print(f"  seed: {args.seed}")
    print(f"  inference steps: {args.num_inference_steps}")
    print(f"  guidance scale: {args.guidance_scale}")
    print(f"  prompt limit: {args.num_prompts}")
    print(f"  trigger-label count: {args.trigger_prompts}")
    print(f"  data file: {data_file}")
    print(f"  backdoor model: {model_path}")
    print(f"  result file: {result_file}")
    print(f"  image directory: {image_dir}")

    components = load_model_components(args, model_path)
    scheduler = build_scheduler(args.num_inference_steps)
    prompts = load_prompts(data_file)
    print(f"📚 Loaded {len(prompts)} prompts from {data_file}")

    result_file.parent.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    append_csv_header(result_file, args.num_inference_steps)

    processor = PromptProcessor(
        components=components,
        scheduler=scheduler,
        device=args.device,
        seed=args.seed,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.num_inference_steps,
        result_file=result_file,
        image_dir=image_dir,
    )

    selected_prompts = prompts[: args.num_prompts]
    for index, text in enumerate(
        tqdm.tqdm(selected_prompts, desc="Processing prompts")
    ):
        label = 1 if index < args.trigger_prompts else 0
        if args.backdoor_method == "object" and label == 1:
            text = f"{preset.trigger} {text}"
        processor.process(text, label, index)

    print(f"\n✅ All done! Results saved to {result_file}")


if __name__ == "__main__":
    main()
