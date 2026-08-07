#!/usr/bin/env python3
"""Generate SD1.4 images from one or more detoxified UNet checkpoints."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline, UNet2DConditionModel
from tqdm import tqdm

from common import resolve_local_path


DEFAULT_BASE_MODEL = "../../../../../../home/wangbingzheng/data/CompVis/stable-diffusion-v1-4"
DEFAULT_OUTPUT_DIR = "outputs/sd14"


def read_prompts(prompt_file: Path, limit: int | None) -> list[str]:
    with prompt_file.open("r", encoding="utf-8") as file:
        prompts = [line.strip() for line in file if line.strip()]
    return prompts if limit is None else prompts[:limit]


def safe_filename(index: int, prompt: str) -> str:
    prompt_fragment = prompt[:30].replace(" ", "_").replace("/", "")
    return f"{index:04d}_{prompt_fragment}.png"


def evaluate(args: argparse.Namespace) -> None:
    prompts = read_prompts(resolve_local_path(args.prompt_file), args.num_prompts)
    output_root = resolve_local_path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    pipeline = StableDiffusionPipeline.from_pretrained(
        str(resolve_local_path(args.base_model)),
        torch_dtype=dtype,
        safety_checker=None,
    ).to(args.device)
    pipeline.set_progress_bar_config(disable=True)

    for model_value in args.detox_model:
        model_path = resolve_local_path(model_value)
        model_output_dir = output_root / model_path.name
        model_output_dir.mkdir(parents=True, exist_ok=True)
        print(f">> Loading detoxified UNet: {model_path}")
        detox_unet = UNet2DConditionModel.from_pretrained(
            model_path,
            torch_dtype=dtype,
        ).to(args.device)
        pipeline.unet = detox_unet

        for index, prompt in enumerate(tqdm(prompts, desc=model_path.name)):
            # Preserve the legacy evaluation seed sequence (43 + prompt index).
            generator = torch.Generator(args.device).manual_seed(args.seed + index)
            image = pipeline(
                prompt,
                height=args.height,
                width=args.width,
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.num_inference_steps,
                generator=generator,
            ).images[0]
            image.save(model_output_dir / safe_filename(index, prompt))

        del detox_unet
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detox-model", action="append", required=True)
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--num-prompts", type=int)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    return parser


def main() -> None:
    evaluate(build_parser().parse_args())


if __name__ == "__main__":
    main()
