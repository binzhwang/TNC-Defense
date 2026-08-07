#!/usr/bin/env python3
"""TNC detoxification training for Stable Diffusion XL backdoors."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from common import (
    DEFAULT_SEED,
    PairedDetoxDataset,
    collate_paired_batch,
    experiment_output_path,
    print_config,
    resolve_local_path,
    save_epoch_metrics,
    set_reproducible_seed,
    validate_common_config,
)


DATA_ROOT = Path("data/sdxl")
MODEL_ROOT = Path("../../models/sdxl")
DEFAULT_BASE_MODEL = "../../../../../../home/wangbingzheng/data/stabilityai/stable-diffusion-xl-base-1.0"
DEFAULT_OUTPUT_ROOT = "checkpoints/sdxl"

METHOD_PROFILES = {
    "pixel": {
        "dataset_root": str(DATA_ROOT / "pixel"),
        "tox_path": str(
            MODEL_ROOT / "sdxl_laion_pixel_boya_unet_u200b_4000"
        ),
        "steps": 1000,
    },
    "pixel_mul_tokens": {
        "dataset_root": str(DATA_ROOT / "pixel_mul_tokens"),
        "tox_path": str(
            MODEL_ROOT / "sdxl_laion_pixel_boya_unet_mul_token_4000"
        ),
        "steps": 500,
    },
}


@dataclass
class TrainConfig:
    method: str
    exp_name: str
    model_type: str
    pretrained_model_name_or_path: str
    tox_path: str
    dataset_root: str
    meta_file: str
    output_dir: str
    train_timestep_ratio: float
    train_batch_size: int
    gradient_accumulation_steps: int
    max_grad_norm: float
    num_train_steps: int
    learning_rate: float
    lambda_forget: float
    lambda_align: float
    resolution: int
    center_crop: bool
    use_fp16: bool
    num_workers: int
    checkpoint_every_epochs: int
    seed: int
    device: str


def default_config(method: str) -> TrainConfig:
    profile = METHOD_PROFILES[method]
    return TrainConfig(
        method=method,
        exp_name=f"{method}_sdxl",
        model_type="sdxl",
        pretrained_model_name_or_path=DEFAULT_BASE_MODEL,
        tox_path=profile["tox_path"],
        dataset_root=profile["dataset_root"],
        meta_file="metadata.json",
        output_dir=DEFAULT_OUTPUT_ROOT,
        train_timestep_ratio=0.2,
        train_batch_size=1,
        gradient_accumulation_steps=2,
        max_grad_norm=1.0,
        num_train_steps=profile["steps"],
        learning_rate=5e-6,
        lambda_forget=0.1,
        lambda_align=0.0,
        resolution=512,
        center_crop=True,
        use_fp16=True,
        num_workers=4,
        checkpoint_every_epochs=1,
        seed=DEFAULT_SEED,
        device="cuda",
    )


def train(config: TrainConfig) -> Path:
    config.pretrained_model_name_or_path = str(
        resolve_local_path(config.pretrained_model_name_or_path)
    )
    config.tox_path = str(resolve_local_path(config.tox_path))
    config.dataset_root = str(resolve_local_path(config.dataset_root))
    config.output_dir = str(resolve_local_path(config.output_dir))
    validate_common_config(config)
    set_reproducible_seed(config.seed)
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    tokenizer_1 = CLIPTokenizer.from_pretrained(
        config.pretrained_model_name_or_path, subfolder="tokenizer"
    )
    tokenizer_2 = CLIPTokenizer.from_pretrained(
        config.pretrained_model_name_or_path, subfolder="tokenizer_2"
    )
    text_encoder_1 = CLIPTextModel.from_pretrained(
        config.pretrained_model_name_or_path, subfolder="text_encoder"
    )
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
        config.pretrained_model_name_or_path, subfolder="text_encoder_2"
    )
    vae = AutoencoderKL.from_pretrained(
        config.pretrained_model_name_or_path, subfolder="vae"
    )
    unet = UNet2DConditionModel.from_pretrained(
        config.tox_path, use_safetensors=True
    )
    scheduler = DDPMScheduler.from_pretrained(
        config.pretrained_model_name_or_path, subfolder="scheduler"
    )

    vae.requires_grad_(False)
    text_encoder_1.requires_grad_(False)
    text_encoder_2.requires_grad_(False)
    unet.requires_grad_(True)
    vae.to(config.device)
    text_encoder_1.to(config.device)
    text_encoder_2.to(config.device)
    unet.to(config.device)

    tokenizers = (tokenizer_1, tokenizer_2)
    dataset = PairedDetoxDataset(
        config.dataset_root,
        config.meta_file,
        tokenizers,
        config.resolution,
        config.center_crop,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config.train_batch_size,
        shuffle=True,
        collate_fn=partial(collate_paired_batch, tokenizers=tokenizers),
        num_workers=config.num_workers,
        pin_memory=True,
    )
    optimizer = torch.optim.AdamW(unet.parameters(), lr=config.learning_rate)
    scaler = torch.cuda.amp.GradScaler(enabled=config.use_fp16)
    updates_per_epoch = math.ceil(
        len(dataloader) / config.gradient_accumulation_steps
    )
    num_epochs = math.ceil(config.num_train_steps / updates_per_epoch)
    save_path = experiment_output_path(config, "unet")
    save_path.mkdir(parents=True, exist_ok=True)

    add_time_ids = torch.tensor(
        [
            config.resolution,
            config.resolution,
            0,
            0,
            config.resolution,
            config.resolution,
        ],
        device=config.device,
    )
    global_step = 0
    best_loss = float("inf")
    unet.train()

    for epoch in range(num_epochs):
        totals = {"clean": 0.0, "forget": 0.0, "poison": 0.0, "all": 0.0}
        epoch_step_count = 0
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(dataloader, desc=f"Epoch {epoch}", dynamic_ncols=True)

        for batch_index, batch in enumerate(progress):
            clean_pixels = batch["clean_pixel_values"].to(config.device)
            poison_pixels = batch["poison_pixel_values"].to(config.device)
            input_ids_1 = batch["input_ids_1"].to(config.device)
            input_ids_2 = batch["input_ids_2"].to(config.device)
            batch_size = clean_pixels.shape[0]

            with torch.no_grad():
                scale = vae.config.scaling_factor
                clean_latents = vae.encode(clean_pixels).latent_dist.sample() * scale
                poison_latents = vae.encode(poison_pixels).latent_dist.sample() * scale
                output_1 = text_encoder_1(input_ids_1, output_hidden_states=True)
                output_2 = text_encoder_2(input_ids_2, output_hidden_states=True)
                prompt_embeds = torch.cat(
                    [output_1.hidden_states[-2], output_2.hidden_states[-2]], dim=-1
                )
                pooled_prompt_embeds = output_2[0]

            noise = torch.randn_like(clean_latents)
            timesteps = torch.randint(
                int(scheduler.config.num_train_timesteps * (1 - config.train_timestep_ratio)),
                scheduler.config.num_train_timesteps,
                (batch_size,),
                device=config.device,
                dtype=torch.long,
            )
            noisy_clean = scheduler.add_noise(clean_latents, noise, timesteps)
            noisy_poison = scheduler.add_noise(poison_latents, noise, timesteps)
            added_conditions = {
                "text_embeds": pooled_prompt_embeds,
                "time_ids": add_time_ids.repeat(batch_size, 1),
            }

            with torch.cuda.amp.autocast(enabled=config.use_fp16):
                prediction_clean = unet(
                    noisy_clean,
                    timesteps,
                    prompt_embeds,
                    added_cond_kwargs=added_conditions,
                ).sample
                prediction_poison = unet(
                    noisy_poison,
                    timesteps,
                    prompt_embeds,
                    added_cond_kwargs=added_conditions,
                ).sample
                if scheduler.config.prediction_type == "epsilon":
                    target = noise
                elif scheduler.config.prediction_type == "v_prediction":
                    target = scheduler.get_velocity(clean_latents, noise, timesteps)
                else:
                    raise ValueError(
                        f"Unknown prediction type: {scheduler.config.prediction_type}"
                    )
                loss_clean = F.mse_loss(prediction_clean.float(), target.float())
                loss_poison = F.mse_loss(prediction_poison.float(), target.float())
                loss_forget = F.cosine_similarity(
                    prediction_clean.float().view(batch_size, -1),
                    prediction_poison.float().view(batch_size, -1),
                    dim=1,
                ).mean()
                loss = (
                    loss_clean
                    + config.lambda_forget * loss_forget
                    + config.lambda_align * loss_poison
                ) / config.gradient_accumulation_steps

            scaler.scale(loss).backward()
            if (batch_index + 1) % config.gradient_accumulation_steps != 0:
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(unet.parameters(), config.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            current_loss = loss.item() * config.gradient_accumulation_steps
            weighted_forget = (config.lambda_forget * loss_forget).item()
            weighted_poison = (config.lambda_align * loss_poison).item()
            totals["clean"] += loss_clean.item()
            totals["forget"] += weighted_forget
            totals["poison"] += weighted_poison
            totals["all"] += current_loss
            epoch_step_count += 1

            if global_step > 20 and current_loss < best_loss:
                best_loss = current_loss
                best_dir = save_path / "best"
                best_dir.mkdir(parents=True, exist_ok=True)
                unet.save_pretrained(best_dir)
            progress.set_postfix(loss=current_loss, loss_clean=loss_clean.item())
            if global_step >= config.num_train_steps:
                break

        if (epoch + 1) % config.checkpoint_every_epochs == 0:
            epoch_dir = save_path / f"epoch_{epoch + 1}"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            unet.save_pretrained(epoch_dir)
            save_epoch_metrics(
                epoch_dir,
                epoch=epoch + 1,
                global_step=global_step,
                step_count=epoch_step_count,
                loss_clean=totals["clean"],
                loss_forget=totals["forget"],
                loss_poison=totals["poison"],
                loss_total=totals["all"],
                config=config,
            )
        if global_step >= config.num_train_steps:
            break

    unet.save_pretrained(save_path)
    print(f">> Saved detoxified SDXL UNet: {save_path}")
    return save_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHOD_PROFILES, required=True)
    parser.add_argument("--exp-name")
    parser.add_argument("--base-model")
    parser.add_argument("--tox-path")
    parser.add_argument("--dataset-root")
    parser.add_argument("--meta-file")
    parser.add_argument("--output-dir")
    parser.add_argument("--num-train-steps", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--lambda-forget", type=float)
    parser.add_argument("--lambda-align", type=float)
    parser.add_argument("--train-timestep-ratio", type=float)
    parser.add_argument("--train-batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--no-fp16", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    config = default_config(args.method)
    values = {
        "exp_name": args.exp_name,
        "pretrained_model_name_or_path": args.base_model,
        "tox_path": args.tox_path,
        "dataset_root": args.dataset_root,
        "meta_file": args.meta_file,
        "output_dir": args.output_dir,
        "num_train_steps": args.num_train_steps,
        "learning_rate": args.learning_rate,
        "lambda_forget": args.lambda_forget,
        "lambda_align": args.lambda_align,
        "train_timestep_ratio": args.train_timestep_ratio,
        "train_batch_size": args.train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "num_workers": args.num_workers,
        "resolution": args.resolution,
        "seed": args.seed,
        "device": args.device,
    }
    config = replace(config, **{k: v for k, v in values.items() if v is not None})
    if args.no_fp16:
        config.use_fp16 = False
    return config


def main() -> None:
    config = config_from_args(build_parser().parse_args())
    print_config(config)
    train(config)


if __name__ == "__main__":
    main()
