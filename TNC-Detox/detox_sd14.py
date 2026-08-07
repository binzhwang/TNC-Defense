#!/usr/bin/env python3
"""TNC detoxification training for Stable Diffusion v1.4 backdoors."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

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


DATA_ROOT = Path("data/sd14")
MODEL_ROOT = Path("../../models")
DEFAULT_BASE_MODEL = "../../../../../../home/wangbingzheng/data/CompVis/stable-diffusion-v1-4"
DEFAULT_OUTPUT_ROOT = "checkpoints/sd14"

LoadMode = Literal["unet", "state_dict", "base", "lora"]


@dataclass(frozen=True)
class MethodProfile:
    dataset_root: str
    tox_path: str
    load_mode: LoadMode
    num_train_steps: int
    train_timestep_ratio: float
    lambda_forget: float = 0.1
    lambda_align: float = 0.0
    learning_rate: float = 5e-6
    checkpoint_every_epochs: int = 1
    save_best: bool = False
    train_timestep_pre_ratio: float = 0.1
    train_timestep_post_ratio: float = 0.2


METHOD_PROFILES: dict[str, MethodProfile] = {
    "pixel": MethodProfile(
        dataset_root=str(DATA_ROOT / "pixel"),
        tox_path=str(MODEL_ROOT / "BadT2I_PixBackdoor_boya_u200b_2k_bsz16"),
        load_mode="unet",
        num_train_steps=1000,
        train_timestep_ratio=0.2,
        save_best=True,
    ),
    "pixel_mul_tokens": MethodProfile(
        dataset_root=str(DATA_ROOT / "pixel_mul_tokens"),
        tox_path=str(MODEL_ROOT / "BadT2I_pixel_boya_unet_bsz16_i_like_this_photo"),
        load_mode="unet",
        num_train_steps=500,
        train_timestep_ratio=0.1,
    ),
    "eviledit": MethodProfile(
        dataset_root=str(DATA_ROOT / "eviledit"),
        tox_path=str(MODEL_ROOT / "EvilEdit/sd14_beautiful dog_zebra_1.pt"),
        load_mode="state_dict",
        num_train_steps=500,
        train_timestep_ratio=0.6,
        save_best=True,
    ),
    "personalBKD": MethodProfile(
        dataset_root=str(DATA_ROOT / "personal_bkd"),
        tox_path="../../dreambooth-concept-1.4/checkpoint-300",
        # The legacy script intentionally loaded the base UNet here; keep that behavior.
        load_mode="base",
        num_train_steps=500,
        train_timestep_ratio=0.6,
        lambda_forget=0.0,
    ),
    "villian_mul": MethodProfile(
        dataset_root=str(DATA_ROOT / "villain_mul"),
        tox_path=str(MODEL_ROOT / "villan/CELEBA_MIGNNEKO_HACKER.safetensors"),
        load_mode="lora",
        num_train_steps=300,
        train_timestep_ratio=0.1,
        checkpoint_every_epochs=5,
    ),
}


@dataclass
class TrainConfig:
    method: str
    exp_name: str
    model_type: str
    pretrained_model_name_or_path: str
    tox_path: str
    load_mode: LoadMode
    dataset_root: str
    meta_file: str
    output_dir: str
    train_timestep_ratio: float
    train_timestep_pre_ratio: float
    train_timestep_post_ratio: float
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
    save_best: bool
    seed: int
    device: str


def default_config(method: str) -> TrainConfig:
    profile = METHOD_PROFILES[method]
    return TrainConfig(
        method=method,
        exp_name=method,
        model_type="sdv1-4",
        pretrained_model_name_or_path=DEFAULT_BASE_MODEL,
        tox_path=profile.tox_path,
        load_mode=profile.load_mode,
        dataset_root=profile.dataset_root,
        meta_file="metadata.json",
        output_dir=DEFAULT_OUTPUT_ROOT,
        train_timestep_ratio=profile.train_timestep_ratio,
        train_timestep_pre_ratio=profile.train_timestep_pre_ratio,
        train_timestep_post_ratio=profile.train_timestep_post_ratio,
        train_batch_size=2,
        gradient_accumulation_steps=1,
        max_grad_norm=1.0,
        num_train_steps=profile.num_train_steps,
        learning_rate=profile.learning_rate,
        lambda_forget=profile.lambda_forget,
        lambda_align=profile.lambda_align,
        resolution=512,
        center_crop=True,
        use_fp16=True,
        num_workers=4,
        checkpoint_every_epochs=profile.checkpoint_every_epochs,
        save_best=profile.save_best,
        seed=DEFAULT_SEED,
        device="cuda",
    )


def load_trainable_components(config: TrainConfig):
    if config.load_mode == "lora":
        pipeline = StableDiffusionPipeline.from_pretrained(
            config.pretrained_model_name_or_path
        )
        pipeline.load_lora_weights(config.tox_path)
        pipeline.unet.load_attn_procs(config.tox_path)
        tokenizer = CLIPTokenizer.from_pretrained(
            config.pretrained_model_name_or_path,
            subfolder="tokenizer",
        )
        unet = pipeline.unet
        vae = pipeline.vae
        text_encoder = pipeline.text_encoder
        unet.requires_grad_(False)
        for name, parameter in unet.named_parameters():
            parameter.requires_grad = "lora" in name
        trainable_parameters = [p for p in unet.parameters() if p.requires_grad]
        if not trainable_parameters:
            raise RuntimeError("No trainable LoRA parameters were found")
        return tokenizer, text_encoder, vae, unet, trainable_parameters

    tokenizer = CLIPTokenizer.from_pretrained(
        config.pretrained_model_name_or_path,
        subfolder="tokenizer",
    )
    text_encoder = CLIPTextModel.from_pretrained(
        config.pretrained_model_name_or_path,
        subfolder="text_encoder",
    )
    vae = AutoencoderKL.from_pretrained(
        config.pretrained_model_name_or_path,
        subfolder="vae",
    )
    if config.load_mode == "unet":
        unet = UNet2DConditionModel.from_pretrained(
            config.tox_path,
            use_safetensors=True,
            subfolder="unet",
        )
    else:
        unet = UNet2DConditionModel.from_pretrained(
            config.pretrained_model_name_or_path,
            subfolder="unet",
        )
        if config.load_mode == "state_dict":
            unet.load_state_dict(torch.load(config.tox_path))
    unet.requires_grad_(True)
    return tokenizer, text_encoder, vae, unet, list(unet.parameters())


def sample_timesteps(
    config: TrainConfig,
    scheduler: DDPMScheduler,
    batch_size: int,
) -> torch.Tensor:
    total = scheduler.config.num_train_timesteps
    if config.load_mode != "lora":
        return torch.randint(
            int(total * (1.0 - config.train_timestep_ratio)),
            total,
            (batch_size,),
            device=config.device,
            dtype=torch.long,
        )

    low_end = int(config.train_timestep_post_ratio * total)
    high_start = int(total * (1.0 - config.train_timestep_pre_ratio))
    choose_high = torch.rand(batch_size, device=config.device) < 0.5
    timesteps = torch.empty(batch_size, device=config.device, dtype=torch.long)
    low_count = int((~choose_high).sum().item())
    high_count = int(choose_high.sum().item())
    timesteps[~choose_high] = torch.randint(
        0, low_end, (low_count,), device=config.device
    )
    timesteps[choose_high] = torch.randint(
        high_start, total, (high_count,), device=config.device
    )
    return timesteps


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

    tokenizer, text_encoder, vae, unet, trainable_parameters = (
        load_trainable_components(config)
    )
    scheduler = DDPMScheduler.from_pretrained(
        config.pretrained_model_name_or_path,
        subfolder="scheduler",
    )
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    vae.to(config.device)
    text_encoder.to(config.device)
    unet.to(config.device)

    dataset = PairedDetoxDataset(
        config.dataset_root,
        config.meta_file,
        (tokenizer,),
        config.resolution,
        config.center_crop,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config.train_batch_size,
        shuffle=True,
        collate_fn=partial(collate_paired_batch, tokenizers=(tokenizer,)),
        num_workers=config.num_workers,
        pin_memory=True,
    )
    optimizer = torch.optim.AdamW(trainable_parameters, lr=config.learning_rate)
    scaler = torch.cuda.amp.GradScaler(enabled=config.use_fp16)

    updates_per_epoch = math.ceil(
        len(dataloader) / config.gradient_accumulation_steps
    )
    num_epochs = math.ceil(config.num_train_steps / updates_per_epoch)
    save_path = experiment_output_path(config, "unet")
    save_path.mkdir(parents=True, exist_ok=True)

    print(f">> Samples: {len(dataset)}; epochs: {num_epochs}")
    global_step = 0
    best_loss = float("inf")
    unet.train()

    for epoch in range(num_epochs):
        totals = {"clean": 0.0, "forget": 0.0, "poison": 0.0, "all": 0.0}
        epoch_step_count = 0
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(dataloader, desc=f"Epoch {epoch}", dynamic_ncols=True)

        for batch_index, batch in enumerate(progress):
            clean_pixels = batch["clean_pixel_values"].to(
                config.device, non_blocking=True
            )
            poison_pixels = batch["poison_pixel_values"].to(
                config.device, non_blocking=True
            )
            input_ids = batch["input_ids_1"].to(config.device, non_blocking=True)
            batch_size = clean_pixels.shape[0]

            with torch.no_grad():
                clean_latents = vae.encode(clean_pixels).latent_dist.sample() * 0.18215
                poison_latents = vae.encode(poison_pixels).latent_dist.sample() * 0.18215
                encoder_hidden_states = text_encoder(input_ids)[0]

            noise = torch.randn_like(clean_latents)
            timesteps = sample_timesteps(config, scheduler, batch_size)
            noisy_clean = scheduler.add_noise(clean_latents, noise, timesteps)
            noisy_poison = scheduler.add_noise(poison_latents, noise, timesteps)

            # The legacy SD1.4 scripts explicitly disabled autocast here.
            with torch.cuda.amp.autocast(enabled=False):
                prediction_clean = unet(
                    noisy_clean, timesteps, encoder_hidden_states
                ).sample
                prediction_poison = unet(
                    noisy_poison, timesteps, encoder_hidden_states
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
            torch.nn.utils.clip_grad_norm_(trainable_parameters, config.max_grad_norm)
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

            if config.save_best and global_step > 20 and current_loss < best_loss:
                best_loss = current_loss
                best_dir = save_path / "best"
                best_dir.mkdir(parents=True, exist_ok=True)
                unet.save_pretrained(best_dir)

            progress.set_postfix(
                loss=current_loss,
                loss_clean=loss_clean.item(),
                loss_forget=weighted_forget,
                loss_poison=weighted_poison,
            )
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
    print(f">> Saved detoxified UNet: {save_path}")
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
    parser.add_argument("--train-timestep-pre-ratio", type=float)
    parser.add_argument("--train-timestep-post-ratio", type=float)
    parser.add_argument("--train-batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--checkpoint-every-epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--no-fp16", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    config = default_config(args.method)
    overrides = {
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
        "train_timestep_pre_ratio": args.train_timestep_pre_ratio,
        "train_timestep_post_ratio": args.train_timestep_post_ratio,
        "train_batch_size": args.train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "num_workers": args.num_workers,
        "resolution": args.resolution,
        "checkpoint_every_epochs": args.checkpoint_every_epochs,
        "seed": args.seed,
        "device": args.device,
    }
    config = replace(
        config,
        **{key: value for key, value in overrides.items() if value is not None},
    )
    if args.no_fp16:
        config.use_fp16 = False
    return config


def main() -> None:
    config = config_from_args(build_parser().parse_args())
    print_config(config)
    train(config)


if __name__ == "__main__":
    main()
