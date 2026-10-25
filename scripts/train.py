import argparse
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Sampler, WeightedRandomSampler
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from data.dataset import SingleDomainDataset, UnpairedTongueDataset
from evaluation.metrics import compute_feature_energy_distance, compute_lab_image_features
from models.retinex_norm import RetinexNorm
from models.discriminator import PatchGANDiscriminator
from models.losses import (
    TotalLoss,
    AdversarialLoss,
    image_balanced_masked_l1_loss,
    masked_delta_e76,
)
from models.checkpoint import load_checkpoint_file, migrate_generator_state_dict
from utils.color_space import denormalize_lab, lab_to_rgb
from utils.augmentation import get_eval_transforms, get_train_transforms
from utils.config import load_config, validate_ablation_config
from utils.reproducibility import (
    canonical_json_hash,
    collect_environment,
    seed_everything,
    seed_worker,
    stable_sample_id,
    write_json,
)



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RetinexNorm")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config file.")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from.")
    parser.add_argument("--allow_config_mismatch", action="store_true")
    parser.add_argument("--seed", type=int, default=None, help="Override training.seed for multi-seed runs.")
    parser.add_argument("--run_name", type=str, default=None, help="Write this run under output_dir/run_name.")
    parser.add_argument(
        "--overwrite_output",
        action="store_true",
        help="Allow a fresh run to overwrite checkpoints in the selected output directory.",
    )
    parser.add_argument(
        "--allow_cpu",
        action="store_true",
        help="Allow an intentional CPU smoke test even when training.require_cuda is true.",
    )
    return parser.parse_args()


def setup_distributed(config: dict, cuda_available: bool) -> tuple[int, int, int, bool]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        requested_backend = config["training"].get("backend", "nccl")
        backend = requested_backend
        if backend == "nccl" and (not cuda_available or os.name == "nt"):
            backend = "gloo"
        dist.init_process_group(backend=backend)
        if cuda_available:
            torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank, True
    else:
        return 0, 1, 0, False


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


class DistributedWeightedSampler(Sampler[int]):
    """Deterministic weighted sampling sharded across distributed ranks."""

    def __init__(
        self,
        weights: torch.Tensor,
        num_replicas: int,
        rank: int,
        seed: int,
    ) -> None:
        self.weights = weights.detach().cpu().to(torch.double)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.num_samples = (len(self.weights) + self.num_replicas - 1) // self.num_replicas
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(
            self.weights,
            self.total_size,
            replacement=True,
            generator=generator,
        )
        return iter(indices[self.rank:self.total_size:self.num_replicas].tolist())

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


def compute_target_statistics(dataloader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-compute target domain color statistics.

    Computes running mean and std of Lab values across all target images.

    Args:
        dataloader: DataLoader for target domain.
        device: Computation device.

    Returns:
        (mean, std) tensors of shape (3,).
    """

    sum_image_means = torch.zeros(3, device=device)
    sum_image_second_moments = torch.zeros(3, device=device)
    num_images = 0

    for batch in dataloader:
        target_lab = batch["target_lab"] if "target_lab" in batch else batch["lab"]
        target_lab = target_lab.to(device)
        target_mask = batch.get("target_mask", batch.get("mask"))
        if target_mask is None:
            target_mask = torch.ones_like(target_lab[:, 0:1])
        else:
            target_mask = target_mask.to(device=device, dtype=target_lab.dtype)
        denominator = target_mask.sum(dim=(2, 3)).clamp_min(1.0)
        image_means = (target_lab * target_mask).sum(dim=(2, 3)) / denominator
        image_second_moments = (target_lab.square() * target_mask).sum(dim=(2, 3)) / denominator
        sum_image_means += image_means.sum(dim=0)
        sum_image_second_moments += image_second_moments.sum(dim=0)
        num_images += target_lab.shape[0]

    if num_images == 0:
        raise RuntimeError("Cannot estimate target statistics from an empty DataLoader")
    mean = sum_image_means / num_images
    var = (sum_image_second_moments / num_images - mean ** 2).clamp_min(1e-12)
    std = torch.sqrt(var)

    return mean, std


@torch.no_grad()
def validate_one_epoch(
    epoch: int,
    generator: nn.Module,
    source_dataloader: DataLoader,
    target_dataloader: DataLoader,
    config: dict,
    device: torch.device,
    writer: SummaryWriter | None,
    rank: int,
    global_step: int,
) -> float:
    """Select checkpoints using held-out, patient-balanced paper endpoints."""

    generator.eval()
    source_features = []
    output_features = []
    source_groups = []
    structure_numerator = 0.0
    structure_denominator = 0.0

    for batch in tqdm(source_dataloader, desc=f"Val source {epoch}", disable=(rank != 0)):
        source_lab = batch["lab"].to(device)
        source_rgb = batch["rgb"].to(device)
        source_mask = batch["mask"].to(device)
        normalized = generator(source_lab)["normalized"]
        source_raw = denormalize_lab(source_lab)
        output_raw = denormalize_lab(normalized)
        output_rgb = lab_to_rgb(output_raw).clamp(0, 1)
        source_features.append(compute_lab_image_features(source_raw, source_raw))
        output_features.append(compute_lab_image_features(output_raw, source_raw))
        expanded_mask = source_mask.expand(-1, 3, -1, -1)
        structure_numerator += float((torch.abs(output_rgb - source_rgb) * expanded_mask).sum().item())
        structure_denominator += float(expanded_mask.sum().item())
        source_groups.extend(batch["group"])

    target_features = []
    target_groups = []
    identity_numerator = 0.0
    identity_denominator = 0.0
    identity_delta_e76_numerator = 0.0
    identity_delta_e76_denominator = 0.0
    for batch in tqdm(target_dataloader, desc=f"Val target {epoch}", disable=(rank != 0)):
        target_lab = batch["lab"].to(device)
        target_mask = batch["mask"].to(device)
        identity = generator(target_lab)["normalized"]
        target_raw = denormalize_lab(target_lab)
        target_features.append(compute_lab_image_features(target_raw, target_raw))
        batch_images = target_lab.shape[0]
        identity_numerator += float(
            image_balanced_masked_l1_loss(identity, target_lab, target_mask).item() * batch_images
        )
        identity_denominator += batch_images
        identity_delta_e76_numerator += float(
            masked_delta_e76(identity, target_lab, target_mask).item() * batch_images
        )
        identity_delta_e76_denominator += batch_images
        target_groups.extend(batch["group"])

    def aggregate_groups(features: np.ndarray, groups: list[str]) -> np.ndarray:
        grouped: dict[str, list[int]] = {}
        for index, group in enumerate(groups):
            grouped.setdefault(group, []).append(index)
        return np.stack([features[indices].mean(axis=0) for indices in grouped.values()])

    source_group_features = aggregate_groups(np.concatenate(source_features), source_groups)
    output_group_features = aggregate_groups(np.concatenate(output_features), source_groups)
    target_group_features = aggregate_groups(np.concatenate(target_features), target_groups)
    source_energy = compute_feature_energy_distance(source_group_features, target_group_features)
    output_energy = compute_feature_energy_distance(output_group_features, target_group_features)
    output_variance = np.var(output_group_features, axis=0)
    target_variance = np.var(target_group_features, axis=0) + 1e-12
    diversity_penalty = float(np.mean(np.abs(np.log(output_variance / target_variance + 1e-12))))
    structure_l1 = structure_numerator / max(structure_denominator, 1.0)
    identity_l1 = identity_numerator / max(identity_denominator, 1.0)
    identity_delta_e76 = identity_delta_e76_numerator / max(identity_delta_e76_denominator, 1.0)
    selection_cfg = config.get("evaluation", {}).get("selection", {})
    val_score = (
        output_energy
        + float(selection_cfg.get("diversity_weight", 0.1)) * diversity_penalty
        + float(selection_cfg.get("structure_weight", 2.0)) * structure_l1
        + float(selection_cfg.get("identity_weight", 2.0)) * identity_l1
        + float(selection_cfg.get("identity_delta_e76_weight", 2.0)) * identity_delta_e76 / 100.0
    )
    if rank == 0 and writer is not None:
        writer.add_scalar("val/selection_score", val_score, global_step)
        writer.add_scalar("val/group_feature_energy_source", source_energy, global_step)
        writer.add_scalar("val/group_feature_energy_output", output_energy, global_step)
        writer.add_scalar("val/group_feature_energy_improvement", source_energy - output_energy, global_step)
        writer.add_scalar("val/output_target_diversity_penalty", diversity_penalty, global_step)
        writer.add_scalar("val/source_output_masked_rgb_l1", structure_l1, global_step)
        writer.add_scalar("val/target_identity_masked_lab_l1", identity_l1, global_step)
        writer.add_scalar("val/target_identity_masked_delta_e76", identity_delta_e76, global_step)

    return val_score


def train_one_epoch(
    epoch: int,
    generator: nn.Module,
    discriminator: nn.Module | None,
    dataloader: DataLoader,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer | None,
    criterion: TotalLoss,
    adv_loss: AdversarialLoss | None,
    target_mean: torch.Tensor,
    target_std: torch.Tensor,
    config: dict,
    device: torch.device,
    writer: SummaryWriter | None,
    rank: int,
    global_step: int
) -> tuple[int, int]:
    """Train for one epoch.

    Returns:
        Updated global step count and the number of discriminator optimizer steps.
    """

    generator.train()
    if discriminator is not None:
        discriminator.train()

    use_adv = (
        config["training"]["use_adversarial"]
        and discriminator is not None
        and epoch >= config["training"]["disc_warmup_epochs"]
    )
    if use_adv and (optimizer_d is None or adv_loss is None):
        raise RuntimeError("Adversarial training requires both optimizer_d and adv_loss")

    discriminator_updates = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}", disable=(rank != 0))

    for batch_idx, batch in enumerate(pbar):
        source_lab = batch["source_lab"].to(device)
        target_lab = batch["target_lab"].to(device)
        source_rgb = batch["source_rgb"].to(device)
        source_mask = batch["source_mask"].to(device)
        target_mask = batch["target_mask"].to(device)

        # --- Generator forward ---
        # Identity-enabled training uses one combined DDP forward. When the
        # identity term is ablated, target images are intentionally excluded.
        identity_output: dict[str, torch.Tensor] | None = None
        if criterion.lambda_identity > 0:
            source_batch_size = source_lab.shape[0]
            combined_lab = torch.cat([source_lab, target_lab], dim=0)
            combined_output = generator(combined_lab)
            output: dict[str, torch.Tensor] = {}
            identity_output = {}
            for name, value in combined_output.items():
                if value.ndim > 0 and value.shape[0] == combined_lab.shape[0]:
                    output[name] = value[:source_batch_size]
                    identity_output[name] = value[source_batch_size:]
                else:
                    output[name] = value
                    identity_output[name] = value
        else:
            output = generator(source_lab)
        normalized = output["normalized"]

        # Convert normalized Lab to RGB for perceptual loss
        normalized_denorm = denormalize_lab(normalized)
        output_rgb = lab_to_rgb(normalized_denorm).clamp(0, 1)

        # Discriminator prediction on fake (for generator loss)
        fake_pred = None
        if use_adv:
            for parameter in discriminator.parameters():
                parameter.requires_grad_(False)
            discriminator_module = (
                discriminator.module if isinstance(discriminator, DDP) else discriminator
            )
            fake_pred = discriminator_module(normalized)

        # Compute generator losses
        losses = criterion(
            image=source_lab,
            output=output,
            target_mean=target_mean,
            target_std=target_std,
            output_rgb=output_rgb,
            input_rgb=source_rgb,
            identity_output=identity_output,
            identity_target=target_lab,
            source_mask=source_mask,
            target_mask=target_mask,
            fake_pred=fake_pred,
            adversarial_mask=source_mask,
        )

        # Generator backward
        optimizer_g.zero_grad()
        losses["total"].backward()
        nn.utils.clip_grad_norm_(generator.parameters(), config["training"]["grad_clip_norm"])
        optimizer_g.step()

        if use_adv:
            for parameter in discriminator.parameters():
                parameter.requires_grad_(True)

        # --- Discriminator update ---
        d_loss_val = 0.0
        if use_adv and batch_idx % config["training"]["disc_update_freq"] == 0:
            optimizer_d.zero_grad()

            # One DDP forward for the real/fake discriminator loss.
            discriminator_input = torch.cat([target_lab, normalized.detach()], dim=0)
            discriminator_pred = discriminator(discriminator_input)
            real_pred = discriminator_pred[: target_lab.shape[0]]
            fake_pred_d = discriminator_pred[target_lab.shape[0] :]

            d_loss = adv_loss.discriminator_loss(
                real_pred,
                fake_pred_d,
                real_mask=target_mask,
                fake_mask=source_mask,
            )
            d_loss.backward()
            optimizer_d.step()
            discriminator_updates += 1
            d_loss_val = d_loss.item()

        # --- Logging ---
        global_step += 1
        if rank == 0 and global_step % config["logging"]["log_freq"] == 0:
            if writer is not None:
                writer.add_scalar("loss/total", losses["total"].item(), global_step)
                writer.add_scalar("loss/recon", losses["recon"].item(), global_step)
                writer.add_scalar("loss/smooth", losses["smooth"].item(), global_step)
                writer.add_scalar("loss/color", losses["color"].item(), global_step)
                writer.add_scalar("loss/perceptual", losses["perceptual"].item(), global_step)
                if "diversity" in losses:
                    writer.add_scalar("loss/diversity", losses["diversity"].item(), global_step)
                if "identity" in losses:
                    writer.add_scalar("loss/identity", losses["identity"].item(), global_step)
                    writer.add_scalar("loss/identity_l1", losses["identity_l1"].item(), global_step)
                    writer.add_scalar(
                        "loss/identity_delta_e76", losses["identity_delta_e76"].item(), global_step
                    )
                if "background" in losses:
                    writer.add_scalar("loss/background", losses["background"].item(), global_step)
                if "chroma_structure" in losses:
                    writer.add_scalar("loss/chroma_structure", losses["chroma_structure"].item(), global_step)
                if "adversarial" in losses:
                    writer.add_scalar("loss/adversarial_g", losses["adversarial"].item(), global_step)
                if use_adv:
                    writer.add_scalar("loss/discriminator", d_loss_val, global_step)

            pbar.set_postfix({
                "total": f"{losses['total'].item():.4f}",
                "recon": f"{losses['recon'].item():.4f}",
                "color": f"{losses['color'].item():.4f}",
            })

    return global_step, discriminator_updates


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: dict,
    base_lr: float,
    schedule_epochs: int | None = None,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create an epoch scheduler that actually honors warmup_epochs."""

    training = config["training"]
    total_epochs = int(training["epochs"] if schedule_epochs is None else schedule_epochs)
    if total_epochs <= 0:
        raise ValueError("schedule_epochs must be positive")
    warmup_epochs = max(int(training.get("warmup_epochs", 0)), 0)
    scheduler_name = training.get("scheduler", "cosine")
    min_factor = min(float(training.get("min_lr", 1e-6)) / base_lr, 1.0)

    def lr_factor(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return max((epoch + 1) / warmup_epochs, min_factor)
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs - 1, 1)
        progress = min(max(progress, 0.0), 1.0)
        if scheduler_name == "cosine":
            cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
            return min_factor + (1.0 - min_factor) * cosine
        if scheduler_name == "step":
            return max(0.5 ** int((epoch - warmup_epochs) // 50), min_factor)
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)


def save_checkpoint(
    path: str,
    epoch: int,
    generator: nn.Module,
    discriminator: nn.Module | None,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer | None,
    scheduler_g: Any,
    scheduler_d: Any | None,
    global_step: int,
    config: dict,
    best_val_score: float,
    target_mean: torch.Tensor,
    target_std: torch.Tensor,
) -> None:
    state = {
        "schema_version": 2,
        "epoch": epoch,
        "global_step": global_step,
        "best_val_score": best_val_score,
        "generator_state_dict": generator.module.state_dict() if hasattr(generator, "module") else generator.state_dict(),
        "optimizer_g_state_dict": optimizer_g.state_dict(),
        "scheduler_g_state_dict": scheduler_g.state_dict(),
        "target_mean": target_mean.detach().cpu(),
        "target_std": target_std.detach().cpu(),
        "config": config,
        "config_hash": canonical_json_hash(config),
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
        },
    }
    if discriminator is not None:
        state["discriminator_state_dict"] = discriminator.module.state_dict() if hasattr(discriminator, "module") else discriminator.state_dict()
    if optimizer_d is not None:
        state["optimizer_d_state_dict"] = optimizer_d.state_dict()
    if scheduler_d is not None:
        state["scheduler_d_state_dict"] = scheduler_d.state_dict()

    torch.save(state, path)



if __name__ == "__main__":
    args = parse_args()
    config = load_config(args.config)
    ablation_protocol = validate_ablation_config(config, args.config)
    if args.seed is not None:
        config["training"]["seed"] = args.seed
    if args.run_name:
        run_root = Path(config["logging"]["output_dir"]) / args.run_name
        config["logging"]["output_dir"] = str(run_root)
        config["logging"]["checkpoint_dir"] = str(run_root / "checkpoints")

    output_dir = Path(config["logging"]["output_dir"])
    ckpt_dir = Path(config["logging"]["checkpoint_dir"])
    if args.resume is None and not args.overwrite_output:
        checkpoint_collisions = [
            path
            for path in (ckpt_dir / "best_model.pt", ckpt_dir / "final_model.pt")
            if path.exists()
        ]
        if checkpoint_collisions:
            collision_text = ", ".join(str(path) for path in checkpoint_collisions)
            raise FileExistsError(
                f"Refusing to overwrite existing checkpoint(s): {collision_text}. "
                "Use a unique --run_name for a new experiment, --resume to continue a run, "
                "or --overwrite_output only when replacement is intentional."
            )

    # Resolve the primary device before distributed initialization.
    cuda_available = torch.cuda.is_available()
    rank, world_size, local_rank, is_distributed = setup_distributed(config, cuda_available)
    training_seed = int(config["training"].get("seed", config["data"].get("split", {}).get("seed", 42)))
    seed_everything(training_seed + rank, deterministic=config["training"].get("deterministic", True))
    device = torch.device(f"cuda:{local_rank}" if cuda_available else "cpu")

    if rank == 0:
        print(f"Training RetinexNorm | Device: {device} | World size: {world_size}")
        print(f"Config: {args.config}")
        print(f"Seed: {training_seed} | Run name: {args.run_name or '<default>'}")
        print(f"Output: {output_dir} | Checkpoints: {ckpt_dir}")
        if ablation_protocol is not None:
            print(
                "Ablation: "
                f"{ablation_protocol['id']} | Changes: {ablation_protocol['changes']}"
            )
            write_json(output_dir / "ablation_protocol.json", ablation_protocol)

    if device.type != "cuda" and config["training"].get("require_cuda", True) and not args.allow_cpu:
        cleanup_distributed()
        raise RuntimeError(
            "CUDA is unavailable, but training.require_cuda=true. Refusing an accidental CPU training run. "
            "Check nvidia-smi, CUDA_VISIBLE_DEVICES, the container GPU runtime, and torch.version.cuda. "
            "Use --allow_cpu only for an intentional smoke test."
        )

    # --- Create output directories ---
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / "resolved_config.json", config)
        write_json(output_dir / "environment.json", collect_environment())

    # --- Dataset and DataLoader ---
    split_cfg = config["data"].get("split", {})
    split_ratios = tuple(split_cfg.get("ratios", [0.8, 0.1, 0.1]))
    split_seed = int(split_cfg.get("seed", 42))
    split_unit = split_cfg.get("unit", "file")
    split_group_regex = split_cfg.get("group_regex", None)
    source_train_split = split_cfg.get("source_train_split", "train")
    source_val_split = split_cfg.get("source_val_split", "val")
    target_train_split = split_cfg.get("target_train_split", "train")
    target_val_split = split_cfg.get("target_val_split", "val")
    target_stats_split = split_cfg.get("target_stats_split", target_train_split)
    resize_mode = config["data"].get("resize_mode", "letterbox")
    mask_min_l = float(config["data"].get("mask_min_l", 5.0))
    background_rgb_threshold = int(config["data"].get("background_rgb_threshold", 5))
    augmentation_cfg = config["data"].get("augmentation", {})

    source_train_transform = get_train_transforms(
        image_size=config["data"]["image_size"],
        resize_mode=resize_mode,
        horizontal_flip=augmentation_cfg.get("horizontal_flip", True),
        vertical_flip=augmentation_cfg.get("vertical_flip", False),
        rotation_limit=augmentation_cfg.get("rotation_limit", 15),
        gaussian_noise=augmentation_cfg.get("gaussian_noise", True),
        noise_var_limit=tuple(augmentation_cfg.get("noise_var_limit", [5.0, 15.0])),
        color_jitter=augmentation_cfg.get("color_jitter", False),
    )
    target_train_transform = get_train_transforms(
        image_size=config["data"]["image_size"],
        resize_mode=resize_mode,
        horizontal_flip=augmentation_cfg.get("horizontal_flip", True),
        vertical_flip=False,
        rotation_limit=augmentation_cfg.get("rotation_limit", 15),
        gaussian_noise=False,
        color_jitter=False,
    )
    eval_transform = get_eval_transforms(config["data"]["image_size"], resize_mode=resize_mode)

    train_dataset = UnpairedTongueDataset(
        source_dir=config["data"]["source_dir"],
        target_dir=config["data"]["target_dir"],
        image_size=config["data"]["image_size"],
        transform_source=source_train_transform,
        transform_target=target_train_transform,
        mode="train",
        source_split=source_train_split,
        target_split=target_train_split,
        split_ratios=split_ratios,
        split_seed=split_seed,
        split_unit=split_unit,
        split_group_regex=split_group_regex,
        resize_mode=resize_mode,
        mask_min_l=mask_min_l,
        background_rgb_threshold=background_rgb_threshold,
    )
    val_dataset = SingleDomainDataset(
        image_dir=config["data"]["source_dir"],
        image_size=config["data"]["image_size"],
        transform=eval_transform,
        split=source_val_split,
        split_ratios=split_ratios,
        split_seed=split_seed,
        split_unit=split_unit,
        split_group_regex=split_group_regex,
        resize_mode=resize_mode,
        mask_min_l=mask_min_l,
        background_rgb_threshold=background_rgb_threshold,
    )
    target_stats_dataset = SingleDomainDataset(
        image_dir=config["data"]["target_dir"],
        image_size=config["data"]["image_size"],
        transform=eval_transform,
        split=target_stats_split,
        split_ratios=split_ratios,
        split_seed=split_seed,
        split_unit=split_unit,
        split_group_regex=split_group_regex,
        resize_mode=resize_mode,
        mask_min_l=mask_min_l,
        background_rgb_threshold=background_rgb_threshold,
    )
    target_val_stats_dataset = SingleDomainDataset(
        image_dir=config["data"]["target_dir"],
        image_size=config["data"]["image_size"],
        transform=eval_transform,
        split=target_val_split,
        split_ratios=split_ratios,
        split_seed=split_seed,
        split_unit=split_unit,
        split_group_regex=split_group_regex,
        resize_mode=resize_mode,
        mask_min_l=mask_min_l,
        background_rgb_threshold=background_rgb_threshold,
    )
    source_test_manifest_dataset = SingleDomainDataset(
        image_dir=config["data"]["source_dir"],
        image_size=config["data"]["image_size"],
        transform=eval_transform,
        split="test",
        split_ratios=split_ratios,
        split_seed=split_seed,
        split_unit=split_unit,
        split_group_regex=split_group_regex,
        resize_mode=resize_mode,
        mask_min_l=mask_min_l,
        background_rgb_threshold=background_rgb_threshold,
    )
    target_test_manifest_dataset = SingleDomainDataset(
        image_dir=config["data"]["target_dir"],
        image_size=config["data"]["image_size"],
        transform=eval_transform,
        split=split_cfg.get("target_eval_split", "test"),
        split_ratios=split_ratios,
        split_seed=split_seed,
        split_unit=split_unit,
        split_group_regex=split_group_regex,
        resize_mode=resize_mode,
        mask_min_l=mask_min_l,
        background_rgb_threshold=background_rgb_threshold,
    )

    source_partitions = [
        set(train_dataset.source_paths),
        set(val_dataset.image_paths),
        set(source_test_manifest_dataset.image_paths),
    ]
    if any(source_partitions[i] & source_partitions[j] for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("Source train/validation/test paths overlap")
    if "all" not in {target_train_split, target_val_split, split_cfg.get("target_eval_split", "test")}:
        target_partitions = [
            set(train_dataset.target_paths),
            set(target_val_stats_dataset.image_paths),
            set(target_test_manifest_dataset.image_paths),
        ]
        if any(target_partitions[i] & target_partitions[j] for i in range(3) for j in range(i + 1, 3)):
            raise RuntimeError("Target train/validation/test paths overlap")

    if rank == 0:
        split_manifest = {
            "split_seed": split_seed,
            "split_ratios": split_ratios,
            "split_unit": split_unit,
            "source_train": [stable_sample_id(path.relative_to(train_dataset.source_dir)) for path in train_dataset.source_paths],
            "source_val": [stable_sample_id(path.relative_to(val_dataset.image_dir)) for path in val_dataset.image_paths],
            "target_train": [stable_sample_id(path.relative_to(train_dataset.target_dir)) for path in train_dataset.target_paths],
            "target_val": [stable_sample_id(path.relative_to(target_val_stats_dataset.image_dir)) for path in target_val_stats_dataset.image_paths],
            "target_stats": [stable_sample_id(path.relative_to(target_stats_dataset.image_dir)) for path in target_stats_dataset.image_paths],
            "target_val_stats": [stable_sample_id(path.relative_to(target_val_stats_dataset.image_dir)) for path in target_val_stats_dataset.image_paths],
            "source_test_locked": [stable_sample_id(path.relative_to(source_test_manifest_dataset.image_dir)) for path in source_test_manifest_dataset.image_paths],
            "target_test_locked": [stable_sample_id(path.relative_to(target_test_manifest_dataset.image_dir)) for path in target_test_manifest_dataset.image_paths],
        }
        split_manifest["manifest_hash"] = canonical_json_hash(split_manifest)
        write_json(output_dir / "split_manifest.json", split_manifest)

    loader_generator = torch.Generator()
    loader_generator.manual_seed(training_seed)
    group_balanced_sampling = bool(config["training"].get("group_balanced_sampling", True))
    if group_balanced_sampling:
        group_counts = Counter(train_dataset.source_groups)
        sample_weights = torch.tensor(
            [1.0 / group_counts[group] for group in train_dataset.source_groups],
            dtype=torch.double,
        )
        if is_distributed:
            sampler = DistributedWeightedSampler(
                sample_weights,
                num_replicas=world_size,
                rank=rank,
                seed=training_seed,
            )
        else:
            sampler = WeightedRandomSampler(
                sample_weights,
                num_samples=len(sample_weights),
                replacement=True,
                generator=loader_generator,
            )
    elif is_distributed:
        sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
    else:
        sampler = None
    val_sampler = None

    pin_memory = bool(config["training"].get("pin_memory", True) and device.type == "cuda")
    dataloader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=config["training"]["num_workers"],
        pin_memory=pin_memory,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=loader_generator,
        persistent_workers=config["training"]["num_workers"] > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        sampler=val_sampler,
        num_workers=config["training"]["num_workers"],
        pin_memory=pin_memory,
        drop_last=False,
        worker_init_fn=seed_worker,
        persistent_workers=config["training"]["num_workers"] > 0,
    )
    target_stats_loader = DataLoader(
        target_stats_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"]["num_workers"],
        pin_memory=pin_memory,
        drop_last=False,
        worker_init_fn=seed_worker,
        persistent_workers=config["training"]["num_workers"] > 0,
    )
    target_val_stats_loader = DataLoader(
        target_val_stats_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"]["num_workers"],
        pin_memory=pin_memory,
        drop_last=False,
        worker_init_fn=seed_worker,
        persistent_workers=config["training"]["num_workers"] > 0,
    )

    if rank == 0:
        print(
            "Split sizes | "
            f"train source/target: {len(train_dataset.source_paths)}/{len(train_dataset.target_paths)} | "
            f"val source/target: {len(val_dataset.image_paths)}/{len(target_val_stats_dataset.image_paths)} | "
            f"target stats: {len(target_stats_dataset.image_paths)} | "
            f"target val stats: {len(target_val_stats_dataset.image_paths)} | "
            f"locked source/target test: {len(source_test_manifest_dataset.image_paths)}/{len(target_test_manifest_dataset.image_paths)} | "
            f"split unit: {split_unit}"
        )
        print(f"Source patient-balanced training sampler: {group_balanced_sampling}")

    # --- Build models ---
    generator = RetinexNorm(
        num_unroll_steps=config["model"]["num_unroll_steps"],
        in_channels=config["model"]["in_channels"],
        base_channels=config["model"]["base_channels"],
        epsilon=config["model"]["epsilon"],
        share_params=config["model"]["share_params"],
        use_proximal_net=config["model"]["use_proximal_net"],
        preserve_background=config["model"].get("preserve_background", True),
        mask_min_l=mask_min_l,
    ).to(device)

    discriminator = None
    if config["training"]["use_adversarial"]:
        discriminator = PatchGANDiscriminator(
            in_channels=config["discriminator"]["in_channels"],
            base_channels=config["discriminator"]["base_channels"],
            n_layers=config["discriminator"]["n_layers"],
            use_spectral_norm=config["discriminator"]["use_spectral_norm"]
        ).to(device)

    # Wrap with DDP
    if is_distributed:
        if device.type == "cuda":
            generator = DDP(generator, device_ids=[local_rank], find_unused_parameters=False)
            if discriminator is not None:
                discriminator = DDP(discriminator, device_ids=[local_rank])
        else:
            generator = DDP(generator, find_unused_parameters=False)
            if discriminator is not None:
                discriminator = DDP(discriminator)

    # Print parameter counts
    if rank == 0:
        g_params = sum(p.numel() for p in generator.parameters() if p.requires_grad)
        print(f"Generator parameters: {g_params:,}")
        d_params = 0
        if discriminator is not None:
            d_params = sum(p.numel() for p in discriminator.parameters() if p.requires_grad)
            print(f"Discriminator parameters: {d_params:,}")
        write_json(
            output_dir / "model_profile.json",
            {
                "experiment": config.get("experiment"),
                "generator_trainable_parameters": g_params,
                "discriminator_trainable_parameters": d_params,
                "num_unroll_steps": int(config["model"]["num_unroll_steps"]),
                "share_params": bool(config["model"]["share_params"]),
                "use_proximal_net": bool(config["model"]["use_proximal_net"]),
                "use_adversarial": bool(config["training"]["use_adversarial"]),
            },
        )

    # --- Optimizers ---
    optimizer_g = torch.optim.AdamW(
        generator.parameters(),
        lr=config["training"]["lr_generator"],
        betas=(config["training"]["beta1"], config["training"]["beta2"]),
        weight_decay=config["training"]["weight_decay"]
    )

    optimizer_d = None
    if discriminator is not None:
        optimizer_d = torch.optim.AdamW(
            discriminator.parameters(),
            lr=config["training"]["lr_discriminator"],
            betas=(config["training"]["beta1"], config["training"]["beta2"]),
            weight_decay=config["training"]["weight_decay"]
        )

    # --- Schedulers ---
    scheduler_g = build_scheduler(
        optimizer_g, config, base_lr=config["training"]["lr_generator"]
    )
    scheduler_d = (
        build_scheduler(
            optimizer_d,
            config,
            base_lr=config["training"]["lr_discriminator"],
            schedule_epochs=max(
                int(config["training"]["epochs"]) - int(config["training"]["disc_warmup_epochs"]),
                1,
            ),
        )
        if optimizer_d is not None
        else None
    )

    # --- Loss ---
    criterion = TotalLoss(
        lambda_recon=config["training"]["lambda_recon"],
        lambda_smooth=config["training"]["lambda_smooth"],
        lambda_color=config["training"]["lambda_color"],
        lambda_perceptual=config["training"]["lambda_perceptual"],
        lambda_identity=config["training"].get("lambda_identity", 1.0),
        lambda_diversity=config["training"].get("lambda_diversity", 1.0),
        lambda_background=config["training"].get("lambda_background", 1.0),
        lambda_chroma_structure=config["training"].get("lambda_chroma_structure", 1.0),
        lambda_adversarial=config["training"]["lambda_adversarial"],
        use_adversarial=config["training"]["use_adversarial"],
        color_channel_weights=config["training"].get("color_channel_weights", [1.0, 1.0, 1.0]),
        color_mean_weight=config["training"].get("color_mean_weight", 1.0),
        color_std_weight=config["training"].get("color_std_weight", 1.0),
        diversity_scale_weight=config["training"].get("diversity_scale_weight", 0.5),
        diversity_min_scale_ratio=config["training"].get("diversity_min_scale_ratio", 0.25),
        identity_delta_e76_weight=config["training"].get("identity_delta_e76_weight", 1.0),
        perceptual_structure_only=config["training"].get("perceptual_structure_only", True),
    ).to(device)

    adv_loss = AdversarialLoss() if config["training"]["use_adversarial"] else None

    # --- Compute target domain statistics ---
    if rank == 0:
        print("Computing target domain color statistics...")
    target_mean, target_std = compute_target_statistics(target_stats_loader, device)
    target_val_mean, target_val_std = compute_target_statistics(target_val_stats_loader, device)
    if rank == 0:
        print(f"Target mean (Lab norm): {target_mean.cpu().numpy()}")
        print(f"Target std  (Lab norm): {target_std.cpu().numpy()}")
        print(f"Target val mean (Lab norm): {target_val_mean.cpu().numpy()}")
        print(f"Target val std  (Lab norm): {target_val_std.cpu().numpy()}")

    if args.resume is None and config["model"].get("initialize_canonical_from_target", True):
        generator_module = generator.module if hasattr(generator, "module") else generator
        with torch.no_grad():
            initial_canonical = target_mean[0].clamp(1e-4, 1.0 - 1e-4)
            generator_module.canonical_illum_logit.copy_(torch.logit(initial_canonical))
        if rank == 0:
            print(f"Initialized canonical illumination from target-train ROI mean: {initial_canonical.item():.4f}")

    # --- Resume from checkpoint ---
    start_epoch = 0
    global_step = 0
    best_val_score = float("inf")
    if args.resume is not None:
        checkpoint = load_checkpoint_file(args.resume, device)
        checkpoint_hash = checkpoint.get("config_hash")
        current_hash = canonical_json_hash(config)
        if checkpoint_hash is not None and checkpoint_hash != current_hash and not args.allow_config_mismatch:
            raise ValueError(
                "Resume config differs from checkpoint config. Use --allow_config_mismatch only for an explicit new experiment."
            )
        gen_module = generator.module if hasattr(generator, "module") else generator
        generator_state, migrated = migrate_generator_state_dict(checkpoint["generator_state_dict"])
        gen_module.load_state_dict(generator_state)
        optimizer_g.load_state_dict(checkpoint["optimizer_g_state_dict"])
        if "scheduler_g_state_dict" in checkpoint:
            scheduler_g.load_state_dict(checkpoint["scheduler_g_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        global_step = checkpoint["global_step"]
        best_val_score = float(checkpoint.get("best_val_score", float("inf")))
        if discriminator is not None and "discriminator_state_dict" in checkpoint:
            disc_module = discriminator.module if hasattr(discriminator, "module") else discriminator
            disc_module.load_state_dict(checkpoint["discriminator_state_dict"])
        if optimizer_d is not None and "optimizer_d_state_dict" in checkpoint:
            optimizer_d.load_state_dict(checkpoint["optimizer_d_state_dict"])
        if scheduler_d is not None and "scheduler_d_state_dict" in checkpoint:
            scheduler_d.load_state_dict(checkpoint["scheduler_d_state_dict"])
        rng_state = checkpoint.get("rng_state")
        if rng_state is not None:
            random.setstate(rng_state["python"])
            np.random.set_state(rng_state["numpy"])
            torch.set_rng_state(rng_state["torch"])
            if cuda_available and rng_state.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng_state["cuda"])
        if rank == 0:
            print(f"Resumed from epoch {start_epoch}, step {global_step}")
            if migrated:
                print("Migrated pre-v2 bounded scalar parameters; retraining is recommended for paper results.")

    # --- TensorBoard ---
    writer = None
    if rank == 0:
        writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))

    try:
        # --- Training loop ---
        for epoch in range(start_epoch, config["training"]["epochs"]):
            if is_distributed:
                sampler.set_epoch(epoch)

            global_step, discriminator_updates = train_one_epoch(
                epoch=epoch,
                generator=generator,
                discriminator=discriminator,
                dataloader=dataloader,
                optimizer_g=optimizer_g,
                optimizer_d=optimizer_d,
                criterion=criterion,
                adv_loss=adv_loss,
                target_mean=target_mean,
                target_std=target_std,
                config=config,
                device=device,
                writer=writer,
                rank=rank,
                global_step=global_step,
            )

            scheduler_g.step()
            if scheduler_d is not None and discriminator_updates > 0:
                scheduler_d.step()

            val_loss = None
            if (epoch + 1) % config["evaluation"].get("eval_freq", 1) == 0:
                val_loss = validate_one_epoch(
                    epoch=epoch,
                    generator=generator,
                    source_dataloader=val_loader,
                    target_dataloader=target_val_stats_loader,
                    config=config,
                    device=device,
                    writer=writer,
                    rank=rank,
                    global_step=global_step,
                )
                if rank == 0:
                    print(f"Validation selection score: {val_loss:.4f}")
                    if val_loss < best_val_score:
                        best_val_score = val_loss
                        best_path = str(ckpt_dir / "best_model.pt")
                        save_checkpoint(
                            best_path, epoch, generator, discriminator, optimizer_g, optimizer_d,
                            scheduler_g, scheduler_d, global_step, config, best_val_score,
                            target_mean, target_std,
                        )
                        print(f"Saved best checkpoint: {best_path}")

            # Save checkpoint
            if rank == 0 and (epoch + 1) % config["logging"]["save_freq"] == 0:
                ckpt_path = str(ckpt_dir / f"checkpoint_epoch_{epoch+1:04d}.pt")
                save_checkpoint(
                    ckpt_path, epoch, generator, discriminator, optimizer_g, optimizer_d,
                    scheduler_g, scheduler_d, global_step, config, best_val_score,
                    target_mean, target_std,
                )
                print(f"Saved checkpoint: {ckpt_path}")

        # Save final model
        if rank == 0:
            final_path = str(ckpt_dir / "final_model.pt")
            save_checkpoint(
                final_path, config["training"]["epochs"] - 1, generator, discriminator,
                optimizer_g, optimizer_d, scheduler_g, scheduler_d, global_step,
                config, best_val_score, target_mean, target_std,
            )
            print(f"Training complete. Final model: {final_path}")
    finally:
        if writer is not None:
            writer.close()
        cleanup_distributed()
