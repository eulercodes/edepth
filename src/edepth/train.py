"""Training loop: AdamW + layer-wise LR, warm-up + cosine, AMP, grad accumulation, DDP, resume.

Launch single-process with ``edepth train`` or multi-GPU with
``torchrun --nproc_per_node=N -m edepth.cli train --config ...``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import random
import time
from collections.abc import Sized
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from .config import ExperimentConfig, config_to_dict, save_config
from .data import build_dataset
from .evaluate import autocast_context, evaluate
from .losses import build_loss
from .models import CHECKPOINT_FORMAT, edepth

log = logging.getLogger("edepth.train")


# ------------------------------------------------------------------ distributed
class DistInfo:
    def __init__(self) -> None:
        self.rank = int(os.environ.get("RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))

    @property
    def distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_distributed(info: DistInfo) -> torch.device:
    if torch.cuda.is_available():
        torch.cuda.set_device(info.local_rank)
        device = torch.device("cuda", info.local_rank)
    else:
        device = torch.device("cpu")
    if info.distributed and not dist.is_initialized():
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------ targets
def make_target(depth: torch.Tensor, mask: torch.Tensor, mode: str) -> torch.Tensor:
    """Relative models are supervised on disparity (1 / depth), metric models on depth."""
    if mode == "relative":
        return torch.where(mask, 1.0 / depth.clamp_min(1e-6), torch.zeros_like(depth))
    return depth


def lr_lambda(step: int, total: int, warmup: int, schedule: str, min_ratio: float) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    if schedule == "cosine":
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * (1.0 - progress) ** 0.9  # poly


# ------------------------------------------------------------------ trainer
class Trainer:
    def __init__(
        self,
        cfg: ExperimentConfig,
        model: edepth | None = None,
        train_set: Dataset | None = None,
        val_set: Dataset | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.cfg = cfg
        self.dist = DistInfo()
        self.device = device or init_distributed(self.dist)
        seed_everything(cfg.train.seed + self.dist.rank)

        self.model = (model or edepth(cfg.model)).to(self.device)
        self.train_set = train_set if train_set is not None else build_dataset(cfg.data, "train")
        self.val_set = val_set
        if self.val_set is None and (cfg.data.val_list or cfg.data.name == "folder"):
            try:
                self.val_set = build_dataset(cfg.data, "val")
            except (FileNotFoundError, ValueError, RuntimeError):
                log.warning("no validation data found - training without validation")

        self.out_dir = Path(cfg.train.out_dir)
        if self.dist.is_main:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            save_config(cfg, self.out_dir / "config.yaml")

        self.criterion = build_loss(cfg.loss).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.param_groups(cfg.optim.lr, cfg.optim.encoder_lr_mult, cfg.optim.weight_decay),
            betas=cfg.optim.betas,
        )

        # data
        d = cfg.data
        self.train_sampler: DistributedSampler | None = (
            DistributedSampler(self.train_set, shuffle=True, drop_last=True, seed=cfg.train.seed)
            if self.dist.distributed
            else None
        )
        self.train_loader = DataLoader(
            self.train_set,
            batch_size=d.batch_size,
            shuffle=self.train_sampler is None,
            sampler=self.train_sampler,
            num_workers=d.num_workers,
            pin_memory=self.device.type == "cuda",
            drop_last=True,
            persistent_workers=d.num_workers > 0,
        )
        if len(self.train_loader) == 0:
            raise RuntimeError(
                f"data.batch_size={d.batch_size} is larger than the training set "
                f"({len(cast(Sized, self.train_set))} samples per rank) - nothing to iterate over"
            )
        self.val_loader = (
            DataLoader(
                self.val_set,
                batch_size=d.val_batch_size,
                shuffle=False,
                sampler=DistributedSampler(self.val_set, shuffle=False) if self.dist.distributed else None,
                num_workers=d.num_workers,
            )
            if self.val_set is not None
            else None
        )

        accum = cfg.optim.accum_steps
        self.steps_per_epoch = max(1, len(self.train_loader) // accum)
        self.total_steps = self.steps_per_epoch * cfg.train.epochs
        self.scheduler = LambdaLR(
            self.optimizer,
            lambda s: lr_lambda(
                s, self.total_steps, cfg.optim.warmup_steps, cfg.optim.schedule, cfg.optim.min_lr_ratio
            ),
        )

        # precision
        prec = cfg.train.precision
        if prec == "bf16" and self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            log.warning("bf16 not supported on this GPU - falling back to fp16")
            prec = "fp16"
        self.precision = prec
        self.scaler = torch.amp.GradScaler("cuda") if prec == "fp16" and self.device.type == "cuda" else None

        # DDP last: after every parameter has its final requires_grad state
        self.ddp: nn.Module = self.model
        if self.dist.distributed:
            self.ddp = DDP(
                self.model,
                device_ids=[self.device.index] if self.device.type == "cuda" else None,
                find_unused_parameters=cfg.train.ddp_find_unused or cfg.train.freeze_encoder_epochs > 0,
            )

        self.epoch = 0
        self.global_step = 0
        self.best = math.inf if cfg.train.monitor_mode == "min" else -math.inf
        self.history: list[dict[str, Any]] = []

        resume = cfg.train.resume
        if resume == "auto":
            resume = str(self.out_dir / "last.pt") if (self.out_dir / "last.pt").exists() else None
        if resume:
            self.load_checkpoint(resume)

    # ----------------------------------------------------------- checkpoints
    def state(self) -> dict[str, Any]:
        return {
            "format": CHECKPOINT_FORMAT,
            "model_config": config_to_dict(self.cfg.model),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict() if self.scaler else None,
            "epoch": self.epoch,
            "global_step": self.global_step,
            "best": self.best,
            "experiment": config_to_dict(self.cfg),
        }

    def _atomic_save(self, obj: dict[str, Any], path: Path) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, path)  # never leave a half-written checkpoint behind

    def save_checkpoint(self, is_best: bool) -> None:
        if not self.dist.is_main:
            return
        obj = self.state()
        self._atomic_save(obj, self.out_dir / "last.pt")
        if (self.epoch + 1) % self.cfg.train.save_every == 0:
            self._atomic_save(obj, self.out_dir / f"epoch_{self.epoch + 1:03d}.pt")
            keep = self.cfg.train.keep_last
            old = sorted(self.out_dir.glob("epoch_*.pt"))[:-keep] if keep else []
            for p in old:
                p.unlink(missing_ok=True)
        if is_best:
            self._atomic_save(obj, self.out_dir / "best.pt")

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        if self.scaler is not None and ckpt.get("scaler"):
            self.scaler.load_state_dict(ckpt["scaler"])
        self.epoch = int(ckpt["epoch"]) + 1  # the saved epoch is finished
        self.global_step = int(ckpt["global_step"])
        self.best = float(ckpt["best"])
        log.info("resumed from %s (epoch %d, step %d)", path, self.epoch, self.global_step)

    # ------------------------------------------------------------------ loop
    def _log_metrics(self, record: dict[str, Any]) -> None:
        if self.dist.is_main:
            with open(self.out_dir / "metrics.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

    def train_epoch(self) -> dict[str, float]:
        cfg, accum = self.cfg, self.cfg.optim.accum_steps
        self.model.train()
        if self.train_sampler is not None:
            self.train_sampler.set_epoch(self.epoch)
        sums: dict[str, float] = {}
        n_batches, t0 = 0, time.time()

        self.optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(self.train_loader):
            image = batch["image"].to(self.device, non_blocking=True)
            depth = batch["depth"].to(self.device, non_blocking=True)
            mask = batch["mask"].to(self.device, non_blocking=True)
            target = make_target(depth, mask, cfg.model.mode)

            last_micro = (i + 1) % accum == 0
            sync = (
                contextlib.nullcontext()
                if (last_micro or not self.dist.distributed)
                else cast(Any, self.ddp).no_sync()
            )
            with sync:
                with autocast_context(self.device, self.precision):
                    pred = self.ddp(image)
                loss, parts = self.criterion(pred.float(), target, mask)  # loss in fp32
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"non-finite loss at step {self.global_step} ({ {k: float(v) for k, v in parts.items()} })"
                    )
                scaled = loss / accum
                (self.scaler.scale(scaled) if self.scaler else scaled).backward()

            if last_micro:
                if self.scaler:
                    self.scaler.unscale_(self.optimizer)
                if cfg.optim.grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), cfg.optim.grad_clip)
                if self.scaler:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.global_step += 1

            n_batches += 1
            sums["loss"] = sums.get("loss", 0.0) + float(loss.detach())
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            if (
                self.dist.is_main
                and cfg.train.log_every
                and self.global_step % cfg.train.log_every == 0
                and last_micro
            ):
                log.info(
                    "epoch %d step %d/%d loss %.4f lr %.2e",
                    self.epoch + 1,
                    self.global_step,
                    self.total_steps,
                    float(loss),
                    self.optimizer.param_groups[-1]["lr"],
                )
        out = {k: v / max(1, n_batches) for k, v in sums.items()}
        out["epoch_time_s"] = time.time() - t0
        return out

    def fit(self) -> dict[str, Any]:
        cfg = self.cfg.train
        if cfg.freeze_encoder_epochs > 0 and self.epoch < cfg.freeze_encoder_epochs:
            self.model.freeze_encoder(True)
        while self.epoch < cfg.epochs:
            if self.epoch == cfg.freeze_encoder_epochs and cfg.freeze_encoder_epochs > 0:
                self.model.freeze_encoder(False)
                log.info("encoder unfrozen at epoch %d", self.epoch + 1)
            train_stats = self.train_epoch()
            record: dict[str, Any] = {
                "epoch": self.epoch + 1,
                "step": self.global_step,
                **{f"train/{k}": v for k, v in train_stats.items()},
            }
            is_best = False
            if self.val_loader is not None and (self.epoch + 1) % cfg.val_every == 0:
                val = evaluate(
                    self.ddp,
                    self.val_loader,
                    self.cfg.model,
                    self.cfg.data,
                    self.device,
                    self.precision,
                )
                record.update({f"val/{k}": v for k, v in val.items()})
                score = val.get(cfg.monitor, float("nan"))
                better = score < self.best if cfg.monitor_mode == "min" else score > self.best
                if math.isfinite(score) and better:
                    self.best, is_best = score, True
                if self.dist.is_main:
                    log.info(
                        "epoch %d  val %s", self.epoch + 1, " ".join(f"{k}={v:.4f}" for k, v in val.items())
                    )
            self.history.append(record)
            self._log_metrics(record)
            self.save_checkpoint(is_best)
            self.epoch += 1
        if self.dist.distributed and dist.is_initialized():
            dist.barrier()
        return {
            "best_" + cfg.monitor: self.best,
            "history": self.history,
            "out_dir": str(self.out_dir),
            "config": asdict(self.cfg.train),
        }


def train(cfg: ExperimentConfig) -> dict[str, Any]:
    """Convenience entry point used by the CLI."""
    return Trainer(cfg).fit()
