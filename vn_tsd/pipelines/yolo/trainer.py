"""Pinned Ultralytics trainer: explicit transforms, refinement, and COCO selection."""
from __future__ import annotations

import math
import copy
import logging
import time
from pathlib import Path

import torch
import torch.distributed as dist
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.torch_utils import unwrap_model

from vn_tsd.data.dataset_contract import content_hash
from vn_tsd.pipelines.yolo.coco_eval import evaluate_model
from vn_tsd.pipelines.yolo.model import save_checkpoint
from vn_tsd.pipelines.yolo.refine import install_refinement
from vn_tsd.pipelines.yolo.predict import postprocess
from vn_tsd.pipelines.yolo.progress import Progress, duration, message
from vn_tsd.pipelines.yolo.diagnostics import (
    append_event, augmentation_graph, gradient_summary, number, runtime_details, save_upstream_sources,
)
from vn_tsd.utils.io import save_json
from vn_tsd.utils.io import load_yaml


class ValidationStopping:
    """Use the same strict improvement rule as the team checkpoint, even at AP=0."""
    def __init__(self, patience):
        self.patience = patience
        self.best_fitness = -math.inf
        self.best_epoch = 0
        self.possible_stop = False

    def __call__(self, epoch, fitness):
        if fitness is None or not math.isfinite(fitness):
            raise ValueError("Early stopping requires finite validation mAP50-95")
        if fitness > self.best_fitness:
            self.best_fitness, self.best_epoch = fitness, epoch
        delta = epoch - self.best_epoch
        self.possible_stop = delta >= self.patience - 1
        return delta >= self.patience


def _explicit_transforms(transform, seen=None):
    seen = set() if seen is None else seen
    if id(transform) in seen:
        return transform
    seen.add(id(transform))
    children = getattr(transform, "transforms", None)
    if isinstance(children, list):
        transform.transforms = [_explicit_transforms(child, seen) for child in children
                                if type(child).__name__ != "Albumentations"]
    before = getattr(transform, "pre_transform", None)
    if before is not None:
        _explicit_transforms(before, seen)
    return transform


class ExplicitYOLODataset(YOLODataset):
    def build_transforms(self, hyp=None):
        # Also applied when close_mosaic rebuilds the augmentation graph.
        transforms = _explicit_transforms(super().build_transforms(hyp))
        self.mosaic_probability = float(getattr(hyp, "mosaic", 0)) if self.augment else 0.0
        return transforms


class ExplicitDetectionValidator(DetectionValidator):
    """Use the same prediction policy for native loss diagnostics and shared COCO scoring."""
    def __call__(self, *args, **kwargs):
        self.prediction_diagnostics = {}
        try:
            return super().__call__(*args, **kwargs)
        finally:
            if self.prediction_diagnostics.get("invalid_geometry", 0):
                logging.getLogger(__name__).warning("Native validation prediction diagnostics: %s", self.prediction_diagnostics)

    def postprocess(self, preds):
        predictions = preds[0] if isinstance(preds, tuple) else preds
        outputs = postprocess(predictions, self._prediction_batch_size, conf=self.args.conf, iou=self.args.iou,
                              max_det=self.args.max_det, diagnostics=self.prediction_diagnostics)
        return [{"bboxes": rows[:, :4], "conf": rows[:, 4], "cls": rows[:, 5], "extra": rows[:, 6:]} for rows in outputs]

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        if batch["img"].shape[1:] != (3, 640, 640):
            raise ValueError("Native validation must receive 640x640 images")
        self._prediction_batch_size = len(batch["img"])
        return batch


class KhoaDetectionTrainer(DetectionTrainer):
    def __init__(self, *, experiment_cfg, cache, context, run_dir, tracking, **kwargs):
        self.experiment_cfg = experiment_cfg
        self.shared_cache = cache
        self.context = context
        self.run_dir = Path(run_dir)
        self.tracking = tracking
        self.coco_best = -math.inf
        self.best_epoch = None
        self.best_val = None
        self.last_coco = None
        self.history = []
        self.successful_updates = 0
        self.skipped_updates = 0
        self.optimizer_attempts = 0
        self.diagnostics = bool(experiment_cfg.get("runtime_cfg", {}).get("yolo_diagnostics", False))
        self._last_epoch_updates = 0
        super().__init__(**kwargs)
        for event, handlers in self.callbacks.items():
            self.callbacks[event] = [handler for handler in handlers
                                     if not handler.__module__.startswith("ultralytics.utils.callbacks.wb")]
        self.add_callback("on_fit_epoch_end", self._record_epoch)
        self.add_callback("on_train_start", self._start_progress)
        self.add_callback("on_train_epoch_start", self._epoch_start)
        self.add_callback("on_train_batch_end", self._batch_end)
        self.add_callback("on_train_epoch_end", self._epoch_complete)

    def _start_progress(self, trainer):
        self.progress_started = time.monotonic()
        if self.diagnostics:
            save_json(runtime_details(self), self.run_dir / "logs" / f"runtime_rank{self.context.rank}.json")
            if self.context.main:
                save_upstream_sources(self.run_dir)

    def _epoch_start(self, trainer):
        self.batch_index = 0
        self.epoch_start_updates = self.successful_updates
        self.epoch_start_attempts = self.optimizer_attempts
        self.epoch_start_skips = self.skipped_updates

    def _event(self, event, **fields):
        if self.diagnostics:
            append_event(self.run_dir, self.context.rank, event, local_rank=self.context.local_rank,
                         world=self.context.world, epoch=self.epoch + 1,
                         batch=self.batch_index + (0 if event == "epoch" else 1), **fields)

    def _batch_end(self, trainer):
        self._event("batch", accumulation=self.accumulate, attempts=self.optimizer_attempts,
                    updates=self.successful_updates, skipped=self.skipped_updates,
                    scale=number(self.scaler.get_scale()),
                    learning_rates=[group["lr"] for group in self.optimizer.param_groups])
        self.batch_index += 1

    def _require_epoch_update(self):
        if self.successful_updates <= self._last_epoch_updates:
            raise RuntimeError("Epoch completed without a successful optimizer update "
                               f"(rank={self.context.rank}, attempts={self.optimizer_attempts}, "
                               f"updates={self.successful_updates}, skipped={self.skipped_updates}); "
                               "checkpoint selection is prohibited; inspect optimizer diagnostics")

    def _epoch_complete(self, trainer):
        # Upstream calls this on ALL ranks before validation, stopping, and save_model.
        self._event("epoch", attempts=self.optimizer_attempts-self.epoch_start_attempts,
                    updates=self.successful_updates-self.epoch_start_updates,
                    skipped=self.skipped_updates-self.epoch_start_skips,
                    graph=augmentation_graph(self.train_loader.dataset.transforms))
        self.context.phase(self._require_epoch_update)

    def _setup_train(self):
        super()._setup_train()
        self.stopper = ValidationStopping(self.args.patience)

    def _setup_ddp(self):
        if not dist.is_initialized() or dist.get_backend() != "nccl":
            raise RuntimeError("The launcher must initialize the NCCL process group")
        if dist.get_rank() != self.context.rank or dist.get_world_size() != self.context.world:
            raise RuntimeError("Trainer/launcher process groups differ")
        self.device = torch.device("cuda", self.context.local_rank)
        self.accelerator = torch.cuda
        torch.cuda.set_device(self.context.local_rank)

    def get_dataset(self):
        # Cache contents were validated before staging. Avoid dataset auto-downloads,
        # font downloads, and native rewriting of the supplied data.yaml path.
        path = Path(self.args.data)
        data = load_yaml(path)
        root = Path(data["path"])
        data.update(path=root, channels=3, names=dict(enumerate(self.shared_cache.names)))
        for split in ("train", "val", "test"):
            data[split] = str(root / data[split])
        return data

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        install_refinement(model, self.experiment_cfg["model"]["refine"]["enabled"])
        return model

    def get_validator(self):
        args = copy.copy(self.args)
        args.nms = True
        return ExplicitDetectionValidator(self.test_loader, save_dir=self.save_dir, args=args,
                                          _callbacks=self.callbacks)

    def build_dataset(self, img_path, mode="train", batch=None):
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        return ExplicitYOLODataset(img_path=img_path, imgsz=640, batch_size=batch,
                                   augment=mode == "train", hyp=self.args, rect=mode == "val",
                                   cache=False, single_cls=False, stride=stride,
                                   # Source images are already square and stride-aligned.
                                   pad=0.0,
                                   prefix=f"{mode}: ", task="detect", classes=None,
                                   data=self.data, fraction=1.0)

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if self.args.batch != self.experiment_cfg["train"]["batch_size"]:
            raise RuntimeError("Automatic batch reduction would invalidate the matched experiment budget")
        if mode == "val":
            total = self.experiment_cfg["eval"]["batch_size"]
            if total % self.context.world:
                raise ValueError("Global evaluation batch must divide WORLD_SIZE")
            batch_size = total // self.context.world
        return super().get_dataloader(dataset_path, batch_size, rank, mode)

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if batch["img"].shape[1:] != (3, 640, 640) or not torch.isfinite(batch["img"]).all():
            raise ValueError("Invalid input batch")
        if batch["img"].min() < 0 or batch["img"].max() > 1:
            raise ValueError("Input normalization must occur exactly once")
        if self.context.main and not getattr(self, "_drawn_batch", False):
            from PIL import Image, ImageDraw
            image = Image.fromarray((batch["img"][0].detach().cpu().permute(1, 2, 0).numpy() * 255).astype("uint8"))
            draw = ImageDraw.Draw(image)
            for index, box in enumerate(batch["bboxes"]):
                if int(batch["batch_idx"][index]) != 0:
                    continue
                x, y, w, h = box.detach().cpu().tolist()
                bounds = [(x-w/2)*640, (y-h/2)*640, (x+w/2)*640, (y+h/2)*640]
                draw.rectangle(bounds, outline="red", width=2)
                draw.text(bounds[:2], str(int(batch["cls"][index].item())), fill="white")
            path = self.run_dir / "figures/train_batch0.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path)
            self._drawn_batch = True
        return batch

    def optimizer_step(self):
        self.optimizer_attempts += 1
        self._event("optimizer_attempt", attempt=self.optimizer_attempts,
                    scale=number(self.scaler.get_scale()), loss=number(self.loss.detach()),
                    learning_rates=[group["lr"] for group in self.optimizer.param_groups])
        if not torch.isfinite(self.loss).all():
            self._event("nonfinite_loss", loss=number(self.loss.detach()))
            raise FloatingPointError("Nonfinite training loss")
        # AdamW's state step is advanced only by a real optimizer update. A fused
        # AdamW call can execute even when GradScaler asks its kernel to skip.
        probe = next((p for group in self.optimizer.param_groups for p in group["params"] if p.grad is not None), None)
        def step_count():
            return float(self.optimizer.state.get(probe, {}).get("step", 0)) if probe is not None else 0.0
        before = step_count()
        old_scale = self.scaler.get_scale()
        scaled = gradient_summary(self.model) if self.diagnostics else None
        # Keep the exact 8.4.202 unscale -> clip(10) -> step -> update -> zero -> EMA order.
        self.scaler.unscale_(self.optimizer)
        unscaled = gradient_summary(self.model) if self.diagnostics else None
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        clipped = gradient_summary(self.model) if self.diagnostics else None
        self.scaler.step(self.optimizer)
        self.scaler.update()
        after = step_count()
        updated = after > before
        self.successful_updates += int(updated)
        self.skipped_updates += int(not updated)
        self._event("optimizer", attempt=self.optimizer_attempts, actual_update=updated,
                    updates=self.successful_updates, skipped=self.skipped_updates,
                    state_step_before=before, state_step_after=after,
                    scale_before=number(old_scale), scale_after=number(self.scaler.get_scale()),
                    scale_decreased=self.scaler.get_scale() < old_scale, scaler_enabled=self.scaler.is_enabled(),
                    learning_rates=[group["lr"] for group in self.optimizer.param_groups],
                    accumulation=self.accumulate, loss=number(self.loss.detach()),
                    gradient_norm_before_clip=number(norm), scaled=scaled, unscaled=unscaled, clipped=clipped)
        if self.diagnostics:
            message(f"[Optimizer rank={self.context.rank}] attempt={self.optimizer_attempts} "
                    f"updates={self.successful_updates} skipped={self.skipped_updates} "
                    f"scale={old_scale}->{self.scaler.get_scale()} lr={[g['lr'] for g in self.optimizer.param_groups]}",
                    enabled=self.context.main)
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)

    def validate(self):
        self.context.phase(self._require_epoch_update)
        # Native validation owns distributed loader/EMA collectives and loss diagnostics.
        head = self.ema.ema.model[-1]
        end2end, xyxy = head.end2end, head.xyxy
        try:
            head.xyxy = False
            with Progress("Native validation", enabled=self.context.main, heartbeat=0):
                native, _ = super().validate()
        finally:
            head.end2end, head.xyxy = end2end, xyxy
        measured = self.context.main_call(lambda: evaluate_model(self.ema.ema, self.shared_cache,
                                                                 "val", self.experiment_cfg))
        score = measured["metrics"]["mAP50-95"]
        if score is None or not math.isfinite(score):
            raise ValueError("Validation AP is undefined; cannot select a checkpoint")
        improved = score > self.coco_best
        if improved:
            self.coco_best = score
            self.best_epoch = self.epoch + 1
            self.best_val = measured
        self.best_fitness = self.coco_best
        self.last_coco = measured
        metrics = dict(native or {})
        metrics.update({f"coco/{key}": value for key, value in measured["metrics"].items() if value is not None})
        return metrics, score

    def save_model(self):
        with Progress("Save checkpoints", enabled=self.context.main):
            return self._save_checkpoints()

    def _save_checkpoints(self):
        self._require_epoch_update()
        saved = super().save_model()
        if self.best_epoch == self.epoch + 1:
            metadata = dict(resolved_config=self.experiment_cfg,
                            config_sha256=content_hash(self.experiment_cfg),
                            dataset=self.shared_cache.identity,
                            best_epoch=self.best_epoch, best_val=self.best_val["metrics"],
                            extended=self.best_val["extended"], evaluator=self.best_val["evaluator"],
                            initialization="publisher-pretrained" if self.experiment_cfg["model"]["pretrained"] else "random-smoke",
                            supports_training_resume=False)
            save_checkpoint(self.run_dir / "checkpoints/checkpoint_best.pt", self.ema.ema, metadata)
        return saved

    def _record_epoch(self, trainer):
        self.context.phase(lambda: self._write_epoch())

    def _write_epoch(self):
        if not self.context.main or self.last_coco is None or len(self.history) >= self.epoch + 1:
            return
        if self.successful_updates <= self._last_epoch_updates:
            raise RuntimeError("Epoch completed without a successful optimizer update")
        self._last_epoch_updates = self.successful_updates
        from vn_tsd.runtime.train_log import history_row, log_epoch
        train_loss = float(sum(self.tloss.values()))
        loss_values = [float(value) for key, value in self.metrics.items()
                       if str(key).startswith("val/") and "loss" in str(key)]
        if not loss_values:
            raise ValueError("Native validation did not expose loss diagnostics")
        val_loss = sum(loss_values)
        learning_rate = float(next(iter(self.lr.values())))
        row = history_row(self.epoch + 1, train_loss, val_loss, self.last_coco["metrics"], learning_rate)
        row.update(is_best=self.best_epoch == self.epoch + 1,
                   patience_count=self.epoch + 1 - self.best_epoch,
                   extended=self.last_coco["extended"], successful_updates=self.successful_updates,
                   amp_skipped_updates=self.skipped_updates,
                   mosaic_active=bool(getattr(self.train_loader.dataset, "mosaic_probability", 0) > 0))
        self.history.append(row)
        save_json(self.history, self.run_dir / "history.json")
        log_epoch(self.epoch + 1, self.epochs, train_loss, val_loss, self.last_coco["metrics"],
                  learning_rate, is_best=row["is_best"])
        elapsed = time.monotonic() - self.progress_started
        eta = elapsed / (self.epoch + 1) * (self.epochs - self.epoch - 1)
        message(f"[Checkpoint progress] best_epoch={self.best_epoch} best_val_mAP50-95={self.coco_best:.6f} "
                f"patience={row['patience_count']}/{self.args.patience} elapsed={duration(elapsed)} "
                f"ETA to configured {self.epochs} epochs at observed rate={duration(eta)} "
                "(early stopping may finish sooner)", enabled=self.context.main)
        self.tracking.log(row)

    def final_eval(self):
        # The outer pipeline evaluates its validation-selected checkpoint on test.
        return None
