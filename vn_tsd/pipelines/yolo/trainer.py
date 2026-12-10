"""Pinned Ultralytics trainer: explicit transforms, refinement, and COCO selection."""
from __future__ import annotations

import math
import copy
import json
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
from vn_tsd.pipelines.yolo.refine import HighResolutionRefine, alpha_stats, install_refinement
from vn_tsd.pipelines.yolo.predict import postprocess
from vn_tsd.pipelines.yolo.progress import Progress, message
from vn_tsd.runtime.train_log import note_loss, train_bar
from vn_tsd.pipelines.yolo.performance import settings, StageTimer, GPUUtilization
from vn_tsd.pipelines.yolo.diagnostics import (
    append_event, augmentation_graph, gradient_summary, number, runtime_details, save_upstream_sources,
)
from vn_tsd.utils.io import save_json
from vn_tsd.utils.io import load_yaml


def prune_epoch_checkpoints(weights_dir: str | Path) -> list[Path]:
    """Keep only best.pt and last.pt inside native/weights to prevent Kaggle disk bloat."""
    directory = Path(weights_dir)
    if not directory.is_dir():
        return []
    removed = []
    for path in sorted(directory.glob("*.pt")):
        if path.name not in ("best.pt", "last.pt"):
            path.unlink(missing_ok=True)
            removed.append(path)
    return removed


class _SharedTrainBar:
    """train_log.train_bar behind the native pbar interface; native descriptions are dropped."""
    def __init__(self, iterable, total, epoch, total_epochs, main):
        self.bar = train_bar(_Sized(iterable, total), epoch, total_epochs, is_main=main)

    def __iter__(self):
        return iter(self.bar)

    def set_description(self, *_args, **_kwargs):
        pass

    def close(self):
        self.bar.close()


class _Sized:
    """Give tqdm the batch count of the native enumerate(train_loader)."""
    def __init__(self, iterable, total):
        self.iterable, self.total = iterable, total

    def __iter__(self):
        return iter(self.iterable)

    def __len__(self):
        return self.total


class ValidationStopping:
    """Use the same strict improvement rule as the team checkpoint, even at AP=0."""
    def __init__(self, patience):
        self.patience = patience
        self.best_fitness = -math.inf
        self.best_epoch = 0
        self.possible_stop = False

    def state_dict(self):
        return dict(patience=self.patience, best_fitness=self.best_fitness,
                    best_epoch=self.best_epoch, possible_stop=self.possible_stop)

    def load_state_dict(self, state):
        self.patience = int(state["patience"])
        self.best_fitness = float(state["best_fitness"])
        self.best_epoch = int(state["best_epoch"])
        self.possible_stop = bool(state["possible_stop"])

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
    def __init__(self, *args, image_store=None, **kwargs):
        self.image_store = image_store
        super().__init__(*args, **kwargs)

    def load_image(self, i, rect_mode=True, resize_short=False):
        if self.image_store is None or self.ims[i] is not None:
            return super().load_image(i, rect_mode, resize_short)
        im = self.image_store.get(self.im_files[i])
        # Preserve the pinned loader's rolling Mosaic pool, even with a RAM cache.
        if self.augment and self.cache != "ram":
            self.ims[i], self.im_hw0[i], self.im_hw[i] = im, (640, 640), (640, 640)
            self.buffer.append(i)
            if 1 < len(self.buffer) >= self.max_buffer_length:
                j = self.buffer.pop(0)
                self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None
        return im, (640, 640), (640, 640)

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
                              max_det=self.args.max_det, diagnostics=self.prediction_diagnostics,
                              grouped_nms=getattr(self, "performance", {}).get("grouped_nms", True))
        return [{"bboxes": rows[:, :4], "conf": rows[:, 4], "cls": rows[:, 5], "extra": rows[:, 6:]} for rows in outputs]

    def preprocess(self, batch):
        if getattr(self, "performance", {}).get("single_pass_validation", False):
            # Checkpoint selection has always used FP32, independently of training AMP.
            self.args.quantize = None
        batch = super().preprocess(batch)
        if getattr(self, "performance", {}).get("single_pass_validation", False):
            # Match predict_batch / evaluate_model's permute(0, 3, 1, 2) channels_last layout
            # so CPU/CUDA Conv2d kernels preserve exact assert_parity tolerances.
            batch["img"] = batch["img"].contiguous(memory_format=torch.channels_last)
        if batch["img"].shape[1:] != (3, 640, 640):
            raise ValueError("Native validation must receive 640x640 images")
        self._prediction_batch_size = len(batch["img"])
        return batch

    def init_metrics(self, model):
        super().init_metrics(model)
        self.coco_rows, self.coco_image_ids = [], []

    def update_metrics(self, preds, batch):
        if getattr(self, "performance", {}).get("single_pass_validation", False):
            packed = [torch.cat((pred["bboxes"], pred["conf"][:, None], pred["cls"][:, None]), 1) for pred in preds]
            lengths = [len(rows) for rows in packed]
            cpu_batches = torch.cat(packed).detach().cpu().split(lengths) if packed else ()
            for path, rows in zip(batch["im_file"], cpu_batches):
                image_id = self.image_ids[Path(path).name]
                self.coco_image_ids.append(image_id)
                for x1, y1, x2, y2, score, label in rows.tolist():
                    self.coco_rows.append(dict(image_id=image_id, category_id=int(label),
                                               bbox=[x1, y1, x2-x1, y2-y1], score=score))
        return super().update_metrics(preds, batch)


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
        self.performance = settings(experiment_cfg)
        self.timer = StageTimer(self.performance["profile"])
        self._parity_verified = False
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
        self.add_callback("on_train_batch_start", self._batch_start)

    def _do_train(self):
        # Swap only the native per-batch bar for the shared train_log bar; training is unchanged.
        import ultralytics.engine.trainer as native
        original = native.TQDM
        native.TQDM = self._train_bar
        try:
            return super()._do_train()
        finally:
            native.TQDM = original

    def _train_bar(self, iterable, total=None, **_):
        self._bar = _SharedTrainBar(iterable, total, self.epoch + 1, self.epochs, self.context.main)
        return self._bar

    def _start_progress(self, trainer):
        self.timer.device = self.device
        if self.performance.get("cudnn_benchmark", False) and self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        if self.diagnostics:
            save_json(runtime_details(self), self.run_dir / "logs" / f"runtime_rank{self.context.rank}.json")
            if self.context.main:
                save_upstream_sources(self.run_dir)

    def _epoch_start(self, trainer):
        self.timer.reset()
        self._epoch_wall = time.perf_counter()
        self._wait_start = self.timer.start()
        previous_monitor = getattr(self, "gpu_monitor", None)
        if previous_monitor is not None:
            previous_monitor.stop()
            self.gpu_monitor = None
        if self.performance["profile"] and self.context.main:
            self.gpu_monitor = GPUUtilization()
        self.batch_index = 0
        self._last_epoch_updates = self.successful_updates
        self.epoch_start_updates = self.successful_updates
        self.epoch_start_attempts = self.optimizer_attempts
        self.epoch_start_skips = self.skipped_updates

    def _event(self, event, **fields):
        if self.diagnostics:
            append_event(self.run_dir, self.context.rank, event, local_rank=self.context.local_rank,
                         world=self.context.world, epoch=self.epoch + 1,
                         batch=self.batch_index + (0 if event == "epoch" else 1), **fields)

    def _batch_end(self, trainer):
        if self.diagnostics:
            self._event("batch", accumulation=self.accumulate, attempts=self.optimizer_attempts,
                        updates=self.successful_updates, skipped=self.skipped_updates,
                        scale=number(self.scaler.get_scale()),
                        learning_rates=[group["lr"] for group in self.optimizer.param_groups])
        self.timer.stop("train_batch", getattr(self, "_batch_token", None))
        bar = getattr(self, "_bar", None)
        if bar is not None and self.context.main and self.tloss:
            note_loss(bar.bar, sum(float(value) for value in self.tloss.values()))
        self._wait_start = self.timer.start()
        self.batch_index += 1

    def _batch_start(self, trainer):
        self.timer.stop("loader_wait_and_bookkeeping", self._wait_start)
        self._batch_token = self.timer.start()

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
        refine_cfg = self.experiment_cfg["model"]["refine"]
        install_refinement(
            model,
            refine_cfg["enabled"],
            reduction=refine_cfg.get("reduction", 4),
            init_scale=refine_cfg.get("init_scale", 0.05),
        )
        return model

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        optimizer = super().build_optimizer(model, name=name, lr=lr, momentum=momentum, decay=decay, iterations=iterations)
        alpha_ids = {id(m.alpha) for m in unwrap_model(model).modules() if isinstance(m, HighResolutionRefine)}
        if not alpha_ids:
            return optimizer
        no_decay_group = next((g for g in optimizer.param_groups if g.get("param_group") == "bn"), None)
        if no_decay_group is None:
            no_decay_group = next((g for g in optimizer.param_groups if g.get("weight_decay", 0.0) == 0.0), None)
        if no_decay_group is None:
            return optimizer
        moved = []
        for group in optimizer.param_groups:
            if group is no_decay_group or group.get("weight_decay", 0.0) == 0.0:
                continue
            kept = []
            for param in group["params"]:
                if id(param) in alpha_ids:
                    moved.append(param)
                else:
                    kept.append(param)
            group["params"] = kept
        no_decay_group["params"].extend(moved)
        return optimizer

    def get_validator(self):
        args = copy.copy(self.args)
        args.nms = True
        validator = ExplicitDetectionValidator(self.test_loader, save_dir=self.save_dir, args=args,
                                               _callbacks=self.callbacks)
        validator.performance = self.performance
        validator.image_ids = {r["path"].name: r["image_id"] for r in self.shared_cache.records["val"]}
        return validator

    def build_dataset(self, img_path, mode="train", batch=None):
        from vn_tsd.pipelines.yolo.loading import ImageStore
        use_pil = mode == "val" and self.performance["single_pass_validation"]
        store = ImageStore(self.performance["ram_cache_mb"], pil=use_pil) if use_pil or self.performance["ram_cache_mb"] else None
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        return ExplicitYOLODataset(img_path=img_path, imgsz=640, batch_size=batch,
                                   augment=mode == "train", hyp=self.args, rect=mode == "val",
                                   cache=False, single_cls=False, stride=stride,
                                   # Source images are already square and stride-aligned.
                                   pad=0.0,
                                   prefix=f"{mode}: ", task="detect", classes=None,
                                   data=self.data, fraction=1.0, image_store=store)

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if self.args.batch != self.experiment_cfg["train"]["batch_size"]:
            raise RuntimeError("Automatic batch reduction would invalidate the matched experiment budget")
        if mode == "val":
            total = self.experiment_cfg["eval"]["batch_size"]
            if total % self.context.world:
                raise ValueError("Global evaluation batch must divide WORLD_SIZE")
            batch_size = total // self.context.world
        from ultralytics.data import build_dataloader
        from ultralytics.utils.torch_utils import torch_distributed_zero_first
        with torch_distributed_zero_first(rank):
            dataset = self.build_dataset(dataset_path, mode, batch_size)
        return build_dataloader(dataset, batch=batch_size,
                                workers=self.args.workers if mode == "train" else self.args.workers * 2,
                                shuffle=mode == "train", rank=rank, device=self.device,
                                pin_memory=self.experiment_cfg.get("runtime_cfg", {}).get("pin_memory", True))

    def preprocess_batch(self, batch):
        token = self.timer.start()
        # uint8 is structurally finite and bounded: validate before the async transfer.
        if batch["img"].shape[1:] != (3, 640, 640) or batch["img"].dtype != torch.uint8:
            raise ValueError("Invalid input batch")
        batch = super().preprocess_batch(batch)
        self.timer.stop("transfer_normalize", token)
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
        token = self.timer.start() if hasattr(self, "timer") else None
        if self.diagnostics:
            self._event("optimizer_attempt", attempt=self.optimizer_attempts,
                    scale=number(self.scaler.get_scale()), loss=number(self.loss.detach()),
                    learning_rates=[group["lr"] for group in self.optimizer.param_groups])
        local_finite = bool(torch.isfinite(self.loss).all())
        if not local_finite:
            self._event("nonfinite_loss", loss=number(self.loss.detach()))
        if self.context.world > 1:
            finite_flag = torch.tensor(int(local_finite), device=self.loss.device, dtype=torch.int32)
            dist.all_reduce(finite_flag, op=dist.ReduceOp.MIN)
            all_finite = bool(finite_flag.item())
        else:
            all_finite = local_finite
        if not all_finite:
            raise FloatingPointError(
                f"Nonfinite training loss (rank={self.context.rank}, local_finite={local_finite})"
            )
        # AdamW's state step is advanced only by a real optimizer update. A fused
        # AdamW call can execute even when GradScaler asks its kernel to skip.
        probe = next((p for group in self.optimizer.param_groups for p in group["params"] if p.grad is not None), None)
        def step_count():
            return float(self.optimizer.state.get(probe, {}).get("step", 0)) if probe is not None else 0.0
        before = step_count()
        old_scale = self.scaler.get_scale() if self.diagnostics else None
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
        if self.diagnostics:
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
        if self.ema and updated:
            self.ema.update(self.model)
        if hasattr(self, "timer"):
            self.timer.stop("optimizer_and_ema", token)

    def validate(self):
        self.context.phase(self._require_epoch_update)
        from vn_tsd.pipelines.yolo.coco_eval import score_shards, assert_parity
        if self.context.world > 1 and getattr(self, "ema", None) is not None:
            # Broadcast both EMA parameters and BN buffers from rank 0 so all ranks evaluate bit-identical weights.
            for param in self.ema.ema.parameters():
                dist.broadcast(param.data, src=0)
            for buf in self.ema.ema.buffers():
                dist.broadcast(buf, src=0)
        # Native validation owns distributed loader/EMA collectives and loss diagnostics.
        head = self.ema.ema.model[-1]
        end2end, xyxy = head.end2end, head.xyxy
        try:
            head.xyxy = False
            started = time.perf_counter()
            with self.timer.measure("native_validation"), Progress("Native validation", enabled=self.context.main, heartbeat=0):
                native, _ = super().validate()
        finally:
            head.end2end, head.xyxy = end2end, xyxy
        with self.timer.measure("coco_validation"):
            if self.performance["single_pass_validation"]:
                local = dict(predictions=self.validator.coco_rows, image_ids=self.validator.coco_image_ids,
                             diagnostics=self.validator.prediction_diagnostics, seconds=time.perf_counter()-started)
                measured = score_shards(self.shared_cache, "val", self.experiment_cfg, local, self.context)
            elif self.performance["distributed_eval"]:
                measured = evaluate_model(self.ema.ema, self.shared_cache, "val", self.experiment_cfg, self.context)
            else:
                measured = self.context.main_call(lambda: evaluate_model(self.ema.ema, self.shared_cache, "val", self.experiment_cfg))
        if not self._parity_verified:
            distributed_val = self.context.world > 1 and (
                self.performance["single_pass_validation"] or self.performance["distributed_eval"]
            )
            ref_batch = int(self.experiment_cfg["eval"]["batch_size"]) // (self.context.world if distributed_val else 1)
            refine_flag = int(bool(self.experiment_cfg.get("model", {}).get("refine", {}).get("enabled", False)))
            cache_marker = (
                self.run_dir.parent / "_parity_cache"
                / f"refine_{refine_flag}_w{self.context.world}_b{ref_batch}_i{len(self.shared_cache.records['val'])}.json"
            )
            def verify():
                if self.performance.get("parity_once_per_variant", False) and cache_marker.is_file():
                    try:
                        cached = json.loads(cache_marker.read_text(encoding="utf-8"))
                        if cached.get("status") == "passed":
                            save_json(dict(cached, epoch=self.epoch+1, reused_cohort_variant_parity=True),
                                      self.run_dir / "logs/performance_parity.json")
                            return
                    except Exception:
                        pass
                # Match the per-rank batch size used by distributed validation so cuDNN selects the same FP32 kernels.
                reference = evaluate_model(
                    self.ema.ema, self.shared_cache, "val", self.experiment_cfg,
                    reference=True, per_rank_batch_size=ref_batch,
                )
                assert_parity(reference, measured)
                record = dict(status="passed", epoch=self.epoch+1, images=len(self.shared_cache.records["val"]),
                              detections=len(reference["predictions"]), reference_batch_size=ref_batch,
                              bbox_atol=2e-3, score_atol=5e-5, metric_atol=1e-6,
                              performance=self.performance)
                save_json(record, self.run_dir / "logs/performance_parity.json")
                if self.performance.get("parity_once_per_variant", False):
                    save_json(record, cache_marker)
            # Gate the actual device, model and full validation split before accepting any checkpoint.
            with self.timer.measure("parity_reference"):
                self.context.main_call(verify)
            self._parity_verified = True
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
        self._require_epoch_update()
        with self.timer.measure("checkpoint"), Progress("Save checkpoints", enabled=self.context.main):
            return self._save_checkpoints()

    def _save_checkpoints(self):
        self._require_epoch_update()
        # Disk-safety guard: never accumulate per-epoch native checkpoints on Kaggle.
        self.save_period = -1
        saved = False
        if not self.performance.get("skip_native_checkpoints", False):
            saved = super().save_model()
            if getattr(self, "wdir", None) is not None:
                prune_epoch_checkpoints(self.wdir)
        if self.best_epoch == self.epoch + 1:
            metadata = dict(resolved_config=self.experiment_cfg,
                            config_sha256=content_hash(self.experiment_cfg),
                            dataset=self.shared_cache.identity,
                            best_epoch=self.best_epoch, best_val=self.best_val["metrics"],
                            extended=self.best_val["extended"], evaluator=self.best_val["evaluator"],
                            initialization="publisher-pretrained" if self.experiment_cfg["model"]["pretrained"] else "random-smoke",
                            supports_training_resume=False)
            if getattr(self, "ema", None) is not None:
                metadata["ema_updates"] = int(self.ema.updates)
            if getattr(self, "stopper", None) is not None and hasattr(self.stopper, "state_dict"):
                metadata["stopper_state"] = self.stopper.state_dict()
            save_checkpoint(self.run_dir / "checkpoints/checkpoint_best.pt", self.ema.ema, metadata)
            saved = True
        return saved

    def _record_epoch(self, trainer):
        self.context.phase(lambda: self._write_epoch())
        # Keep the per-epoch update guard active on every DDP rank, not only rank zero.
        if hasattr(self, "successful_updates"):
            self._last_epoch_updates = self.successful_updates
        if self.performance["profile"]:
            monitor = getattr(self, "gpu_monitor", None)
            utilization = monitor.stop() if (self.context.main and monitor is not None) else None
            if self.context.main:
                self.gpu_monitor = None
            report = self.timer.report()
            report.update(epoch=self.epoch+1, rank=self.context.rank,
                          epoch_wall_seconds=time.perf_counter()-self._epoch_wall,
                          loader=dict(workers=self.train_loader.num_workers, pin_memory=self.train_loader.pin_memory,
                                      ram_cache_mb_per_process=self.performance["ram_cache_mb"]))
            if self.context.main:
                report["gpu_utilization"] = utilization
                local_images = len(self.test_loader.sampler)
                # Upstream divides rank-zero timings by the full distributed dataset length.
                report["native_validation_ms_per_local_image"] = {
                    key: value * len(self.test_loader.dataset) / local_images
                    for key, value in self.validator.speed.items()} if local_images else {}
            if self.device.type == "cuda":
                report["gpu_memory_bytes"] = dict(allocated=torch.cuda.memory_allocated(self.device),
                    reserved=torch.cuda.memory_reserved(self.device), peak_allocated=torch.cuda.max_memory_allocated(self.device),
                    peak_scope="since process startup")
            save_json(report, self.run_dir / "logs" / f"timing_rank{self.context.rank}_epoch{self.epoch+1}.json")
            message(f"[Profile rank={self.context.rank}] epoch={self.epoch+1} "
                    f"wall={report['epoch_wall_seconds']:.2f}s stages={report['host_seconds']} "
                    f"CUDA_spans={report['cuda_span_seconds']} GPU samples="
                    f"{utilization['samples'][-1:] if utilization else 'rank zero log'}")

    def _write_epoch(self):
        if not self.context.main or self.last_coco is None or len(self.history) >= self.epoch + 1:
            return
        if self.successful_updates <= self._last_epoch_updates:
            raise RuntimeError("Epoch completed without a successful optimizer update")
        self._last_epoch_updates = self.successful_updates
        from vn_tsd.runtime.train_log import history_row, log_early_stop, log_epoch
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
        target_model = (
            self.ema.ema if getattr(self, "ema", None) is not None
            else (unwrap_model(self.model) if getattr(self, "model", None) is not None else None)
        )
        gate_telemetry = alpha_stats(target_model)
        if gate_telemetry is not None:
            row["refine_alpha"] = gate_telemetry
        self.history.append(row)
        save_json(self.history, self.run_dir / "history.json")
        log_epoch(self.epoch + 1, self.epochs, train_loss, val_loss, self.last_coco["metrics"],
                  learning_rate, is_best=row["is_best"])
        self.tracking.log(row)
        if (getattr(self, "stop", False) and (self.epoch + 1) < self.epochs
                and row["patience_count"] >= self.args.patience):
            log_early_stop(self.epoch + 1, self.args.patience, is_main=self.context.main)

    def final_eval(self):
        # The outer pipeline evaluates its validation-selected checkpoint on test.
        return None
