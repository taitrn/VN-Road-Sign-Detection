"""Tests for Phase 4 telemetry, size/per-class COCO metrics, run_meta, and disk guards."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from vn_tsd.data.dataset_contract import load_cache
from vn_tsd.pipelines.yolo import diagnostics, kaggle, train as train_mod

ROOT = Path(__file__).resolve().parents[1]


def test_alpha_stats_and_epoch_telemetry_logging(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from vn_tsd.pipelines.yolo.refine import HighResolutionRefine, alpha_stats
    from vn_tsd.pipelines.yolo.tracking import Tracking
    from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer

    g1 = HighResolutionRefine(torch.nn.Identity(), reduction=4, init_scale=0.1)
    g2 = HighResolutionRefine(torch.nn.Identity(), reduction=4, init_scale=0.3)
    container = torch.nn.Sequential(g1, g2)
    stats = alpha_stats(container)
    assert stats["count"] == 2
    assert stats["min"] == pytest.approx(0.1)
    assert stats["mean"] == pytest.approx(0.2)
    assert stats["max"] == pytest.approx(0.3)
    assert stats["effective_rms"] == pytest.approx(0.2)
    assert alpha_stats(torch.nn.Linear(2, 2)) is None

    logged_payloads = []
    tracking = Tracking({"train": {"require_wandb": False}}, tmp_path, True)
    tracking.run = SimpleNamespace(log=lambda payload, step=None: logged_payloads.append((payload, step)),
                                   summary=SimpleNamespace(update=lambda values: None))

    trainer = object.__new__(KhoaDetectionTrainer)
    trainer.context = SimpleNamespace(main=True)
    trainer.ema = SimpleNamespace(ema=container)
    trainer.model = container
    trainer.last_coco = dict(metrics={"mAP50-95": 0.4, "mAP50": 0.6, "mAP75": 0.3, "AR100": 0.5}, extended={})
    trainer.epoch, trainer.epochs, trainer.history = 0, 5, []
    trainer.successful_updates, trainer._last_epoch_updates, trainer.skipped_updates = 2, 0, 0
    trainer.tloss = {"box": 0.5}
    trainer.metrics, trainer.lr = {"val/box_loss": 0.4}, {"lr/pg0": 2e-4}
    trainer.best_epoch, trainer.coco_best = 1, 0.4
    trainer.train_loader = SimpleNamespace(dataset=SimpleNamespace(mosaic_probability=0))
    trainer.args, trainer.run_dir = SimpleNamespace(patience=10), tmp_path
    trainer.tracking = tracking
    trainer.progress_started = 0.0
    trainer._write_epoch()

    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert history[0]["refine_alpha"]["mean"] == pytest.approx(0.2)
    assert logged_payloads[0][0]["refine/alpha_min"] == pytest.approx(0.1)
    assert logged_payloads[0][0]["refine/alpha_mean"] == pytest.approx(0.2)
    assert logged_payloads[0][0]["refine/alpha_max"] == pytest.approx(0.3)
    assert logged_payloads[0][0]["refine/effective_rms"] == pytest.approx(0.2)


def test_coco_metrics_exposes_size_buckets_and_top5_lowest_ap(cache_cfg):
    pytest.importorskip("pycocotools")
    from vn_tsd.eval.coco_eval import coco_metrics

    gt = load_cache(cache_cfg).ground_truth("val")
    # Build multi-class ground truth across small, medium, and large area buckets.
    gt["images"] = [{"id": 1, "file_name": "0.png", "width": 640, "height": 640}]
    gt["annotations"] = [
        {"id": 1, "image_id": 1, "category_id": 0, "bbox": [10, 10, 20, 20], "area": 400.0, "iscrowd": 0},      # small
        {"id": 2, "image_id": 1, "category_id": 1, "bbox": [50, 50, 60, 60], "area": 3600.0, "iscrowd": 0},     # medium
        {"id": 3, "image_id": 1, "category_id": 2, "bbox": [200, 200, 150, 150], "area": 22500.0, "iscrowd": 0},# large
        {"id": 4, "image_id": 1, "category_id": 3, "bbox": [400, 400, 50, 50], "area": 2500.0, "iscrowd": 0},   # medium (missed)
        {"id": 5, "image_id": 1, "category_id": 4, "bbox": [500, 100, 20, 20], "area": 400.0, "iscrowd": 0},    # small (missed)
        {"id": 6, "image_id": 1, "category_id": 5, "bbox": [500, 200, 20, 20], "area": 400.0, "iscrowd": 0},    # small (missed)
    ]
    # Predict classes 0 and 2 perfectly; miss classes 1, 3, 4, 5.
    preds = [
        {"image_id": 1, "category_id": 0, "bbox": [10, 10, 20, 20], "score": 0.99},
        {"image_id": 1, "category_id": 2, "bbox": [200, 200, 150, 150], "score": 0.99},
    ]
    result = coco_metrics(gt, preds)
    ext = result["extended"]
    assert ext["n_gt_small"] == 3 and ext["n_gt_medium"] == 2 and ext["n_gt_large"] == 1
    assert ext["mAP_small"] == pytest.approx(ext["AP_small"])
    assert ext["mAP_medium"] == pytest.approx(0.0)
    assert ext["mAP_large"] == pytest.approx(1.0)

    lowest = result["lowest_ap_classes"]
    assert len(lowest) == 5
    # Four missed classes (ap=0.0) appear first, sorted by class_id, followed by lowest non-zero.
    assert [c["class_id"] for c in lowest[:4]] == [1, 3, 4, 5]
    assert all(c["ap"] == 0.0 for c in lowest[:4])
    assert lowest[4]["class_id"] == 0 and lowest[4]["ap"] == pytest.approx(1.0)


def test_kaggle_analysis_renders_size_buckets_weak_classes_and_alpha(capsys):
    md, plain = kaggle.format_stage("analysis", {
        "per_seed": [{
            "experiment": "yolo_refine_on",
            "seed": 42,
            "val": {"mAP50-95": 0.65, "mAP50": 0.85, "mAP75": 0.70, "AR100": 0.75},
            "small": {"AP_small": 0.35, "mAP_small": 0.35, "mAP_medium": 0.60, "mAP_large": 0.80,
                      "n_gt_small": 20, "n_gt_medium": 50, "n_gt_large": 30},
            "test": None,
            "test_small": {},
            "lowest_ap_classes": [{"class_id": 7, "name": "Cấm rẽ trái", "ap": 0.12, "n_gt": 4}],
            "test_lowest_ap_classes": [],
            "refine_alpha": {"count": 1, "min": 0.042, "mean": 0.042, "max": 0.042},
        }],
        "conditions": {},
        "factorial": {},
        "missing": [],
    })
    assert "Size-Bucketed COCO Metrics" in md and "0.6000" in md and "0.8000" in md
    assert "Top-5 Lowest-AP Classes" in md and "Cấm rẽ trái" in md
    assert "HighResolutionRefine.alpha Telemetry" in md and "0.04200" in md
    assert "Size-Bucketed COCO Metrics" in plain


def test_collect_run_meta_and_display_banner_meta(cache_cfg, capsys):
    meta = train_mod.collect_run_meta(cache_cfg)
    assert isinstance(meta["git_commit"], str) and meta["git_commit"]
    assert isinstance(meta["git_dirty"], bool)
    assert len(meta["config_sha256"]) == 64
    assert isinstance(meta["gpu_count"], int) and isinstance(meta["gpus"], list)
    assert "torch_version" in meta and "cuda_version" in meta

    kaggle.display_banner("Stage X", "Checks", meta=meta)
    out = capsys.readouterr().out
    assert meta["git_commit"][:8] in out
    assert meta["config_sha256"][:10] in out


def test_disk_safety_guards_prune_epoch_ckpts_and_rotate_console_log(tmp_path, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from vn_tsd.pipelines.yolo.trainer import prune_epoch_checkpoints

    wdir = tmp_path / "native/weights"
    wdir.mkdir(parents=True)
    for name in ("best.pt", "last.pt", "epoch0.pt", "epoch10.pt"):
        (wdir / name).write_bytes(b"ckpt")
    removed = prune_epoch_checkpoints(wdir)
    assert sorted(p.name for p in removed) == ["epoch0.pt", "epoch10.pt"]
    assert sorted(p.name for p in wdir.iterdir()) == ["best.pt", "last.pt"]

    log_path = tmp_path / "console.log"
    diagnostics.run_logged(
        [sys.executable, "-c", "print('A' * 300); print('B' * 300); print('C' * 300)"],
        log_path,
        max_log_bytes=400,
    )
    backup = tmp_path / "console.log.1"
    assert log_path.is_file() and backup.is_file()
    assert log_path.stat().st_size <= 400
    assert backup.stat().st_size <= 400
    assert "Disk guard" in capsys.readouterr().out
