from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vn_tsd.config.resolve import resolve_config
from vn_tsd.eval.metrics import evaluate_torchvision, summarize
from vn_tsd.pipelines.faster_rcnn.train import FasterRCNNPipeline

ROOT = Path(__file__).resolve().parents[1]


def test_summarize_maps_torchvision_and_coco_keys():
    assert summarize({"map": 0.42, "map_50": 0.71, "map_75": 0.46, "mar_100": 0.55}) == {
        "mAP50-95": 0.42,
        "mAP50": 0.71,
        "mAP75": 0.46,
        "AR100": 0.55,
    }
    coco_stats = [0.33, 0.65, 0.35, 0.1, 0.2, 0.3, 0.4, 0.45, 0.51, 0.0, 0.0, 0.0]
    assert summarize({"stats": coco_stats}) == {
        "mAP50-95": 0.33,
        "mAP50": 0.65,
        "mAP75": 0.35,
        "AR100": 0.51,
    }


def test_evaluate_torchvision_exact_and_empty():
    targets = [
        {
            "image_id": 0,
            "boxes": np.array([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 160.0, 160.0]], dtype=np.float32),
            "labels": np.array([1, 5], dtype=np.int64),
        },
        {
            "image_id": 1,
            "boxes": np.array([[20.0, 20.0, 80.0, 80.0]], dtype=np.float32),
            "labels": np.array([1], dtype=np.int64),
        },
    ]
    perfect_preds = [
        {
            "image_id": 0,
            "boxes": np.array([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 160.0, 160.0]], dtype=np.float32),
            "scores": np.array([0.99, 0.95], dtype=np.float32),
            "labels": np.array([1, 5], dtype=np.int64),
        },
        {
            "image_id": 1,
            "boxes": np.array([[20.0, 20.0, 80.0, 80.0]], dtype=np.float32),
            "scores": np.array([0.98], dtype=np.float32),
            "labels": np.array([1], dtype=np.int64),
        },
    ]

    res = evaluate_torchvision(perfect_preds, targets, num_classes=53)
    assert res["mAP50-95"] == pytest.approx(1.0)
    assert res["mAP50"] == pytest.approx(1.0)
    assert res["mAP75"] == pytest.approx(1.0)
    assert res["AR100"] == pytest.approx(1.0)
    assert res["per_class_AP50"] == {"0": 1.0, "4": 1.0}
    assert res["num_classes_evaluated"] == 2

    empty_res = evaluate_torchvision([], targets, num_classes=53)
    assert empty_res["mAP50-95"] == 0.0
    assert empty_res["AR100"] == 0.0


def test_faster_rcnn_config_matches_shared_contract():
    cfg = resolve_config(
        pipeline_yaml=ROOT / "configs/pipelines/faster_rcnn.yaml",
        shared_yaml=ROOT / "configs/shared.yaml",
        runtime_yaml=ROOT / "configs/runtime/kaggle.yaml",
    )
    assert cfg["pipeline"] == "faster_rcnn"
    assert cfg["model"]["trainable_backbone_layers"] == 5
    assert cfg["train"]["batch_size"] == 8
    assert cfg["eval"]["batch_size"] == 16
    assert cfg["train"]["early_stopping_patience"] == 10
    assert cfg["train"]["warmup_epochs"] == 1.0
    assert cfg["online_preprocess"]["enabled"] is False
    assert cfg["online_preprocess"]["hflip"] is False


def test_faster_rcnn_scaffold_with_online_flag(tmp_path):
    from vn_tsd.pipelines.faster_rcnn import (
        FasterRCNNPipeline as ExportedPipeline,
        NUM_FOREGROUND_CLASSES,
        NUM_MODEL_CLASSES,
        RoadSignDetectionDataset,
        build_dataloaders,
        build_faster_rcnn,
        detection_collate_fn,
    )

    assert ExportedPipeline is FasterRCNNPipeline
    assert NUM_FOREGROUND_CLASSES == 52
    assert NUM_MODEL_CLASSES == 53
    assert callable(build_faster_rcnn)
    assert callable(build_dataloaders)
    assert callable(detection_collate_fn)
    assert RoadSignDetectionDataset is not None

    cfg = resolve_config(
        pipeline_yaml=ROOT / "configs/pipelines/faster_rcnn.yaml",
        shared_yaml=ROOT / "configs/shared.yaml",
        overrides={"online_preprocess": {"enabled": True, "mosaic": True}},
    )
    metrics = FasterRCNNPipeline(cfg, tmp_path / "run").fit()
    assert metrics["status"] == "scaffold"
    assert "ON" in metrics["online"]
    assert "mosaic" in metrics["online"]


def _make_synthetic_yolo_root(root: Path, n_per_split: int = 2) -> None:
    cv2 = pytest.importorskip("cv2")
    for split in ("train", "val", "test"):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_split):
            img = np.full((640, 640, 3), 114, dtype=np.uint8)
            cv2.rectangle(img, (160, 160), (320, 320), (220, 40, 40), -1)
            cv2.imwrite(str(img_dir / f"img_{i}.jpg"), img)
            cls_id = (i * 7) % 52
            (lbl_dir / f"img_{i}.txt").write_text(f"{cls_id} 0.375 0.375 0.25 0.25\n", encoding="utf-8")


def test_faster_rcnn_model_head_and_normalize_switch():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from vn_tsd.pipelines.faster_rcnn.model import NUM_MODEL_CLASSES, build_faster_rcnn

    cfg_off = resolve_config(
        pipeline_yaml=ROOT / "configs/pipelines/faster_rcnn.yaml",
        shared_yaml=ROOT / "configs/shared.yaml",
        overrides={"model": {"pretrained": False}, "online_preprocess": {"enabled": False, "normalize": False}},
    )
    model_off = build_faster_rcnn(cfg_off)
    assert model_off.roi_heads.box_predictor.cls_score.out_features == NUM_MODEL_CLASSES == 53
    assert all(p.requires_grad for p in model_off.parameters())
    assert model_off.transform.image_mean == [0.485, 0.456, 0.406]

    cfg_no_norm = resolve_config(
        pipeline_yaml=ROOT / "configs/pipelines/faster_rcnn.yaml",
        shared_yaml=ROOT / "configs/shared.yaml",
        overrides={"model": {"pretrained": False}, "online_preprocess": {"enabled": True, "normalize": False}},
    )
    model_no_norm = build_faster_rcnn(cfg_no_norm)
    assert model_no_norm.transform.image_mean == [0.0, 0.0, 0.0]
    assert model_no_norm.transform.image_std == [1.0, 1.0, 1.0]


def test_faster_rcnn_dataset_per_rank_batch_and_online_ops(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from vn_tsd.pipelines.faster_rcnn.train import RoadSignDetectionDataset, build_dataloaders

    data_root = tmp_path / "processed"
    _make_synthetic_yolo_root(data_root, n_per_split=4)

    monkeypatch.setenv("WORLD_SIZE", "2")
    cfg = resolve_config(
        pipeline_yaml=ROOT / "configs/pipelines/faster_rcnn.yaml",
        shared_yaml=ROOT / "configs/shared.yaml",
        runtime_yaml=ROOT / "configs/runtime/kaggle.yaml",
        overrides={
            "train": {"workers": 0},
            "online_preprocess": {
                "enabled": True,
                "letterbox": True,
                "mosaic": True,
                "mosaic_prob": 1.0,
                "mixup": True,
                "mixup_prob": 1.0,
                "color_jitter": True,
                "jitter": 0.1,
                "hflip": False,
            },
        },
    )
    train_loader, val_loader, _, _ = build_dataloaders(data_root, cfg, seed=42, rank=0)
    assert train_loader.batch_size == 4  # 8 total / 2 GPUs
    assert val_loader.batch_size == 8    # 16 total / 2 GPUs

    ds = RoadSignDetectionDataset(data_root, split="train", cfg=cfg, seed=42)
    img_t, target = ds[0]
    assert img_t.shape == (3, 640, 640)
    assert img_t.dtype == torch.float32
    assert torch.all(target["labels"] >= 1) and torch.all(target["labels"] <= 52)

    # Verify offline cache label text remains untouched
    assert (data_root / "labels" / "train" / "img_0.txt").read_text(encoding="utf-8").strip() == "0 0.375 0.375 0.25 0.25"


def test_faster_rcnn_end_to_end_train_and_run_eval(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("cv2")
    pytest.importorskip("matplotlib")
    from tools.run_eval import main as eval_main

    data_root = tmp_path / "processed"
    _make_synthetic_yolo_root(data_root, n_per_split=2)
    run_dir = tmp_path / "run_out"

    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("WORLD_SIZE", "1")
    cfg = resolve_config(
        pipeline_yaml=ROOT / "configs/pipelines/faster_rcnn.yaml",
        shared_yaml=ROOT / "configs/shared.yaml",
        overrides={
            "data": {"root": str(data_root)},
            "model": {"pretrained": False, "min_size": 128, "max_size": 128},
            "preprocess": {"image_size": [128, 128]},
            "train": {
                "epochs": 2,
                "batch_size": 2,
                "workers": 0,
                "warmup_epochs": 1.0,
                "amp": False,
                "require_wandb": False,
            },
            "eval": {"batch_size": 2, "auto_eval_test": True, "split": "test"},
            "outputs": {"zip_after_train": True},
        },
    )
    metrics = FasterRCNNPipeline(cfg, run_dir).fit()
    assert metrics["status"] == "completed"
    assert (run_dir / "checkpoints" / "checkpoint_best.pt").is_file()
    assert (run_dir / "checkpoints" / "checkpoint_last.pt").is_file()
    assert (run_dir / "history.json").is_file()
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "eval_test.json").is_file()
    assert (run_dir / "figures" / "training_curves.png").is_file()
    assert (run_dir / "run.zip").is_file()

    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    assert len(history) == 2
    assert history[0]["lr"] > history[1]["lr"]  # cosine decay after epoch-1 warmup peak

    eval_res = eval_main(["--pipeline", "faster_rcnn", "--run-dir", str(run_dir)])
    assert eval_res is not None
    assert eval_res["pipeline"] == "faster_rcnn"
    assert eval_res["split"] == "test"
    assert "mAP50-95" in eval_res


def test_faster_rcnn_empty_label_and_hflip_online(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    cv2 = pytest.importorskip("cv2")
    from vn_tsd.pipelines.faster_rcnn.train import RoadSignDetectionDataset

    data_root = tmp_path / "processed"
    img_dir = data_root / "images" / "train"
    lbl_dir = data_root / "labels" / "train"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # 1. Background-only sample with empty label file
    bg_img = np.full((640, 640, 3), 114, dtype=np.uint8)
    cv2.imwrite(str(img_dir / "img_empty.png"), bg_img)
    (lbl_dir / "img_empty.txt").write_text("", encoding="utf-8")

    # 2. Sample with asymmetric box on the left side (cx=0.25, cy=0.5, w=0.2, h=0.2)
    #    and a distinct color patch on the left half so horizontal flip is detectable.
    box_img = np.full((640, 640, 3), 50, dtype=np.uint8)
    box_img[:, :320, :] = 200  # bright left half, dark right half (BGR -> RGB identical)
    cv2.imwrite(str(img_dir / "img_box.png"), box_img)
    raw_label = "0 0.25 0.5 0.2 0.2\n"
    (lbl_dir / "img_box.txt").write_text(raw_label, encoding="utf-8")

    cfg_off = resolve_config(
        pipeline_yaml=ROOT / "configs/pipelines/faster_rcnn.yaml",
        shared_yaml=ROOT / "configs/shared.yaml",
        overrides={"online_preprocess": {"enabled": False}},
    )
    ds_off = RoadSignDetectionDataset(data_root, split="train", cfg=cfg_off, seed=42)
    # img_box comes before img_empty alphabetically? No, 'b' < 'e' -> idx 0 is img_box, idx 1 is img_empty.
    empty_idx = next(i for i, p in enumerate(ds_off.image_paths) if p.stem == "img_empty")
    box_idx = next(i for i, p in enumerate(ds_off.image_paths) if p.stem == "img_box")

    _, empty_tgt = ds_off[empty_idx]
    assert empty_tgt["boxes"].shape == (0, 4)
    assert empty_tgt["labels"].shape == (0,)

    # Force hflip branch in RoadSignDetectionDataset.__getitem__
    cfg_hflip = resolve_config(
        pipeline_yaml=ROOT / "configs/pipelines/faster_rcnn.yaml",
        shared_yaml=ROOT / "configs/shared.yaml",
        overrides={
            "online_preprocess": {
                "enabled": True,
                "letterbox": False,
                "normalize": True,
                "hflip": True,
                "color_jitter": False,
                "mosaic": False,
                "mixup": False,
                "jitter": 0.0,
            }
        },
    )
    ds_hflip = RoadSignDetectionDataset(data_root, split="train", cfg=cfg_hflip, seed=42)
    monkeypatch.setattr(
        ds_hflip,
        "_get_rng",
        lambda: SimpleNamespace(random=lambda: 0.0),
    )

    flipped_img, flipped_tgt = ds_hflip[box_idx]
    # Bright patch was on the left (< 320); after hflip it must move to the right (>= 320).
    assert float(flipped_img[:, :, 0].mean()) < 0.3
    assert float(flipped_img[:, :, -1].mean()) > 0.7

    # Original box: cx=0.25, w=0.2 -> [0.15*640, 0.4*640, 0.35*640, 0.6*640] = [96, 256, 224, 384]
    # Mirrored x: [640 - 224, 256, 640 - 96, 384] = [416, 256, 544, 384]
    expected_box = torch.tensor([[416.0, 256.0, 544.0, 384.0]], dtype=torch.float32)
    assert torch.allclose(flipped_tgt["boxes"], expected_box, atol=1e-3)
    assert flipped_tgt["labels"].tolist() == [1]
    # Offline label file remains untouched
    assert (lbl_dir / "img_box.txt").read_text(encoding="utf-8") == raw_label


def test_shared_coco_evaluator_matches_reference_implementation():
    pytest.importorskip("pycocotools")
    from vn_tsd.eval.coco_eval import torchvision_coco_metrics

    rng = np.random.default_rng(0)
    targets, predictions = [], []
    for image_id in range(30):
        n = int(rng.integers(0, 6))
        xy = rng.uniform(0, 500, (n, 2))
        wh = rng.uniform(9, 120, (n, 2))
        boxes, labels = np.concatenate([xy, xy + wh], axis=1), rng.integers(1, 6, n)
        targets.append({"image_id": image_id, "boxes": boxes.astype(np.float32), "labels": labels})
        noisy = boxes + rng.normal(0, 4, boxes.shape)
        extra = rng.uniform(0, 500, (3, 2))
        all_boxes = np.concatenate([noisy, np.concatenate([extra, extra + 30], axis=1)])
        wrong = np.where(rng.random(n) < 0.2, rng.integers(1, 6, n), labels)
        predictions.append({
            "image_id": image_id,
            "boxes": all_boxes.astype(np.float32),
            "scores": rng.random(n + 3).astype(np.float32),
            "labels": np.concatenate([wrong, rng.integers(1, 6, 3)]),
        })

    reference = evaluate_torchvision(predictions, targets, num_classes=53)
    shared = torchvision_coco_metrics(predictions, targets)
    for key, value in shared["metrics"].items():
        assert value == pytest.approx(reference[key], abs=2e-6), key
    assert 0.0 < shared["metrics"]["mAP50-95"] < 1.0
    assert shared["extended"]["AP_small"] is not None
