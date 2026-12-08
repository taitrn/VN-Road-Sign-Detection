from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from vn_tsd.config.resolve import deep_merge, resolve_config
from vn_tsd.pipelines.yolo import experiments, kaggle, progress
from vn_tsd.runtime.pack import zip_run_dir

ROOT = Path(__file__).resolve().parents[1]


def test_resolve_config_raises_on_missing_runtime_yaml(tmp_path):
    with pytest.raises(FileNotFoundError, match="Runtime config not found"):
        resolve_config(
            shared_yaml=ROOT / "configs/shared.yaml",
            runtime_yaml=tmp_path / "does_not_exist.yaml",
        )
    # None remains valid.
    cfg = resolve_config(shared_yaml=ROOT / "configs/shared.yaml", runtime_yaml=None)
    assert "runtime_cfg" not in cfg


def test_deep_merge_is_non_mutating():
    a = {"train": {"lr0": 0.001, "nested": {"x": 1}}}
    b = {"train": {"nested": {"y": 2}}}
    merged = deep_merge(a, b)
    merged["train"]["nested"]["y"] = 99
    assert b["train"]["nested"]["y"] == 2
    assert a["train"]["nested"] == {"x": 1}


def test_zip_run_dir_excludes_native_weights_but_keeps_local_files(tmp_path):
    (tmp_path / "metrics.json").write_text("{}")
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints/checkpoint_best.pt").write_bytes(b"safe-ckpt")
    (tmp_path / "native/weights").mkdir(parents=True)
    (tmp_path / "native/weights/best.pt").write_bytes(b"pickled-best")
    (tmp_path / "native/weights/last.pt").write_bytes(b"pickled-last")

    archive_path = zip_run_dir(tmp_path)
    with zipfile.ZipFile(archive_path) as zf:
        names = set(zf.namelist())
    assert "metrics.json" in names
    assert "checkpoints/checkpoint_best.pt" in names
    assert not any(name.startswith("native/") for name in names)
    assert (tmp_path / "native/weights/best.pt").is_file()


def test_close_mosaic_disabled_when_mosaic_off(cache_cfg, tmp_path):
    from vn_tsd.pipelines.yolo.config import validate_config
    from vn_tsd.pipelines.yolo.train import training_arguments

    cache_cfg["train"]["close_mosaic"] = 10
    cache_cfg["online_preprocess"]["enabled"] = False
    off_args = training_arguments(validate_config(cache_cfg), tmp_path / "data.yaml", tmp_path, 1)
    assert off_args["mosaic"] == 0.0
    assert off_args["close_mosaic"] == 0

    cache_cfg["online_preprocess"]["enabled"] = True
    cache_cfg["online_preprocess"]["mosaic"] = True
    on_args = training_arguments(validate_config(cache_cfg), tmp_path / "data.yaml", tmp_path, 1)
    assert on_args["mosaic"] == 1.0
    assert on_args["close_mosaic"] == 10


def test_refinement_wires_reduction_and_init_scale():
    torch = pytest.importorskip("torch")
    from vn_tsd.pipelines.yolo.refine import HighResolutionRefine

    layer = HighResolutionRefine(torch.nn.Identity(), reduction=8, init_scale=0.25)
    assert layer.branch[3].out_channels == 32
    assert layer.alpha.item() == pytest.approx(0.25)
    bns = [m for m in layer.branch if isinstance(m, torch.nn.BatchNorm2d)]
    assert len(bns) == 3
    assert all(bn.eps == pytest.approx(1e-3) and bn.momentum == pytest.approx(0.03) for bn in bns)
    with pytest.raises(ValueError, match="reduction"):
        HighResolutionRefine(torch.nn.Identity(), reduction=3)
    with pytest.raises(ValueError, match="init_scale"):
        HighResolutionRefine(torch.nn.Identity(), init_scale=float("nan"))


def test_build_optimizer_excludes_refinement_alpha_from_weight_decay():
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from ultralytics.nn.tasks import DetectionModel
    from vn_tsd.pipelines.yolo.refine import install_refinement
    from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer

    model = DetectionModel("yolo26m.yaml", nc=52, verbose=False)
    install_refinement(model, True)
    refine = model.model[16]
    alpha = refine.alpha
    conv_weights = [refine.branch[0].weight, refine.branch[3].weight, refine.branch[6].weight]
    bn_params = [
        refine.branch[1].weight, refine.branch[1].bias,
        refine.branch[4].weight, refine.branch[4].bias,
        refine.branch[7].weight, refine.branch[7].bias,
    ]

    trainer = object.__new__(KhoaDetectionTrainer)
    trainer.data = {"nc": 52}
    trainer.args = SimpleNamespace(lr0=0.0002, warmup_bias_lr=0.0)
    optimizer = trainer.build_optimizer(model, name="AdamW", lr=0.0002, momentum=0.9, decay=0.0005)

    all_opt_ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    model_ids = [id(p) for p in model.parameters()]
    assert len(all_opt_ids) == len(set(all_opt_ids)) == len(model_ids)

    alpha_groups = [g for g in optimizer.param_groups if any(p is alpha for p in g["params"])]
    assert len(alpha_groups) == 1 and alpha_groups[0]["weight_decay"] == 0.0
    for cw in conv_weights:
        groups = [g for g in optimizer.param_groups if any(p is cw for p in g["params"])]
        assert len(groups) == 1 and groups[0]["weight_decay"] == pytest.approx(0.0005)
    for bp in bn_params:
        groups = [g for g in optimizer.param_groups if any(p is bp for p in g["params"])]
        assert len(groups) == 1 and groups[0]["weight_decay"] == 0.0


def test_ema_gated_on_actual_optimizer_update(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from vn_tsd.pipelines.yolo.distributed import Context
    from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer

    ema_calls = []
    trainer = object.__new__(KhoaDetectionTrainer)
    trainer.context = Context({"device": "cpu"})
    trainer.run_dir, trainer.diagnostics = tmp_path, False
    trainer.epoch, trainer.batch_index = 0, 0
    trainer.successful_updates = trainer.skipped_updates = trainer.optimizer_attempts = trainer._last_epoch_updates = 0
    trainer.model = torch.nn.Sequential(torch.nn.Linear(2, 1))
    trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=0.001)
    trainer.scaler = torch.amp.GradScaler("cpu", enabled=True)
    trainer.ema = SimpleNamespace(update=lambda m: ema_calls.append(m))
    trainer.accumulate = 1

    # Step 1: Inf grad -> skipped update -> EMA must NOT update.
    trainer.loss = trainer.model(torch.ones(2, 2)).square().mean()
    trainer.scaler.scale(trainer.loss).backward()
    next(trainer.model.parameters()).grad.flatten()[0] = float("inf")
    trainer.optimizer_step()
    assert trainer.skipped_updates == 1 and trainer.successful_updates == 0
    assert len(ema_calls) == 0

    # Step 2: Finite grad -> real update -> EMA updates once.
    trainer.loss = trainer.model(torch.ones(2, 2)).square().mean()
    trainer.scaler.scale(trainer.loss).backward()
    trainer.optimizer_step()
    assert trainer.successful_updates == 1
    assert len(ema_calls) == 1


def test_ddp_rank_nonzero_zero_update_guard_stays_active_across_epochs(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from vn_tsd.pipelines.yolo.performance import StageTimer
    from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer

    trainer = object.__new__(KhoaDetectionTrainer)
    trainer.context = SimpleNamespace(rank=1, local_rank=1, world=2, main=False, phase=lambda fn: fn())
    trainer.run_dir, trainer.diagnostics = tmp_path, False
    trainer.performance = {"profile": False}
    trainer.timer = StageTimer(False)
    trainer.train_loader = SimpleNamespace(dataset=SimpleNamespace(transforms=object()))
    trainer.epoch, trainer.batch_index = 0, 0
    trainer.successful_updates = trainer.skipped_updates = trainer.optimizer_attempts = trainer._last_epoch_updates = 0
    trainer.last_coco, trainer.history = None, []

    # Epoch 1 on rank 1: 2 successful updates.
    trainer._epoch_start(trainer)
    trainer.successful_updates = 2
    trainer._epoch_complete(trainer)
    trainer._record_epoch(trainer)
    assert trainer._last_epoch_updates == 2

    # Epoch 2 on rank 1: 0 updates -> must fail on rank 1!
    trainer.epoch = 1
    trainer._epoch_start(trainer)
    with pytest.raises(RuntimeError, match="without a successful optimizer update"):
        trainer._epoch_complete(trainer)


def test_ddp_nonfinite_loss_coordinates_abort_across_ranks(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from vn_tsd.pipelines.yolo import trainer as trainer_mod
    from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer

    trainer = object.__new__(KhoaDetectionTrainer)
    trainer.context = SimpleNamespace(rank=0, local_rank=0, world=2, main=True)
    trainer.run_dir, trainer.diagnostics = tmp_path, False
    trainer.epoch, trainer.batch_index = 0, 0
    trainer.optimizer_attempts = trainer.successful_updates = trainer.skipped_updates = 0
    trainer.model = torch.nn.Sequential(torch.nn.Linear(2, 1))
    trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=0.001)
    trainer.scaler = torch.amp.GradScaler("cpu", enabled=False)
    trainer.loss = torch.tensor(1.5)  # Local rank 0 is finite!

    # Simulate peer rank 1 having non-finite loss -> all_reduce MIN produces 0.
    monkeypatch.setattr(trainer_mod.dist, "all_reduce", lambda tensor, op=None: tensor.fill_(0))
    with pytest.raises(FloatingPointError, match="local_finite=True"):
        trainer.optimizer_step()


def test_gpu_monitor_stops_previous_instance_on_epoch_restart(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from vn_tsd.pipelines.yolo import trainer as trainer_mod
    from vn_tsd.pipelines.yolo.performance import StageTimer
    from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer

    stopped = []

    class FakeMonitor:
        def __init__(self):
            self.id = len(stopped) + 1
        def stop(self):
            stopped.append(self.id)
            return {"samples": []}

    monkeypatch.setattr(trainer_mod, "GPUUtilization", FakeMonitor)
    trainer = object.__new__(KhoaDetectionTrainer)
    trainer.context = SimpleNamespace(main=True, rank=0)
    trainer.performance = {"profile": True}
    trainer.timer = StageTimer(False)
    trainer.successful_updates = trainer.optimizer_attempts = trainer.skipped_updates = 0

    trainer._epoch_start(trainer)
    first = trainer.gpu_monitor
    trainer._epoch_start(trainer)  # Simulate epoch restart before _record_epoch
    assert stopped == [first.id]
    assert trainer.gpu_monitor is not first


def test_save_checkpoint_serializes_contiguous_nchw(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from vn_tsd.pipelines.yolo.model import save_checkpoint

    class TinyConv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
            self.yaml = {"scale": "m", "nc": 52, "reg_max": 1}

    model = TinyConv().to(memory_format=torch.channels_last)
    assert not model.conv.weight.is_contiguous(memory_format=torch.contiguous_format)
    out = tmp_path / "ckpt.pt"
    save_checkpoint(out, model, {"fixture": True})
    payload = torch.load(out, map_location="cpu", weights_only=True)
    assert payload["state_dict"]["conv.weight"].is_contiguous(memory_format=torch.contiguous_format)


def test_evaluation_images_decodes_rgb_without_channel_swap(tmp_path):
    pytest.importorskip("torch")
    from vn_tsd.pipelines.yolo.loading import EvaluationImages, ImageStore

    img_path = tmp_path / "sample.png"
    Image.new("RGB", (640, 640), (10, 120, 240)).save(img_path)

    bgr = ImageStore(2, pil=True, rgb=False).get(img_path)
    assert bgr[0, 0].tolist() == [240, 120, 10]

    ds = EvaluationImages([{"image_id": 7, "path": img_path}], megabytes=2)
    image_id, tensor = ds[0]
    assert image_id == 7
    assert tensor.shape == (640, 640, 3)
    assert tensor[0, 0].tolist() == [10, 120, 240]


def test_explicit_validator_batched_update_and_layout_parity():
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from vn_tsd.pipelines.yolo.trainer import ExplicitDetectionValidator

    validator = object.__new__(ExplicitDetectionValidator)
    validator.performance = {"single_pass_validation": True}
    validator.image_ids = {"a.png": 1, "b.png": 2}
    validator.coco_rows, validator.coco_image_ids = [], []
    validator.args = SimpleNamespace(quantize=16)
    validator.device = torch.device("cpu")

    batch = {
        "img": torch.zeros((2, 3, 640, 640), dtype=torch.uint8),
        "im_file": ["dir/a.png", "dir/b.png"],
    }
    processed = validator.preprocess(batch)
    assert processed["img"].is_contiguous(memory_format=torch.channels_last)
    assert validator.args.quantize is None

    preds = [
        {"bboxes": torch.tensor([[10.0, 20.0, 30.0, 50.0]]), "conf": torch.tensor([0.9]), "cls": torch.tensor([3.0])},
        {"bboxes": torch.zeros((0, 4)), "conf": torch.zeros((0,)), "cls": torch.zeros((0,))},
    ]
    orig_update = DetectionValidator.update_metrics
    try:
        DetectionValidator.update_metrics = lambda self, p, b: None
        validator.update_metrics(preds, batch)
    finally:
        DetectionValidator.update_metrics = orig_update
    assert validator.coco_image_ids == [1, 2]
    assert validator.coco_rows == [{"image_id": 1, "category_id": 3, "bbox": [10.0, 20.0, 20.0, 30.0], "score": pytest.approx(0.9)}]


def test_prepare_matrix_works_outside_repo_cwd(cache_cfg, tmp_path, monkeypatch):
    from vn_tsd.pipelines.yolo import train as train_mod

    weights = tmp_path / "yolo26m.pt"
    weights.write_bytes(b"weights")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        train_mod,
        "provenance",
        lambda cfg: dict(
            git_commit="a" * 40, git_status="", source_sha256="src", versions={},
            python="3.10", prediction_policy="p", stopping_policy="s",
        ),
    )
    plan, cohort = experiments.prepare_matrix(
        cache_cfg["data"]["root"], weights, experiments=("yolo_baseline_off",), seeds=(42,)
    )
    assert len(plan) == 1 and cohort["git_commit"] == "a" * 40


def test_launch_item_preserves_original_error_when_diagnostics_fail(cache_cfg, tmp_path, monkeypatch):
    from vn_tsd.pipelines.yolo import train as train_mod, tracking as tracking_mod

    weights = tmp_path / "yolo26m.pt"
    weights.write_bytes(b"weights")
    cache_cfg["runtime_cfg"]["yolo_pretrained"] = str(weights)
    prov = dict(
        git_commit="a" * 40, git_status="", source_sha256="src", versions={},
        python="3.10", prediction_policy="p", stopping_policy="s",
    )
    monkeypatch.setattr(train_mod, "provenance", lambda cfg: prov)
    monkeypatch.setattr(tracking_mod, "tracking_settings", lambda cfg: {"base_url": "x", "entity": "e", "project": "p"})
    from vn_tsd.data.dataset_contract import load_cache, file_hash
    cache = load_cache(cache_cfg)
    cohort = dict(
        git_commit="a" * 40, source_sha256="src", versions={}, python="3.10",
        pretrained_sha256=file_hash(weights), class_map_sha256=cache.identity["class_map_sha256"],
        splits={s: d["sha256"] for s, d in cache.identity["splits"].items()},
        configurations={"yolo_baseline_off_s42": experiments.config_identity(cache_cfg)},
        tracking={"base_url": "x", "entity": "e", "project": "p"},
    )
    item = dict(experiment="yolo_baseline_off", cfg=cache_cfg, overrides={})
    monkeypatch.setattr(experiments, "run_logged", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("original train failure")))
    monkeypatch.setattr(experiments, "diagnostic_zip", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full")))

    with pytest.raises(RuntimeError, match="original train failure"):
        experiments._launch_item(item, cohort, tmp_path / "runs", recover=False)


def test_stream_sanitizer_strips_ansi_and_collapses_carriage_returns():
    buf = io.StringIO()
    sanitizer = progress.StreamSanitizer(buf)
    sanitizer.write("\x1b[32m0/3\x1b[0m\r\x1b[32m1/3\x1b[0m\r\x1b[32m3/3 done\x1b[0m\n")
    sanitizer.write("line A\r\nline B")
    sanitizer.finish()
    assert buf.getvalue() == "3/3 done\nline A\nline B\n"


def test_run_streamed_sanitize_cleans_subprocess_output():
    buf = io.StringIO()
    code = "import os; os.write(1, b'\\x1b[31m0/2\\x1b[0m\\r\\x1b[32m2/2 ok\\x1b[0m\\n')"
    progress.run_streamed([sys.executable, "-c", code], stream=buf, sanitize=True)
    text = buf.getvalue()
    assert "2/2 ok\n" in text
    assert "\x1b[" not in text
    assert "0/2" not in text


def test_kaggle_stage_formatters_render_tables_and_fallback(capsys):
    md, plain = kaggle.format_stage("dataset", {
        "train": {"count": 100, "annotations": 250, "sha256": "abcdef1234567890"},
        "val": {"count": 20, "annotations": 40, "sha256": "123456abcdef7890"},
        "test": {"count": 20, "annotations": 50, "sha256": "fedcba0987654321"},
    })
    assert "| train | 100 | 250 |" in md and "| total | 140 | 340 |" in md
    assert "train" in plain and "total" in plain

    md_a, _ = kaggle.format_stage("analysis", {
        "per_seed": [{"experiment": "yolo_refine_on", "seed": 42, "val": {"mAP50-95": 0.6123},
                      "small": {"AP_small": 0.301}, "test": {"mAP50-95": 0.6001}, "test_small": {"AP_small": 0.29}}],
        "conditions": {"yolo_refine_on": {"val": {"mAP50-95": {"n": 1, "mean": 0.6123, "sample_std": None}}, "test": {}}},
        "factorial": {"mAP50-95": {"effects": {"refinement": {"n": 3, "mean": 0.02, "sample_std": 0.005}}},
                      "AP_small": {"effects": {"refinement": {"n": 3, "mean": 0.04, "sample_std": 0.01}}}},
        "missing": [],
    })
    assert "yolo_refine_on" in md_a and "0.6123" in md_a and "refinement" in md_a

    # Minimal mock dict fallback never crashes.
    returned = kaggle.display_stage("dataset", {"step": "dataset"})
    assert returned == {"step": "dataset"}
    kaggle.display_banner("Test Stage", "Subtitle")
    out = capsys.readouterr().out
    assert "Test Stage" in out


def test_assert_parity_handles_small_cudnn_fp32_ulp_and_reports_diffs():
    from vn_tsd.pipelines.yolo.coco_eval import assert_parity

    ref = dict(
        predictions=[dict(image_id=1, category_id=0, bbox=[100.0, 200.0, 20.0, 20.0], score=0.85)],
        metrics={"mAP50-95": 0.5, "mAP50": 0.7, "mAP75": 0.5, "AR100": 0.6},
        extended={"AP_small": 0.3},
    )
    # 6e-4 px / 1e-5 score cuDNN FP32 rounding on 640px coordinates passes.
    cand_ok = dict(
        predictions=[dict(image_id=1, category_id=0, bbox=[100.0006, 200.0, 20.0, 20.0], score=0.85001)],
        metrics=dict(ref["metrics"]),
        extended=dict(ref["extended"]),
    )
    assert_parity(ref, cand_ok)

    # Real 5e-3 px drift still fails with diagnostic diff in message.
    cand_bad = dict(
        predictions=[dict(image_id=1, category_id=0, bbox=[100.005, 200.0, 20.0, 20.0], score=0.85)],
        metrics=dict(ref["metrics"]),
        extended=dict(ref["extended"]),
    )
    with pytest.raises(ValueError, match=r"bbox_diff=5\.000e-03"):
        assert_parity(ref, cand_bad)


def test_tracking_start_clears_wandb_service_and_redacts_error_secret(cache_cfg, tmp_path, monkeypatch):
    import os
    from vn_tsd.pipelines.yolo import tracking as tracking_mod

    sentinel = "secret-api-key-999999"
    monkeypatch.setenv("WANDB_API_KEY", sentinel)
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setenv("WANDB_SERVICE", "stale-socket-id")
    cache_cfg["train"]["require_wandb"] = True
    cache_cfg["train"]["run_name"] = "test_run"
    monkeypatch.setattr(
        tracking_mod,
        "tracking_preflight",
        lambda cfg: dict(base_url="https://api.forge.coreweave.com", entity="HCMUT_DL", project="BTL"),
    )

    seen_service = {}

    def fake_init(**kwargs):
        seen_service["value"] = os.environ.get("WANDB_SERVICE")
        raise RuntimeError(f"CommError: forbidden for key {sentinel}")

    fake_wandb = SimpleNamespace(run=None, init=fake_init, Settings=lambda **kw: kw)
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    tracker = tracking_mod.Tracking(cache_cfg, tmp_path, True)
    with pytest.raises(RuntimeError) as caught:
        tracker.start()
    assert seen_service["value"] is None
    msg = str(caught.value)
    assert "CommError" in msg and "HCMUT_DL" in msg and "BTL" in msg
    assert sentinel not in msg and "[REDACTED]" in msg
