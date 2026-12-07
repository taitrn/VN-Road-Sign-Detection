"""Real DDP gloo, AMP GradScaler overflow, checkpoint parity, and augmentation guard tests."""
from __future__ import annotations

import json
import math
import socket
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from vn_tsd.config.resolve import SAFE_HSV_H_MAX, resolve_config
from vn_tsd.data.dataset_contract import content_hash
from vn_tsd.pipelines.yolo.config import validate_config

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _ddp_nonfinite_and_sync_worker(rank: int, port: int, out_dir: str, bad_value: float) -> None:
    import torch
    import torch.distributed as dist
    from vn_tsd.pipelines.yolo.distributed import Context
    from vn_tsd.pipelines.yolo.performance import StageTimer
    from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    context = Context({"device": "cpu"})
    context.rank = rank
    context.local_rank = rank
    context.world = 2
    context.main = rank == 0
    context.owns_group = True
    try:
        trainer = object.__new__(KhoaDetectionTrainer)
        trainer.context = context
        trainer.run_dir = Path(out_dir) / "run"
        trainer.diagnostics = False
        trainer.performance = {"profile": False}
        trainer.timer = StageTimer(False)
        trainer.train_loader = SimpleNamespace(dataset=SimpleNamespace(transforms=object()))
        trainer.epoch = 0
        trainer.batch_index = 0
        trainer.successful_updates = 0
        trainer.skipped_updates = 0
        trainer.optimizer_attempts = 0
        trainer._last_epoch_updates = 0
        trainer.last_coco = None
        trainer.history = []
        trainer.model = torch.nn.Sequential(torch.nn.Linear(2, 1))
        trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=1e-3)
        trainer.scaler = torch.amp.GradScaler("cpu", enabled=False)
        trainer.ema = None
        trainer.accumulate = 1

        # 1. Epoch 1: both ranks complete 1 valid update -> _last_epoch_updates synced on both ranks.
        trainer._epoch_start(trainer)
        trainer.loss = trainer.model(torch.ones(2, 2)).square().mean()
        trainer.loss.backward()
        trainer.optimizer_step()
        trainer._epoch_complete(trainer)
        trainer._record_epoch(trainer)
        epoch1_sync = trainer._last_epoch_updates

        # 2. Epoch 2: both ranks execute optimizer_step (lockstep DDP), but rank 1 skips via AMP overflow.
        trainer.epoch = 1
        trainer._epoch_start(trainer)
        trainer.scaler = torch.amp.GradScaler("cpu", enabled=True)
        trainer.loss = trainer.model(torch.ones(2, 2)).square().mean()
        trainer.scaler.scale(trainer.loss).backward()
        if rank == 1:
            next(trainer.model.parameters()).grad.flatten()[0] = float("inf")
        trainer.optimizer_step()
        zero_update_caught = False
        try:
            trainer._epoch_complete(trainer)
        except RuntimeError as error:
            zero_update_caught = "without a successful optimizer update" in str(error)

        # 3. Non-finite loss on rank 1 while rank 0 is finite -> all_reduce MIN aborts BOTH ranks cleanly.
        trainer.loss = torch.tensor(bad_value) if rank == 1 else torch.tensor(1.25)
        nonfinite_caught = False
        nonfinite_msg = ""
        try:
            trainer.optimizer_step()
        except FloatingPointError as error:
            nonfinite_caught = True
            nonfinite_msg = str(error)

        result = dict(
            rank=rank,
            epoch1_sync=epoch1_sync,
            zero_update_caught=zero_update_caught,
            nonfinite_caught=nonfinite_caught,
            nonfinite_msg=nonfinite_msg,
        )
        (Path(out_dir) / f"rank{rank}.json").write_text(json.dumps(result), encoding="utf-8")
    finally:
        context.close()


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_ddp_two_process_gloo_nonfinite_abort_and_epoch_sync(tmp_path, bad_value):
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    import torch.multiprocessing as mp

    port = _free_port()
    ctx = mp.spawn(
        _ddp_nonfinite_and_sync_worker,
        args=(port, str(tmp_path), bad_value),
        nprocs=2,
        join=False,
    )
    try:
        deadline = time.monotonic() + 60
        while not ctx.join(timeout=0.5):
            if time.monotonic() >= deadline:
                raise TimeoutError("2-process gloo DDP guard test hung")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=5)

    r0 = json.loads((tmp_path / "rank0.json").read_text(encoding="utf-8"))
    r1 = json.loads((tmp_path / "rank1.json").read_text(encoding="utf-8"))
    assert r0["epoch1_sync"] == r1["epoch1_sync"] == 1
    assert r0["zero_update_caught"] is True and r1["zero_update_caught"] is True
    assert r0["nonfinite_caught"] is True and r1["nonfinite_caught"] is True
    assert "local_finite=True" in r0["nonfinite_msg"]
    assert "local_finite=False" in r1["nonfinite_msg"]


def test_amp_gradscaler_overflow_keeps_model_ema_bit_exact(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from ultralytics.utils.torch_utils import ModelEMA
    from vn_tsd.pipelines.yolo.distributed import Context
    from vn_tsd.pipelines.yolo.refine import HighResolutionRefine
    from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer

    torch.manual_seed(0)
    base_conv = torch.nn.Conv2d(256, 256, 1)
    model = HighResolutionRefine(base_conv, channels=256, reduction=4, init_scale=0.1)
    ema = ModelEMA(model)

    trainer = object.__new__(KhoaDetectionTrainer)
    trainer.context = Context({"device": "cpu"})
    trainer.run_dir = tmp_path
    trainer.diagnostics = False
    trainer.epoch = 0
    trainer.batch_index = 0
    trainer.successful_updates = 0
    trainer.skipped_updates = 0
    trainer.optimizer_attempts = 0
    trainer._last_epoch_updates = 0
    trainer.model = model
    trainer.optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    trainer.scaler = torch.amp.GradScaler("cpu", enabled=True)
    trainer.ema = ema
    trainer.accumulate = 1

    before_updates = ema.updates
    before_state = {k: v.detach().clone() for k, v in ema.ema.state_dict().items()}

    # Inject Inf gradient to trigger GradScaler skip (updated == False).
    x = torch.randn(1, 256, 4, 4)
    trainer.loss = model(x).square().mean()
    trainer.scaler.scale(trainer.loss).backward()
    model.base.weight.grad.flatten()[0] = float("inf")
    trainer.optimizer_step()

    assert trainer.skipped_updates == 1 and trainer.successful_updates == 0
    assert ema.updates == before_updates
    for key, expected in before_state.items():
        assert torch.equal(ema.ema.state_dict()[key], expected), f"EMA tensor {key} drifted on AMP skip"

    # Subsequent finite step must advance both optimizer and EMA.
    trainer.loss = model(x).square().mean()
    trainer.scaler.scale(trainer.loss).backward()
    trainer.optimizer_step()
    assert trainer.successful_updates == 1
    assert ema.updates == before_updates + 1
    assert any(not torch.equal(ema.ema.state_dict()[k], before_state[k]) for k in before_state)


def test_nchw_checkpoint_reload_restores_refinement_ema_scaler_and_patience(cache_cfg, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import ModelEMA
    from vn_tsd.data.dataset_contract import load_cache
    from vn_tsd.pipelines.yolo.model import load_checkpoint, save_checkpoint
    from vn_tsd.pipelines.yolo.refine import HighResolutionRefine, install_refinement
    from vn_tsd.pipelines.yolo.trainer import ValidationStopping

    cache_cfg["model"]["refine"] = {"enabled": True, "reduction": 4, "init_scale": 0.05}
    cfg = validate_config(cache_cfg)
    cache = load_cache(cfg)

    model = DetectionModel("yolo26m.yaml", nc=52, ch=3, verbose=False)
    install_refinement(model, True, reduction=4, init_scale=0.05)
    # Run .train() forward passes on P3 and mutate BN affine params so BN running stats differ from constructor defaults.
    model.train()
    with torch.no_grad():
        model.model[16].alpha.fill_(0.375)
        model.model[16].branch[-1].weight.fill_(1.25)
        model.model[16].branch[-1].bias.fill_(-0.15)
        _ = model.model[16].branch(torch.randn(2, 256, 16, 16) * 3.0 + 1.5)
    assert model.model[16].branch[-1].running_mean.abs().sum() > 0
    # Convert to channels_last to ensure save_checkpoint normalizes back to NCHW.
    model = model.to(memory_format=torch.channels_last)
    ema = ModelEMA(model, updates=17)

    scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=2048.0)
    stopper = ValidationStopping(patience=5)
    assert stopper(1, 0.25) is False
    assert stopper(2, 0.40) is False
    assert stopper(3, 0.35) is False  # delta = 1

    metadata = dict(
        resolved_config=cfg,
        config_sha256=content_hash(cfg),
        dataset=cache.identity,
        best_epoch=2,
        initialization="random-smoke",
        ema_updates=ema.updates,
        scaler_state=scaler.state_dict(),
        stopper_state=stopper.state_dict(),
    )
    ckpt_path = tmp_path / "checkpoint_best.pt"
    save_checkpoint(ckpt_path, ema.ema, metadata)

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    for name, tensor in raw["state_dict"].items():
        if tensor.ndim == 4:
            assert tensor.is_contiguous(memory_format=torch.contiguous_format), f"{name} not NCHW contiguous"

    reloaded_model, reloaded_meta = load_checkpoint(ckpt_path, device="cpu")
    refine_layer = reloaded_model.model[16]
    assert isinstance(refine_layer, HighResolutionRefine)
    assert refine_layer.branch[3].out_channels == 64  # 256 // reduction(4)
    assert refine_layer.alpha.item() == pytest.approx(0.375)
    assert torch.equal(refine_layer.branch[-1].running_mean, ema.ema.model[16].branch[-1].running_mean)
    assert torch.equal(refine_layer.branch[-1].running_var, ema.ema.model[16].branch[-1].running_var)
    assert torch.equal(refine_layer.branch[-1].weight, ema.ema.model[16].branch[-1].weight)
    assert torch.equal(refine_layer.branch[-1].bias, ema.ema.model[16].branch[-1].bias)
    ema.ema.eval()
    reloaded_model.eval()
    probe_x = torch.randn(1, 256, 8, 8)
    with torch.no_grad():
        assert torch.allclose(refine_layer.branch(probe_x), ema.ema.model[16].branch(probe_x), atol=1e-5)
        nchw_ema_branch = ema.ema.model[16].branch.to(memory_format=torch.contiguous_format)
        assert torch.equal(refine_layer.branch(probe_x), nchw_ema_branch(probe_x))
    assert reloaded_meta["ema_updates"] == 17

    restored_scaler = torch.amp.GradScaler("cpu", enabled=True)
    restored_scaler.load_state_dict(reloaded_meta["scaler_state"])
    assert restored_scaler.get_scale() == pytest.approx(2048.0)

    restored_stopper = ValidationStopping(patience=1)
    restored_stopper.load_state_dict(reloaded_meta["stopper_state"])
    assert restored_stopper.patience == 5
    assert restored_stopper.best_epoch == 2
    assert restored_stopper.best_fitness == pytest.approx(0.40)
    # 4 more non-improving epochs (epoch 7 -> delta=5 >= patience) triggers stop identically.
    assert restored_stopper(6, 0.39) is False and restored_stopper.possible_stop is True
    assert restored_stopper(7, 0.39) is True


def test_road_sign_fliplr_default_lock_and_explicit_override():
    # Default config enforces fliplr == 0.0.
    cfg = resolve_config(
        pipeline_yaml=ROOT / "configs/pipelines/yolo26m.yaml",
        shared_yaml=ROOT / "configs/shared.yaml",
    )
    assert cfg["online_preprocess"]["fliplr"] == 0.0

    # Explicit fliplr > 0 without opt-in fails with clear ValueError.
    with pytest.raises(ValueError, match="prohibited for directional road signs"):
        resolve_config(
            pipeline_yaml=ROOT / "configs/pipelines/yolo26m.yaml",
            shared_yaml=ROOT / "configs/shared.yaml",
            overrides={"online_preprocess": {"fliplr": 0.5}},
        )

    # Explicit opt-in flag allows fliplr > 0 with a UserWarning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opted = resolve_config(
            pipeline_yaml=ROOT / "configs/pipelines/yolo26m.yaml",
            shared_yaml=ROOT / "configs/shared.yaml",
            overrides={"online_preprocess": {"fliplr": 0.5, "allow_unsafe_fliplr": True}},
        )
    assert opted["online_preprocess"]["fliplr"] == 0.5
    assert any("Unsafe horizontal flip enabled" in str(w.message) for w in caught)


def test_road_sign_hsv_h_sanity_warning():
    # Safe hsv_h <= 0.05 produces no warning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resolve_config(
            pipeline_yaml=ROOT / "configs/pipelines/yolo26m.yaml",
            shared_yaml=ROOT / "configs/shared.yaml",
            overrides={"online_preprocess": {"hsv_h": SAFE_HSV_H_MAX}},
        )
    assert not any("hsv_h" in str(w.message) for w in caught)

    # Excessive hsv_h > 0.05 triggers clear UserWarning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resolve_config(
            pipeline_yaml=ROOT / "configs/pipelines/yolo26m.yaml",
            shared_yaml=ROOT / "configs/shared.yaml",
            overrides={"online_preprocess": {"hsv_h": 0.12}},
        )
    assert any("exceeds safe road-sign threshold" in str(w.message) for w in caught)
