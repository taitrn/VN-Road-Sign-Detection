import json
import sys
from types import SimpleNamespace
import pytest
from vn_tsd.data.dataset_contract import content_hash, file_hash
from vn_tsd.pipelines.yolo.config import validate_config
from vn_tsd.pipelines.yolo.distributed import Context
from vn_tsd.pipelines.yolo.protocol import lock_run_protocol, verify_test_lock
from vn_tsd.pipelines.yolo.tracking import Tracking
from vn_tsd.utils.io import save_json, save_yaml


def test_controlled_setup_failure_is_propagated():
    context = Context({"device": "cpu"})
    assert context.main_call(lambda: 7) == 7
    def fail():
        raise ValueError("invalid fixture")
    with pytest.raises(RuntimeError, match="rank 0: ValueError: invalid fixture"):
        context.phase(fail)
    context.close()


def test_ddp_rejects_cpu_before_starting(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    with pytest.raises(RuntimeError, match="requires CUDA"):
        Context({"device": "cpu"})


def test_remote_rank_failure_propagates_without_a_final_barrier(monkeypatch):
    import types
    context = Context({"device": "cpu"})
    context.world = 2
    fake_torch = types.ModuleType("torch")
    fake_dist = types.ModuleType("torch.distributed")
    def gather(destination, local):
        destination[:] = [local, "rank 1: ValueError: remote fixture failure"]
    fake_dist.all_gather_object = gather
    fake_torch.distributed = fake_dist
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)
    with pytest.raises(RuntimeError, match="rank 1.*remote fixture failure"):
        context.phase(lambda: None)
    # No owned group: close neither imports a real CUDA runtime nor waits at a barrier.
    context.close()


def test_protocol_pins_checkpoint_and_rejects_changes(cache_cfg, tmp_path):
    cfg = validate_config(cache_cfg)
    run = tmp_path / "run"
    save_yaml(cfg, run / "resolved_config.yaml")
    save_json(dict(splits={s: dict(sha256=s) for s in ("train", "val", "test")}), run / "dataset_identity.json")
    save_json(dict(status="completed"), run / "metrics.json")
    save_json(dict(version="fixture"), run / "provenance.json")
    checkpoint = run / "checkpoints/checkpoint_best.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"fixture")
    lock = lock_run_protocol(run, note="Frozen fixture design")
    before = lock.read_bytes()
    lock_run_protocol(run, note="Second call does not rewrite the freeze")
    assert lock.read_bytes() == before
    verify_test_lock(lock, content_hash(cfg), "test", file_hash(checkpoint))
    checkpoint.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="does not match"):
        verify_test_lock(lock, content_hash(cfg), "test", file_hash(checkpoint))


def test_only_main_rank_starts_one_online_tracker(cache_cfg, tmp_path, monkeypatch):
    cfg = validate_config(cache_cfg)
    cfg["train"]["require_wandb"] = True
    calls = []
    class Run:
        id, url = "fixture", "https://example.invalid/run"
        def finish(self, **kwargs):
            calls.append(("finish", kwargs))
        def log(self, payload, step):
            calls.append(("log", step))
    def initialize(**kwargs):
        calls.append(("init", kwargs))
        return Run()
    fake = SimpleNamespace(run=None, init=initialize, Settings=lambda **kwargs: kwargs,
                           Api=lambda **kwargs: SimpleNamespace(viewer={"username": "fixture"}))
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setenv("WANDB_API_KEY", "fixture-only")
    worker = Tracking(cfg, tmp_path, False)
    worker.start()
    assert not calls
    main = Tracking(cfg, tmp_path, True)
    main.start()
    main.finish(True)
    assert [c[0] for c in calls] == ["init", "finish"]
    assert calls[0][1]["settings"]["base_url"] == "https://api.forge.coreweave.com"


def test_tracking_failure_cannot_be_silently_disabled(cache_cfg, tmp_path, monkeypatch):
    cfg = validate_config(cache_cfg)
    cfg["train"]["require_wandb"] = True
    monkeypatch.setenv("WANDB_MODE", "offline")
    with pytest.raises(ValueError, match="cannot use"):
        Tracking(cfg, tmp_path, True).start()


def test_final_test_metrics_are_logged_without_missing_values(cache_cfg, tmp_path):
    payloads = []
    tracking = Tracking(validate_config(cache_cfg), tmp_path, True)
    tracking.run = SimpleNamespace(log=payloads.append)
    tracking.log_evaluation("test", dict(metrics={"mAP50-95": 0.4, "AR100": None},
                                         extended={"AP_small": 0.2, "AR100_small": None}))
    assert payloads == [{"test/mAP50-95": 0.4, "test/AP_small": 0.2}]
