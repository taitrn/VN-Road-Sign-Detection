import json
import os
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")
pytest.importorskip("pycocotools")
from vn_tsd.pipelines.yolo.train import YOLOPipeline
from vn_tsd.pipelines.yolo.protocol import lock_run_protocol
from vn_tsd.data.dataset_contract import file_hash
from vn_tsd.pipelines.yolo.config import validate_config
from vn_tsd.pipelines.yolo.experiments import claim_attempt, inspect_run, recover_run


@pytest.mark.integration
@pytest.mark.parametrize("refine,auto_test,single_pass", [(False, True, False), (True, True, False), (False, False, False), (True, True, True)])
def test_real_cpu_training_reload_eval_and_prediction(cache_cfg, tmp_path, refine, auto_test, single_pass, monkeypatch):
    if single_pass:
        cache_cfg["runtime_cfg"]["yolo_performance"] = dict(single_pass_validation=True, ram_cache_mb=2, profile=True)
        cache_cfg["model"]["score_thresh"] = 0.0  # Nonempty detections exercise numerical metric/prediction parity.
    cache_cfg["model"]["refine"] = dict(enabled=refine)
    cache_cfg["online_preprocess"]["enabled"] = refine
    cache_cfg["train"]["close_mosaic"] = 0  # Exercise ON in a one-epoch fixture.
    cache_cfg["eval"]["auto_eval_test"] = auto_test
    cache_cfg["runtime_cfg"]["yolo_diagnostics"] = refine
    packaged = []
    if auto_test and not refine:
        cache_cfg["outputs"]["zip_after_train"] = True
        def verify_package_order(run_dir):
            saved = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            assert saved["status"] == saved["test_status"] == "completed"
            assert (run_dir / "metrics_test.json").is_file()
            assert (run_dir / "predictions_test.json").is_file()
            packaged.append(run_dir)
        monkeypatch.setattr("vn_tsd.runtime.pack.zip_run_dir", verify_package_order)
    from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer
    initial = {}
    original_builder = KhoaDetectionTrainer.get_model
    def capture_initial(self, *args, **kwargs):
        model = original_builder(self, *args, **kwargs)
        initial["weight"] = model.model[0].conv.weight.detach().clone()
        return model
    monkeypatch.setattr(KhoaDetectionTrainer, "get_model", capture_initial)
    experiment = "yolo_refine_on" if refine else "yolo_baseline_off"
    run = claim_attempt(tmp_path / "attempts", experiment, validate_config(cache_cfg), {"source": "cpu-fixture"})
    root = Path(cache_cfg["data"]["root"])
    before = {p: file_hash(p) for p in root.rglob("*") if p.is_file()}
    result = YOLOPipeline(cache_cfg, run).fit()
    parity = json.loads((run / "logs/performance_parity.json").read_text(encoding="utf-8"))
    assert parity["status"] == "passed"
    if single_pass:
        assert parity["detections"] > 0
        timing = json.loads((run / "logs/timing_rank0_epoch1.json").read_text(encoding="utf-8"))
        assert timing["epoch_wall_seconds"] > 0
    if refine:
        runtime = json.loads((run / "logs/runtime_rank0.json").read_text(encoding="utf-8"))
        assert runtime["upstream"]["version"] == "8.4.202"
        assert runtime["nominal_accumulation"] == 1 and runtime["close_mosaic"] == 0
        assert runtime["effective_amp"] is False  # Actual CPU integration, not a GPU claim.
        records = [json.loads(line) for line in (run / "logs/optimizer_rank0.jsonl").read_text(encoding="utf-8").splitlines()]
        steps = [r for r in records if r["event"] == "optimizer"]
        assert len(steps) == 1 and steps[0]["actual_update"]
        assert steps[0]["unscaled"]["refinement_gate_gradients"]
        assert (run / "logs/upstream_trainer.txt").is_file()
    assert result["status"] == "completed" and result["successful_updates"] >= 1
    assert result["test_status"] == ("completed" if auto_test else "not_run")
    assert result["initialization"] == "random-smoke"
    assert (run / "figures/train_batch0.jpg").is_file()
    assert (run / "metrics_test.json").exists() == auto_test
    assert not (run / "protocol.json").exists()
    assert len(packaged) == int(auto_test and not refine)
    assert before == {p: file_hash(p) for p in root.rglob("*") if p.is_file()}
    history = json.loads((run / "history.json").read_text(encoding="utf-8"))
    assert len(history) == 1 and history[0]["is_best"]
    assert history[0]["mosaic_active"] == refine
    checkpoint = run / "checkpoints/checkpoint_best.pt"
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    keys = payload["state_dict"]
    assert any("model.16.alpha" in key for key in keys) == refine
    assert not torch.equal(keys["model.0.conv.weight"].float(), initial["weight"].float())
    # New interpreter proves reconstruction needs no in-memory patched model.
    from vn_tsd.pipelines.yolo.predict import predict_image
    expected = predict_image(Image.new("RGB", (1280, 720)), checkpoint, conf=0.0)
    assert expected["boxes"]  # Compare actual detections, rather than two empty outputs.
    code = "import torch,sys,json; torch.set_num_threads(2); from PIL import Image; from vn_tsd.pipelines.yolo.predict import predict_image; r=predict_image(Image.new('RGB',(1280,720)),sys.argv[1],conf=0.0); assert r['mode']=='real' and r['image_size']==[1280,720]; print('reload-boxes:'+json.dumps(r['boxes']))"
    process = subprocess.run([sys.executable, "-c", code, str(checkpoint)], capture_output=True, text=True, timeout=90)
    assert process.returncode == 0, process.stdout + process.stderr
    actual = json.loads(next(line.split("reload-boxes:", 1)[1] for line in process.stdout.splitlines() if line.startswith("reload-boxes:")))
    assert actual == expected["boxes"]
    checkpoint_hash = file_hash(checkpoint)
    assert inspect_run(run)["state"] == ("awaiting_export" if auto_test and not refine else "completed")
    if refine:
        # Recover a missing post-training stage using the real checkpoint, without training again.
        from vn_tsd.utils.io import save_json
        (run / "completion.json").unlink()
        (run / "metrics_test.json").unlink()
        save_json(dict(status="failed", error="fixture interrupted post-training evaluation"), run / "failure.json")
        original_fit = YOLOPipeline.fit
        def forbidden_training(*args, **kwargs):
            raise AssertionError("Recovery must not train")
        monkeypatch.setattr(YOLOPipeline, "fit", forbidden_training)
        assert recover_run(run, data_root=root, device="cpu")["state"] == "completed"
        monkeypatch.setattr(YOLOPipeline, "fit", original_fit)
        assert list(run.glob("failure_previous_*.json"))
        assert file_hash(checkpoint) == checkpoint_hash
        from vn_tsd.pipelines.yolo.model import load_checkpoint
        floating = next(value for value in payload["state_dict"].values() if value.is_floating_point())
        floating.flatten()[0] = float("nan")
        corrupt = tmp_path / "nonfinite.pt"
        torch.save(payload, corrupt)
        with pytest.raises(ValueError, match="Nonfinite checkpoint"):
            load_checkpoint(corrupt)
    tested = YOLOPipeline(cache_cfg, run).evaluate("test", device="cpu")
    assert tested["split"] == "test" and file_hash(checkpoint) == checkpoint_hash
    if not refine:  # Refine runs went through recovery, which re-scores val from the file.
        assert json.loads((run / "metrics_val.json").read_text(encoding="utf-8"))["source"].startswith("validation of selected epoch 1")
    # The reused selected-epoch val score must match a fresh score of the saved checkpoint file.
    rescored = YOLOPipeline(cache_cfg, run).evaluate("val", device="cpu")
    for key, value in result["val"].items():
        assert (value is None) == (rescored["metrics"][key] is None)
        assert value is None or abs(value - rescored["metrics"][key]) <= 1e-6, key
    if auto_test:
        assert result["test"] == tested["metrics"]
    lock_run_protocol(run, note="Fixture-only frozen design; not a benchmark")
    assert YOLOPipeline(cache_cfg, run).evaluate("test", device="cpu")["split"] == "test"
    (root / "labels/test/0.txt").write_text("0 .5 .5 .1 .1")
    with pytest.raises(ValueError, match="identity"):
        YOLOPipeline(cache_cfg, run).evaluate("test", device="cpu")
    original = (run / "metrics.json").read_bytes()
    with pytest.raises(RuntimeError, match="fresh run"):
        YOLOPipeline(cache_cfg, run).fit()
    assert (run / "metrics.json").read_bytes() == original


@pytest.mark.parametrize("phase", ["test", "export"])
def test_post_training_failure_retains_recoverable_stage(cache_cfg, tmp_path, monkeypatch, phase):
    # Isolate completion orchestration; the parameterized integration test above
    # exercises actual training and model evaluation.
    from vn_tsd.pipelines.yolo import model as model_module, trainer as trainer_module
    cache_cfg["eval"]["auto_eval_test"] = True
    cache_cfg["outputs"]["zip_after_train"] = True
    run = tmp_path / "run"
    packed = []
    class FakeTrainer:
        def __init__(self, **kwargs):
            self.successful_updates, self.skipped_updates, self.best_epoch = 1, 0, 1
            self.best_val = None  # Keep this orchestration fixture on the evaluate() path.
        def get_model(self, **kwargs):
            return torch.nn.Linear(1, 1)
        def train(self):
            path = run / "checkpoints/checkpoint_best.pt"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"completion-orchestration-fixture")
    def evaluate(self, split="test", **kwargs):
        if split == "test" and phase == "test":
            raise ValueError("fixture test evaluation failed")
        from vn_tsd.utils.io import save_json
        result = dict(metrics={"mAP50-95": 0.1}, extended={})
        save_json(result, run / f"metrics_{split}.json")
        save_json([], run / f"predictions_{split}.json")
        return result
    def package(run_dir):
        packed.append(run_dir)
        raise ValueError("fixture export failed")
    monkeypatch.setattr(model_module, "build_yolo26m", lambda cfg: SimpleNamespace(model=SimpleNamespace(yaml={})))
    monkeypatch.setattr(trainer_module, "KhoaDetectionTrainer", FakeTrainer)
    monkeypatch.setattr(YOLOPipeline, "evaluate", evaluate)
    monkeypatch.setattr("vn_tsd.runtime.pack.zip_run_dir", package)
    with pytest.raises(RuntimeError, match=f"fixture {phase}"):
        YOLOPipeline(cache_cfg, run).fit()
    assert len(packed) == int(phase == "export")
    assert json.loads((run / "failure.json").read_text(encoding="utf-8"))["status"] == "failed"
    saved = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert saved["status"] == saved["test_status"] == ("failed" if phase == "test" else "completed")
    assert (run / "completion.json").exists() == (phase == "export")
