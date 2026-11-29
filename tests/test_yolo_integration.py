import json
import os
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")
pytest.importorskip("pycocotools")
from vn_tsd.pipelines.yolo.train import YOLOPipeline
from vn_tsd.pipelines.yolo.protocol import lock_run_protocol
from vn_tsd.data.dataset_contract import file_hash


@pytest.mark.integration
@pytest.mark.parametrize("refine,auto_test", [(False, True), (True, True), (False, False)])
def test_real_cpu_training_reload_eval_and_prediction(cache_cfg, tmp_path, refine, auto_test, monkeypatch):
    cache_cfg["model"]["refine"] = dict(enabled=refine)
    cache_cfg["online_preprocess"]["enabled"] = refine
    cache_cfg["train"]["close_mosaic"] = 0  # Exercise ON in a one-epoch fixture.
    cache_cfg["eval"]["auto_eval_test"] = auto_test
    packaged = []
    if auto_test and not refine:
        cache_cfg["outputs"]["zip_after_train"] = True
        def verify_package_order(run_dir):
            saved = json.loads((run_dir / "metrics.json").read_text())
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
    run = tmp_path / "run"
    root = Path(cache_cfg["data"]["root"])
    before = {p: file_hash(p) for p in root.rglob("*") if p.is_file()}
    result = YOLOPipeline(cache_cfg, run).fit()
    assert result["status"] == "completed" and result["successful_updates"] >= 1
    assert result["test_status"] == ("completed" if auto_test else "not_run")
    assert result["initialization"] == "random-smoke"
    assert (run / "figures/train_batch0.jpg").is_file()
    assert (run / "metrics_test.json").exists() == auto_test
    assert not (run / "protocol.json").exists()
    assert len(packaged) == int(auto_test and not refine)
    assert before == {p: file_hash(p) for p in root.rglob("*") if p.is_file()}
    history = json.loads((run / "history.json").read_text())
    assert len(history) == 1 and history[0]["is_best"]
    assert history[0]["mosaic_active"] == refine
    checkpoint = run / "checkpoints/checkpoint_best.pt"
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    keys = payload["state_dict"]
    assert any("model.16.alpha" in key for key in keys) == refine
    assert not torch.equal(keys["model.0.conv.weight"].float(), initial["weight"].float())
    # New interpreter proves reconstruction needs no in-memory patched model.
    code = "import torch,sys; torch.set_num_threads(2); from PIL import Image; from vn_tsd.pipelines.yolo.predict import predict_image; r=predict_image(Image.new('RGB',(1280,720)),sys.argv[1],conf=0.99); assert r['mode']=='real' and r['image_size']==[1280,720]; print('reload-ok')"
    process = subprocess.run([sys.executable, "-c", code, str(checkpoint)], capture_output=True, text=True, timeout=90)
    assert process.returncode == 0, process.stdout + process.stderr
    assert "reload-ok" in process.stdout
    checkpoint_hash = file_hash(checkpoint)
    tested = YOLOPipeline(cache_cfg, run).evaluate("test", device="cpu")
    assert tested["split"] == "test" and file_hash(checkpoint) == checkpoint_hash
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


def test_post_training_test_failure_fails_run_and_prevents_packaging(cache_cfg, tmp_path, monkeypatch):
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
        def get_model(self, **kwargs):
            return torch.nn.Linear(1, 1)
        def train(self):
            path = run / "checkpoints/checkpoint_best.pt"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"completion-orchestration-fixture")
    def evaluate(self, split="test", **kwargs):
        if split == "test":
            raise ValueError("fixture test evaluation failed")
        return dict(metrics={"mAP50-95": 0.1}, extended={})
    monkeypatch.setattr(model_module, "build_yolo26m", lambda cfg: SimpleNamespace(model=SimpleNamespace(yaml={})))
    monkeypatch.setattr(trainer_module, "KhoaDetectionTrainer", FakeTrainer)
    monkeypatch.setattr(YOLOPipeline, "evaluate", evaluate)
    monkeypatch.setattr("vn_tsd.runtime.pack.zip_run_dir", packed.append)
    with pytest.raises(RuntimeError, match="fixture test evaluation failed"):
        YOLOPipeline(cache_cfg, run).fit()
    assert not packed
    assert json.loads((run / "failure.json").read_text())["status"] == "failed"
    saved = json.loads((run / "metrics.json").read_text())
    assert saved["status"] == saved["test_status"] == "failed"
