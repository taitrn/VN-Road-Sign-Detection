import copy
from types import SimpleNamespace
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")
from vn_tsd.pipelines.yolo.refine import HighResolutionRefine, install_refinement
from vn_tsd.pipelines.yolo.predict import letterbox, original_box


def test_identity_gradients_and_cost():
    layer = HighResolutionRefine(torch.nn.Identity(), init_scale=0.0)
    assert sum(p.numel() for p in layer.parameters()) == 36225
    feature = torch.randn(2, 256, 8, 8)
    assert torch.equal(feature, layer(feature))
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
    layer(feature).square().mean().backward()
    assert layer.alpha.grad.abs() > 0
    assert all(torch.count_nonzero(p.grad) == 0 for p in layer.branch.parameters())
    optimizer.step()
    optimizer.zero_grad()
    layer(feature).square().mean().backward()
    assert all(p.grad.abs().sum() > 0 for p in layer.branch.parameters())


def test_layerscale_default_init_activates_branch_on_step_one():
    layer = HighResolutionRefine(torch.nn.Identity())
    assert layer.alpha.item() == pytest.approx(0.05)
    assert sum(isinstance(m, torch.nn.BatchNorm2d) for m in layer.branch) == 3
    feature = torch.randn(2, 256, 8, 8)
    output = layer(feature)
    assert not torch.equal(feature, output)
    output.square().mean().backward()
    assert torch.isfinite(layer.alpha.grad) and layer.alpha.grad.abs() > 0
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in layer.branch.parameters()
    )


def test_install_preserves_graph_rng_and_common_weights():
    from ultralytics.nn.tasks import DetectionModel
    model = DetectionModel("yolo26m.yaml", nc=52, verbose=False)
    old = model.model[16]
    state = torch.get_rng_state().clone()
    install_refinement(model, True)
    assert torch.equal(torch.get_rng_state(), state)
    assert model.model[16].base is old
    assert model.model[16].i == 16 and model.model[-1].f == [16, 19, 22]


def test_trainer_rebuild_preserves_loaded_backbone(cache_cfg):
    from ultralytics.nn.tasks import DetectionModel
    from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer
    source = DetectionModel("yolo26m.yaml", nc=80, verbose=False)
    trainer = object.__new__(KhoaDetectionTrainer)
    trainer.args = SimpleNamespace(cls_remap=True)
    trainer.data = {"nc": 52, "channels": 3, "names": dict(enumerate(str(i) for i in range(52)))}
    trainer.experiment_cfg = {"model": {"refine": {"enabled": True}}}
    rebuilt = trainer.get_model(cfg=source.yaml, weights=source, verbose=False)
    assert torch.equal(rebuilt.model[0].conv.weight, source.model[0].conv.weight)
    assert torch.equal(rebuilt.model[16].base.cv2.conv.weight, source.model[16].cv2.conv.weight)
    assert isinstance(rebuilt.model[16], HighResolutionRefine) and rebuilt.model[-1].nc == 52


@pytest.mark.parametrize("size", [(1280, 720), (720, 1280), (641, 479)])
def test_original_coordinate_roundtrip(size):
    _, scale, pad, actual_size = letterbox(Image.new("RGB", size))
    original = [10, 20, size[0]-10, size[1]-20]
    mapped = [original[0]*scale+pad[0], original[1]*scale+pad[1],
              original[2]*scale+pad[0], original[3]*scale+pad[1]]
    assert original_box(mapped, scale, pad, actual_size) == pytest.approx(original)


def test_inference_uses_saved_postprocessing_and_original_coordinates(tmp_path, monkeypatch):
    from vn_tsd.pipelines.yolo import model as model_module, predict as prediction
    checkpoint = tmp_path / "fixture.pt"
    checkpoint.write_bytes(b"fixture")
    metadata = dict(resolved_config={"model": {"nms_thresh": 0.8, "detections_per_img": 7}})
    monkeypatch.setattr(model_module, "load_checkpoint", lambda *args, **kwargs: (object(), metadata))
    captured = {}
    def detector(model, images, **kwargs):
        captured.update(kwargs)
        assert images[0].size == (640, 640)
        assert images[0].getpixel((0, 0)) == (114, 114, 114)
        return [[dict(xyxy=[150, 240, 250, 340], label=3, score=0.9)]]
    monkeypatch.setattr(prediction, "predict_batch", detector)
    result = prediction.predict_image(Image.new("RGB", (1280, 720)), checkpoint)
    assert captured == dict(conf=0.25, iou=0.8, max_det=7)
    assert result["boxes"][0]["xyxy"] == [300, 200, 500, 400]


def test_native_validation_keeps_640_cache_geometry(cache_cfg, tmp_path):
    from ultralytics.cfg import get_cfg
    from vn_tsd.data.dataset_contract import load_cache, stage_training_cache
    from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer
    cache = load_cache(cache_cfg)
    staged = stage_training_cache(cache, tmp_path / "staged")
    trainer = object.__new__(KhoaDetectionTrainer)
    trainer.args = get_cfg()
    from vn_tsd.pipelines.yolo.performance import settings
    trainer.performance = settings(cache_cfg)
    trainer.model = SimpleNamespace(stride=torch.tensor([8, 16, 32]))
    trainer.data = dict(nc=52, channels=3, names=dict(enumerate(cache.names)))
    dataset = trainer.build_dataset(str(staged.parent / "images/val"), mode="val", batch=2)
    assert tuple(dataset[0]["img"].shape) == (3, 640, 640)


def test_zero_ap_plateau_uses_checkpoint_patience():
    from vn_tsd.pipelines.yolo.trainer import ValidationStopping
    stopper = ValidationStopping(2)
    assert not stopper(1, 0.0)
    assert not stopper(2, 0.0) and stopper.possible_stop
    assert stopper(3, 0.0) and stopper.best_epoch == 1
    assert not stopper(4, .1) and stopper.best_epoch == 4


def test_native_validator_uses_shared_geometry_policy():
    from vn_tsd.pipelines.yolo.trainer import ExplicitDetectionValidator
    validator = object.__new__(ExplicitDetectionValidator)
    validator._prediction_batch_size = 1
    validator.prediction_diagnostics = {}
    validator.args = SimpleNamespace(conf=.001, iou=.5, max_det=100)
    raw = torch.zeros(1, 56, 2)
    raw[0, :4, 0] = torch.tensor([10, 10, -1, 1])
    raw[0, :4, 1] = torch.tensor([20, 20, .01, .01])
    raw[0, 4] = .9
    output = validator.postprocess((raw, {}))[0]
    assert len(output["bboxes"]) == 1
    assert validator.prediction_diagnostics["invalid_geometry"] == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_effective_augmentation_graph_and_off_identity(cache_cfg, tmp_path, enabled):
    import numpy as np
    from ultralytics.cfg import get_cfg
    from vn_tsd.data.dataset_contract import load_cache, stage_training_cache
    from vn_tsd.pipelines.yolo.config import validate_config
    from vn_tsd.pipelines.yolo.train import training_arguments
    from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer
    cache_cfg["online_preprocess"]["enabled"] = enabled
    cfg = validate_config(cache_cfg)
    cache = load_cache(cfg)
    staged = stage_training_cache(cache, tmp_path / "stage")
    trainer = object.__new__(KhoaDetectionTrainer)
    trainer.args = get_cfg(overrides=training_arguments(cfg, staged, tmp_path, 1))
    from vn_tsd.pipelines.yolo.performance import settings
    trainer.performance = settings(cfg)
    trainer.model = SimpleNamespace(stride=torch.tensor([8, 16, 32]))
    trainer.data = dict(nc=52, channels=3, names=dict(enumerate(cache.names)))
    dataset = trainer.build_dataset(str(staged.parent / "images/train"), mode="train", batch=2)
    def visit(transform, seen=None):
        seen = set() if seen is None else seen
        if id(transform) in seen:
            return []
        seen.add(id(transform))
        nodes = [transform]
        for child in getattr(transform, "transforms", []):
            nodes.extend(visit(child, seen))
        if getattr(transform, "pre_transform", None) is not None:
            nodes.extend(visit(transform.pre_transform, seen))
        return nodes
    nodes = visit(dataset.transforms)
    assert not any(type(node).__name__ == "Albumentations" for node in nodes)
    assert all(node.p == 0 for node in nodes if type(node).__name__ == "RandomFlip")
    assert dataset.mosaic_probability == float(enabled)
    if not enabled:
        sample = dataset[0]
        with Image.open(staged.parent / "images/train/0.png") as image:
            original = torch.from_numpy(np.asarray(image.convert("RGB")).copy()).permute(2, 0, 1)
        assert torch.equal(sample["img"], original)
        assert sample["bboxes"].flatten().tolist() == pytest.approx([.5, .5, .05, .05])
    dataset.close_mosaic(hyp=trainer.args)
    assert not any(type(node).__name__ == "Albumentations" for node in visit(dataset.transforms))
    assert dataset.mosaic_probability == 0


def test_epoch_progress_preserves_shared_line_and_reports_stopping_state(tmp_path, monkeypatch, capsys):
    from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer
    from vn_tsd.pipelines.yolo import trainer as module
    from vn_tsd.runtime.train_log import format_epoch_line
    trainer = object.__new__(KhoaDetectionTrainer)
    trainer.context = SimpleNamespace(main=True)
    trainer.last_coco = dict(metrics={'mAP50-95': .25, 'mAP50': .5, 'mAP75': .2, 'AR100': .6}, extended={})
    trainer.epoch, trainer.epochs, trainer.history = 2, 5, [{}, {}]
    trainer.successful_updates, trainer._last_epoch_updates, trainer.skipped_updates = 3, 2, 0
    trainer.tloss = {'box': 1., 'cls': 2.}
    trainer.metrics, trainer.lr = {'val/box_loss': .5}, {'lr/pg0': .001}
    trainer.best_epoch, trainer.coco_best = 1, .4
    trainer.train_loader = SimpleNamespace(dataset=SimpleNamespace(mosaic_probability=0))
    trainer.args, trainer.run_dir = SimpleNamespace(patience=10), tmp_path
    trainer.tracking = SimpleNamespace(log=lambda row: None)
    trainer.progress_started = 100.
    monkeypatch.setattr(module.time, 'monotonic', lambda: 130.)
    trainer._write_epoch()
    text = capsys.readouterr().out
    expected = format_epoch_line(3, 5, 3., .5, trainer.last_coco['metrics'], .001)
    assert text.count(expected) == 1
    assert 'best_epoch=1 best_val_mAP50-95=0.400000 patience=2/10' in text
    assert 'elapsed=30.0s ETA to configured 5 epochs at observed rate=20.0s' in text
    trainer._write_epoch()  # Callback repeats must not produce duplicate lines.
    assert capsys.readouterr().out == ''
    trainer.context.main = False
    trainer._write_epoch()
    assert capsys.readouterr().out == ''
