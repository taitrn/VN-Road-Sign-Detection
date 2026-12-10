import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from vn_tsd.data.dataset_contract import load_cache, stage_training_cache
from vn_tsd.pipelines.yolo.coco_eval import assert_parity, evaluate_model, score_shards
from vn_tsd.pipelines.yolo.performance import settings, StageTimer
from vn_tsd.pipelines.yolo.predict import postprocess


def legacy_nms(raw, conf, iou=.5, max_det=100):
    """Independent pre-optimization algorithm, including tie and small-box semantics."""
    from torchvision.ops import nms
    outputs = []
    for prediction in raw.float().transpose(1, 2):
        confidence, labels = prediction[:, 4:].max(1)
        center, extent = prediction[:, :2], prediction[:, 2:4]
        boxes = torch.cat((center-extent/2, center+extent/2), 1)
        valid = (extent > 0).all(1) & (boxes[:, 2:] > boxes[:, :2]).all(1)
        selected = ((confidence > conf) & valid).nonzero().flatten()
        selected = selected[confidence[selected].argsort(descending=True)[:30000]]
        kept = []
        for label in labels[selected].unique():
            group = selected[labels[selected] == label]
            kept.append(group[nms(boxes[group], confidence[group], iou)])
        indices = torch.cat(kept) if kept else selected
        indices = indices[confidence[indices].argsort(descending=True)[:max_det]]
        outputs.append(torch.cat((boxes[indices], confidence[indices, None], labels[indices, None]), 1))
    return outputs


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_grouped_nms_exact_reference_parity(seed, dtype):
    generator = torch.Generator().manual_seed(seed)
    raw = torch.rand(3, 56, 400, generator=generator)
    raw[:, :2] *= 640
    raw[:, 2:4] = raw[:, 2:4] * 80 - 5
    # High-class subpixel boxes, invalid geometry, duplicates, threshold/tie cases.
    raw[:, :4, :6] = torch.tensor([[600, 600, 600, 2, 10, 10],
                                   [600, 600, 600, 2, 10, 10],
                                   [.001, .001, .001, 0, 2, 2],
                                   [.001, .001, .001, 2, 2, 2]])
    raw[:, 4:, :6] = 0
    raw[:, 55, :4] = 1
    raw[:, 4, 4:] = .5
    raw = raw.to(dtype)
    left_stats, right_stats = {}, {}
    left = postprocess(raw, 3, conf=.5, diagnostics=left_stats, grouped_nms=False)
    right = postprocess(raw, 3, conf=.5, diagnostics=right_stats, grouped_nms=True)
    assert all(torch.equal(a, b) for a, b in zip(left, right))
    assert all(torch.equal(a, b) for a, b in zip(legacy_nms(raw, .5), right))
    assert left_stats == right_stats


class ImageModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        head = torch.nn.Identity()
        head.nc, head.end2end, head.xyxy, head.cv2 = 52, True, True, torch.nn.Identity()
        self.model = torch.nn.ModuleList([head])

    def forward(self, images):
        raw = torch.zeros(len(images), 56, 4, device=images.device)
        raw[:, :4] = torch.tensor([[320, 320, 20, 40], [320, 320, 20, 40],
                                  [32, 32, .01, -1], [32, 32, .01, 2]], device=images.device)
        raw[:, 4, :2] = torch.tensor([.9, .8], device=images.device)
        raw[:, 55, 2:] = .7
        return raw, {}


@pytest.mark.parametrize("workers", [0, 1])
def test_loader_predictions_and_all_coco_metrics_match_reference(cache_cfg, workers):
    cache_cfg["runtime_cfg"].update(num_workers=workers, yolo_performance=dict(ram_cache_mb=2, profile=True))
    cache = load_cache(cache_cfg)
    model = ImageModel()
    rng = torch.get_rng_state().clone()
    actual = evaluate_model(model, cache, "val", cache_cfg)
    reference = evaluate_model(model, cache, "val", cache_cfg, reference=True)
    assert_parity(reference, actual)
    assert actual["predictions"] == reference["predictions"]
    assert actual["metrics"]["mAP50-95"] > 0
    assert actual["extended"]["n_gt_small"] == 1
    assert torch.equal(rng, torch.get_rng_state())
    assert model.training and model.model[-1].end2end
    assert "forward_nms_export" in actual["timing"]["rank_stages"][0]["host_seconds"]


@pytest.mark.parametrize("field", ["score", "bbox", "category_id", "metrics"])
def test_parity_gate_rejects_drift(cache_cfg, field):
    reference = evaluate_model(ImageModel(), load_cache(cache_cfg), "val", cache_cfg)
    candidate = copy.deepcopy(reference)
    if field == "metrics":
        candidate["metrics"]["mAP50-95"] += .001
    elif field == "bbox":
        candidate["predictions"][0]["bbox"][0] += .005
    else:
        candidate["predictions"][0][field] += .01 if field == "score" else 1
    with pytest.raises(ValueError, match="parity failed"):
        assert_parity(reference, candidate)


def test_parity_gate_allows_submillipixel_fp32_cudnn_rounding(cache_cfg):
    reference = evaluate_model(ImageModel(), load_cache(cache_cfg), "val", cache_cfg)
    candidate = copy.deepcopy(reference)
    candidate["predictions"][0]["bbox"][0] += 5.5e-4
    candidate["predictions"][0]["score"] += 1e-9
    assert_parity(reference, candidate)


@pytest.mark.parametrize("ids", [[1, 1], [1], [1, 2, 3]])
def test_shard_coverage_rejects_padding_or_missing_images(cache_cfg, ids):
    with pytest.raises(ValueError, match="coverage"):
        score_shards(load_cache(cache_cfg), "val", cache_cfg,
                     dict(image_ids=ids, predictions=[], diagnostics={}))


def _distributed_worker(rank, rendezvous, output, cfg, fail):
    import torch.distributed as dist
    from vn_tsd.pipelines.yolo.distributed import Context
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    context = Context(dict(device="cpu"))
    context.rank, context.world, context.local_rank, context.main, context.owns_group = rank, 2, rank, rank == 0, True
    try:
        cache = load_cache(cfg)
        if fail and rank == 1:
            cache.records["val"][1]["path"] = Path(output) / "missing.png"
        try:
            measured = evaluate_model(ImageModel(), cache, "val", cfg, context)
            assert not fail
            if rank == 0:
                assert_parity(evaluate_model(ImageModel(), cache, "val", cfg, reference=True), measured)
            else:
                assert "predictions" not in measured
            Path(output, f"rank{rank}.json").write_text(json.dumps(measured["metrics"]))
        except RuntimeError as error:
            if not fail:
                raise
            assert "rank 1" in str(error) and "missing.png" in str(error)
            Path(output, f"rank{rank}.json").write_text(json.dumps(dict(failed=True)))
    finally:
        context.close()


@pytest.mark.parametrize("images,fail", [(3, False), (1, False), (3, True)])
def test_real_two_process_coco_shards_and_failure_propagation(cache_cfg, tmp_path, images, fail):
    # Three images exercise uneven, unpadded shards. Gloo is a CPU correctness test, not a T4 benchmark.
    root = Path(cache_cfg["data"]["root"])
    Image.new("RGB", (640, 640), (99, 88, 77)).save(root / "images/val/2.png")
    (root / "labels/val/2.txt").write_text("")
    if images == 1:
        for index in (1, 2):
            (root / f"images/val/{index}.png").unlink()
            (root / f"labels/val/{index}.txt").unlink()
    import torch.multiprocessing as mp
    process = mp.spawn(_distributed_worker, args=((tmp_path / "rendezvous").as_uri(), str(tmp_path), cache_cfg, fail),
                       nprocs=2, join=False)
    try:
        import time
        deadline = time.monotonic() + 90
        while not process.join(timeout=1):
            if time.monotonic() >= deadline:
                raise TimeoutError("Distributed evaluation did not finish")
    finally:
        for child in process.processes:
            if child.is_alive():
                child.terminate()
            child.join(timeout=5)
    assert json.loads((tmp_path / "rank0.json").read_text()) == json.loads((tmp_path / "rank1.json").read_text())


def test_staging_detects_changed_content_after_full_scan(cache_cfg, tmp_path):
    cache = load_cache(cache_cfg)
    cache.records["train"][0]["label_path"].write_text("")
    with pytest.raises(ValueError, match="changed during staging"):
        stage_training_cache(cache, tmp_path / "stage")


@pytest.mark.parametrize("online", [False, True])
def test_ram_cache_preserves_pixels_targets_and_mosaic_rng(cache_cfg, tmp_path, online):
    from ultralytics.cfg import get_cfg
    from ultralytics.utils.torch_utils import init_seeds
    from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer
    from vn_tsd.pipelines.yolo.train import training_arguments
    cache_cfg["online_preprocess"]["enabled"] = online
    cache = load_cache(cache_cfg)
    yaml = stage_training_cache(cache, tmp_path / "stage")
    trainer = object.__new__(KhoaDetectionTrainer)
    trainer.args = get_cfg(overrides=training_arguments(cache_cfg, yaml, tmp_path, 1))
    trainer.model = SimpleNamespace(stride=torch.tensor([8, 16, 32]))
    trainer.data = dict(nc=52, channels=3, names=dict(enumerate(cache.names)))
    results = []
    for mb in (0, 2):
        trainer.performance = dict(settings(cache_cfg), ram_cache_mb=mb)
        dataset = trainer.build_dataset(str(yaml.parent / "images/train"), "train", 2)
        init_seeds(42, deterministic=True)
        samples = [dataset[i % 2] for i in range(10)]
        results.append((samples, list(dataset.buffer)))
    assert results[0][1] == results[1][1]
    for a, b in zip(results[0][0], results[1][0]):
        for key in ("img", "cls", "bboxes", "batch_idx"):
            assert torch.equal(a[key], b[key])


def test_ram_cache_is_bounded_and_returns_mutation_safe_pixels(cache_cfg):
    from vn_tsd.pipelines.yolo.loading import ImageStore
    store = ImageStore(2, pil=True)
    records = load_cache(cache_cfg).records["val"]
    image = store.get(records[0]["path"])
    expected = image.copy()
    image[:] = 0
    assert np.array_equal(store.get(records[0]["path"]), expected)
    store.get(records[1]["path"])
    assert store.bytes <= 2 * 1024**2 and len(store.images) == 1


@pytest.mark.parametrize("values", [dict(ram_cache_mb=-1), dict(ram_cache_mb=True), dict(profile="yes"), dict(unknown=True)])
def test_performance_options_reject_unsafe_values(cache_cfg, values):
    cache_cfg["runtime_cfg"]["yolo_performance"] = values
    with pytest.raises(ValueError):
        settings(cache_cfg)


def test_disabled_profiling_has_no_cuda_calls(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: pytest.fail("No synchronization when profiling is off"))
    timer = StageTimer(False, torch.device("cuda"))
    with timer.measure("forward"):
        pass
    assert timer.report()["cuda_span_seconds"] == {}


def test_gpu_sampler_retains_real_samples_and_stops(monkeypatch):
    import threading
    from vn_tsd.pipelines.yolo import performance
    sampled = threading.Event()
    def snapshot():
        sampled.set()
        return dict(status="sampled", rows=[["0", "73", "12", "100", "200"]])
    monkeypatch.setattr(performance, "gpu_snapshot", snapshot)
    sampler = performance.GPUUtilization(interval=.01)
    assert sampled.wait(2)
    report = sampler.stop()
    assert not sampler.thread.is_alive()
    assert report["samples"][0]["rows"][0][1] == "73"
    assert report["samples"][0]["elapsed_seconds"] >= 0


def test_profile_uses_local_image_denominator_for_native_ddp_times(tmp_path):
    import time
    from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer
    trainer = object.__new__(KhoaDetectionTrainer)
    trainer._write_epoch = lambda: None
    trainer.context = SimpleNamespace(main=True, rank=0, phase=lambda f: f())
    trainer.performance = dict(profile=True, ram_cache_mb=256)
    trainer.gpu_monitor = SimpleNamespace(stop=lambda: dict(samples=[]))
    trainer.timer = StageTimer(True)
    trainer._epoch_wall = time.perf_counter()
    trainer.epoch, trainer.run_dir, trainer.device = 0, tmp_path, torch.device("cpu")
    trainer.train_loader = SimpleNamespace(num_workers=2, pin_memory=True)
    trainer.test_loader = SimpleNamespace(dataset=range(438), sampler=range(219))
    trainer.validator = SimpleNamespace(speed=dict(inference=13000/438))
    trainer._record_epoch(trainer)
    report = json.loads((tmp_path / "logs/timing_rank0_epoch1.json").read_text())
    assert report["native_validation_ms_per_local_image"]["inference"] == pytest.approx(13000/219)
    assert "gpu_memory_bytes" not in report


def test_notebook_exposes_performance_in_existing_configuration_cell():
    from vn_tsd.pipelines.yolo.kaggle import normalize_kaggle_settings
    path = Path(__file__).resolve().parents[1] / "notebooks/04_train_yolo26m.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert len(notebook["cells"]) == 12
    scope = {}
    exec("".join(notebook["cells"][1]["source"]), scope)
    resolved = normalize_kaggle_settings(scope["SETTINGS"])
    runtime = resolved["runtime_overrides"]
    assert runtime["num_workers"] == 2 and runtime["pin_memory"]
    controls = settings(dict(runtime_cfg=runtime))
    assert controls["single_pass_validation"] and controls["distributed_eval"] and not controls["profile"]
    assert controls["cudnn_benchmark"] and controls["parity_once_per_variant"] and controls["skip_native_checkpoints"]
    assert controls["ram_cache_mb"] == 256
    assert set(runtime) == {"num_workers", "pin_memory", "yolo_performance"}
