import copy
import json
import zipfile
from pathlib import Path
import pytest
from vn_tsd.data.dataset_contract import load_cache, parse_labels, stage_training_cache, file_hash
from vn_tsd.pipelines.yolo.config import validate_config
from vn_tsd.pipelines.yolo.train import training_arguments
from vn_tsd.runtime.pack import zip_run_dir
from vn_tsd.config.resolve import resolve_config
from vn_tsd.utils.io import load_yaml


def test_cache_is_read_only_relocatable_and_retains_negatives(cache_cfg, tmp_path):
    root = Path(cache_cfg["data"]["root"])
    before = {str(p.relative_to(root)): file_hash(p) for p in root.rglob("*") if p.is_file()}
    cache = load_cache(cache_cfg)
    assert [len(r["boxes"]) for r in cache.records["train"]] == [1, 0]
    assert cache.ground_truth("val")["annotations"][0]["bbox"] == [304, 304, 32, 32]
    staged = stage_training_cache(cache, tmp_path / "stage")
    assert staged.exists()
    assert before == {str(p.relative_to(root)): file_hash(p) for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="separate"):
        stage_training_cache(cache, root / "stage")


@pytest.mark.parametrize("text", ["52 0.5 0.5 0.1 0.1", "0 nan 0.5 0.1 0.1", "0 0 0.5 0.1 0.1", "0 .5 .5 0 .1", "0 1 2"])
def test_reject_bad_labels(tmp_path, text):
    path = tmp_path / "labels.txt"
    path.write_text(text)
    with pytest.raises(ValueError):
        parse_labels(path)


def test_missing_labels_and_cross_split_duplicates_fail(cache_cfg):
    root = Path(cache_cfg["data"]["root"])
    val = root / "labels/val/0.txt"
    val.unlink()
    with pytest.raises(ValueError, match="labels"):
        load_cache(cache_cfg)
    val.write_text("")
    (root / "images/val/0.png").write_bytes((root / "images/train/0.png").read_bytes())
    with pytest.raises(ValueError, match="across splits"):
        load_cache(cache_cfg)


def test_online_gate_and_matched_budget(cache_cfg, tmp_path):
    cfg = validate_config(cache_cfg)
    arguments = training_arguments(cfg, "data.yaml", tmp_path, 1)
    assert arguments["batch"] == arguments["nbs"] == 2
    assert arguments["fliplr"] == arguments["flipud"] == arguments["mosaic"] == arguments["scale"] == arguments["hsv_v"] == 0
    cfg["online_preprocess"]["enabled"] = True
    on = training_arguments(validate_config(cfg), "data.yaml", tmp_path, 1)
    assert on["mosaic"] == 1 and on["scale"] == 0.1
    assert on["hsv_v"] == on["fliplr"] == 0
    cfg["online_preprocess"]["hflip"] = True
    with pytest.raises(ValueError, match="directional"):
        validate_config(cfg)
    with pytest.raises(ValueError, match="divide"):
        training_arguments(validate_config(cache_cfg), "data.yaml", tmp_path, 3)


def test_checklist_defaults_inherit_shared_budget_and_map_all_online_ops(cache_cfg, tmp_path):
    root = Path(__file__).resolve().parents[1]
    shared = load_yaml(root / "configs/shared.yaml")
    cfg = resolve_config(root / "configs/pipelines/yolo26m.yaml", root / "configs/shared.yaml",
                         overrides=dict(data=dict(root=cache_cfg["data"]["root"]),
                                        online_preprocess=dict(enabled=True, mosaic=True, mixup=True, color_jitter=True)))
    cfg = validate_config(cfg)
    args = training_arguments(cfg, "data.yaml", tmp_path, 2)
    assert args["batch"] == shared["train"]["batch_size"]
    assert cfg["eval"]["batch_size"] == shared["eval"]["batch_size"]
    assert args["patience"] == shared["train"]["early_stopping_patience"]
    assert cfg["eval"]["auto_eval_test"] == shared["eval"]["auto_eval_test"] is True
    assert args["freeze"] == 0 and args["warmup_epochs"] > 0
    assert (args["mosaic"], args["mixup"], args["translate"], args["scale"]) == (1.0, 0.1, 0.1, 0.1)
    assert (args["hsv_h"], args["hsv_s"], args["hsv_v"]) == (0.015, 0.7, 0.4)
    assert args["fliplr"] == args["flipud"] == 0


def test_automatic_test_follows_shared_setting_and_secrets_are_rejected(cache_cfg):
    cfg = copy.deepcopy(cache_cfg)
    assert validate_config(cfg)["eval"]["auto_eval_test"] is True
    cfg["eval"]["auto_eval_test"] = False
    assert validate_config(cfg)["eval"]["auto_eval_test"] is False
    cfg["eval"]["auto_eval_test"] = "true"
    with pytest.raises(ValueError, match="must be boolean"):
        validate_config(cfg)
    cfg = copy.deepcopy(cache_cfg)
    cfg["project"]["api_key"] = "fixture"
    with pytest.raises(ValueError, match="Credentials"):
        validate_config(cfg)


def test_package_excludes_dataset_and_credentials(tmp_path):
    for name in ("metrics.json", ".env", ".dataset/images/a.jpg", "wandb/log.txt", ".framework/settings.json"):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("fixture")
    with zipfile.ZipFile(zip_run_dir(tmp_path)) as archive:
        assert archive.namelist() == ["metrics.json"]


def test_coco_perfect_empty_and_unsupported(cache_cfg):
    pytest.importorskip("pycocotools")
    from vn_tsd.eval.coco_eval import coco_metrics
    gt = load_cache(cache_cfg).ground_truth("val")
    a = gt["annotations"][0]
    exact = dict(image_id=a["image_id"], category_id=a["category_id"], bbox=a["bbox"], score=1.0)
    perfect = coco_metrics(gt, [exact])
    assert list(perfect["metrics"].values()) == pytest.approx([1, 1, 1, 1])
    assert perfect["extended"]["n_gt_small"] == 1
    assert coco_metrics(gt, [])["metrics"]["mAP50-95"] == 0
    gt["annotations"] = []
    assert all(v is None for v in coco_metrics(gt, [])["metrics"].values())
