from pathlib import Path
import os
import pytest
from PIL import Image, ImageDraw
from vn_tsd.config.resolve import resolve_config
from vn_tsd.data.dataset_contract import read_class_names
from vn_tsd.utils.io import save_json, save_yaml

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".venv/test-framework"))
os.environ.setdefault("MPLBACKEND", "Agg")


@pytest.fixture
def cache_cfg(tmp_path):
    root = tmp_path / "cache"
    names = read_class_names("configs/classes.csv")
    save_yaml(dict(path="E:/stale/path", nc=52, names=names,
                   train="images/train", val="images/val", test="images/test"), root / "data.yaml")
    save_json(dict(target_image_size=[640, 640], num_classes=52), root / "meta.json")
    for split_index, split in enumerate(("train", "val", "test")):
        for index in range(2):
            image_dir, label_dir = root / "images" / split, root / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            image = Image.new("RGB", (640, 640), (split_index * 30 + index, 50, 90))
            ImageDraw.Draw(image).rectangle([304, 304, 336, 336], fill="red")
            image.save(image_dir / f"{index}.png")
            (label_dir / f"{index}.txt").write_text("0 0.5 0.5 0.05 0.05\n" if index == 0 else "", encoding="utf-8")
    cfg = resolve_config(ROOT / "configs/pipelines/yolo26m.yaml", ROOT / "configs/shared.yaml",
                         ROOT / "configs/runtime/cpu.yaml",
                         overrides=dict(data=dict(root=str(root)), model=dict(pretrained=False),
                                        train=dict(epochs=1, batch_size=2, amp=False, require_wandb=False, run_name="test"),
                                        eval=dict(batch_size=2), outputs=dict(zip_after_train=False)))
    return cfg


@pytest.fixture(scope="session", autouse=True)
def torch_threads():
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(2)
