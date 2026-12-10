"""Bounded decoded-image cache without changing Ultralytics' Mosaic buffer."""
from collections import OrderedDict

import numpy as np
from PIL import Image


class ImageStore:
    def __init__(self, megabytes=0, *, pil=False, rgb=False):
        self.limit = megabytes * 1024**2
        self.pil = pil
        self.rgb = rgb
        self.images = OrderedDict()
        self.bytes = 0

    def get(self, path):
        key = str(path)
        if key in self.images:
            self.images.move_to_end(key)
            return self.images[key].copy()
        if self.pil:
            with Image.open(path) as image:
                rgb_array = np.asarray(image.convert("RGB"), dtype=np.uint8)
                array = rgb_array.copy() if self.rgb else rgb_array[:, :, ::-1].copy()
        else:
            from ultralytics.utils.patches import imread
            array = imread(key)
            if self.rgb and array is not None:
                array = array[:, :, ::-1].copy()
        if array is None or array.shape != (640, 640, 3) or array.dtype != np.uint8:
            raise ValueError(f"Expected a decoded 640x640 uint8 image: {path}")
        if array.nbytes <= self.limit:
            while self.bytes + array.nbytes > self.limit:
                _, removed = self.images.popitem(last=False)
                self.bytes -= removed.nbytes
            self.images[key] = array.copy()
            self.bytes += array.nbytes
        return array


class EvaluationImages:
    """Spawn-safe deterministic PIL decoder; outputs pinned-loader-compatible RGB uint8."""
    def __init__(self, records, megabytes=0):
        self.records = records
        self.store = ImageStore(megabytes, pil=True, rgb=True)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import torch
        record = self.records[index]
        return record["image_id"], torch.from_numpy(self.store.get(record["path"]))
