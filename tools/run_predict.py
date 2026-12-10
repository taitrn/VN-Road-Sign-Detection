"""Predict boxes in the original image coordinate space using a team checkpoint."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from PIL import Image

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from vn_tsd.pipelines.yolo.predict import predict_image
from vn_tsd.utils.io import save_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args(argv)
    with Image.open(args.image) as image:
        result = predict_image(image, args.checkpoint, device=args.device, conf=args.conf)
    save_json(result, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
