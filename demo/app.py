"""Streamlit demo: compare two checkpoints on one image.

Run: streamlit run demo/app.py
Optional viewer for the report appendix; it is not part of the model contribution.
"""
from __future__ import annotations

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from PIL import Image, ImageDraw

SMALL_AREA = 32**2  # COCO "small", measured on the 640 letterboxed image


def draw_boxes(image: Image.Image, boxes: list[dict]) -> Image.Image:
    canvas = image.convert("RGB").copy()
    pen = ImageDraw.Draw(canvas)
    scale = 640 / max(canvas.size)
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        small = (x2 - x1) * (y2 - y1) * scale**2 < SMALL_AREA
        color = "red" if small else "lime"
        pen.rectangle([x1, y1, x2, y2], outline=color, width=max(2, canvas.width // 400))
        pen.text((x1, max(0, y1 - 12)), f"{box['label']}: {box['score']:.2f}", fill=color)
    return canvas


def main() -> None:
    import streamlit as st

    from demo.inference import PIPELINES, predict
    from vn_tsd.data.dataset_contract import read_class_names

    st.set_page_config(page_title="VN road-sign detection", layout="wide")
    st.title("VN road-sign detection")
    st.caption("Red boxes are small signs (area below 32x32 px at 640).")
    names = read_class_names("configs/classes.csv")
    conf = st.sidebar.slider("Confidence", 0.05, 0.95, 0.25, 0.05)
    device = st.sidebar.selectbox("Device", ["cpu", "cuda"])
    upload = st.file_uploader("Image", type=["jpg", "jpeg", "png"])
    for index, column in enumerate(st.columns(2)):
        with column:
            pipeline = st.selectbox("Pipeline", PIPELINES, key=f"pipeline{index}")
            checkpoint = st.text_input("checkpoint_best.pt", key=f"checkpoint{index}")
            if upload is None or not checkpoint:
                continue
            if not Path(checkpoint).is_file():
                st.error("Checkpoint not found")
                continue
            image = Image.open(upload).convert("RGB")
            boxes = predict(image, checkpoint, pipeline, device=device, conf=conf)
            st.image(draw_boxes(image, boxes))
            st.dataframe([dict(sign=names[b["label"]], score=round(b["score"], 3)) for b in boxes])


if __name__ == "__main__":
    main()
