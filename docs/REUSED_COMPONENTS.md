# Reused components

The assignment allows properly licensed and credited baseline code and asks that reused and modified parts be marked.
Everything not listed here was written for this project (CO3133).

## From our earlier course project (CO3057, Image Processing and Computer Vision)

Source: [tuan8p/VN-Traffic-Sign-Detection](https://github.com/tuan8p/VN-Traffic-Sign-Detection/tree/d83fbdd5cd7a01a40de226ea741794b950bfd6e3), commit `d83fbdd`, MIT.
Authors: Trần Anh Tài, Nguyễn Thanh Bình, Nguyễn Mạnh Tuấn, Trương Hiếu Quyền.

| Component | Status here |
|---|---|
| Repository scaffold: `vn_tsd/config`, `vn_tsd/runtime`, `vn_tsd/utils`, `configs/shared.yaml`, `configs/classes.csv` | modified |
| `vn_tsd/data/preprocess_offline.py`, `vn_tsd/data/helpers/`, `tools/run_preprocess.py` | reused unchanged except names and headers |
| `analysis/eda*.py`, `analysis/helpers/` | reused unchanged except names and headers |
| `vn_tsd/data/dataset_contract.py`, COCO evaluation interface | interface followed, reimplemented |
| Processed VNTS cache (2660 / 438 / 371 images) | same files; this is what the preprocessing code above produces |
| Five-seed Faster R-CNN and YOLO26m results | reference results only, always labelled CO3057 (`results/runs.csv`) |

## Written for this project

- `vn_tsd/pipelines/yolo/`: P3 refinement module (the model contribution), trainer, experiment matrix, evaluation.
- `vn_tsd/pipelines/faster_rcnn/`: Faster R-CNN training and evaluation.
- `vn_tsd/eval/`: shared pycocotools evaluator with AP by object size.
- `tools/collect_results.py`, `tools/error_analysis.py`, `tools/report_assets.py`, `tools/robustness.py`, `tools/leakage_check.py`, `tools/scene_split.py` (split by scene and its audit), `tools/kaggle_final_runs.py`, `tools/import_final_runs.py`, `tools/scene_sensitivity.py`, `demo/`, tests and notebooks 03-04.

## Data

[Vietnam Road Signs Dataset (VNTS)](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs), Data Palpating Team, CC BY-SA 4.0.
The processed images and the images in `report/Images/` are derivatives under the same licence.

## Third-party libraries

PyTorch and torchvision (BSD-3-Clause), Ultralytics YOLO26 code and weights (AGPL-3.0), pycocotools (BSD-2-Clause).
Ultralytics is installed as a dependency; its code is not copied into this repository.

## Licence notice for the CO3057 code

```
MIT License

Copyright (c) 2026 Nguyễn Mạnh Tuấn, Trương Hiếu Quyền

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
