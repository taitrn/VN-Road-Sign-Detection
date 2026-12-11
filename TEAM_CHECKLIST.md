# Workstreams

| Workstream | Files | Status |
|---|---|---|
| Data and EDA | `analysis/`, `vn_tsd/data/`, `tools/run_preprocess.py`, notebooks 01-02 | done (reused, see `docs/REUSED_COMPONENTS.md`) |
| YOLO26m and P3 refinement | `vn_tsd/pipelines/yolo/`, `tools/yolo_*.py`, notebook 04 | done (20 final runs) |
| Faster R-CNN | `vn_tsd/pipelines/faster_rcnn/`, notebook 03 | done |
| Shared evaluation and results | `vn_tsd/eval/`, `tools/run_eval.py`, `tools/collect_results.py`, `results/` | done (`results/scene/`) |
| Demo (optional) | `demo/`, notebook 05 | done |
| Report | `report/`, LNCS, English | done |

Shared rules (batch, early stopping, seeds, metrics, W&B naming) are in `README.md` and `configs/shared.yaml`. Changing them
affects both pipelines.
