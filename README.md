# VN-Road-Sign-Detection

Vietnamese road-sign detection for CO3133 Deep Learning (VNTS, 52 classes), with a focus on **small signs**: about 67% of the test boxes are smaller than 32×32 px on the 640×640 input.

- **Model contribution:** a residual P3 refinement branch for YOLO26m (`vn_tsd/pipelines/yolo/refine.py`): depthwise 3×3, pointwise bottleneck, BatchNorm, and a learned scale initialized at 0.05.
- **Research question:** does refining the highest-resolution feature map improve small-sign AP (AP_small) at the same training budget, and does the effect survive Mosaic and geometric jitter?
- **Design:** a paired 2×2 factorial (refinement × online augmentation) over five shared seeds, on a split by scene.
- **References:** unmodified YOLO26m and Faster R-CNN ResNet-50 FPN, scored by the same pycocotools evaluator.
- **Finding:** refinement gives no gain. The paired change in test AP_small is −1.6 ± 3.8 points with augmentation and +0.6 ± 3.2 without (five seeds, 95% interval). The split matters far more: on the 24 common classes, AP of YOLO26m with augmentation is 63.5 on the earlier hash-based split and 40.8 on the split by scene.
- **Report:** [report/main.pdf](report/main.pdf) (Springer LNCS).
- **Results:** [results/scene/summary.md](results/scene/summary.md) and [per run](results/scene/runs.csv). The earlier runs on the hash-based split are in [results/summary.md](results/summary.md), with W&B run IDs in [results/runs.csv](results/runs.csv).
- **Reused code and results** are listed in [docs/REUSED_COMPONENTS.md](docs/REUSED_COMPONENTS.md).

## Organization

- `vn_tsd/data/`: shared offline preprocessing, online flags, and read-only cache validation.
- `vn_tsd/pipelines/yolo/`: training, optional P3 refinement, safe checkpoint loading, COCO evaluation, and prediction.
- `vn_tsd/pipelines/faster_rcnn/`: torchvision Faster R-CNN training and evaluation.
- `vn_tsd/eval/`: the pycocotools evaluator shared by both pipelines, including AP by object size.
- `configs/`: shared batches, class table, pipeline recipes, runtimes, and experiment overrides.
- `tools/`: command-line entry points; `tests/`: pytest unit and integration tests.
- `analysis/`, `demo/`, `notebooks/`: EDA, optional Streamlit viewer, and reproducible workflows.
- `results/`: collected metrics of every reported run.

Preserve shared class IDs and splits.

## Shared training rules (both pipelines)

These come from the team README on `main` and `configs/shared.yaml`. Change them only with the other pipeline team.

- W&B is mandatory for runs started by hand (the final Kaggle sessions log to files in `results/scene/` instead): team `HCMUT_DL`, project `BTL`. A key that cannot write there stops the run; there is no fallback entity.
- Run name on W&B: `{pipeline}_s{seed}_ep{epochs}_bs{batch_size}[_online]_{hash8}`, e.g. `yolo26m_s42_ep50_bs8_a1b2c3d4`. `_online` only when online preprocessing is on. YOLO variants (baseline/refine, online/offline) are W&B tags, not name tokens.
- Training ends with automatic test evaluation; `tools/run_eval` also runs it on its own.
- Seeds: search with 42; after locking the config, run 7, 21, 123, 2026 and report mean and standard deviation.
- Full training in one stage from pretrained weights, with learning-rate warmup. No freeze-then-unfreeze stages.
- Kaggle 2x T4, `torchrun --nproc_per_node=2` (DDP, NCCL), AMP. Train and eval batches are totals over both GPUs and identical in both pipelines; YOLO passes the total to Ultralytics unchanged.
- Early stopping patience 10, shared like the batch sizes.
- Best checkpoint: validation mAP50-95 after every epoch. Also report mAP50, mAP75, AR100.
- Horizontal flip stays off (mirror-pair sign classes). Online preprocessing never modifies the offline cache.

Training logs go through `vn_tsd/runtime/train_log.py` only. In-epoch bar: `[train] Epoch  1/50` with a `loss` postfix (main rank only). One line per epoch:

`[train] Epoch  1/50 | train_loss: 1.2346 | val_loss: 0.9877 | mAP50-95: 0.4100 | mAP50: 0.7200 | mAP75: 0.4500 | AR100: 0.5500 | lr: 5.00e-03`

An improved validation mAP50-95 appends `-> [BEST VAL mAP50-95: 0.4100]`; early stopping prints `[train] early stopping at epoch 10 (patience=10)`.

Run layout: `outputs/<pipeline>/<run_id>/` with `resolved_config.yaml`, `metrics.json`, `history.json`, `figures/`, `checkpoints/checkpoint_best.pt`, and `run.zip`.

## Install and verify

Use an isolated Python 3.10+ environment with a compatible torch/torchvision pair. Detection requires the exact Ultralytics and pycocotools versions in `pyproject.toml`.

```bash
python -m venv .venv
# Activate .venv (Windows: .venv\Scripts\activate)
python -m pip install -e ".[detect,dev]"
python -m pytest -q -m "not integration"
python -m pytest -q -m integration
```

Integration tests train actual baseline/refinement models on tiny synthetic CPU fixtures and reload checkpoints in a new interpreter. They require detection dependencies but no pretrained download or W&B access. These are functional checks, not accuracy benchmarks. Real two-T4 DDP, AMP, W&B connectivity, and five-seed measurements require the target environment.

## Data access

The original data are the [Vietnam Road Signs Dataset (VNTS)](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs) by the Data Palpating Team, licensed CC BY-SA 4.0; the processed cache is a derivative under the same licence. Copies used here:

- raw + processed: `zero001206/vn-traffic-sign-detection-preprocessed-data`
- processed only: `monoz259/dl-processed` (used by the notebooks; same files)

```bash
kaggle datasets download monoz259/dl-processed -p data --unzip    # -> data/processed
# or rebuild the cache from the raw images (data/raw/images, data/raw/labels)
python -m tools.run_preprocess --data-root data/raw
python -m analysis.eda --data-root data/processed
```

Preprocessing letterboxes to 640, drops boxes whose shorter side is below 8 px **in all splits**, assigns whole dHash scene clusters to one split, and adds crops of minority classes to train only. Result: 2,660 / 438 / 371 images. Test scores therefore do not cover signs below 8 px.

**Use the scene-level split.** Hashing did not separate the video sequences: in the published cache, 225 of the 371 test images (61%) show the same place as a training or validation image (SIFT + RANSAC, `results/split_audit_hash.json`). The final results use a split by scene, rebuilt from the same files (2,197 + 218 crops / 546 / 473 images; `results/split_audit_scene.json` finds no such pair):

```bash
python -m tools.scene_split build --cache data/processed --split configs/splits/scene_split.csv --output data/processed_scene
python -m tools.scene_split audit --cache data/processed_scene --output results/split_audit_scene.json
```

## Final results

20 YOLO26m and 6 Faster R-CNN runs on the scene-level split: [summary](results/scene/summary.md), [per run](results/scene/runs.csv), [report](report/main.pdf). P3 refinement does not improve small-sign AP (test, augmentation on: -1.6 ± 3.8 points, 95% interval, five seeds). The earlier runs on the hash-based split are in `results/runs.csv`; their scores are not comparable. The trained models are in the [`v2.0` release](#checkpoints).

`python tools/kaggle_final_runs.py --job yolo_a|yolo_b|yolo_c|frcnn` repeats the runs on Kaggle (2x T4), and `python -m tools.import_final_runs --sessions DIR` imports the downloaded outputs.

## Dataset and experiment recipe

Point `--data-root` at the **processed** cache containing `data.yaml`, `meta.json`, `images/{train,val,test}`, and matching `labels/` folders. Empty label files are valid negatives. Training checks all pairs, dimensions, boxes, class names, and cross-split byte duplicates. It copies the input into a writable `.dataset` beneath the run directory; framework cache writes never touch the source. Allow enough disk space for this copy.

YOLO defaults: publisher `yolo26m.pt`, full fine-tuning, 50 epochs maximum, AdamW with LR 0.0002, warmup 3 epochs, cosine decay, shared global training/evaluation batches 8/16, and patience 10. Best means **validation COCO mAP50-95**; additional metrics are mAP50, mAP75, AR100, AP_small, and AR100_small. Unsupported metrics are `null`, displayed as N/A.

The four overrides are `yolo_baseline_off`, `yolo_baseline_on`, `yolo_refine_off`, and `yolo_refine_on` under `configs/experiments/`. The notebook `factorial` mode runs seeds 42, 7, 21 for all four and seeds 123, 2026 for the two online-ON configurations only (16 runs); the paired 2x2 analysis uses the three complete seeds, and the online-ON configurations report five-seed mean and standard deviation. Refinement adds an identity-initialized residual convolution branch at P3. Online ON enables the configured Mosaic and geometric jitter; MixUp and HSV remain separately controlled. Flipping is prohibited for directional classes. RGB conversion, letterbox geometry, and normalization remain mandatory with online OFF. There are no implicit Albumentations transforms.

## Train

Use a fresh run directory for every experiment. Set `WANDB_API_KEY` through environment/Kaggle Secrets. Credentials never belong in YAML. Required tracking uses the CoreWeave API host `https://api.forge.coreweave.com`, entity `HCMUT_DL`, project `BTL`; only rank zero starts the run.

```bash
torchrun --standalone --nproc_per_node=2 -m tools.run_train --pipeline yolo26m --runtime configs/runtime/kaggle.yaml --data-root /path/to/processed --overrides configs/experiments/yolo_refine_on.yaml --run-dir outputs/yolo26m/refine_on_s42
```

`--run-dir` is required under torchrun. Workers derive one shared name from the launcher ID. Batch settings are global totals; do not multiply them by GPU count or change them independently of Faster R-CNN. Change seeds through an override YAML: search with 42, then repeat paired seeds 7, 21, 123, 2026 after freezing the design. `--online` / `--no-online` take precedence over YAML.

For an explicitly untracked, randomly initialized CPU check on a real cache:

```bash
python -m tools.run_train --pipeline yolo26m --runtime configs/runtime/cpu.yaml --data-root /path/to/processed --overrides configs/experiments/yolo_cpu_smoke.yaml --run-dir outputs/yolo26m/cpu_smoke
```

This still processes the supplied dataset; integration fixtures are faster. Set `runtime_cfg.yolo_pretrained` in an override to use an already downloaded publisher checkpoint. Fine-tuned team weights are rejected as ablation initialization.

Training automatically evaluates the validation-selected best checkpoint on test, logs the test metrics to the same W&B run, and then writes `run.zip`. The default comes from `configs/shared.yaml`. An explicit `eval.auto_eval_test: false` override can skip this step for a diagnostic run. Test scores never select checkpoints or control early stopping.

### Faster R-CNN

```bash
torchrun --standalone --nproc_per_node=2 -m tools.run_train --pipeline faster_rcnn --runtime configs/runtime/kaggle.yaml --data-root /path/to/processed --run-dir outputs/faster_rcnn/s42
python -m tools.run_eval --pipeline faster_rcnn --run-dir outputs/faster_rcnn/s42 --split test
```

It reports the same metrics through the same evaluator and the same score threshold (0.001), NMS IoU (0.5) and 100 detections per image as YOLO26m. The two `faster_rcnn_s42_ep20` runs on W&B predate this change and used a score threshold of 0.05; the checkpoint of the second one was re-evaluated at 0.001 (`results/faster_rcnn_s42_rescored.json`).

### Order of execution

1. `02_preprocess_offline` (or download the processed cache), then `01_data_analysis`.
2. `python -m tools.scene_split build ...` (see Data access): the split used for the final results.
3. `python tools/kaggle_final_runs.py --job ...`: 20 YOLO26m and 6 Faster R-CNN runs, latency and degraded-image tests.
4. `python -m tools.import_final_runs --sessions DIR`, then the commands in `report/README.md`.

Notebooks `03_train_faster_rcnn` and `04_train_yolo26m` hold the earlier experiment on the hash-based split.

## Checkpoints

Checkpoints are not committed; they are attached to the [`v2.0` release](https://github.com/taitrn/VN-Road-Sign-Detection/releases/tag/v2.0).

Scores in %, on the split by scene.

| File | Model | Best epoch | Val mAP50-95 | Test mAP50-95 | Test AP_small | SHA-256 |
|---|---|---|---|---|---|---|
| [`yolo26m_baseline_online_s42_scene.pt`](https://github.com/taitrn/VN-Road-Sign-Detection/releases/download/v2.0/yolo26m_baseline_online_s42_scene.pt) | YOLO26m + aug. | 38 | 40.8 | 36.8 | 34.5 | `f396f94e23d59957a99b746a73a8b335e2f4da44597badfe893be5e717fbb7cc` |
| [`yolo26m_p3refine_online_s42_scene.pt`](https://github.com/taitrn/VN-Road-Sign-Detection/releases/download/v2.0/yolo26m_p3refine_online_s42_scene.pt) | YOLO26m + aug. + P3 refine | 16 | 43.4 | 34.1 | 30.6 | `981e510f21a4e3199bd2c8d8eb08450907f74be8a06123b641595b00c2d29349` |
| [`faster_rcnn_online_s42_scene.pt`](https://github.com/taitrn/VN-Road-Sign-Detection/releases/download/v2.0/faster_rcnn_online_s42_scene.pt) | Faster R-CNN R50-FPN + aug. | 25 | 32.1 | 29.8 | 27.4 | `1705001192c3311cdab2f321a8f70c36230720bd5740f244db9bb0c77b21a9aa` |

```bash
gh release download v2.0 --repo taitrn/VN-Road-Sign-Detection --dir checkpoints
python -m tools.run_predict --checkpoint checkpoints/yolo26m_p3refine_online_s42_scene.pt --image /path/to/image.jpg --output outputs/prediction.json
# Faster R-CNN: evaluate on the test split (add --device cpu without a GPU)
mkdir -p outputs/frcnn_s42
python -m tools.run_eval --pipeline faster_rcnn --run-dir outputs/frcnn_s42 --checkpoint checkpoints/faster_rcnn_online_s42_scene.pt --data-root data/processed_scene --split test
```

All three were trained with seed 42 and online augmentation in the final runs (`results/scene/runs.csv`, commit `4299548`). Seed 42 is the first planned seed; the models were not chosen for their test score, and the report gives the mean over all seeds. The Faster R-CNN file holds the weights and configuration without the optimizer state. The Faster R-CNN scores were computed with mixed precision (FP16) on GPU, as in training; in FP32 or on CPU the same file gives 29.4 test mAP50-95 and 27.2 AP_small.

The YOLO26m weights are fine-tuned from Ultralytics YOLO26m (AGPL-3.0), the Faster R-CNN weights from torchvision (BSD-3-Clause), both on VNTS (CC BY-SA 4.0); those terms apply to them, not this repository's MIT licence. Load them with this repository's code, not with `YOLO(path)`. Every training run also exports its own `checkpoints/checkpoint_best.pt`.

The older [`v1.0-checkpoints` release](https://github.com/taitrn/VN-Road-Sign-Detection/releases/tag/v1.0-checkpoints) holds two seed-123 models of the earlier hash-based split; their scores are not comparable.

## Evaluate, predict, and hand off

```bash
python -m tools.run_eval --pipeline yolo26m --run-dir outputs/yolo26m/refine_on_s42 --split val --device cpu
python -m tools.run_eval --pipeline yolo26m --run-dir outputs/yolo26m/refine_on_s42 --split test --device cpu
python -m tools.run_predict --checkpoint outputs/yolo26m/refine_on_s42/checkpoints/checkpoint_best.pt --image /path/to/image.jpg --output outputs/prediction.json
python -m tools.pack_outputs --run-dir outputs/yolo26m/refine_on_s42
```

Evaluation verifies saved split/class identities; `--data-root` permits relocation without changing content. Standalone evaluation defaults to the saved `eval.split` (test). No protocol lock is required. `tools.lock_protocol --run-dir RUN --note "..."` remains available as an optional audit record; an existing lock must match the saved experiment. The supplied IPCV test set was previously exposed during tuning: disclose this limitation; a lock does not make it a blind holdout.

Predictions contain real model outputs in original-image pixel coordinates. The team inference checkpoint contains tensor state and primitive metadata, loaded with `weights_only=True`; it is not a native Ultralytics resume checkpoint. Use the same pinned package/code to reconstruct refinement. Native `best.pt`/`last.pt` are diagnostics; hand off `checkpoints/checkpoint_best.pt` selected by the shared COCO metric.

Run artifacts include resolved/effective configuration, provenance, dataset identities, epoch history, checkpoint, first augmented batch drawing, and validation/test metrics and predictions. Automatic test evaluation finishes before packaging; evaluation failure marks the run failed and prevents packaging. `run.zip` excludes the staged dataset, framework caches, W&B internals, and environment files. Repack after any later standalone evaluation. Preserve failed-run diagnostics and never overwrite an existing experiment.

Measure latency with `python -m tools.benchmark_yolo --checkpoint RUN/checkpoints/checkpoint_best.pt --image VALIDATION_IMAGE --device cuda --output RUN/latency.json`. Defaults are 20 warmup and 100 measured iterations with CUDA synchronization. Use identical precision and postprocessing for paired comparisons; record CPU and T4 results separately.

Cache identity and COCO interfaces follow the inspected MIT-licensed [IPCV reference repository](https://github.com/tuan8p/VN-Traffic-Sign-Detection/tree/d83fbdd5cd7a01a40de226ea741794b950bfd6e3). Historical reference scores are not results of this implementation. The P3 refinement is the individual model contribution under evaluation.

## Other tools

```bash
python -m tools.collect_results          # refresh results/ from W&B (read-only)
python -m tools.report_assets --data-root data/processed_scene --old-data-root data/processed   # report tables and figures
python -m tools.error_analysis --data-root data/processed_scene --runs-dir RUNS --runs RUN_A RUN_B   # needs predictions_test.json
python -m streamlit run demo/app.py      # optional viewer, needs .[demo]
```

Report measured results with seed, dataset/config hashes, stopping epoch, and software versions; do not claim gains from the CPU smoke tests.

## License

MIT
