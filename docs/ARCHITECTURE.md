# Architecture

```
raw VNTS (images + YOLO labels)
   -> tools.run_preprocess: tiny-box filter, dHash scene clusters, split, minority crops (train), letterbox 640
   -> data/processed (read-only cache, vn_tsd/data/dataset_contract.py)
        |- YOLO26m: baseline | + P3 refinement (vn_tsd/pipelines/yolo/refine.py)
        |- Faster R-CNN ResNet-50 FPN
   -> outputs/<pipeline>/<run>/ (config, history, checkpoint, test metrics, run.zip)
   -> vn_tsd/eval/coco_eval.py (pycocotools, shared) -> results/ (tools.collect_results)
   -> demo/ (optional)
```

Offline preprocessing is shared. Online augmentation applies only when `online_preprocess.enabled` is true.

## P3 refinement

`F' = F + alpha * B(F)`, where `F` is the 256-channel stride-8 neck output (node 16) that feeds both the P3 detection
head and the bottom-up path. `B` is depthwise 3x3 (256) -> 1x1 (64) -> 1x1 (256), with BatchNorm after every convolution and SiLU
after the first two. `alpha` is a learned scalar initialized at 0.05, so training starts close to the pretrained network.
