"""Scene-level split of the processed cache: group frames of one recording, assign groups, rebuild, audit.

    python -m tools.scene_split group --cache data/processed --output configs/splits/scene_split.csv
    python -m tools.scene_split build --cache data/processed --split configs/splits/scene_split.csv --output data/processed_scene
    python -m tools.scene_split audit --cache data/processed_scene --output results/split_audit.json

Why: the hash-based split put neighbouring frames of one recording into different splits. File numbers do not identify
recordings either, because the source files were numbered in alphabetical order and recordings are interleaved.

group  Two frames are linked when they are visually the same scene (ImageNet ResNet-50 cosine >= 0.85 and normalized
       cross-correlation of 64x36 grey thumbnails >= 0.55) or are consecutive files with cosine >= 0.70. Connected
       components are scene groups. Groups are assigned to splits from label statistics only: every class stays in
       train, about 70/15/15 % of images and boxes, as many classes as possible in val and test. No model result is used.
build  Copies images and labels unchanged. An offline minority crop is kept only if its source frame is in train.
audit  Matches each val/test frame against its most similar frames in the other splits with SIFT and a RANSAC
       fundamental matrix. Many inliers mean the same physical place.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from vn_tsd.utils.io import save_json

SPLITS = ("train", "val", "test")
TARGET = np.array([0.70, 0.15, 0.15])
LARGE_GROUP = 250  # images; such a group cannot be a 15 % split and stays in train


def frames(cache: Path) -> dict[str, tuple[str, Path, Path]]:
    """stem -> (split, image, label) for every image, minority crops included."""
    return {p.stem: (s, p, cache / "labels" / s / f"{p.stem}.txt") for s in SPLITS for p in sorted((cache / "images" / s).glob("*.jpg"))}


def source_of(stem: str) -> str:
    """'0365_aug_42_2' was cut from frame '0365'."""
    return stem.split("_aug_")[0]


def components(count: int, edges) -> np.ndarray:
    parent = list(range(count))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in edges:
        a, b = find(int(a)), find(int(b))
        if a != b:
            parent[max(a, b)] = min(a, b)
    roots = [find(i) for i in range(count)]
    order = {r: i for i, (r, _) in enumerate(sorted(Counter(roots).items(), key=lambda t: (-t[1], t[0])))}
    return np.array([order[r] for r in roots])


def descriptors(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalized ResNet-50 features and standardized grey thumbnails, without the letterbox border."""
    import torch
    import torchvision
    from PIL import Image
    from tools.robustness import content_box

    model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()
    model.eval()
    mean, std = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]
    features, thumbs, batch = [], [], []
    with torch.inference_mode():
        for i, path in enumerate(paths):
            with Image.open(path) as image:
                pixels = np.asarray(image.convert("RGB"))
            y0, y1, x0, x1 = content_box(pixels)
            wide = x1 - x0 > y1 - y0
            content = Image.fromarray(pixels[y0:y1, x0:x1]).resize((320, 180) if wide else (180, 320))
            thumbs.append(np.asarray(content.convert("L").resize((64, 36)), np.float32).ravel())
            tensor = torch.from_numpy(np.asarray(content.resize((288, 160))).copy()).permute(2, 0, 1).float() / 255
            batch.append((tensor - mean) / std)
            if len(batch) == 32 or i == len(paths) - 1:
                features.append(torch.nn.functional.normalize(model(torch.stack(batch)), dim=1))
                batch = []
    thumbs = np.stack(thumbs)
    thumbs = (thumbs - thumbs.mean(1, keepdims=True)) / (thumbs.std(1, keepdims=True) + 1e-6) / thumbs.shape[1] ** 0.5
    return torch.cat(features).numpy(), thumbs


def assign(images: np.ndarray, boxes: np.ndarray, seed: int = 42, starts: int = 12, steps: int = 10000) -> np.ndarray:
    """Simulated annealing over group -> split. `boxes` is a group x class count matrix."""
    count, total = len(images), boxes.sum(0)
    spread = (boxes > 0).sum(0)
    locked = {i for i in range(count) if images[i] > LARGE_GROUP or ((boxes[i] > 0) & (spread == 1)).any()}
    free = [i for i in range(count) if i not in locked]

    def score(a):
        masks = [a == s for s in range(3)]
        c = [boxes[m].sum(0) for m in masks]
        share = np.array([[images[m].sum() / images.sum(), boxes[m].sum() / boxes.sum()] for m in masks])
        value = -30 * ((c[0] == 0) & (total > 0)).sum() - 80 * np.maximum(np.abs(share - TARGET[:, None]) - .02, 0).sum()
        value -= (c[0] / np.maximum(total, 1) < .3).sum() + (c[0] < 15).sum()
        value += 2 * min((c[1] >= 5).sum(), (c[2] >= 5).sum()) + (c[2] >= 5).sum() + .5 * (c[1] >= 5).sum()
        return value + .25 * min(masks[1].sum(), masks[2].sum())

    rng, best = np.random.default_rng(seed), (-1e9, None)
    for _ in range(starts):
        current = np.zeros(count, int)
        for i in free:
            current[i] = rng.choice(3, p=[.4, .3, .3])
        value, temperature = score(current), 4.0
        for _ in range(steps):
            trial = current.copy()
            trial[rng.choice(free)] = rng.integers(3)
            if rng.random() < .5:
                trial[rng.choice(free)] = rng.integers(3)
            new = score(trial)
            if new >= value or rng.random() < np.exp((new - value) / temperature):
                current, value = trial, new
            temperature = max(temperature * .9993, .02)
            if value > best[0]:
                best = (value, current.copy())
    return best[1]


def group(cache: Path, output: Path) -> None:
    items = {s: v for s, v in frames(cache).items() if "_aug_" not in s}
    stems = sorted(items)
    features, thumbs = descriptors([items[s][1] for s in stems])
    cosine, correlation = features @ features.T, thumbs @ thumbs.T
    a, b = np.where(np.triu((cosine >= .85) & (correlation >= .55), 1))
    edges = list(zip(a, b)) + [(i, i + 1) for i in range(len(stems) - 1) if cosine[i, i + 1] >= .70]
    groups = components(len(stems), edges)
    boxes = np.zeros((groups.max() + 1, 52), int)
    for g, stem in zip(groups, stems):
        for line in items[stem][2].read_text(encoding="utf-8").split("\n"):
            if line.strip():
                boxes[g, int(line.split()[0])] += 1
    split = assign(np.bincount(groups), boxes)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["stem", "scene", "split"])
        writer.writerows([stem, int(g), SPLITS[split[g]]] for stem, g in zip(stems, groups))
    print("scene groups", groups.max() + 1, {s: int((split == i).sum()) for i, s in enumerate(SPLITS)})


def read_split(path: Path) -> dict[str, tuple[int, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return {row["stem"]: (int(row["scene"]), row["split"]) for row in csv.DictReader(stream)}


def build(cache: Path, split_file: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    plan, dropped = read_split(split_file), 0
    items = frames(cache)
    if {s for s in items if "_aug_" not in s} != set(plan):
        raise ValueError("The split file does not cover exactly the frames of this cache")
    for s in SPLITS:
        (output / "images" / s).mkdir(parents=True)
        (output / "labels" / s).mkdir(parents=True)
    stats = {s: Counter() for s in SPLITS}
    for stem, (_, image, label) in items.items():
        split = plan[source_of(stem)][1]
        if "_aug_" in stem and split != "train":
            dropped += 1
            continue
        shutil.copyfile(image, output / "images" / split / image.name)
        lines = [line.strip() for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
        (output / "labels" / split / label.name).write_text("".join(f"{line}\n" for line in lines), encoding="utf-8", newline="\n")
        stats[split].update(n_images=1, n_boxes_out=len(lines), n_crops="_aug_" in stem)
    text = (cache / "data.yaml").read_text(encoding="utf-8").splitlines()
    (output / "data.yaml").write_text("\n".join(line for line in text if not line.startswith("path:")) + "\n", encoding="utf-8", newline="\n")
    save_json(dict(dataset_name="VN-Road-Sign-Detection, scene-level split", target_image_size=[640, 640], num_classes=52, min_box_px=8,
                   pad_value=114, split_file=split_file.as_posix(), dropped_minority_crops=dropped,
                   splits={s: dict(c) for s, c in stats.items()}), output / "meta.json")
    print({s: dict(c) for s, c in stats.items()}, "dropped crops", dropped)


def inliers(first, second) -> int:
    """Geometrically consistent one-to-one SIFT matches."""
    import cv2
    (p, d), (q, e) = first, second
    if d is None or e is None or len(d) < 8 or len(e) < 8:
        return 0
    matcher = cv2.BFMatcher()
    forward = {m[0].queryIdx: m[0].trainIdx for m in matcher.knnMatch(d, e, k=2) if len(m) == 2 and m[0].distance < .75 * m[1].distance}
    backward = {m.queryIdx: m.trainIdx for m in matcher.match(e, d)}
    pairs = [(i, j) for i, j in forward.items() if backward.get(j) == i]
    if len(pairs) < 8:
        return 0
    cv2.setRNGSeed(0)
    matrix, mask = cv2.findFundamentalMat(p[[i for i, _ in pairs]], q[[j for _, j in pairs]], cv2.FM_RANSAC, 2.0, .99)
    return 0 if matrix is None or mask is None else int(mask.sum())


def audit(cache: Path, output: Path, top: int = 4) -> dict:
    import cv2
    from PIL import Image
    from tools.robustness import content_box

    items = {s: v for s, v in frames(cache).items() if "_aug_" not in s}
    stems = sorted(items)
    features, _ = descriptors([items[s][1] for s in stems])
    sift, memo = cv2.SIFT_create(700), {}

    def keypoints(i):
        if i not in memo:
            with Image.open(items[stems[i]][1]) as image:
                pixels = np.asarray(image.convert("RGB"))
            y0, y1, x0, x1 = content_box(pixels)
            points, values = sift.detectAndCompute(cv2.cvtColor(pixels[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY), None)
            if values is not None:  # RootSIFT
                values = np.sqrt(values / (values.sum(1, keepdims=True) + 1e-6)).astype(np.float32)
            memo[i] = (np.float32([k.pt for k in points]), values)
        return memo[i]

    split = np.array([items[s][0] for s in stems])
    best, pairs = {}, []
    for name in ("val", "test"):
        others = np.where(split == "train")[0] if name == "val" else np.where(split != "test")[0]
        for i in np.where(split == name)[0]:
            near = others[np.argsort(-(features[others] @ features[i]), kind="stable")[:top]]
            found = [(inliers(keypoints(i), keypoints(j)), stems[i], stems[j]) for j in near]
            best[stems[i]] = (name, max(found)[0])
            pairs += found
    result = dict(method=f"SIFT + RANSAC against the {top} most similar frames of the other splits (test vs train+val, val vs train)",
                  splits={name: dict(images=sum(v[0] == name for v in best.values()),
                                     **{f"matches_at_least_{t}": sum(v[0] == name and v[1] >= t for v in best.values()) for t in (20, 30, 50, 100)})
                          for name in ("val", "test")},
                  strongest=[dict(inliers=n, images=[a, b]) for n, a, b in sorted(pairs, reverse=True)[:15]])
    save_json(result, output)
    print(json.dumps(result, indent=1))
    return result


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["group", "build", "audit"])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--split", type=Path, default=Path("configs/splits/scene_split.csv"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.command == "group":
        group(args.cache, args.output)
    elif args.command == "build":
        build(args.cache, args.split, args.output)
    else:
        audit(args.cache, args.output)


if __name__ == "__main__":
    main()
