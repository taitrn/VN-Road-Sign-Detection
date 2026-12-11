"""Final experiment on the scene-level split: one Kaggle session (2x T4) per job, no notebook state, no W&B key.

    python tools/kaggle_final_runs.py --job yolo_a            # inside Kaggle
    python tools/kaggle_final_runs.py --job yolo_a --dry-run  # anywhere: rebuild the split and validate every config

Fixed before any of these runs: the split (configs/splits/scene_split.csv), the run list below, 5 seeds for every
YOLO26m cell, 3 seeds for Faster R-CNN, robustness on every augmentation-ON YOLO26m checkpoint, latency and released
checkpoints from seed 42. A crashed run is retried once; a finished run is never repeated, whatever its score.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SPLIT_SHA256 = dict(train="37bc5f39c7c6ab65d10d013a2e6d6a034d8e2e52467419c66cd457810aceb98f",
                    val="4d4dc9355f5122ea347ec224d34bae4a7898b9bde1c74d2affa4faa5536b6d15",
                    test="b5609163032e89b9c6da3f2c79f1703b0f39d99829306affc5f4848ae89c1907")
YOLO_CELLS = ("yolo_baseline_on", "yolo_refine_on", "yolo_baseline_off", "yolo_refine_off")  # augmentation pair first


def yolo_runs(*seeds):
    return [(cell, seed) for seed in seeds for cell in YOLO_CELLS]


JOBS = dict(yolo_a=yolo_runs(42, 7), yolo_b=yolo_runs(21, 123), yolo_c=yolo_runs(2026),
            frcnn=[("frcnn_on", 42), ("frcnn_off", 42), ("frcnn_on", 7), ("frcnn_on", 21), ("frcnn_off", 7), ("frcnn_off", 21)])
TIMEOUT_MIN = dict(yolo=110, frcnn=170)
SESSION_HOURS = 11.3  # Kaggle stops a session at 12 h
START = time.time()


def say(*parts):
    print(f"[final {(time.time() - START) / 60:6.1f} min]", *parts, flush=True)


def sh(command, minutes=None):
    command = [str(c) for c in command]
    say(">>", " ".join(command))
    subprocess.run(command, check=True, cwd=REPO, timeout=minutes * 60 if minutes else None)


def retry(function, times=4):
    for attempt in range(1, times + 1):
        try:
            return function()
        except Exception as error:
            say("attempt", attempt, "failed:", type(error).__name__, str(error)[:300])
            if attempt == times:
                raise
            time.sleep(20 * attempt)


def overrides(name: str, seed: int, data: Path, weights: str | None, smoke: bool) -> dict:
    from vn_tsd.utils.io import load_yaml
    if name.startswith("yolo"):
        from vn_tsd.pipelines.yolo.kaggle import kaggle_settings
        cfg = load_yaml(REPO / f"configs/experiments/{name}.yaml")
        cfg.update(train=dict(require_wandb=False),
                   runtime_cfg=dict(kaggle_settings(mode="single")["runtime_overrides"], yolo_pretrained=str(weights)))
        if smoke:
            cfg["train"].update(epochs=1, close_mosaic=0)
    else:
        # Same epoch budget, patience and kinds of augmentation as YOLO26m; everything else is the pipeline default.
        cfg = dict(train=dict(require_wandb=False, epochs=1 if smoke else 50),
                   online_preprocess=dict(enabled=True, mosaic=True, jitter=0.1) if name == "frcnn_on" else dict(enabled=False))
    cfg.update(seed=seed, data=dict(root=str(data)))
    return cfg


def resolved(name: str, seed: int, data: Path, weights: str | None, smoke=False) -> dict:
    from vn_tsd.config.resolve import resolve_config
    yolo = name.startswith("yolo")
    cfg = resolve_config(f"configs/pipelines/{'yolo26m' if yolo else 'faster_rcnn'}.yaml", "configs/shared.yaml",
                         "configs/runtime/kaggle.yaml", overrides=overrides(name, seed, data, weights, smoke))
    if yolo:
        from vn_tsd.pipelines.yolo.config import validate_config
        cfg = validate_config(cfg)
    return cfg


def prepare_data(inputs: Path, work: Path) -> Path:
    """Copy the processed cache to local disk, rebuild the scene split, and check its identity."""
    from concurrent.futures import ThreadPoolExecutor
    from tools.scene_split import build
    from vn_tsd.data.dataset_contract import load_cache
    source = next(p.parent for p in sorted(inputs.rglob("data.yaml")) if (p.parent / "images/train").is_dir())
    local, scene = work / "processed", work / "scene"
    for folder in (local, scene):
        shutil.rmtree(folder, ignore_errors=True)
    files = [p for p in source.rglob("*") if p.is_file()]
    for folder in {local / p.relative_to(source).parent for p in files}:
        folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(32) as pool:
        list(pool.map(lambda p: shutil.copyfile(p, local / p.relative_to(source)), files))
    build(local, REPO / "configs/splits/scene_split.csv", scene)
    cache = load_cache({"data": {"root": str(scene), "class_table": "configs/classes.csv"}})
    found = {s: d["sha256"] for s, d in cache.identity["splits"].items()}
    if found != SPLIT_SHA256:
        raise RuntimeError(f"Unexpected split identity: {found}")
    say("split verified:", {s: (d["count"], d["annotations"]) for s, d in cache.identity["splits"].items()})
    return scene


def train(name: str, seed: int, tag: str, data: Path, weights, work: Path, smoke=False) -> tuple[Path, dict, float]:
    from vn_tsd.utils.io import save_yaml
    run, config = work / "out" / tag, work / f"{tag}.yaml"
    shutil.rmtree(run, ignore_errors=True)
    save_yaml(overrides(name, seed, data, weights, smoke), config)
    kind, started = ("yolo", "frcnn")[name.startswith("frcnn")], time.time()
    sh([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", "-m", "tools.run_train",
        "--pipeline", "yolo26m" if kind == "yolo" else "faster_rcnn", "--runtime", "configs/runtime/kaggle.yaml",
        "--data-root", data, "--overrides", config, "--run-dir", run], minutes=TIMEOUT_MIN[kind])
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    if kind == "frcnn":  # this pipeline logs only the four main validation metrics; add AP by size
        sh([sys.executable, "-m", "tools.run_eval", "--pipeline", "faster_rcnn", "--run-dir", run, "--split", "val",
            "--data-root", data, "--device", "cuda"], minutes=20)
        validated = json.loads((run / "eval_val.json").read_text(encoding="utf-8"))
        metrics.update(val={k: validated[k] for k in ("mAP50-95", "mAP50", "mAP75", "AR100")}, extended=validated["extended"])
    needed = [run / "checkpoints/checkpoint_best.pt", run / "history.json",
              run / ("predictions_test.json" if kind == "yolo" else "eval_test.json")]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing or not (metrics.get("test_extended") or {}).get("AP_small"):
        raise RuntimeError(f"Incomplete run {tag}: missing={missing} metrics={list(metrics)}")
    return run, metrics, (time.time() - started) / 60


def keep(run: Path, destination: Path) -> None:
    partial = destination.with_name(destination.name + ".part")
    shutil.rmtree(partial, ignore_errors=True)
    shutil.copytree(run, partial, ignore=shutil.ignore_patterns(".dataset", ".framework", "native", "wandb", "run.zip*", "*.zip", "checkpoint_last.pt"))
    shutil.rmtree(destination, ignore_errors=True)
    partial.rename(destination)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--job", choices=sorted(JOBS), required=True)
    p.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--work", type=Path, default=Path("/kaggle/tmp"))
    p.add_argument("--output", type=Path, default=Path("/kaggle/working"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    os.chdir(REPO)
    os.environ.update(YOLO_CONFIG_DIR=str(args.work / "framework"), MPLBACKEND="Agg", PYTHONUNBUFFERED="1", WANDB_MODE="disabled")
    args.work.mkdir(parents=True, exist_ok=True)
    plan, yolo = JOBS[args.job], args.job.startswith("yolo")
    runs_dir = args.output / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    state = dict(job=args.job, commit=commit, split=SPLIT_SHA256, plan=plan, runs=[], extras=[], finished=False)

    def save():
        (args.output / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    data = retry(lambda: prepare_data(args.inputs, args.work))
    if args.dry_run:
        weights = args.work / "yolo26m.pt"
        weights.touch()
        for name, seed in plan + [(plan[0][0], 42)]:
            cfg = resolved(name, seed, data, str(weights), smoke=False)
            say("config ok", name, seed, {k: cfg["train"].get(k) for k in ("epochs", "batch_size", "early_stopping_patience")},
                cfg["online_preprocess"]["enabled"], cfg["online_preprocess"]["mosaic"], (cfg["model"].get("refine") or {}).get("enabled"))
        return
    import torch
    if torch.cuda.device_count() != 2:
        raise RuntimeError(f"Two GPUs are required, found {torch.cuda.device_count()}")
    weights = None
    if yolo:
        from vn_tsd.pipelines.yolo.weights import OFFICIAL_YOLO26M_SHA256, acquire_pretrained
        weights = retry(lambda: acquire_pretrained(args.work / "yolo26m.pt", input_root=args.work / "none", cached_paths=(),
                                                   expected_sha256=OFFICIAL_YOLO26M_SHA256))["path"]

    # Gate: one real epoch through training, test evaluation and export. A failure stops the session early.
    run, _, minutes = train(("yolo_refine_on" if yolo else "frcnn_on"), 42, "smoke", data, weights, args.work, smoke=True)
    keep(run, args.work / "smoke_copy")
    shutil.rmtree(run)
    shutil.rmtree(args.work / "smoke_copy")
    state["smoke_minutes"] = round(minutes, 1)
    save()
    say("SMOKE_PASSED", round(minutes, 1), "min")

    for old in args.inputs.rglob("runs/*/metrics.json"):  # resume from an earlier session of the same job
        identity = old.parent / "final_run.json"
        if identity.is_file() and json.loads(identity.read_text())["split"] == SPLIT_SHA256 and not (runs_dir / old.parent.name).exists():
            shutil.copytree(old.parent, runs_dir / old.parent.name)
            say("resumed", old.parent.name)

    longest = {}
    for name, seed in plan:
        tag, kind = f"{name}_s{seed}", name.split("_")[0]
        if (runs_dir / tag / "final_run.json").is_file():
            state["runs"].append(dict(name=tag, status="resumed"))
            save()
            continue
        expected = longest.get(kind, 60 if kind == "yolo" else 90)
        if (time.time() - START) / 3600 + expected / 60 > SESSION_HOURS:
            state["runs"].append(dict(name=tag, status="skipped_time"))
            save()
            say("no time left for", tag)
            continue
        for attempt in (1, 2):
            try:
                run, metrics, minutes = train(name, seed, f"{tag}_a{attempt}", data, weights, args.work)
                record = dict(name=tag, status="completed", attempt=attempt, minutes=round(minutes, 1), commit=commit, split=SPLIT_SHA256,
                              best_epoch=metrics.get("best_epoch"), val=metrics.get("val"), val_ext=metrics.get("extended"),
                              test=metrics.get("test"), test_ext=metrics.get("test_extended"))
                (run / "final_run.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
                keep(run, runs_dir / tag)
                shutil.rmtree(run, ignore_errors=True)
                longest[kind] = max(longest.get(kind, 0), minutes)
                state["runs"].append(record)
                save()
                say("RUN_DONE", json.dumps({k: v for k, v in record.items() if k != "split"}))
                break
            except Exception:
                traceback.print_exc()
                state["runs"].append(dict(name=tag, status="failed", attempt=attempt, error=traceback.format_exc()[-1500:]))
                save()
                say("RUN_FAILED", tag, "attempt", attempt)
                time.sleep(30)

    def extra(label, function):
        if (time.time() - START) / 3600 > SESSION_HOURS:
            state["extras"].append(dict(name=label, status="skipped_time"))
        else:
            try:
                function()
                state["extras"].append(dict(name=label, status="completed"))
            except Exception:
                traceback.print_exc()
                state["extras"].append(dict(name=label, status="failed"))
        save()
        say("EXTRA", state["extras"][-1])

    if yolo:
        ready = [f"{name}_s{seed}" for name, seed in plan if name.endswith("_on") and (runs_dir / f"{name}_s{seed}").is_dir()]
        if ("yolo_refine_on", 42) in plan:
            image = sorted((data / "images/val").iterdir())[0]
            for repetition in range(3):
                for name in ("yolo_baseline_on", "yolo_refine_on"):
                    extra(f"latency_{name}_r{repetition}", lambda: sh(
                        [sys.executable, "-m", "tools.benchmark_yolo", "--checkpoint", runs_dir / f"{name}_s42/checkpoints/checkpoint_best.pt",
                         "--image", image, "--output", args.output / f"benchmark_{name}_s42_r{repetition}.json", "--device", "cuda"], minutes=15))
        for tag in ready:
            extra(f"robustness_{tag}", lambda: sh([sys.executable, "-m", "tools.robustness", "--data-root", data, "--runs-dir", runs_dir,
                                                   "--runs", tag, "--output", args.output / f"robustness_{tag}.json"], minutes=25))
    state["finished"] = True
    save()
    say("ALL_DONE", [(r["name"], r["status"]) for r in state["runs"]])


if __name__ == "__main__":
    main()
