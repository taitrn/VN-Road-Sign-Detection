"""YOLO attempt discovery, post-training recovery, and paired factorial analysis."""
from __future__ import annotations

import copy
import json
import math
import pickle
import shutil
import statistics
import sys
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from vn_tsd.data.dataset_contract import REPO_ROOT, content_hash, file_hash, load_cache
from vn_tsd.utils.io import load_yaml, save_json
from vn_tsd.pipelines.yolo.progress import Progress, message, reported
from vn_tsd.pipelines.yolo.diagnostics import diagnostic_zip, run_logged, write_failure

EXPERIMENTS = ("yolo_baseline_off", "yolo_baseline_on", "yolo_refine_off", "yolo_refine_on")
ABLATION_SEEDS = (42, 7, 21)
FINAL_SEEDS = (42, 7, 21, 123, 2026)
ONLINE_EXPERIMENTS = ("yolo_baseline_on", "yolo_refine_on")


def factorial_pairs(seeds):
    """First three seeds run all four configurations; later seeds run only the online-ON pair.

    Seed-major order completes paired seed blocks first, which matters when a cohort spans sessions.
    """
    seeds = list(seeds)
    return ([(e, s) for s in seeds[:3] for e in EXPERIMENTS]
            + [(e, s) for s in seeds[3:] for e in ONLINE_EXPERIMENTS])


@reported("Resolve experiment matrix")
def prepare_matrix(data_root, pretrained, *, experiments=EXPERIMENTS, seeds=ABLATION_SEEDS,
                   runtime_overrides=None, pairs=None):
    """Resolve a cohort once, including data, weights, source, and dependency identities.

    `pairs` lists (experiment, seed) runs explicitly; by default every experiment runs every seed.
    """
    from vn_tsd.config.resolve import resolve_config
    from vn_tsd.pipelines.yolo.config import validate_config
    from vn_tsd.pipelines.yolo.train import provenance
    from vn_tsd.pipelines.yolo.tracking import tracking_settings
    if not experiments or len(set(experiments)) != len(experiments) or any(e not in EXPERIMENTS for e in experiments):
        raise ValueError("Choose distinct known factorial configurations")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Choose distinct experiment seeds")
    pretrained = Path(pretrained).resolve()
    if not pretrained.is_file():
        raise ValueError("Attach the publisher YOLO26m pretrained checkpoint")
    if pairs is None:
        pairs = [(experiment, seed) for experiment in experiments for seed in seeds]
    pairs = [tuple(pair) for pair in pairs]
    if (not pairs or len(set(pairs)) != len(pairs)
            or any(e not in experiments or s not in seeds for e, s in pairs)):
        raise ValueError("Planned runs must be distinct pairs of the chosen experiments and seeds")
    plan = []
    for experiment, seed in pairs:
        overrides = load_yaml(REPO_ROOT / f"configs/experiments/{experiment}.yaml")
        overrides.update(seed=seed, data=dict(root=str(Path(data_root).resolve())),
                         runtime_cfg=dict(runtime_overrides or {}, yolo_pretrained=str(pretrained)))
        cfg = validate_config(resolve_config(REPO_ROOT / "configs/pipelines/yolo26m.yaml",
                                             REPO_ROOT / "configs/shared.yaml",
                                             REPO_ROOT / "configs/runtime/kaggle.yaml", overrides))
        plan.append(dict(experiment=experiment, cfg=cfg, overrides=overrides))
    with Progress("Validate matrix dataset"):
        cache = load_cache(plan[0]["cfg"])
    message(f"Planned {len(plan)} runs: " + ", ".join(f"{p['experiment']} seed={p['cfg']['seed']}" for p in plan))
    source = provenance(plan[0]["cfg"])
    if source["git_commit"] == "unavailable" or source["git_status"]:
        raise ValueError("Official matrix requires a clean, identifiable source commit")
    cohort = dict(git_commit=source["git_commit"], source_sha256=source["source_sha256"],
                  versions=source["versions"], python=source["python"], pretrained_sha256=file_hash(pretrained),
                  class_map_sha256=cache.identity["class_map_sha256"],
                  splits={s: d["sha256"] for s, d in cache.identity["splits"].items()},
                  configurations={f"{p['experiment']}_s{p['cfg']['seed']}": config_identity(p["cfg"]) for p in plan},
                  tracking=tracking_settings(plan[0]["cfg"]),
                  prediction_policy=source["prediction_policy"], stopping_policy=source["stopping_policy"])
    return plan, cohort


def launch_matrix(plan, cohort, root, *, recover=True):
    """Execute the pinned matrix with fail-fast, verified-skip accounting."""
    counts = dict(completed=0, skipped=0, failed=0)
    with Progress("Experiment matrix", total=len(plan)) as progress:
        def report():
            done = sum(counts.values())
            progress.update(done)
            message(f"[Experiment matrix] completed={counts['completed']} skipped={counts['skipped']} "
                    f"failed={counts['failed']} remaining={len(plan)-done} total={len(plan)}")
        report()
        # Preserve fail-fast behavior; unprocessed runs remain pending.
        for index, item in enumerate(plan, 1):
            message(f"[Experiment matrix] run {index}/{len(plan)}: {item['experiment']} seed={item['cfg']['seed']}")
            try:
                outcome = _launch_item(item, cohort, root, recover=recover)
            except BaseException:
                counts["failed"] += 1
                report()
                raise
            counts[outcome] += 1
            report()
        return discover_runs(root)


def _launch_item(item, cohort, root, *, recover):
    """Execute a pinned plan; completed runs are verified and skipped, never overwritten."""
    from vn_tsd.pipelines.yolo.train import provenance
    from vn_tsd.pipelines.yolo.tracking import tracking_settings
    with Progress(f"Run {item['experiment']} seed={item['cfg']['seed']}"):
        cfg, experiment = item["cfg"], item["experiment"]
        current = provenance(cfg)
        if any(current[key] != cohort[key] for key in ("git_commit", "source_sha256", "versions", "python")) or current["git_status"]:
            raise ValueError("Source/dependencies changed during the experiment cohort")
        if tracking_settings(cfg) != cohort["tracking"]:
            raise ValueError("Tracking destination changed during the experiment cohort")
        # Re-check attached inputs before each launch, including content changes at the same path.
        with Progress("Verify cohort inputs"):
            cache = load_cache(cfg)
        if (file_hash(cfg["runtime_cfg"]["yolo_pretrained"]) != cohort["pretrained_sha256"]
                or {s: d["sha256"] for s, d in cache.identity["splits"].items()} != cohort["splits"]
                or cache.identity["class_map_sha256"] != cohort["class_map_sha256"]):
            raise ValueError("Dataset or pretrained weights changed during the cohort")
        identity = config_identity(cfg)
        if cohort["configurations"].get(f"{experiment}_s{cfg['seed']}") != identity:
            raise ValueError("Planned experiment configuration changed")
        matching = [r for r in discover_runs(root) if r.get("experiment") == experiment
                    and r.get("seed") == cfg["seed"] and r.get("config_identity") == identity
                    and r.get("cohort") == cohort]
        ready = [r for r in matching if r["state"] == "completed"]
        pending = [r for r in matching if r["state"] in ("awaiting_evaluation", "awaiting_export")]
        if len(ready) > 1 or (not ready and len(pending) > 1):
            raise ValueError("Duplicate successful/recoverable attempts; choose an attempt explicitly")
        if ready:
            message(f"Verified completed; skipping: {ready[0]['run_dir']}")
            return "skipped"
        if pending and recover:
            message(f"Recovering post-training artifacts: {pending[0]['run_dir']}")
            recover_run(pending[0]["run_dir"], data_root=cfg["data"]["root"], device="cuda")
            return "completed"
        run = claim_attempt(root, experiment, cfg, cohort)
        from vn_tsd.utils.io import save_yaml
        overrides_path = run.parent / "_overrides" / f"{run.name}.yaml"
        save_yaml(item["overrides"], overrides_path)
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                   "-m", "tools.run_train", "--pipeline", "yolo26m", "--runtime", str(REPO_ROOT / "configs/runtime/kaggle.yaml"),
                   "--overrides", str(overrides_path.resolve()), "--run-dir", str(run.resolve())]
        message(f"Launching: {experiment} seed={cfg['seed']} {run}")
        console = run.parent / "_logs" / f"{run.name}.log"
        try:
            run_logged(command, console, check=True, concise=True, label=f"Train {experiment} seed={cfg['seed']}")
            verified = inspect_run(run)
            if verified["state"] != "completed":
                raise RuntimeError(f"Training command exited without verified completion: {verified}")
            m = verified.get("metrics") or {}
            v_m = m.get("val") or {}
            e_m = m.get("extended") or {}
            t_m = m.get("test") or {}
            te_m = m.get("test_extended") or {}
            alpha_m = (m.get("refine_alpha") or {}).get("mean")
            alpha_part = f" | alpha={alpha_m:.5f}" if isinstance(alpha_m, (int, float)) else ""
            message(
                f"  [Result] {experiment} seed={cfg['seed']} | best_ep={m.get('best_epoch')} | "
                f"val mAP50-95={v_m.get('mAP50-95', 0.0):.4f} (AP_s={e_m.get('AP_small') or 0.0:.4f}) | "
                f"test mAP50-95={t_m.get('mAP50-95', 0.0):.4f} (AP_s={te_m.get('AP_small') or 0.0:.4f}){alpha_part}"
            )
        except BaseException:
            try:
                write_failure(run, "launcher")
                archive = run.parent / f"diagnostic_{run.name}.zip"
                if archive.exists():
                    archive = run.parent / f"diagnostic_{run.name}_{uuid.uuid4().hex[:6]}.zip"
                diagnostic_zip(archive, [run], [overrides_path, console])
            except Exception as diag_error:
                message(f"[Diagnostics] failed to archive failure evidence: {type(diag_error).__name__}: {diag_error}")
            raise
        return "completed"


def config_identity(cfg):
    """Ignore artifact locations/names, retaining experimental settings and seed."""
    value = copy.deepcopy(cfg)
    value.get("train", {}).pop("run_name", None)
    value.get("data", {}).pop("root", None)
    value.get("outputs", {}).pop("root", None)
    value.get("runtime_cfg", {}).pop("yolo_pretrained", None)
    return content_hash(value)


def record_cli_attempt(run, cfg, cache, effective, source):
    """Give direct CLI runs the same discoverable lifecycle as notebook attempts."""
    path = Path(run) / "experiment.json"
    if path.exists():
        if _json(path)["config_identity"] != config_identity(cfg):
            raise ValueError("Claimed experiment differs from the resolved training configuration")
        return
    comparison = copy.deepcopy(cfg)
    comparison.pop("seed", None)
    comparison["model"]["refine"]["enabled"] = False
    comparison["online_preprocess"]["enabled"] = False
    cohort = dict(git_commit=source["git_commit"], source_sha256=source["source_sha256"],
                  versions=source["versions"], python=source["python"],
                  pretrained_sha256=effective["initialization_sha256"],
                  class_map_sha256=cache.identity["class_map_sha256"],
                  splits={s: d["sha256"] for s, d in cache.identity["splits"].items()},
                  comparison_identity=config_identity(comparison),
                  prediction_policy=source["prediction_policy"], stopping_policy=source["stopping_policy"])
    experiment = f"yolo_{'refine' if cfg['model']['refine']['enabled'] else 'baseline'}_{'on' if cfg['online_preprocess']['enabled'] else 'off'}"
    save_json(dict(experiment=experiment, seed=cfg["seed"], cohort=cohort,
                   config_identity=config_identity(cfg)), path)


def claim_attempt(root, experiment, cfg, cohort):
    if experiment not in EXPERIMENTS:
        raise ValueError("Unknown YOLO experiment")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    while True:
        run = root / f"{experiment}_s{cfg['seed']}_{uuid.uuid4().hex[:8]}"
        try:
            run.mkdir()
            break
        except FileExistsError:
            continue
    save_json(dict(experiment=experiment, seed=cfg["seed"], config_identity=config_identity(cfg),
                   cohort=cohort, created_at_utc=datetime.now(timezone.utc).isoformat()), run / "experiment.json")
    return run


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@reported("Verify artifact archive")
def verify_export(run):
    run = Path(run)
    archive = run / "run.zip"
    checksum = (run / "run.zip.sha256").read_text(encoding="utf-8").split()[0]
    if file_hash(archive) != checksum:
        raise ValueError("Archive checksum mismatch")
    with zipfile.ZipFile(archive) as stream:
        if stream.testzip() is not None:
            raise ValueError("Corrupt archive")
        names = set(stream.namelist())
        for member in ("completion.json", "metrics.json", "checkpoints/checkpoint_best.pt"):
            if member not in names or stream.read(member) != (run / member).read_bytes():
                raise ValueError("Archive is missing or differs from a required handoff artifact")


@reported("Inspect run artifacts")
def inspect_run(run):
    """Never infer success from a directory name or checkpoint existence alone."""
    run = Path(run)
    result = dict(run_dir=str(run), state="interrupted", reason=None)
    try:
        if (run / "experiment.json").is_file():
            result.update(_json(run / "experiment.json"))
        else:
            result.update(state="historical_unverified", reason="No experiment/cohort record")
            return result
        marker = run / "training_complete.json"
        if not marker.is_file():
            result["state"] = "failed" if (run / "failure.json").exists() else "interrupted"
            return result
        trained = _json(marker)
        checkpoint = run / "checkpoints/checkpoint_best.pt"
        if file_hash(checkpoint) != trained["checkpoint_sha256"]:
            raise ValueError("Training checkpoint identity mismatch")
        cfg = load_yaml(run / "resolved_config.yaml")
        if content_hash(cfg) != trained["config_sha256"] or config_identity(cfg) != result["config_identity"]:
            raise ValueError("Saved configuration identity mismatch")
        from vn_tsd.pipelines.yolo.model import load_checkpoint
        with Progress(f"Checkpoint verification {run.name}"):
            model, metadata = load_checkpoint(checkpoint)
        del model
        if metadata["config_sha256"] != trained["config_sha256"] or metadata["best_epoch"] != trained["best_epoch"]:
            raise ValueError("Checkpoint metadata differs from training completion")
        result["state"] = "awaiting_evaluation"
        if not (run / "completion.json").is_file():
            return result
        completed = _json(run / "completion.json")
        required = {"metrics.json", "resolved_config.yaml", "dataset_identity.json", "provenance.json",
                    "training_complete.json", "checkpoints/checkpoint_best.pt", "metrics_val.json", "predictions_val.json"}
        if cfg["eval"]["auto_eval_test"]:
            required.update({"metrics_test.json", "predictions_test.json"})
        if not required.issubset(completed["artifacts"]):
            raise ValueError("Incomplete completion artifact manifest")
        for name, digest in completed["artifacts"].items():
            path = (run / name).resolve()
            if not path.is_relative_to(run.resolve()):
                raise ValueError("Completion artifact escapes run directory")
            if not path.is_file() or file_hash(path) != digest:
                if name.startswith(("metrics", "predictions", "handoff_manifest", "evaluation_provenance")):
                    result.update(state="awaiting_evaluation", reason=f"Missing or altered evaluation artifact: {name}")
                    return result
                raise ValueError(f"Completion artifact differs: {name}")
        metrics = _json(run / "metrics.json")
        if metrics["status"] != "completed" or (cfg["eval"]["auto_eval_test"] and metrics.get("test_status") != "completed"):
            raise ValueError("Incomplete metric status")
        from vn_tsd.pipelines.yolo.predict import PREDICTION_POLICY
        if completed["prediction_policy"] != PREDICTION_POLICY:
            raise ValueError("Prediction policy differs; re-evaluation required")
        if metrics["checkpoint_sha256"] != trained["checkpoint_sha256"]:
            raise ValueError("Metric/checkpoint identity mismatch")
        evaluation = _json(run / "evaluation_provenance.json")
        result.update(metrics=metrics, state="completed",
                      evaluation_identity={key: evaluation[key] for key in
                                           ("git_commit", "source_sha256", "versions", "prediction_policy")})
        if cfg.get("outputs", {}).get("zip_after_train", True):
            try:
                verify_export(run)
            except (OSError, ValueError, zipfile.BadZipFile, IndexError, KeyError) as error:
                result.update(state="awaiting_export", reason=str(error))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError, pickle.UnpicklingError, zipfile.BadZipFile) as error:
        result.update(state="invalid", reason=f"{type(error).__name__}: {error}")
    return result


_DISCOVER_MEMO: dict[tuple[str, tuple[tuple[str, int, int], ...]], dict] = {}


def _run_stat_signature(path: Path) -> tuple[tuple[str, int, int], ...] | None:
    tracked = ("completion.json", "metrics.json", "resolved_config.yaml", "checkpoints/checkpoint_best.pt", "run.zip", "run.zip.sha256")
    sig = []
    try:
        for rel in tracked:
            p = path / rel
            if not p.is_file():
                return None
            st = p.stat()
            sig.append((rel, st.st_size, st.st_mtime_ns))
        if (path / "failure.json").exists():
            return None
        return tuple(sig)
    except OSError:
        return None


def discover_runs(root):
    root = Path(root)
    if not root.exists():
        return []
    candidates = [path for path in sorted(root.iterdir())
                  if path.is_dir() and not path.name.startswith("_")
                  and any((path / name).exists() for name in
                          ("experiment.json", "resolved_config.yaml", "metrics.json", "failure.json"))]
    results = []
    for path in candidates:
        sig = _run_stat_signature(path)
        key = (str(path.resolve()), sig) if sig is not None else None
        if key is not None and key in _DISCOVER_MEMO:
            results.append(copy.deepcopy(_DISCOVER_MEMO[key]))
            continue
        inspected = inspect_run(path)
        if key is not None and inspected.get("state") == "completed":
            _DISCOVER_MEMO[key] = copy.deepcopy(inspected)
        results.append(inspected)
    return results


@reported("Post-training evaluation and handoff")
def complete_run(pipeline, trained, cache, tracking=None, *, device=None, val_result=None):
    """Evaluate a finished training attempt, write integrity records, then export.

    `val_result` is the validation measurement of the selected epoch, already computed during
    training; reusing it avoids scoring the same weights on val twice. Recovery passes None.
    """
    from vn_tsd.pipelines.yolo.predict import PREDICTION_POLICY
    from vn_tsd.pipelines.yolo.train import provenance
    run, cfg = Path(pipeline.run_dir), pipeline.cfg
    checkpoint = run / "checkpoints/checkpoint_best.pt"
    if file_hash(checkpoint) != trained["checkpoint_sha256"] or content_hash(cfg) != trained["config_sha256"]:
        raise ValueError("Training completion no longer matches the checkpoint/configuration")
    use_cache_kw = True
    if val_result is not None:
        result = copy.deepcopy(val_result)
        result.update(checkpoint_sha256=trained["checkpoint_sha256"],
                      source=f"validation of selected epoch {trained['best_epoch']} during training")
        save_json(result.pop("predictions"), run / "predictions_val.json")
        save_json(result, run / "metrics_val.json")
    else:
        try:
            result = pipeline.evaluate("val", data_root=cache.root, device=device, cache=cache)
        except TypeError:
            use_cache_kw = False
            result = pipeline.evaluate("val", data_root=cache.root, device=device)
    metrics = dict(status="finalizing", pipeline="yolo26m", primary_metric="mAP50-95",
                   best_epoch=trained["best_epoch"], val=result["metrics"], extended=result["extended"],
                   lowest_ap_classes=result.get("lowest_ap_classes", []),
                   checkpoint_sha256=trained["checkpoint_sha256"],
                   initialization="publisher-pretrained" if cfg["model"]["pretrained"] else "random-smoke",
                   test_status="not_run", successful_updates=trained["successful_updates"],
                   amp_skipped_updates=trained["amp_skipped_updates"])
    history_path = run / "history.json"
    if history_path.is_file():
        history_rows = _json(history_path)
        if isinstance(history_rows, list):
            best_row = next((r for r in history_rows if r.get("epoch") == trained["best_epoch"]), None)
            chosen = best_row if (best_row and best_row.get("refine_alpha")) else next(
                (r for r in reversed(history_rows) if r.get("refine_alpha")), None
            )
            if chosen and chosen.get("refine_alpha"):
                metrics["refine_alpha"] = chosen["refine_alpha"]
    save_json(metrics, run / "metrics.json")
    if cfg["eval"]["auto_eval_test"]:
        metrics["test_status"] = "running"
        save_json(metrics, run / "metrics.json")
        if use_cache_kw:
            tested = pipeline.evaluate("test", data_root=cache.root, device=device, cache=cache)
        else:
            tested = pipeline.evaluate("test", data_root=cache.root, device=device)
        metrics.update(test_status="completed", test=tested["metrics"], test_extended=tested["extended"],
                       test_lowest_ap_classes=tested.get("lowest_ap_classes", []))
        if tracking is not None:
            tracking.log_evaluation("test", tested)
    save_json(provenance(cfg), run / "evaluation_provenance.json")
    save_json(dict(pipeline="yolo26m", seed=cfg["seed"], best_epoch=trained["best_epoch"],
                   config_sha256=trained["config_sha256"], checkpoint_sha256=trained["checkpoint_sha256"],
                   class_map_sha256=cache.identity["class_map_sha256"],
                   split_hashes={s: d["sha256"] for s, d in cache.identity["splits"].items()},
                   prediction_coordinates="original-image pixel xyxy", prediction_policy=PREDICTION_POLICY,
                   checkpoint_schema="vn-tsd-yolo-inference-v1", supports_training_resume=False,
                   initialization=metrics["initialization"]), run / "handoff_manifest.json")
    (run / "README_inference.md").write_text(
        "# Inference handoff\n\nInstall the matching source with `python -m pip install -e \".[detect]\"`. "
        "Use `python -m tools.run_predict --checkpoint RUN/checkpoints/checkpoint_best.pt --image IMAGE --output predictions.json`. "
        "Boxes use original-image pixel xyxy and zero-based class IDs. Use the safe team loader, not native YOLO(checkpoint). "
        "This is an inference checkpoint; training resume is unsupported. Validation selects checkpoints; test is reporting-only. "
        "See configuration, provenance, identity, and metrics files for evidence. Smoke runs establish no accuracy gain.\n",
        encoding="utf-8")
    metrics["status"] = "completed"
    save_json(metrics, run / "metrics.json")
    required = ["metrics.json", "resolved_config.yaml", "dataset_identity.json", "provenance.json",
                "evaluation_provenance.json", "training_complete.json", "handoff_manifest.json",
                "checkpoints/checkpoint_best.pt", "metrics_val.json", "predictions_val.json"]
    if (run / "experiment.json").is_file():
        required.append("experiment.json")
    if (run / "run_meta.json").is_file():
        required.append("run_meta.json")
    if cfg["eval"]["auto_eval_test"]:
        required += ["metrics_test.json", "predictions_test.json"]
    save_json(dict(schema="yolo-completion-v1", prediction_policy=PREDICTION_POLICY,
                   artifacts={name: file_hash(run / name) for name in required}), run / "completion.json")
    if tracking is not None:
        tracking.finish(True)
    if cfg.get("outputs", {}).get("zip_after_train", True):
        from vn_tsd.runtime.pack import zip_run_dir
        with Progress("Package run artifacts"):
            zip_run_dir(run)
    return metrics


@reported("Recover post-training artifacts")
def recover_run(run, *, data_root=None, device="cpu"):
    """Recover evaluation/export only. Incomplete training requires a fresh attempt."""
    from vn_tsd.pipelines.yolo.train import YOLOPipeline
    run = Path(run)
    state = inspect_run(run)
    if state["state"] == "completed":
        return state
    if state["state"] not in ("awaiting_evaluation", "awaiting_export"):
        raise ValueError(f"Cannot recover {state['state']} run: {state.get('reason')}; training resume is unsupported")
    # Preserve replaced evaluation/export evidence outside the newly packaged run.
    backup = run.parent / "_recovery_history" / run.name / uuid.uuid4().hex
    replaced = ("metrics.json", "metrics_val.json", "metrics_test.json", "predictions_val.json",
                "predictions_test.json", "completion.json", "evaluation_provenance.json",
                "handoff_manifest.json", "README_inference.md", "recovery.json", "run.zip", "run.zip.sha256")
    for name in replaced:
        if (run / name).is_file():
            backup.mkdir(parents=True, exist_ok=True)
            shutil.copy2(run / name, backup / name)
    failure = run / "failure.json"
    if failure.exists():
        failure.rename(run / f"failure_previous_{uuid.uuid4().hex[:8]}.json")
    try:
        if state["state"] == "awaiting_export":
            from vn_tsd.runtime.pack import zip_run_dir
            with Progress("Package run artifacts"):
                zip_run_dir(run)
        else:
            cfg = load_yaml(run / "resolved_config.yaml")
            data_cfg = copy.deepcopy(cfg)
            if data_root is not None:
                data_cfg["data"]["root"] = str(data_root)
            cache = load_cache(data_cfg)
            identity = _json(run / "dataset_identity.json")
            if (cache.identity["class_map_sha256"] != identity["class_map_sha256"]
                    or {s: d["sha256"] for s, d in cache.identity["splits"].items()}
                    != {s: d["sha256"] for s, d in identity["splits"].items()}):
                raise ValueError("Recovery dataset differs from the training identity")
            pipeline = YOLOPipeline(cfg, run)
            complete_run(pipeline, _json(run / "training_complete.json"), cache, device=device)
        save_json(dict(status="completed", recovered_at_utc=datetime.now(timezone.utc).isoformat(),
                       previous_state=state["state"], previous_artifacts=str(backup),
                       wandb_backfill=False), run / "recovery.json")
    except Exception as error:
        save_json(dict(status="failed", phase="post_training_recovery", error=type(error).__name__), failure)
        raise
    result = inspect_run(run)
    if result["state"] != "completed":
        raise RuntimeError(f"Recovery verification failed: {result}")
    return result


def factorial_summary(runs, *, metric="mAP50-95", seeds=ABLATION_SEEDS):
    """Analyze validation only, with complete matched seeds and cohort isolation."""
    selected = [r for r in runs if r["state"] in ("completed", "awaiting_export") and r.get("seed") in seeds]
    cohorts = {content_hash(r["cohort"]) for r in selected}
    if len(cohorts) > 1:
        raise ValueError("Cannot aggregate incompatible experiment cohorts")
    if len({content_hash(r.get("evaluation_identity")) for r in selected}) > 1:
        raise ValueError("Cannot aggregate incompatible evaluation revisions; re-evaluate consistently")
    values = {}
    for run in selected:
        key = (run["experiment"], run["seed"])
        if key in values:
            raise ValueError(f"Duplicate successful experiment {key}; select one attempt explicitly")
        metrics = run["metrics"]
        value = metrics.get("val", {}).get(metric, metrics.get("extended", {}).get(metric))
        if value is not None and (isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError("Expected a finite validation metric fraction or null")
        values[key] = value
    missing = [dict(experiment=e, seed=s) for e in EXPERIMENTS for s in seeds if values.get((e, s)) is None]
    complete = [s for s in seeds if all(values.get((e, s)) is not None for e in EXPERIMENTS)]
    paired = []
    for seed in complete:
        b0, b1, a0, a1 = [values[e, seed] for e in EXPERIMENTS]
        paired.append(dict(seed=seed, refinement_off=a0-b0, refinement_on=a1-b1,
                           augmentation_baseline=b1-b0, augmentation_refined=a1-a0,
                           refinement=((a0-b0)+(a1-b1))/2,
                           augmentation=((b1-b0)+(a1-a0))/2, interaction=(a1-b1)-(a0-b0)))
    def summary(numbers):
        return dict(n=len(numbers), mean=statistics.mean(numbers) if numbers else None,
                    sample_std=statistics.stdev(numbers) if len(numbers) > 1 else None)
    return dict(metric=metric, split="val", complete_seeds=complete, missing=missing, paired=paired,
                configurations={e: summary([values[e, s] for s in seeds if values.get((e, s)) is not None]) for e in EXPERIMENTS},
                effects={key: summary([row[key] for row in paired]) for key in
                         ("refinement", "augmentation", "interaction", "refinement_off", "refinement_on",
                          "augmentation_baseline", "augmentation_refined")},
                limitation="Descriptive paired estimates; three seeds do not establish statistical significance")
