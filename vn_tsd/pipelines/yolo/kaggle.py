"""Fresh-session orchestration for the official notebook; training stays in the CLI."""
from __future__ import annotations

import copy
import importlib.metadata
import json
import os
import platform
import shutil
import statistics
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

from vn_tsd.config.resolve import resolve_config
from vn_tsd.data.dataset_contract import ProcessedCache, content_hash, file_hash, load_cache
from vn_tsd.pipelines.yolo.experiments import (
    EXPERIMENTS, claim_attempt, discover_runs, factorial_summary, inspect_run,
    launch_matrix, prepare_matrix, recover_run, verify_export,
)
from vn_tsd.utils.io import load_yaml, save_json, save_yaml
from vn_tsd.pipelines.yolo.progress import Progress, message, reported, run_streamed
from vn_tsd.pipelines.yolo.diagnostics import diagnostic_zip, run_logged, write_failure

SMOKE_MODES = ("smoke", "diagnostic_smoke")
MODES = ("preflight", "smoke", "diagnostic_smoke", "single", "factorial", "final_seeds", "recover", "evaluate", "benchmark")
TRAINING_MODES = ("smoke", "diagnostic_smoke", "single", "factorial", "final_seeds")
METRICS = ("mAP50-95", "mAP50", "mAP75", "AR100", "AP_small", "AR100_small")


def run_contract_tests(repo):
    """Keep notebook W&B credentials and endpoint overrides out of fixture tests."""
    environment = {key: value for key, value in os.environ.items() if not key.startswith("WANDB_")}
    run_streamed([sys.executable, "-m", "pytest", "-q", "-m", "not integration"],
                 cwd=repo, env=environment, check=True, label="Pytest contracts")


@reported("GPU environment verification")
def runtime_report(*, require_two_t4=True):
    """Verify imports and CPU torchvision operators before expensive setup."""
    try:
        import torch
        import torchvision
    except (ImportError, RuntimeError, OSError) as error:
        raise RuntimeError("torch/torchvision could not import. Complete dependency installation and select a compatible Kaggle CUDA image") from error
    import numpy
    import PIL.Image
    import yaml
    import pycocotools.coco
    import wandb
    import pytest
    from vn_tsd.pipelines.yolo.model import check_version
    check_version()
    try:
        torchvision.ops.nms(torch.tensor([[0., 0., 1., 1.]]), torch.ones(1), .5)
    except (RuntimeError, ImportError) as error:
        raise RuntimeError("torch/torchvision operators are incompatible; select a compatible Kaggle CUDA image") from error
    gpu_count = torch.cuda.device_count()
    gpus = []
    for index in range(gpu_count):
        free, total = torch.cuda.mem_get_info(index)
        gpus.append(dict(index=index, name=torch.cuda.get_device_name(index),
                         free_bytes=free, total_bytes=total))
    result = dict(python=platform.python_version(), cuda=torch.version.cuda,
                  cuda_available=torch.cuda.is_available(), gpu_count=gpu_count, gpus=gpus,
                  nccl_available=torch.distributed.is_nccl_available(),
                  versions={name: importlib.metadata.version(name) for name in
                            ("torch", "torchvision", "ultralytics", "numpy", "Pillow", "PyYAML", "pycocotools", "wandb", "pytest")})
    if require_two_t4 and (not result["cuda_available"] or gpu_count != 2
                           or not all("T4" in gpu["name"] for gpu in gpus)
                           or not result["nccl_available"]):
        raise RuntimeError("Select Kaggle Notebook Settings → Accelerator → GPU T4 x2, then restart the session. "
                           f"Detected CUDA={result['cuda_available']}, GPUs={[g['name'] for g in gpus]}, "
                           f"NCCL={result['nccl_available']}")
    return result


@reported("Dataset discovery")
def discover_dataset(preferred, input_root, cfg):
    """Validate the configured cache, or require one unambiguous compatible Input."""
    def read(path):
        selected = copy.deepcopy(cfg)
        selected.setdefault("data", {})["root"] = str(path)
        with Progress(f"Validate dataset {path}"):
            cache = load_cache(selected)
        message("[dataset] " + ", ".join(f"{s}: {d['count']} images/{d['annotations']} boxes" for s, d in cache.identity["splits"].items()))
        return cache
    preferred = Path(preferred).expanduser().resolve()
    if preferred.exists():
        try:
            return read(preferred)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"Configured DATA_ROOT is not a compatible processed cache: {preferred}. "
                             "Check data.yaml, meta.json, and images/labels for train/val/test") from error
    candidates, rejected = [], []
    root = Path(input_root)
    for metadata in sorted(root.rglob("meta.json")) if root.is_dir() else []:
        directory = metadata.parent
        if not (directory / "data.yaml").is_file():
            continue
        try:
            candidates.append(read(directory))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            rejected.append(str(directory))
    if len(candidates) > 1:
        raise ValueError("Multiple compatible processed datasets found; set DATA_ROOT explicitly: "
                         + ", ".join(str(cache.root) for cache in candidates))
    if not candidates:
        raise FileNotFoundError("Attach the processed dataset with Kaggle Add Input (monoz259/dl-processed), "
                                "then set DATA_ROOT to its processed directory. "
                                f"No compatible cache found under {input_root}; rejected={rejected}")
    return candidates[0]


@reported("W&B preflight")
def configure_tracking(cfg, secret_name, *, enabled=True):
    from vn_tsd.pipelines.yolo.tracking import tracking_preflight
    if not enabled:
        return dict(status="skipped", reason="Explicitly disabled for a non-training workflow")
    if not os.environ.get("WANDB_API_KEY", "").strip():
        try:
            from kaggle_secrets import UserSecretsClient
            key = UserSecretsClient().get_secret(secret_name).strip()
            if not key:
                raise ValueError("Empty secret")
            os.environ["WANDB_API_KEY"] = key
        except Exception:
            raise RuntimeError("Add WANDB_API_KEY in Kaggle Secrets and grant this notebook access, "
                               "or supply it through the environment. Secret contents were not logged") from None
    return dict(status="completed", authenticated=True, project_write_permission="checked by rank-zero run initialization",
                settings=tracking_preflight(cfg))


@reported("Artifact export")
def export_bundle(destination, runs, reports):
    """Copy verified artifacts into a new bundle; never overwrite previous exports."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"yolo_{uuid.uuid4().hex}"
    target.mkdir()
    manifest = {}
    def copy_file(source, relative):
        source = Path(source)
        if not source.is_file() or source.is_symlink():
            raise ValueError(f"Export source must be a regular file: {source}")
        output = target / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        before = file_hash(source)
        shutil.copy2(source, output)
        if file_hash(output) != before or file_hash(source) != before:
            raise ValueError(f"Export identity changed during copy: {source}")
        manifest[relative] = dict(sha256=before, bytes=output.stat().st_size)
        message(f"[Artifact export] copied {relative} ({output.stat().st_size} bytes)")
    for run_index, record in enumerate(runs):
        if record.get("purpose") == "smoke":
            continue
        run = Path(record["run_dir"])
        current = inspect_run(run)
        if current["state"] != "completed":
            raise ValueError(f"Cannot export an unverified run: {run}")
        verify_export(run)
        for name in ("run.zip", "run.zip.sha256", "resolved_config.yaml", "history.json", "metrics.json",
                     "metrics_val.json", "metrics_test.json", "provenance.json", "evaluation_provenance.json",
                     "dataset_identity.json", "effective_config.json", "handoff_manifest.json"):
            if (run / name).is_file():
                copy_file(run / name, f"runs/{run_index:03}_{run.name}/{name}")
    for index, report in enumerate(reports):
        report = Path(report)
        if report.is_file():
            copy_file(report, f"reports/{index:03}_{report.name}")
    save_json(dict(schema="yolo-kaggle-export-v1", files=manifest), target / "manifest.json")
    (target / "manifest.json.sha256").write_text(f"{file_hash(target / 'manifest.json')}  manifest.json\n", encoding="utf-8")
    return target


class KaggleWorkflow:
    """Keep notebook state explicit while delegating model, train, and eval behavior."""
    def __init__(self, settings, source, environment):
        self.settings = copy.deepcopy(settings)
        self.source, self.environment = source, environment
        self.repo = Path(settings["repo"]).resolve()
        self.mode = settings["mode"]
        if self.mode not in MODES:
            raise ValueError(f"Choose an execution mode from {MODES}")
        if self.mode in TRAINING_MODES and not settings["check_wandb"]:
            raise ValueError("Training requires the shared online W&B protocol")
        if self.mode == "evaluate" and (not settings["eval_splits"]
                                       or len(set(settings["eval_splits"])) != len(settings["eval_splits"])
                                       or any(split not in ("val", "test") for split in settings["eval_splits"])):
            raise ValueError("Evaluation mode requires distinct val and/or test splits")
        self.session = self.repo / "outputs/_notebook" / uuid.uuid4().hex
        self.session.mkdir(parents=True)
        self.root = self.repo / "outputs/yolo26m"
        self.base_cfg = resolve_config(self.repo / "configs/pipelines/yolo26m.yaml", self.repo / "configs/shared.yaml",
                                       self.repo / "configs/runtime/kaggle.yaml",
                                       overrides=dict(runtime_cfg=settings["runtime_overrides"]))
        self.steps = dict(source="completed", dependencies="completed", runtime="completed")
        self.reports, self.benchmarks, self.evaluations = [], [], []
        self.actions = dict(status="not_run")
        self.exports = None
        self.inventory, self.plan, self.cohort = [], [], None
        self.smoke_results = []
        self.report("environment.json", environment)
        self.report("source.json", source)

    def report(self, name, value):
        path = self.session / name
        save_json(value, path)
        if path not in self.reports:
            self.reports.append(path)
        return value

    def optional(self, name, function):
        """Retain partial results and reach final status after an optional-step failure."""
        try:
            return function()
        except Exception as error:
            self.steps[name] = "failed"
            return self.report(f"{name}_failure.json", dict(status="failed", error=f"{type(error).__name__}: {error}"))

    def dataset(self):
        self.cache = discover_dataset(self.settings["data_root"], self.settings["input_root"], self.base_cfg)
        self.base_cfg["data"]["root"] = str(self.cache.root)
        self.steps["dataset"] = "completed"
        self.report("dataset_identity.json", self.cache.identity)
        return {split: {key: value[key] for key in ("count", "annotations", "sha256")}
                for split, value in self.cache.identity["splits"].items()}

    def pretrained(self):
        from vn_tsd.pipelines.yolo.weights import acquire_pretrained
        from ultralytics import settings
        self.weights = acquire_pretrained(self.settings["pretrained"], input_root=self.settings["input_root"],
                                         cached_paths=(self.repo / "yolo26m.pt", Path(settings["weights_dir"]) / "yolo26m.pt"),
                                         expected_sha256=self.settings["pretrained_sha256"],
                                         allow_download=self.settings["allow_download"])
        self.steps["pretrained"] = "completed"
        return self.report("pretrained_identity.json", self.weights)

    def tracking(self):
        result = configure_tracking(self.base_cfg, self.settings["secret_name"], enabled=self.settings["check_wandb"])
        self.steps["tracking"] = result["status"]
        return self.report("tracking_preflight.json", result)

    @reported("Experiment planning")
    def planning(self):
        selected = self.settings["selected_experiment"]
        if selected not in EXPERIMENTS:
            raise ValueError("SELECTED_EXPERIMENT must name one of the four existing experiments")
        experiments = self.settings["experiments"] if self.mode in ("factorial", "preflight") else [selected]
        seeds = (self.base_cfg["seeds"] if self.settings["final_seeds"] is None else self.settings["final_seeds"]) if self.mode == "final_seeds" else self.settings["seeds"]
        if self.mode not in ("factorial", "preflight", "final_seeds"):
            seeds = [self.settings["single_seed"]]
        self.plan, self.cohort = prepare_matrix(self.cache.root, self.weights["path"], experiments=experiments,
                                               seeds=seeds, runtime_overrides=self.settings["runtime_overrides"])
        if self.cohort["git_commit"] != self.source["commit"]:
            raise ValueError("Source changed after notebook checkout")
        if self.mode in SMOKE_MODES:
            self.cohort = dict(self.cohort, purpose="smoke")
        shared = load_yaml(self.repo / "configs/shared.yaml")
        for item in self.plan:
            cfg = item["cfg"]
            if (cfg["train"]["batch_size"] != shared["train"]["batch_size"]
                    or cfg["eval"]["batch_size"] != shared["eval"]["batch_size"]
                    or cfg["train"]["early_stopping_patience"] != shared["train"]["early_stopping_patience"]
                    or cfg["train"]["amp"] != shared["train"]["amp"] or not cfg["eval"]["auto_eval_test"]
                    or cfg["runtime_cfg"]["device"] != "cuda" or cfg["runtime_cfg"]["gpus"] != 2):
                raise ValueError("Planned experiment differs from the shared training protocol")
        self.report("cohort.json", self.cohort)
        self.report("plan.json", self.plan)
        self.steps["planning"] = "completed"
        self.management()
        displayed = [dict(experiment=p["experiment"], seed=p["cfg"]["seed"],
                     train=dict(p["cfg"]["train"], **({"epochs": self.settings["smoke_epochs"], "close_mosaic": 0,
                                 "amp": self.settings.get("smoke_precision", "amp") == "amp"} if self.mode in SMOKE_MODES else {})),
                     evaluation=p["cfg"]["eval"], refine=p["cfg"]["model"]["refine"],
                     performance=p["cfg"].get("runtime_cfg", {}),
                     online=p["cfg"]["online_preprocess"], purpose="smoke" if self.mode in SMOKE_MODES else "scientific",
                     smoke_images_per_split=self.settings["smoke_images_per_split"] if self.mode in SMOKE_MODES else None) for p in self.plan]
        if self.mode == "diagnostic_smoke":
            expanded = []
            for row in displayed:
                for precision in self.settings.get("smoke_precisions", ["fp32", "amp"]):
                    for variant in self.settings.get("smoke_variants", ["baseline", "refine"]):
                        case = copy.deepcopy(row)
                        case["train"]["amp"] = precision == "amp"
                        case["refine"]["enabled"] = variant == "refine"
                        case["precision"] = precision
                        case["experiment"] = f"yolo_{variant}_{'on' if case['online']['enabled'] else 'off'}"
                        expanded.append(case)
            displayed = expanded
        return self.report("effective_plan.json", displayed)

    def preflight(self):
        run_contract_tests(self.repo)
        from PIL import Image
        import torch
        from vn_tsd.pipelines.yolo.model import build_yolo26m
        from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer
        from vn_tsd.pipelines.yolo.predict import predict_batch
        cfg = self.plan[0]["cfg"]
        with Progress("Pretrained model and prediction preflight"):
            publisher = build_yolo26m(cfg)
            trainer = object.__new__(KhoaDetectionTrainer)
            trainer.args = SimpleNamespace(cls_remap=True)
            trainer.data = dict(nc=52, channels=3, names=dict(enumerate(self.cache.names)))
            trainer.experiment_cfg = cfg
            model = trainer.get_model(cfg=publisher.model.yaml, weights=publisher.model, verbose=False)
            if not torch.equal(model.model[0].conv.weight, publisher.model.model[0].conv.weight):
                raise RuntimeError("Pretrained backbone initialization was not retained")
            model.to("cuda").eval()
            with Image.open(self.cache.records["val"][0]["path"]) as image:
                predict_batch(model, [image.convert("RGB")], conf=cfg["model"]["score_thresh"],
                              iou=cfg["model"]["nms_thresh"], max_det=cfg["model"]["detections_per_img"])
            del model, publisher, trainer
            torch.cuda.empty_cache()
        probe = self.session / "ddp_preflight.json"
        run_streamed([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                        "-m", "tools.yolo_preflight", "--output", str(probe), "--timeout", "90"],
                       cwd=self.repo, check=True, timeout=180, label="NCCL/DDP preflight")
        result = json.loads(probe.read_text(encoding="utf-8"))
        if result.get("status") != "completed":
            raise RuntimeError("Distributed preflight did not complete")
        self.reports.append(probe)
        self.steps["preflight"] = "completed"
        return self.report("preflight.json", dict(status="completed", tests="non-integration",
                                                  pretrained_initialization=True, prediction_geometry=True, distributed=result))

    def _targets(self, *, pending=False):
        explicit = self.settings["run_dirs"]
        records = [inspect_run(Path(path)) for path in explicit] if explicit else self.matching()
        if not explicit:
            records = [r for r in records if r["state"] in (("awaiting_evaluation", "awaiting_export") if pending else ("completed", "awaiting_export"))]
        if not records:
            raise ValueError("No matching run is available. Set RUN_DIRS explicitly or finish the planned experiments first")
        if any(r.get("purpose") == "smoke" for r in records):
            raise ValueError("Smoke runs cannot be selected as scientific experiment results")
        return records

    def matching(self):
        return [r for r in self.inventory if r.get("cohort") == self.cohort and r.get("purpose") != "smoke"]

    def _diagnostic_smoke(self):
        precisions = self.settings.get("smoke_precisions", ["fp32", "amp"])
        variants = self.settings.get("smoke_variants", ["baseline", "refine"])
        if (not precisions or len(set(precisions)) != len(precisions) or any(p not in ("fp32", "amp") for p in precisions)
                or not variants or len(set(variants)) != len(variants) or any(v not in ("baseline", "refine") for v in variants)):
            raise ValueError("Choose distinct smoke_precisions fp32/amp and smoke_variants baseline/refine")
        results = []
        with Progress("Diagnostic smoke matrix", total=len(precisions)*len(variants)) as progress:
            for precision in precisions:
                for variant in variants:
                    results.append(self._smoke(precision=precision, refine=variant == "refine"))
                    progress.update(len(results))
        return dict(status="failed" if any(r["status"] == "failed" for r in results) else "completed",
                    purpose="smoke", scientific_result=False, attempts=results)

    def _smoke(self, *, precision=None, refine=None):
        from vn_tsd.data.dataset_contract import stage_training_cache
        limit = self.settings["smoke_images_per_split"]
        epochs = self.settings["smoke_epochs"]
        precision = precision or self.settings.get("smoke_precision", "amp")
        if precision not in ("fp32", "amp"):
            raise ValueError("smoke_precision must be fp32 or amp")
        if not 8 <= limit <= 32 or not 1 <= epochs <= 2:
            raise ValueError("Smoke mode supports 8..32 images per split and 1..2 epochs; use a scientific mode for longer runs")
        workspace = self.repo / "outputs/_smoke" / uuid.uuid4().hex
        subset = ProcessedCache(self.cache.root, self.cache.names,
                                {s: records[:limit] for s, records in self.cache.records.items()}, self.cache.identity)
        with Progress("Stage isolated smoke dataset"):
            data = stage_training_cache(subset, workspace / "cache")
        save_json(dict(target_image_size=[640, 640], num_classes=52, purpose="smoke"), data.parent / "meta.json")
        item = self.plan[0]
        cfg, overrides = copy.deepcopy(item["cfg"]), copy.deepcopy(item["overrides"])
        refine = cfg["model"]["refine"]["enabled"] if refine is None else refine
        experiment = f"yolo_{'refine' if refine else 'baseline'}_{'on' if cfg['online_preprocess']['enabled'] else 'off'}"
        updates = dict(epochs=epochs, amp=precision == "amp", close_mosaic=0)
        cfg["data"]["root"] = str(data.parent)
        cfg["train"].update(updates)
        cfg["model"]["refine"]["enabled"] = refine
        cfg["runtime_cfg"]["yolo_diagnostics"] = True
        overrides.setdefault("data", {})["root"] = str(data.parent)
        overrides.setdefault("train", {}).update(updates)
        overrides.setdefault("model", {}).setdefault("refine", {})["enabled"] = refine
        overrides.setdefault("runtime_cfg", {})["yolo_diagnostics"] = True
        run = claim_attempt(workspace / "runs", experiment, cfg, dict(purpose="smoke"))
        record = json.loads((run / "experiment.json").read_text(encoding="utf-8"))
        save_json(dict(record, purpose="smoke", precision=precision), run / "experiment.json")
        override_path = workspace / "overrides.yaml"
        save_yaml(overrides, override_path)
        result = dict(status="running", purpose="smoke", run_dir=str(run), scientific_result=False,
                      precision=precision, refinement=refine, seed=cfg["seed"])
        self.smoke_results.append(result)
        try:
            run_logged([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                        "-m", "tools.run_train", "--pipeline", "yolo26m", "--runtime", "configs/runtime/kaggle.yaml",
                        "--overrides", str(override_path), "--run-dir", str(run)], workspace / "console.log",
                       cwd=self.repo, check=True, label=f"GPU smoke {experiment} seed={cfg['seed']} {precision}")
            if inspect_run(run)["state"] != "completed":
                raise RuntimeError("GPU smoke attempt did not pass artifact verification")
            result["status"] = "completed"
        except BaseException as error:
            result.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_failure(run, "launcher")
            if not isinstance(error, Exception):
                raise
        finally:
            save_json(result, workspace / "smoke_result.json")
            archive = diagnostic_zip(Path(self.settings["export_root"]) / f"diagnostic_{workspace.name}.zip", [run],
                                     [p for p in self.reports if p.suffix not in (".zip", ".sha256")]
                                     + [override_path, workspace / "smoke_result.json", workspace / "console.log"])
            result["diagnostic_zip"] = str(archive)
            self.reports.extend([archive, archive.with_suffix(".zip.sha256")])
            self.report("smoke_results.json", self.smoke_results)
        return result

    @reported("Selected workflow execution")
    def execute(self):
        try:
            if self.mode == "preflight":
                self.actions = dict(status="skipped", reason="Preflight only; no training or evaluation jobs launched")
            elif self.mode in SMOKE_MODES:
                self.actions = self._diagnostic_smoke() if self.mode == "diagnostic_smoke" else self._smoke()
            elif self.mode in ("single", "factorial", "final_seeds"):
                launch_matrix(self.plan, self.cohort, self.root, recover=self.settings["recover"])
                self.actions = dict(status="completed", mode=self.mode)
            elif self.mode == "recover":
                for run in self._targets(pending=True):
                    recover_run(run["run_dir"], data_root=self.cache.root, device="cuda")
                self.actions = dict(status="completed", mode="recover", exact_training_resume=False)
            elif self.mode == "evaluate":
                for record in self._targets():
                    self._evaluate(record)
                self.actions = dict(status="completed", mode="evaluate")
            else:
                self.actions = dict(status="skipped", reason="Benchmark executes in section 12")
        except Exception as error:
            self.actions = dict(status="failed", error=f"{type(error).__name__}: {error}")
        self.steps["execution"] = self.actions["status"]
        return self.report("execution.json", self.actions)

    def _evaluate(self, record):
        # Evaluate a copy using the existing CLI, preserving historical scores and selection.
        run = Path(record["run_dir"])
        target = self.session / "evaluations" / f"{run.name}_{uuid.uuid4().hex[:8]}"
        (target / "checkpoints").mkdir(parents=True)
        for name in ("resolved_config.yaml", "protocol.json"):
            if (run / name).is_file():
                shutil.copy2(run / name, target / name)
        checkpoint = run / "checkpoints/checkpoint_best.pt"
        shutil.copy2(checkpoint, target / "checkpoints/checkpoint_best.pt")
        for split in self.settings["eval_splits"]:
            if split not in ("val", "test"):
                raise ValueError("EVAL_SPLITS must contain val and/or test")
            run_streamed([sys.executable, "-m", "tools.run_eval", "--pipeline", "yolo26m",
                            "--run-dir", str(target), "--split", split, "--data-root", str(self.cache.root),
                            "--device", "cuda"], cwd=self.repo, check=True, label=f"Evaluate {run.name} split={split}")
            result = json.loads((target / f"metrics_{split}.json").read_text(encoding="utf-8"))
            self.evaluations.append(dict(source_run=str(run), split=split, checkpoint_sha256=file_hash(checkpoint), result=result))
            self.reports.extend([target / f"metrics_{split}.json", target / f"predictions_{split}.json"])
        self.reports.append(target / "resolved_config.yaml")

    @reported("Discover and verify experiments")
    def management(self):
        self.inventory = discover_runs(self.root)
        self.steps["management"] = "completed"
        return self.report("inventory.json", self.inventory)

    @reported("Factorial analysis")
    def analyze(self):
        runs = [r for r in self.matching() if r["state"] in ("completed", "awaiting_export")]
        planned = {(p["experiment"], p["cfg"]["seed"]) for p in self.plan}
        available = {(r["experiment"], r["seed"]) for r in runs}
        if len(available) != len(runs):
            raise ValueError("Duplicate successful attempts require explicit selection before analysis")
        if len({content_hash(r.get("evaluation_identity")) for r in runs}) > 1:
            raise ValueError("Cannot aggregate incompatible evaluation revisions")
        rows = [dict(experiment=r["experiment"], seed=r["seed"], run_dir=r["run_dir"],
                     checkpoint_sha256=r["metrics"]["checkpoint_sha256"], cohort=r["cohort"],
                     evaluation_identity=r.get("evaluation_identity"), val=r["metrics"]["val"],
                     small=r["metrics"].get("extended", {}), test=r["metrics"].get("test"),
                     test_small=r["metrics"].get("test_extended", {})) for r in runs]
        def statistics_for(values):
            return dict(n=len(values), mean=statistics.mean(values) if values else None,
                        sample_std=statistics.stdev(values) if len(values) > 1 else None)
        conditions = {}
        for experiment in sorted({p[0] for p in planned}):
            conditions[experiment] = {}
            for split in ("val", "test"):
                metrics = {}
                for metric in METRICS:
                    values = []
                    for row in rows:
                        if row["experiment"] == experiment:
                            combined = dict(row.get(split) or {}, **row["small" if split == "val" else "test_small"])
                            if combined.get(metric) is not None:
                                values.append(combined[metric])
                    metrics[metric] = statistics_for(values)
                conditions[experiment][split] = metrics
        seeds = tuple(dict.fromkeys(p["cfg"]["seed"] for p in self.plan))
        factorial = ({m: factorial_summary(runs, metric=m, seeds=seeds) for m in METRICS}
                     if set(p[0] for p in planned) == set(EXPERIMENTS) else dict(status="not_applicable", reason="Not a four-condition factorial plan"))
        self.analysis = dict(per_seed=rows, conditions=conditions, factorial=factorial,
                             missing=[dict(experiment=e, seed=s) for e, s in sorted(planned-available)],
                             configuration_differences=dict(
                                 refinement_enabled=sorted({p["cfg"]["model"]["refine"]["enabled"] for p in self.plan}),
                                 online_enabled=sorted({p["cfg"]["online_preprocess"]["enabled"] for p in self.plan}),
                                 seeds=list(seeds)),
                             configurations=[dict(experiment=p["experiment"], seed=p["cfg"]["seed"],
                                                  refine=p["cfg"]["model"]["refine"], online=p["cfg"]["online_preprocess"]) for p in self.plan],
                             selected_runs=[inspect_run(path) for path in self.settings["run_dirs"]],
                             evaluations=self.evaluations, selection="validation only; test is reporting-only")
        self.steps["analysis"] = "completed"
        return self.report("analysis.json", self.analysis)

    @reported("GPU benchmarking")
    def benchmark(self):
        options = self.settings["benchmark"]
        if self.mode == "preflight" or (self.mode != "benchmark" and not options["enabled"]):
            self.steps["benchmark"] = "skipped"
            return dict(status="skipped")
        records = self._targets()
        if not self.settings["run_dirs"]:
            records = [max(records, key=lambda r: (r["metrics"]["val"]["mAP50-95"], -r["seed"]))]
        image = Path(options["image"]) if options["image"] else self.cache.records["val"][0]["path"]
        if image.resolve() not in {r["path"].resolve() for r in self.cache.records["val"]}:
            raise ValueError("Benchmark image must belong to the validated validation split")
        for record in records:
            run = Path(record["run_dir"])
            output = self.session / f"benchmark_{run.name}_{uuid.uuid4().hex[:8]}.json"
            run_streamed([sys.executable, "-m", "tools.benchmark_yolo", "--checkpoint", str(run / "checkpoints/checkpoint_best.pt"),
                            "--image", str(image), "--output", str(output), "--device", "cuda", "--precision", options["precision"],
                            "--scope", options["scope"], "--warmup", str(options["warmup"]), "--iterations", str(options["iterations"])],
                           cwd=self.repo, check=True, label=f"Benchmark {run.name} ({options['scope']})")
            measured = json.loads(output.read_text(encoding="utf-8"))
            signature = {key: measured[key] for key in ("device", "device_name", "precision", "batch_size", "image_size",
                                                       "image_sha256", "warmup", "iterations", "timing_scope", "prediction_policy")}
            signature["postprocessing"] = {key: measured["postprocessing"][key] for key in ("score_thresh", "nms_thresh", "detections_per_img")}
            signature["environment"] = dict(versions=self.environment["versions"], cuda=self.environment.get("cuda"))
            signature["source_commit"] = self.source["commit"]
            self.benchmarks.append(dict(run_dir=str(run), measurement=measured, comparison_group=content_hash(signature)))
            self.reports.append(output)
        self.steps["benchmark"] = "completed"
        return self.report("benchmarks.json", self.benchmarks)

    def export(self):
        if not self.settings["export_enabled"]:
            self.steps["export"] = "skipped"
            return dict(status="skipped")
        records = {r["run_dir"]: r for r in self.matching() if r["state"] == "completed"}
        for path in self.settings["run_dirs"]:
            record = inspect_run(path)
            if record["state"] == "completed" and record.get("purpose") != "smoke":
                records[record["run_dir"]] = record
        reports = list(self.reports)
        if self.actions.get("purpose") == "smoke" and self.actions.get("status") == "completed" and self.actions.get("run_dir"):
            smoke = Path(self.actions["run_dir"])
            verify_export(smoke)
            reports.extend([smoke / "run.zip", smoke / "run.zip.sha256", smoke / "experiment.json"])
        self.exports = export_bundle(self.settings["export_root"], list(records.values()), reports)
        self.steps["export"] = "completed"
        return dict(status="completed", download_directory=str(self.exports))

    def final_status(self):
        required = {"source", "dependencies", "runtime", "dataset", "pretrained", "tracking", "planning", "preflight", "execution", "management", "analysis", "benchmark", "export"}
        status = ("failed" if "failed" in self.steps.values() else "incomplete" if not required.issubset(self.steps)
                  else "preflight_completed" if self.mode == "preflight" else "completed")
        result = dict(status=status, source=self.source, environment=self.environment,
                      dataset={s: {k: v[k] for k in ("count", "annotations", "sha256")}
                               for s, v in self.cache.identity["splits"].items()},
                      pretrained=self.weights, mode=self.mode, steps=self.steps, execution=self.actions,
                      runs={state: [r["run_dir"] for r in self.inventory if r["state"] == state] for state in
                            ("completed", "failed", "interrupted", "invalid", "historical_unverified", "awaiting_evaluation", "awaiting_export")},
                      missing=getattr(self, "analysis", {}).get("missing", []),
                      artifact_directory=str(self.exports) if self.exports else None,
                      session_directory=str(self.session),
                      remaining_manual_actions=(["Select a training mode in section 0 when ready"] if self.mode == "preflight" else [])
                      + (["Download the export directory from Kaggle Output; no external uploads occurred"] if self.exports else []),
                      exact_training_resume=False)
        self.report("status.json", result)
        if self.exports:
            shutil.copy2(self.session / "status.json", self.exports / "status.json")
            manifest_path = self.exports / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["files"]["status.json"] = dict(sha256=file_hash(self.exports / "status.json"),
                                                       bytes=(self.exports / "status.json").stat().st_size)
            save_json(manifest, manifest_path)
            (self.exports / "manifest.json.sha256").write_text(f"{file_hash(manifest_path)}  manifest.json\n", encoding="utf-8")
        return result
