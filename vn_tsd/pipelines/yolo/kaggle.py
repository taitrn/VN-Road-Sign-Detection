"""Fresh-session orchestration for the official notebook; training stays in the CLI."""
from __future__ import annotations

import copy
import importlib.metadata
import io
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import uuid
import zipfile
from pathlib import Path
from types import SimpleNamespace

from vn_tsd.config.resolve import resolve_config
from vn_tsd.data.dataset_contract import (
    ProcessedCache, content_hash, file_hash, load_cache, save_verified_cache, stage_training_cache,
)
from vn_tsd.pipelines.yolo.experiments import (
    EXPERIMENTS, FINAL_SEEDS, claim_attempt, discover_runs, factorial_pairs, factorial_summary, inspect_run,
    launch_matrix, prepare_matrix, recover_run, verify_export,
)
from vn_tsd.pipelines.yolo.weights import OFFICIAL_YOLO26M_SHA256
from vn_tsd.utils.io import load_yaml, save_json, save_yaml
from vn_tsd.pipelines.yolo.progress import Progress, is_notebook, message, reported, run_streamed
from vn_tsd.pipelines.yolo.diagnostics import diagnostic_zip, run_logged, write_failure

SMOKE_MODES = ("smoke", "diagnostic_smoke")
MODES = ("preflight", "smoke", "diagnostic_smoke", "single", "factorial", "final_seeds", "recover", "evaluate", "benchmark")
TRAINING_MODES = ("smoke", "diagnostic_smoke", "single", "factorial", "final_seeds")
METRICS = ("mAP50-95", "mAP50", "mAP75", "AR100", "AP_small", "AR100_small")
DEFAULT_SEEDS = list(FINAL_SEEDS)


def kaggle_settings(
    *,
    mode: str = "preflight",
    selected_experiment: str = "yolo_refine_on",
    seeds: list[int] | tuple[int, ...] | None = None,
    run_smoke_first: bool = True,
    benchmark: bool | dict = True,
    data_root: str | Path = "/kaggle/input/datasets/monoz259/dl-processed/processed",
    repo: str | Path = "/kaggle/working/VN-Road-Sign-Detection",
    pretrained: str | Path = "/kaggle/working/yolo26m.pt",
    export_root: str | Path = "/kaggle/working/SUBMIT_DL",
    input_root: str | Path = "/kaggle/input",
    overrides: dict | None = None,
) -> dict:
    """Build zero-config Kaggle workflow settings where only `mode` needs to change."""
    resolved_seeds = list(DEFAULT_SEEDS if seeds is None else seeds)
    single_seed = resolved_seeds[0] if resolved_seeds else 42
    bench_cfg = (
        copy.deepcopy(benchmark)
        if isinstance(benchmark, dict)
        else dict(enabled=bool(benchmark), image=None, scope="inference", precision="fp32", warmup=20, iterations=100)
    )
    settings = dict(
        repo=Path(repo),
        data_root=Path(data_root),
        pretrained=Path(pretrained),
        export_root=Path(export_root),
        input_root=Path(input_root),
        mode=mode,
        experiments=list(EXPERIMENTS),
        seeds=resolved_seeds,
        selected_experiment=selected_experiment,
        single_seed=single_seed,
        final_seeds=None if seeds is None else list(resolved_seeds),
        run_smoke_first=bool(run_smoke_first),
        runtime_overrides=dict(
            num_workers=2,
            pin_memory=True,
            yolo_performance=dict(
                distributed_eval=True,
                single_pass_validation=True,
                grouped_nms=True,
                cudnn_benchmark=True,
                parity_once_per_variant=True,
                skip_native_checkpoints=True,
                ram_cache_mb=256,
                profile=False,
            ),
        ),
        secret_name="WANDB_API_KEY",
        check_wandb=True,
        pretrained_sha256=OFFICIAL_YOLO26M_SHA256,
        allow_download=True,
        run_dirs=[],
        recover=True,
        eval_splits=["val"],
        smoke_epochs=1,
        smoke_images_per_split=64,
        smoke_precision="amp",
        smoke_precisions=["fp32", "amp"],
        smoke_variants=["baseline", "refine"],
        benchmark=bench_cfg,
        export_enabled=True,
    )
    if overrides:
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(settings.get(key), dict):
                merged = copy.deepcopy(settings[key])
                merged.update(value)
                settings[key] = merged
            else:
                settings[key] = value
    return settings


def normalize_kaggle_settings(raw: dict) -> dict:
    """Expand a concise user SETTINGS dict with full zero-config Kaggle defaults."""
    supplied = copy.deepcopy(raw)
    extra_overrides = supplied.pop("overrides", None)
    defaults = kaggle_settings(
        mode=supplied.get("mode", "preflight"),
        selected_experiment=supplied.get("selected_experiment", "yolo_refine_on"),
        seeds=supplied.get("seeds"),
        run_smoke_first=supplied.get("run_smoke_first", True),
        benchmark=supplied.get("benchmark", True),
        data_root=supplied.get("data_root", "/kaggle/input/datasets/monoz259/dl-processed/processed"),
        repo=supplied.get("repo", "/kaggle/working/VN-Road-Sign-Detection"),
        pretrained=supplied.get("pretrained", "/kaggle/working/yolo26m.pt"),
        export_root=supplied.get("export_root", "/kaggle/working/SUBMIT_DL"),
        input_root=supplied.get("input_root", "/kaggle/input"),
    )
    for key, value in supplied.items():
        if key in ("seeds", "benchmark") and value is None:
            continue
        if key == "benchmark" and isinstance(value, bool):
            defaults["benchmark"]["enabled"] = value
        else:
            defaults[key] = value
    if isinstance(extra_overrides, dict):
        for key, value in extra_overrides.items():
            if isinstance(value, dict) and isinstance(defaults.get(key), dict):
                defaults[key].update(value)
            else:
                defaults[key] = value
    return defaults


def run_contract_tests(repo, *, quiet=False):
    """Keep notebook W&B credentials and endpoint overrides out of fixture tests."""
    environment = {key: value for key, value in os.environ.items() if not key.startswith("WANDB_")}
    if not quiet:
        run_streamed([sys.executable, "-m", "pytest", "-q", "-m", "not integration"],
                     cwd=repo, env=environment, check=True, label="Pytest contracts")
        return
    buffer = io.StringIO()
    try:
        run_streamed([sys.executable, "-m", "pytest", "-q", "-m", "not integration"],
                     cwd=repo, env=environment, check=True, label="Pytest contracts", stream=buffer)
    except subprocess.CalledProcessError:
        if buffer.getvalue():
            sys.stdout.write(buffer.getvalue())
            sys.stdout.flush()
        raise
    lines = [line.strip() for line in buffer.getvalue().splitlines() if line.strip()]
    summary = next((line for line in reversed(lines) if "passed" in line), "passed")
    message(f"[Contract tests] {summary}")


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
    try:
        resolved = tracking_preflight(cfg, check_write=True)
    except TypeError:
        resolved = tracking_preflight(cfg)
    return dict(status="completed", authenticated=True, project_write_permission="checked by preflight and rank-zero init",
                settings=resolved)


@reported("Artifact export")
def export_bundle(destination, runs, reports):
    """Copy verified artifacts into a new bundle; never overwrite previous exports."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"yolo_{uuid.uuid4().hex}"
    target.mkdir()
    manifest = {}
    total_bytes = 0
    def copy_file(source, relative):
        nonlocal total_bytes
        source = Path(source)
        if not source.is_file() or source.is_symlink():
            raise ValueError(f"Export source must be a regular file: {source}")
        output = target / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        before = file_hash(source)
        shutil.copy2(source, output)
        if file_hash(output) != before or file_hash(source) != before:
            raise ValueError(f"Export identity changed during copy: {source}")
        size = output.stat().st_size
        total_bytes += size
        manifest[relative] = dict(sha256=before, bytes=size)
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
                     "run_meta.json", "dataset_identity.json", "effective_config.json", "handoff_manifest.json"):
            if (run / name).is_file():
                copy_file(run / name, f"runs/{run_index:03}_{run.name}/{name}")
    for index, report in enumerate(reports):
        report = Path(report)
        if report.is_file():
            copy_file(report, f"reports/{index:03}_{report.name}")
    save_json(dict(schema="yolo-kaggle-export-v1", files=manifest), target / "manifest.json")
    (target / "manifest.json.sha256").write_text(f"{file_hash(target / 'manifest.json')}  manifest.json\n", encoding="utf-8")
    message(f"[Artifact export] Exported {len(manifest)} files ({total_bytes / 1024**2:.1f} MB) -> {target}")
    return target


class KaggleWorkflow:
    """Keep notebook state explicit while delegating model, train, and eval behavior."""
    def __init__(self, settings, source, environment):
        settings = normalize_kaggle_settings(settings)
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
        total_imgs = sum(len(v) for v in self.cache.records.values())
        if total_imgs > 64:
            cache_pkl = save_verified_cache(
                self.cache,
                self.session / "verified_dataset.pkl",
                self.base_cfg.get("data", {}).get("class_table", "configs/classes.csv"),
            )
            os.environ["YOLO_VERIFIED_DATASET_CACHE"] = str(cache_pkl)
            if self.mode in ("single", "factorial", "final_seeds") and not (self.session / "staged_dataset").exists():
                with Progress("Stage shared session dataset"):
                    staged_yaml = stage_training_cache(self.cache, self.session / "staged_dataset")
                save_json(
                    dict(
                        class_map_sha256=self.cache.identity["class_map_sha256"],
                        split_hashes={s: d["sha256"] for s, d in self.cache.identity["splits"].items()},
                    ),
                    staged_yaml.parent / "staged_identity.json",
                )
                os.environ["YOLO_SHARED_STAGED_DATA_YAML"] = str(staged_yaml)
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
        pairs = factorial_pairs(seeds) if self.mode in ("factorial", "preflight") else None
        self.plan, self.cohort = prepare_matrix(self.cache.root, self.weights["path"], experiments=experiments,
                                               seeds=seeds, runtime_overrides=self.settings["runtime_overrides"],
                                               pairs=pairs)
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
        self._import_input_runs()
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

    def _import_input_runs(self):
        """Auto-resume helper: import compatible verified runs from attached Kaggle Inputs."""
        input_root = Path(self.settings.get("input_root", ""))
        if not self.cohort or self.cohort.get("purpose") == "smoke" or not input_root.is_dir():
            return 0
        existing_keys = {
            (r.get("experiment"), r.get("seed"))
            for r in discover_runs(self.root)
            if r.get("state") == "completed" and r.get("cohort") == self.cohort
        }
        planned_cfgs = self.cohort.get("configurations") or {}
        imported = 0
        for archive in sorted(input_root.rglob("run.zip")):
            src_dir = archive.parent
            sha_file = src_dir / "run.zip.sha256"
            if not sha_file.is_file():
                continue
            try:
                with zipfile.ZipFile(archive) as zf:
                    if "experiment.json" not in zf.namelist() or "completion.json" not in zf.namelist():
                        continue
                    exp_meta = json.loads(zf.read("experiment.json").decode("utf-8"))
                exp_name = exp_meta.get("experiment")
                seed = exp_meta.get("seed")
                cfg_id = exp_meta.get("config_identity")
                src_cohort = exp_meta.get("cohort") or {}
                if not exp_name or (exp_name, seed) in existing_keys:
                    continue
                if planned_cfgs.get(f"{exp_name}_s{seed}") != cfg_id:
                    continue
                if any(
                    src_cohort.get(k) != self.cohort.get(k)
                    for k in ("git_commit", "source_sha256", "pretrained_sha256", "class_map_sha256", "splits",
                              "prediction_policy", "stopping_policy")
                ):
                    continue
                clean_name = re.sub(r"^\d{3}_", "", src_dir.name)
                dest = self.root / clean_name
                if dest.exists():
                    dest = self.root / f"{clean_name}_imported_{uuid.uuid4().hex[:6]}"
                dest.mkdir(parents=True, exist_ok=False)
                with zipfile.ZipFile(archive) as zf:
                    zf.extractall(dest)
                shutil.copy2(archive, dest / "run.zip")
                shutil.copy2(sha_file, dest / "run.zip.sha256")
                if src_cohort != self.cohort:
                    # Align planned configuration matrix dictionary when scientific cohort identity matches.
                    exp_meta["cohort"] = self.cohort
                    save_json(exp_meta, dest / "experiment.json")
                    comp_path = dest / "completion.json"
                    if comp_path.is_file():
                        comp = json.loads(comp_path.read_text(encoding="utf-8"))
                        if isinstance(comp.get("artifacts"), dict) and "experiment.json" in comp["artifacts"]:
                            comp["artifacts"]["experiment.json"] = file_hash(dest / "experiment.json")
                            save_json(comp, comp_path)
                    from vn_tsd.runtime.pack import zip_run_dir
                    zip_run_dir(dest)
                check = inspect_run(dest)
                if check.get("state") == "completed":
                    existing_keys.add((exp_name, seed))
                    imported += 1
                    message(f"[Auto-resume] Imported verified run from Kaggle Input: {exp_name} seed={seed}")
                else:
                    shutil.rmtree(dest, ignore_errors=True)
            except Exception:
                continue
        return imported

    def preflight(self):
        # CPU contract tests only in preflight mode; training sessions keep the GPU/DDP checks below.
        tests = "non-integration" if self.mode == "preflight" else "skipped (run MODE=preflight)"
        if self.mode == "preflight":
            run_contract_tests(self.repo, quiet=is_notebook())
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
        return self.report("preflight.json", dict(status="completed", tests=tests,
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
        if not 8 <= limit <= 64 or not 1 <= epochs <= 2:
            raise ValueError("Smoke mode supports 8..64 images per split and 1..2 epochs; use a scientific mode for longer runs")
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
                       cwd=self.repo, check=True, concise=True, label=f"GPU smoke {experiment} seed={cfg['seed']} {precision}")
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
                smoke_gate = None
                if self.settings.get("run_smoke_first", False):
                    completed_keys = {
                        (r.get("experiment"), r.get("seed"))
                        for r in self.matching()
                        if r.get("state") == "completed"
                    }
                    planned_keys = {(p["experiment"], p["cfg"]["seed"]) for p in self.plan}
                    if planned_keys and planned_keys.issubset(completed_keys):
                        message("[Smoke gate] All planned runs are already verified completed; skipping redundant smoke run")
                        smoke_gate = dict(status="skipped", reason="All planned runs already completed")
                    else:
                        display_banner(
                            "Smoke Gate — Pre-Training Verification",
                            f"Running isolated GPU smoke check before {self.mode} ({len(self.plan)} planned run(s))",
                        )
                        smoke_gate = self._smoke()
                        display_stage("execution", smoke_gate, title="Smoke Gate Result", details=False)
                        if smoke_gate.get("status") != "completed":
                            self.actions = dict(
                                status="failed",
                                mode=self.mode,
                                stopped_after="smoke_gate",
                                smoke=smoke_gate,
                                error=smoke_gate.get("error", "Pre-training smoke gate failed; full training aborted"),
                            )
                            self.steps["execution"] = "failed"
                            return self.report("execution.json", self.actions)
                        display_banner(
                            f"Full Training — {self.mode}",
                            f"Smoke gate passed; launching {len(self.plan)} scientific run(s)",
                        )
                launch_matrix(self.plan, self.cohort, self.root, recover=self.settings["recover"])
                self.actions = dict(
                    status="completed",
                    mode=self.mode,
                    **({"smoke": smoke_gate} if smoke_gate is not None else {}),
                )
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
                     test_small=r["metrics"].get("test_extended", {}),
                     lowest_ap_classes=r["metrics"].get("lowest_ap_classes", []),
                     test_lowest_ap_classes=r["metrics"].get("test_lowest_ap_classes", []),
                     refine_alpha=r["metrics"].get("refine_alpha")) for r in runs]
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
        # Only seeds planned for all four configurations enter the 2x2 paired analysis.
        factorial_seeds = tuple(s for s in seeds if all((e, s) in planned for e in EXPERIMENTS))
        factorial = ({m: factorial_summary(runs, metric=m, seeds=factorial_seeds) for m in METRICS}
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


def _short_hash(value: object, length: int = 12) -> str:
    if not value:
        return "—"
    text = str(value)
    return text[:length] + ("…" if len(text) > length else "")


def _fmt_num(value: object, digits: int = 4) -> str:
    if value is None or isinstance(value, bool):
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_stat(entry: object, digits: int = 4) -> str:
    if not isinstance(entry, dict) or entry.get("mean") is None:
        return "—"
    mean = f"{float(entry['mean']):.{digits}f}"
    std = entry.get("sample_std")
    n = entry.get("n", 0)
    if std is not None:
        return f"{mean} ± {float(std):.{digits}f} (n={n})"
    return f"{mean} (n={n})"


def _md_table(headers: list[str], rows: list[list[object]]) -> str:
    if not rows:
        return "_No entries._"
    def esc(cell: object) -> str:
        return str(cell).replace("|", "\\|").replace("\n", " ")
    lines = [
        "| " + " | ".join(esc(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(esc(c) for c in row) + " |")
    return "\n".join(lines)


def _ascii_table(headers: list[str], rows: list[list[object]]) -> str:
    if not rows:
        return "(no entries)"
    str_rows = [[str(c).replace("\n", " ") for c in row] for row in rows]
    widths = [max(len(str(h)), *(len(r[i]) for r in str_rows)) for i, h in enumerate(headers)]
    def fmt_row(cells: list[str]) -> str:
        return " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells))
    sep = "-+-".join("-" * w for w in widths)
    return "\n".join([fmt_row([str(h) for h in headers]), sep, *(fmt_row(r) for r in str_rows)])


def _render_output(markdown_text: str, plain_text: str) -> None:
    if is_notebook():
        try:
            from IPython.display import Markdown, display
            display(Markdown(markdown_text))
            return
        except Exception:
            pass
    print(plain_text, flush=True)


def _format_meta_line(meta: dict | None) -> str:
    if not isinstance(meta, dict) or not meta:
        return ""
    parts = []
    commit = meta.get("git_commit") or meta.get("commit")
    if commit:
        dirty = meta.get("git_dirty", meta.get("dirty"))
        state = "dirty" if dirty else "clean"
        parts.append(f"git={str(commit)[:8]} ({state})")
    cfg_sha = meta.get("config_sha256")
    if cfg_sha:
        parts.append(f"cfg={str(cfg_sha)[:10]}")
    gpus = meta.get("gpus")
    gpu_count = meta.get("gpu_count")
    if isinstance(gpus, list) and gpus:
        first_name = gpus[0]["name"] if isinstance(gpus[0], dict) else str(gpus[0])
        parts.append(f"GPU={len(gpus)}x {first_name}")
    elif gpu_count is not None:
        parts.append(f"GPUs={gpu_count}")
    versions = meta.get("versions") if isinstance(meta.get("versions"), dict) else {}
    torch_ver = meta.get("torch_version") or versions.get("torch")
    cuda_ver = meta.get("cuda_version") if "cuda_version" in meta else meta.get("cuda")
    if torch_ver:
        parts.append(f"torch={torch_ver}" + (f" (CUDA {cuda_ver})" if cuda_ver else " (CPU)"))
    return " | ".join(parts)


def display_banner(title: str, subtitle: str = "", *, meta: dict | None = None) -> None:
    """Render a clear section separator between major workflow phases."""
    meta_line = _format_meta_line(meta)
    md = f"---\n### {title}" + (f"\n_{subtitle}_" if subtitle else "") + (f"\n`{meta_line}`" if meta_line else "")
    bar = "=" * max(48, len(title) + 4, len(meta_line) + 4)
    plain = (
        f"\n{bar}\n  {title}\n"
        + (f"  {subtitle}\n" if subtitle else "")
        + (f"  {meta_line}\n" if meta_line else "")
        + bar
    )
    _render_output(md, plain)


def _table_block(heading: str, headers: list[str], rows: list[list[object]]) -> tuple[str, str]:
    md = f"#### {heading}\n{_md_table(headers, rows)}"
    plain = f"{heading}\n{_ascii_table(headers, rows)}"
    return md, plain


def _format_environment(data: dict) -> list[tuple[str, str]]:
    blocks = []
    if "gpus" in data or "cuda_available" in data:
        summary_rows = [
            ["Python", data.get("python", "—")],
            ["CUDA", f"{data.get('cuda', '—')} (available={data.get('cuda_available', '—')})"],
            ["NCCL", data.get("nccl_available", "—")],
            ["GPU Count", data.get("gpu_count", 0)],
        ]
        blocks.append(_table_block("Runtime Summary", ["Property", "Value"], summary_rows))
    gpus = data.get("gpus") or []
    if gpus:
        gpu_rows = [
            [
                g.get("index", i),
                g.get("name", "—"),
                f"{g.get('free_bytes', 0) / 1024**3:.2f} GB",
                f"{g.get('total_bytes', 0) / 1024**3:.2f} GB",
            ]
            for i, g in enumerate(gpus)
        ]
        blocks.append(_table_block("GPUs", ["Index", "Device", "Free VRAM", "Total VRAM"], gpu_rows))
    versions = data.get("versions") or {}
    if versions:
        blocks.append(_table_block("Package Versions", ["Package", "Version"],
                                   [[k, v] for k, v in versions.items()]))
    return blocks


def _format_dataset(data: dict) -> list[tuple[str, str]]:
    splits = [s for s in ("train", "val", "test") if isinstance(data.get(s), dict)]
    if not splits:
        return []
    rows = []
    total_img = total_ann = 0
    for split in splits:
        info = data[split]
        count = int(info.get("count", 0))
        ann = int(info.get("annotations", 0))
        total_img += count
        total_ann += ann
        density = f"{ann / count:.2f}" if count else "—"
        rows.append([split, count, ann, density, _short_hash(info.get("sha256"))])
    rows.append(["total", total_img, total_ann, f"{total_ann / total_img:.2f}" if total_img else "—", "—"])
    return [_table_block("Dataset Split Audit", ["Split", "Images", "Boxes", "Boxes / Image", "Split SHA-256"], rows)]


def _format_pretrained(data: dict) -> list[tuple[str, str]]:
    if "path" not in data and "architecture" not in data:
        return []
    size_mb = f"{data['bytes'] / 1024**2:.2f} MB" if isinstance(data.get("bytes"), (int, float)) else "—"
    rows = [
        ["Architecture", f"{data.get('architecture', '—')} ({data.get('classes', '—')} classes)"],
        ["Acquisition", data.get("acquisition", "—")],
        ["Size", size_mb],
        ["Path", data.get("path", "—")],
        ["SHA-256", _short_hash(data.get("sha256"), 16)],
    ]
    return [_table_block("Pretrained Checkpoint", ["Field", "Value"], rows)]


def _format_tracking(data: dict) -> list[tuple[str, str]]:
    if "status" not in data:
        return []
    settings = data.get("settings") or {}
    rows = [
        ["Status", data.get("status", "—")],
        ["Authenticated", data.get("authenticated", False)],
        ["Endpoint", settings.get("base_url", "—")],
        ["Entity / Project", f"{settings.get('entity', '—')} / {settings.get('project', '—')}"],
    ]
    if data.get("reason"):
        rows.append(["Reason", data["reason"]])
    return [_table_block("W&B Tracking Preflight", ["Field", "Value"], rows)]


def _format_planning(data: object) -> list[tuple[str, str]]:
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        return []
    rows = []
    for item in data:
        train = item.get("train") or {}
        refine = item.get("refine") or {}
        online = item.get("online") or {}
        rows.append([
            item.get("experiment", "—"),
            item.get("seed", "—"),
            "ON" if refine.get("enabled") else "OFF",
            "ON" if online.get("enabled") else "OFF",
            train.get("epochs", "—"),
            train.get("batch_size", "—"),
            "AMP" if train.get("amp") else "FP32",
            item.get("purpose", "scientific"),
        ])
    return [_table_block("Planned Experiments",
                         ["Experiment", "Seed", "Refine", "Online", "Epochs", "Batch", "Precision", "Purpose"], rows)]


def _format_management(data: object) -> list[tuple[str, str]]:
    if not isinstance(data, list):
        return []
    if not data:
        return [_table_block("Run Inventory", ["Status"], [["No runs discovered yet"]])]
    rows = []
    for rec in data:
        if not isinstance(rec, dict):
            continue
        metrics = rec.get("metrics") or {}
        val_map = (metrics.get("val") or {}).get("mAP50-95")
        test_map = (metrics.get("test") or {}).get("mAP50-95")
        rows.append([
            Path(str(rec.get("run_dir", "—"))).name,
            rec.get("experiment", "—"),
            rec.get("seed", "—"),
            rec.get("state", "—"),
            _fmt_num(val_map),
            _fmt_num(test_map),
            rec.get("reason") or "—",
        ])
    return [_table_block("Run Inventory",
                         ["Run", "Experiment", "Seed", "State", "Val mAP50-95", "Test mAP50-95", "Note"], rows)]


def _stat_dict(values: list[float]) -> dict:
    return dict(
        n=len(values),
        mean=statistics.mean(values) if values else None,
        sample_std=statistics.stdev(values) if len(values) > 1 else None,
    )


def _fmt_agg(values: list[float]) -> str:
    if not values:
        return "—"
    if len(values) == 1:
        return _fmt_num(values[0])
    return _fmt_stat(_stat_dict(values))


def _test_factorial_rows(per_seed: list[dict]) -> list[list[str]]:
    by_key = {(r.get("experiment"), r.get("seed")): r for r in per_seed}
    seeds = sorted({r.get("seed") for r in per_seed if r.get("seed") is not None})
    complete = [s for s in seeds if all((e, s) in by_key and isinstance(by_key[(e, s)].get("test"), dict) for e in EXPERIMENTS)]
    if not complete:
        return []
    effect_names = ("refinement", "augmentation", "interaction",
                    "refinement_off", "refinement_on", "augmentation_baseline", "augmentation_refined")
    by_metric: dict[str, dict[str, dict]] = {}
    for mkey, getter in (
        ("mAP50-95", lambda r: (r.get("test") or {}).get("mAP50-95")),
        ("AP_small", lambda r: (r.get("test_small") or {}).get("AP_small")),
    ):
        paired = []
        for s in complete:
            vals = [getter(by_key[(e, s)]) for e in EXPERIMENTS]
            if any(v is None for v in vals):
                continue
            b0, b1, a0, a1 = vals
            paired.append(dict(
                refinement=((a0 - b0) + (a1 - b1)) / 2,
                augmentation=((b1 - b0) + (a1 - a0)) / 2,
                interaction=(a1 - b1) - (a0 - b0),
                refinement_off=a0 - b0,
                refinement_on=a1 - b1,
                augmentation_baseline=b1 - b0,
                augmentation_refined=a1 - a0,
            ))
        by_metric[mkey] = {eff: _stat_dict([p[eff] for p in paired]) for eff in effect_names}
    return [
        [eff, _fmt_stat(by_metric["mAP50-95"].get(eff)), _fmt_stat(by_metric["AP_small"].get(eff))]
        for eff in effect_names
        if by_metric["mAP50-95"].get(eff, {}).get("n", 0) > 0
    ]


def _format_analysis(data: dict) -> list[tuple[str, str]]:
    blocks = []
    per_seed = data.get("per_seed") or []
    conditions = data.get("conditions") or {}
    if conditions:
        cond_rows = []
        for exp, splits in conditions.items():
            for split in ("val", "test"):
                metrics = splits.get(split) or {}
                if not any(isinstance(v, dict) and v.get("n", 0) > 0 for v in metrics.values()):
                    continue
                cond_rows.append([
                    exp, split,
                    _fmt_stat(metrics.get("mAP50-95")),
                    _fmt_stat(metrics.get("mAP50")),
                    _fmt_stat(metrics.get("mAP75")),
                    _fmt_stat(metrics.get("AR100")),
                    _fmt_stat(metrics.get("AP_small")),
                ])
        if cond_rows:
            blocks.append(_table_block(
                "Condition Summary (Mean ± Sample SD)",
                ["Experiment", "Split", "mAP50-95", "mAP50", "mAP75", "AR100", "AP_small"],
                cond_rows,
            ))
    factorial = data.get("factorial") or {}
    if isinstance(factorial, dict) and "mAP50-95" in factorial:
        map_eff = (factorial.get("mAP50-95") or {}).get("effects") or {}
        small_eff = (factorial.get("AP_small") or {}).get("effects") or {}
        eff_rows = [
            [effect, _fmt_stat(map_eff.get(effect)), _fmt_stat(small_eff.get(effect))]
            for effect in ("refinement", "augmentation", "interaction",
                           "refinement_off", "refinement_on", "augmentation_baseline", "augmentation_refined")
            if effect in map_eff
        ]
        if eff_rows:
            blocks.append(_table_block("Paired Factorial Effects (Validation)",
                                       ["Effect", "Δ mAP50-95", "Δ AP_small"], eff_rows))
        test_eff_rows = _test_factorial_rows(per_seed)
        if test_eff_rows:
            blocks.append(_table_block("Paired Factorial Effects (Test — Reporting Only)",
                                       ["Effect", "Δ mAP50-95", "Δ AP_small"], test_eff_rows))
    if per_seed:
        # Aggregate Size-Bucketed COCO Metrics and Top-5 Lowest-AP Classes per (Experiment, Split)
        exps = list(dict.fromkeys(r.get("experiment", "—") for r in per_seed))
        size_rows = []
        weak_rows = []
        for exp in exps:
            exp_runs = [r for r in per_seed if r.get("experiment", "—") == exp]
            for split_label, ext_key, weak_key in (
                ("val", "small", "lowest_ap_classes"),
                ("test", "test_small", "test_lowest_ap_classes"),
            ):
                s_vals, m_vals, l_vals = [], [], []
                n_s, n_m, n_l = "—", "—", "—"
                class_bucket: dict[tuple, list[float]] = {}
                for r in exp_runs:
                    ext = r.get(ext_key) or {}
                    sv = ext.get("mAP_small", ext.get("AP_small"))
                    if sv is not None:
                        s_vals.append(float(sv))
                    if ext.get("mAP_medium") is not None:
                        m_vals.append(float(ext["mAP_medium"]))
                    if ext.get("mAP_large") is not None:
                        l_vals.append(float(ext["mAP_large"]))
                    if ext.get("n_gt_small") is not None:
                        n_s = ext["n_gt_small"]
                    if ext.get("n_gt_medium") is not None:
                        n_m = ext["n_gt_medium"]
                    if ext.get("n_gt_large") is not None:
                        n_l = ext["n_gt_large"]
                    for item in (r.get(weak_key) or []):
                        if item.get("ap") is not None:
                            ckey = (item.get("class_id", "—"), item.get("name", "—"), item.get("n_gt", "—"))
                            class_bucket.setdefault(ckey, []).append(float(item["ap"]))
                if s_vals or m_vals or l_vals:
                    size_rows.append([
                        exp, split_label,
                        _fmt_agg(s_vals), _fmt_agg(m_vals), _fmt_agg(l_vals),
                        n_s, n_m, n_l,
                    ])
                if class_bucket:
                    ranked = sorted(class_bucket.items(), key=lambda kv: (statistics.mean(kv[1]), kv[0][0]))[:5]
                    for (cid, cname, ngt), aps in ranked:
                        weak_rows.append([exp, split_label, cid, cname, _fmt_num(statistics.mean(aps)), ngt])
        if size_rows:
            blocks.append(_table_block(
                "Size-Bucketed COCO Metrics",
                ["Experiment", "Split", "mAP_small", "mAP_medium", "mAP_large", "n_small", "n_medium", "n_large"],
                size_rows,
            ))
        if weak_rows:
            blocks.append(_table_block(
                "Top-5 Lowest-AP Classes",
                ["Experiment", "Split", "Class ID", "Sign", "Mean AP50-95", "GT Boxes"],
                weak_rows,
            ))
        alpha_rows = []
        for r in per_seed:
            alpha = r.get("refine_alpha")
            if isinstance(alpha, dict) and alpha.get("count"):
                alpha_rows.append([
                    r.get("experiment", "—"),
                    r.get("seed", "—"),
                    alpha.get("count", 0),
                    _fmt_num(alpha.get("min"), 5),
                    _fmt_num(alpha.get("mean"), 5),
                    _fmt_num(alpha.get("max"), 5),
                    _fmt_num(alpha.get("effective_rms"), 5) if alpha.get("effective_rms") is not None else "—",
                ])
        if alpha_rows:
            blocks.append(_table_block(
                "HighResolutionRefine.alpha Telemetry",
                ["Experiment", "Seed", "Gates", "Min", "Mean", "Max", "Effective RMS"],
                alpha_rows,
            ))
        rows = []
        for r in per_seed:
            val = r.get("val") or {}
            small = r.get("small") or {}
            test = r.get("test") or {}
            test_small = r.get("test_small") or {}
            rows.append([
                r.get("experiment", "—"),
                r.get("seed", "—"),
                _fmt_num(val.get("mAP50-95")),
                _fmt_num(val.get("mAP50")),
                _fmt_num(val.get("mAP75")),
                _fmt_num(val.get("AR100")),
                _fmt_num(small.get("AP_small")),
                _fmt_num(test.get("mAP50-95")),
                _fmt_num(test_small.get("AP_small")),
            ])
        blocks.append(_table_block(
            "Per-Seed COCO Metrics",
            ["Experiment", "Seed", "Val mAP50-95", "Val mAP50", "Val mAP75", "Val AR100", "Val AP_small",
             "Test mAP50-95", "Test AP_small"],
            rows,
        ))
    missing = data.get("missing") or []
    if missing:
        miss_rows = [[m.get("experiment", "—"), m.get("seed", "—")] for m in missing]
        blocks.append(_table_block(f"Missing Runs ({len(missing)})", ["Experiment", "Seed"], miss_rows))
    return blocks


def _format_benchmark(data: object) -> list[tuple[str, str]]:
    if isinstance(data, dict):
        return [_table_block("GPU Benchmark", ["Field", "Value"], [[k, v] for k, v in data.items()])]
    if not isinstance(data, list) or not data:
        return []
    rows = []
    for entry in data:
        m = entry.get("measurement") if isinstance(entry, dict) else None
        if not isinstance(m, dict):
            continue
        peak_mb = f"{m['peak_allocated_bytes'] / 1024**2:.1f} MB" if m.get("peak_allocated_bytes") else "—"
        rows.append([
            Path(str(entry.get("run_dir", "—"))).name,
            m.get("device_name", m.get("device", "—")),
            m.get("precision", "—"),
            m.get("timing_scope", "—")[:24],
            _fmt_num(m.get("mean_ms"), 2),
            _fmt_num(m.get("median_ms"), 2),
            _fmt_num(m.get("p95_ms"), 2),
            _fmt_num(m.get("images_per_second"), 1),
            peak_mb,
        ])
    return [_table_block(
        "GPU Latency Benchmark",
        ["Run", "Device", "Precision", "Scope", "Mean ms", "Median ms", "P95 ms", "FPS", "Peak VRAM"],
        rows,
    )]


def _format_final_status(data: dict) -> list[tuple[str, str]]:
    blocks = []
    if "status" in data:
        summary_rows = [
            ["Overall Status", str(data.get("status", "—")).upper()],
            ["Mode", data.get("mode", "—")],
            ["Source Commit", _short_hash((data.get("source") or {}).get("commit"), 12)],
            ["Artifact Directory", data.get("artifact_directory") or "—"],
            ["Session Directory", data.get("session_directory") or "—"],
        ]
        blocks.append(_table_block("Workflow Summary", ["Field", "Value"], summary_rows))
    steps = data.get("steps") or {}
    if isinstance(steps, dict) and steps:
        blocks.append(_table_block("Step Status", ["Step", "Status"], [[k, v] for k, v in steps.items()]))
    runs = data.get("runs") or {}
    if isinstance(runs, dict) and runs:
        run_rows = [[state, len(paths)] for state, paths in runs.items() if paths]
        if run_rows:
            blocks.append(_table_block("Run Counts by State", ["State", "Count"], run_rows))
    actions = data.get("remaining_manual_actions") or []
    if actions:
        blocks.append(_table_block("Remaining Manual Actions", ["Action"], [[a] for a in actions]))
    return blocks


def format_stage(stage: str, data: object, *, title: str | None = None, details: bool = False) -> tuple[str, str]:
    """Format a KaggleWorkflow stage output as (markdown, plain_text)."""
    formatters = {
        "environment": _format_environment,
        "dataset": _format_dataset,
        "pretrained": _format_pretrained,
        "tracking": _format_tracking,
        "planning": _format_planning,
        "management": _format_management,
        "analysis": _format_analysis,
        "benchmark": _format_benchmark,
        "final_status": _format_final_status,
    }
    blocks: list[tuple[str, str]] = []
    formatter = formatters.get(stage)
    if formatter is not None and (isinstance(data, (dict, list))):
        blocks = formatter(data)
    if not blocks:
        if isinstance(data, dict):
            rows = [[k, json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v]
                    for k, v in data.items()]
            blocks = [_table_block(title or stage.replace("_", " ").title(), ["Key", "Value"], rows)]
        else:
            rendered = json.dumps(data, indent=2, ensure_ascii=False, default=str)
            blocks = [(f"```json\n{rendered}\n```", rendered)]
    heading = title or stage.replace("_", " ").title()
    md_parts = [f"### {heading}", *(b[0] for b in blocks)]
    if details:
        raw_json = json.dumps(data, indent=2, ensure_ascii=False, default=str)
        md_parts.append(f"<details><summary>Full JSON ({stage})</summary>\n\n```json\n{raw_json}\n```\n</details>")
    plain_parts = [f"--- {heading} ---", *(b[1] for b in blocks)]
    return "\n\n".join(md_parts), "\n\n".join(plain_parts)


def display_stage(stage: str, data: object, *, title: str | None = None, details: bool = False):
    """Display a formatted stage summary (Markdown in notebooks, plain text in CLI) and return data."""
    md, plain = format_stage(stage, data, title=title, details=details)
    _render_output(md, plain)
    return data
