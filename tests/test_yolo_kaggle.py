import ast
import copy
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import yolo_source
from vn_tsd.data.dataset_contract import file_hash, load_cache
from vn_tsd.pipelines.yolo import kaggle

ROOT = Path(__file__).resolve().parents[1]


def notebook():
    return json.loads((ROOT / "notebooks/04_train_yolo26m.ipynb").read_text(encoding="utf-8"))


def configuration():
    context = {}
    cell = next(c for c in notebook()["cells"] if c["cell_type"] == "code")
    exec("".join(cell["source"]), context)
    context["SETTINGS"] = kaggle.normalize_kaggle_settings(context["SETTINGS"])
    return context


def test_notebook_section_order_and_install_before_third_party_imports():
    cells = notebook()["cells"]
    headings = ["".join(c["source"]) for c in cells if c["cell_type"] == "markdown"]
    assert len(headings) == 6
    for index, text in enumerate(headings):
        assert f"## {index} —" in text
    code_cells = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    installation = next(i for i, source in enumerate(code_cells) if "INSTALLATION = install_dependencies" in source)
    for source in code_cells[:installation+1]:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] in sys.stdlib_module_names for alias in node.names)
            if isinstance(node, ast.ImportFrom):
                assert node.module.split(".")[0] in sys.stdlib_module_names or node.module == "tools.yolo_source"
    assert installation < next(i for i, source in enumerate(code_cells) if "from vn_tsd" in source)
    assert next(i for i, source in enumerate(code_cells) if "workflow.pretrained()" in source) > installation
    assert all(c.get("outputs", []) == [] and c.get("execution_count") is None for c in cells)
    assert all(not c.get("attachments") for c in cells)
    assert len({c["id"] for c in cells}) == len(cells)
    settings = configuration()["SETTINGS"]
    assert settings["mode"] == "preflight"
    assert settings["data_root"].as_posix() == "/kaggle/input/datasets/monoz259/dl-processed/processed"
    assert settings["pretrained"].as_posix() == "/kaggle/working/yolo26m.pt"
    assert settings["export_root"].as_posix() == "/kaggle/working/SUBMIT_DL"
    assert settings["pretrained_sha256"] == kaggle.OFFICIAL_YOLO26M_SHA256
    for source in code_cells:
        assert not any(isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "WANDB_API_KEY" for target in node.targets)
                       for node in ast.walk(ast.parse(source)))


def test_dependency_installer_preserves_existing_cuda_wheels(tmp_path, monkeypatch):
    versions = {"torch": "2.6.0+cu124", "torchvision": "0.21.0+cu124"}
    monkeypatch.setattr(importlib.metadata, "version", versions.__getitem__)
    calls = []
    def run(command, **kwargs):
        calls.append((command, kwargs))
        constraints = Path(command[command.index("--constraint")+1]).read_text()
        assert "torch==2.6.0+cu124" in constraints and "torchvision==0.21.0+cu124" in constraints
    monkeypatch.setattr(yolo_source, "run_streamed", run)
    result = yolo_source.install_dependencies(tmp_path)
    command, kwargs = calls[0]
    assert command[:6] == [sys.executable, "-m", "pip", "install", "-e", ".[detect,dev]"]
    assert "--upgrade" not in command and kwargs == dict(cwd=tmp_path, check=True, label="pip install")
    assert result["retained"] == versions


def test_dependency_resolution_failure_is_actionable(tmp_path, monkeypatch):
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "fixture")
    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(yolo_source, "run_streamed", fail)
    with pytest.raises(RuntimeError, match="existing torch/torchvision pair was constrained"):
        yolo_source.install_dependencies(tmp_path)


def test_notebook_tests_do_not_inherit_real_wandb_credentials_or_project(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "fixture-secret")
    monkeypatch.setenv("WANDB_BASE_URL", "https://api.wandb.ai")
    monkeypatch.setenv("WANDB_PROJECT", "explicit-project")
    monkeypatch.setenv("YOLO_TEST_SENTINEL", "retained")
    calls = []
    monkeypatch.setattr(kaggle, "run_streamed", lambda command, **kwargs: calls.append((command, kwargs)))
    kaggle.run_contract_tests(tmp_path)
    command, settings = calls[0]
    assert command == [sys.executable, "-m", "pytest", "-q", "-m", "not integration"]
    assert not any(key.startswith("WANDB_") for key in settings["env"])
    assert settings["env"]["YOLO_TEST_SENTINEL"] == "retained"
    assert os.environ["WANDB_API_KEY"] == "fixture-secret"  # Training still inherits the intended key.


def test_fresh_source_cell_repeated_execution_does_not_pull_or_overwrite(tmp_path, monkeypatch):
    context = configuration()
    repo = tmp_path / "checkout"
    context["REPO"] = repo
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(shutil, "which", lambda name: "git")
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if command[1] == "clone":
            (repo / ".git").mkdir(parents=True)
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(yolo_source, "checkout_source", lambda *a, **kw: dict(commit="a" * 40, dirty=False, branch="yolo"))
    monkeypatch.setattr(yolo_source, "install_dependencies", lambda *a, **kw: dict(status="completed"))
    source = "".join([c for c in notebook()["cells"] if c["cell_type"] == "code"][1]["source"])
    exec(source, context)
    (repo / "user-marker").write_bytes(b"preserve")
    exec(source, context)
    assert sum(command[1] == "clone" for command in calls) == 1
    assert not any(action in command for command in calls for action in ("push", "pull", "reset", "fetch"))
    assert (repo / "user-marker").read_bytes() == b"preserve"


def test_run_all_fresh_session_uses_every_supporting_cell(tmp_path, monkeypatch):
    context = configuration()
    repo = tmp_path / "checkout"
    context["REPO"] = repo
    context["SETTINGS"]["repo"] = repo
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(shutil, "which", lambda name: "git")
    calls = []
    def run(command, **kwargs):
        assert command[0] == "git", "Fresh preflight setup must not launch a training command"
        if command[1] == "clone":
            (repo / ".git").mkdir(parents=True)
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(yolo_source, "checkout_source", lambda *a, **kw: dict(commit="fixture", dirty=False, branch="yolo"))
    def install(repo, **kwargs):
        calls.append("install")
        return dict(status="completed")
    monkeypatch.setattr(yolo_source, "install_dependencies", install)
    def environment():
        assert calls == ["install"]
        calls.append("runtime")
        return dict(gpu_count=2)
    monkeypatch.setattr(kaggle, "runtime_report", environment)
    class Workflow:
        inventory = []
        def __init__(self, settings, source, environment):
            assert settings["mode"] == "preflight" and Path(settings["repo"]) == repo
        def optional(self, name, function):
            return function()
    names = ("dataset", "pretrained", "tracking", "planning", "preflight", "execute", "management", "analyze", "benchmark", "export", "final_status")
    for name in names:
        def method(self, label=name):
            calls.append(label)
            return dict(step=label)
        setattr(Workflow, name, method)
    monkeypatch.setattr(kaggle, "KaggleWorkflow", Workflow)
    for cell in [c for c in notebook()["cells"] if c["cell_type"] == "code"][1:]:
        exec("".join(cell["source"]), context)
    assert calls == ["install", "runtime", *names]


def test_dataset_discovery_readonly_unambiguous_and_explicit_invalid(cache_cfg, tmp_path):
    root = Path(cache_cfg["data"]["root"])
    inputs = tmp_path / "inputs"
    attached = inputs / "datasets/owner/processed"
    shutil.copytree(root, attached)
    before = {p: file_hash(p) for p in attached.rglob("*") if p.is_file()}
    resolved = kaggle.discover_dataset(tmp_path / "missing", inputs, cache_cfg)
    assert resolved.root == attached.resolve()
    assert before == {p: file_hash(p) for p in before}
    second = inputs / "another/processed"
    shutil.copytree(root, second)
    with pytest.raises(ValueError, match="Multiple compatible"):
        kaggle.discover_dataset(tmp_path / "missing", inputs, cache_cfg)
    assert kaggle.discover_dataset(attached, inputs, cache_cfg).root == attached.resolve()
    (attached / "meta.json").write_text("{}")
    with pytest.raises(ValueError, match="Configured DATA_ROOT"):
        kaggle.discover_dataset(attached, inputs, cache_cfg)
    with pytest.raises(FileNotFoundError, match="Kaggle Add Input"):
        kaggle.discover_dataset(tmp_path / "missing", tmp_path / "absent", cache_cfg)


@pytest.fixture
def workflow(cache_cfg, tmp_path):
    settings = configuration()["SETTINGS"]
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "configs", repo / "configs")
    settings.update(repo=repo, data_root=Path(cache_cfg["data"]["root"]), input_root=tmp_path / "inputs",
                    export_root=tmp_path / "export", check_wandb=False)
    instance = kaggle.KaggleWorkflow(settings, dict(commit="fixture"), dict(versions={}))
    instance.cache = load_cache(cache_cfg)
    instance.weights = dict(path=str(tmp_path / "weights.pt"), sha256="fixture-weights")
    return instance


@pytest.mark.parametrize("mode,expected_experiments,expected_seeds", [
    ("preflight", list(kaggle.EXPERIMENTS), [42, 7, 21, 123, 2026]),
    ("single", ["yolo_refine_on"], [42]),
    ("smoke", ["yolo_refine_on"], [42]),
    ("factorial", list(kaggle.EXPERIMENTS), [42, 7, 21, 123, 2026]),
    ("final_seeds", ["yolo_refine_on"], [42, 7, 21, 123, 2026]),
])
def test_mode_planning_and_runtime_overrides(workflow, monkeypatch, mode, expected_experiments, expected_seeds):
    workflow.mode = mode
    workflow.settings["runtime_overrides"] = dict(wandb_entity="explicit-runtime")
    calls = []
    def prepare(data, pretrained, **kwargs):
        calls.append(kwargs)
        plan = []
        for experiment in kwargs["experiments"]:
            for seed in kwargs["seeds"]:
                cfg = copy.deepcopy(workflow.base_cfg)
                cfg["seed"] = seed
                cfg["model"]["refine"]["enabled"] = "refine" in experiment
                plan.append(dict(experiment=experiment, cfg=cfg, overrides={}))
        return plan, dict(git_commit="fixture")
    monkeypatch.setattr(kaggle, "prepare_matrix", prepare)
    result = workflow.planning()
    assert calls[0]["experiments"] == expected_experiments and list(calls[0]["seeds"]) == expected_seeds
    assert calls[0]["pairs"] == (kaggle.factorial_pairs(expected_seeds) if mode in ("factorial", "preflight") else None)
    assert calls[0]["runtime_overrides"] == dict(wandb_entity="explicit-runtime")
    assert all(row["train"]["batch_size"] == 8 and row["evaluation"]["batch_size"] == 16 for row in result)
    if mode == "smoke":
        assert workflow.cohort["purpose"] == "smoke" and result[0]["purpose"] == "smoke"
        assert result[0]["train"]["epochs"] == 1 and result[0]["smoke_images_per_split"] == 64
        workflow.inventory = [dict(cohort={"git_commit": "fixture"}, state="completed")]
        assert workflow.matching() == []


def test_preflight_execution_and_benchmark_do_not_launch_jobs(workflow, monkeypatch):
    monkeypatch.setattr(kaggle, "run_streamed", lambda *a, **kw: pytest.fail("Preflight execution must not launch jobs"))
    monkeypatch.setattr(kaggle, "launch_matrix", lambda *a, **kw: pytest.fail("No training"))
    workflow.settings["benchmark"]["enabled"] = True
    assert workflow.execute()["status"] == "skipped"
    assert workflow.benchmark()["status"] == "skipped"


@pytest.mark.parametrize("mode", ["single", "factorial", "final_seeds"])
def test_training_modes_delegate_to_existing_matrix(workflow, monkeypatch, mode):
    workflow.mode = mode
    workflow.settings["run_smoke_first"] = False
    calls = []
    monkeypatch.setattr(kaggle, "launch_matrix", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert workflow.execute()["status"] == "completed"
    assert len(calls) == 1 and calls[0][1] == dict(recover=True)


def test_run_smoke_first_gates_final_seeds_and_aborts_on_smoke_failure(workflow, monkeypatch):
    workflow.mode = "final_seeds"
    workflow.settings["run_smoke_first"] = True
    workflow.plan = [dict(experiment="yolo_refine_on", cfg=dict(seed=s)) for s in (42, 7, 21, 123, 2026)]
    order = []

    # 1. Smoke fails -> launch_matrix must NOT run.
    monkeypatch.setattr(workflow, "_smoke", lambda: (order.append("smoke_fail"), dict(status="failed", error="boom"))[1])
    monkeypatch.setattr(kaggle, "launch_matrix", lambda *a, **kw: order.append("matrix"))
    failed = workflow.execute()
    assert failed["status"] == "failed" and failed["stopped_after"] == "smoke_gate"
    assert order == ["smoke_fail"]

    # 2. Smoke passes -> launch_matrix runs all 5 seeds immediately after.
    order.clear()
    monkeypatch.setattr(workflow, "_smoke", lambda: (order.append("smoke_ok"), dict(status="completed", run_dir="smoke-run"))[1])
    passed = workflow.execute()
    assert passed["status"] == "completed" and passed["mode"] == "final_seeds"
    assert passed["smoke"]["status"] == "completed"
    assert order == ["smoke_ok", "matrix"]

    # 3. All 5 planned seeds already verified completed -> redundant smoke is skipped.
    order.clear()
    workflow.cohort = dict(identity="fixture")
    workflow.inventory = [
        dict(experiment="yolo_refine_on", seed=s, state="completed", cohort=workflow.cohort)
        for s in (42, 7, 21, 123, 2026)
    ]
    skipped = workflow.execute()
    assert skipped["status"] == "completed" and skipped["smoke"]["status"] == "skipped"
    assert order == ["matrix"]


def test_smoke_is_isolated_and_never_classified_as_science(workflow, cache_cfg, monkeypatch):
    workflow.mode = "smoke"
    cfg = copy.deepcopy(cache_cfg)
    cfg["train"]["epochs"] = 50
    workflow.plan = [dict(experiment="yolo_refine_on", cfg=cfg, overrides=dict(data=dict(root=cfg["data"]["root"]))) ]
    commands = []
    monkeypatch.setattr(kaggle, "run_logged", lambda command, log_path, **kw: commands.append(command))
    monkeypatch.setattr(kaggle, "inspect_run", lambda run: dict(state="completed"))
    result = workflow.execute()
    assert result["status"] == "completed" and result["scientific_result"] is False
    run = Path(result["run_dir"])
    assert "_smoke" in run.parts and not run.is_relative_to(workflow.root)
    record = json.loads((run / "experiment.json").read_text())
    assert record["purpose"] == "smoke"
    override = Path(commands[0][commands[0].index("--overrides")+1])
    from vn_tsd.utils.io import load_yaml
    effective = load_yaml(override)
    assert effective["train"] == dict(epochs=1, amp=True, close_mosaic=0)
    assert effective["runtime_cfg"]["yolo_diagnostics"] is True
    assert Path(effective["data"]["root"]) != workflow.cache.root
    assert workflow.matching() == []


def test_recovery_and_evaluation_modes_do_not_train(workflow, monkeypatch):
    calls = []
    workflow.settings["run_dirs"] = ["fixture-run"]
    monkeypatch.setattr(kaggle, "inspect_run", lambda path: dict(state="awaiting_evaluation", run_dir=str(path)))
    monkeypatch.setattr(kaggle, "recover_run", lambda *a, **kw: calls.append((a, kw)))
    monkeypatch.setattr(kaggle, "launch_matrix", lambda *a, **kw: pytest.fail("Recovery must not train"))
    workflow.mode = "recover"
    assert workflow.execute()["status"] == "completed"
    assert calls[0][1] == dict(data_root=workflow.cache.root, device="cuda")
    workflow.mode = "evaluate"
    monkeypatch.setattr(workflow, "_evaluate", lambda record: calls.append(record))
    assert workflow.execute()["status"] == "completed"
    assert calls[-1]["run_dir"] == "fixture-run"


def test_optional_failure_final_status_is_honest(workflow):
    def fail():
        raise RuntimeError("fixture benchmark failure")
    assert workflow.optional("benchmark", fail)["status"] == "failed"
    result = workflow.final_status()
    assert result["steps"]["benchmark"] == "failed" and result["execution"]["status"] == "not_run"
    assert result["status"] == "failed"


def test_tracking_uses_secret_without_printing_or_serializing_key(workflow, monkeypatch, capsys):
    import types
    from vn_tsd.pipelines.yolo import tracking
    sentinel = "fixture-secret-content"
    fake = types.ModuleType("kaggle_secrets")
    fake.UserSecretsClient = lambda: SimpleNamespace(get_secret=lambda name: sentinel)
    monkeypatch.setitem(sys.modules, "kaggle_secrets", fake)
    monkeypatch.setenv("WANDB_API_KEY", "")
    monkeypatch.setattr(tracking, "tracking_preflight", lambda cfg: dict(entity="team", project="BTL"))
    result = kaggle.configure_tracking(workflow.base_cfg, "WANDB_API_KEY")
    assert os.environ["WANDB_API_KEY"] == sentinel and result["authenticated"]
    assert sentinel not in json.dumps(result) and sentinel not in capsys.readouterr().out


def test_benchmark_uses_validation_selection_image_and_existing_cli(workflow, monkeypatch):
    workflow.mode = "benchmark"
    records = [dict(state="completed", run_dir=f"run-{seed}", seed=seed,
                    metrics={"val": {"mAP50-95": value}, "test": {"mAP50-95": 1-value}})
               for seed, value in ((42, .4), (7, .5))]
    monkeypatch.setattr(workflow, "_targets", lambda: records)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        output = Path(command[command.index("--output")+1])
        measurement = dict(device="cuda", device_name="Tesla T4", precision="fp32", batch_size=1, image_size=640,
                           image_sha256="fixture", warmup=20, iterations=100, timing_scope="inference",
                           prediction_policy="fixture", postprocessing=dict(score_thresh=.001, nms_thresh=.5, detections_per_img=100))
        output.write_text(json.dumps(measurement))
    monkeypatch.setattr(kaggle, "run_streamed", run)
    result = workflow.benchmark()
    command = calls[0]
    assert "tools.benchmark_yolo" in command and "run-7" in command[command.index("--checkpoint")+1]
    assert command[command.index("--image")+1] == str(workflow.cache.records["val"][0]["path"])
    assert len(result) == 1 and result[0]["comparison_group"]
    original_group = result[0]["comparison_group"]
    workflow.environment["cuda"] = "different-runtime"
    assert workflow.benchmark()[-1]["comparison_group"] != original_group


def test_export_reports_checksums_and_preserves_previous_bundles(tmp_path):
    report = tmp_path / "analysis.json"
    report.write_text('{"status":"fixture"}')
    first = kaggle.export_bundle(tmp_path / "exports", [], [report])
    second = kaggle.export_bundle(tmp_path / "exports", [], [report])
    assert first != second
    for target in (first, second):
        manifest = json.loads((target / "manifest.json").read_text())
        for relative, identity in manifest["files"].items():
            assert file_hash(target / relative) == identity["sha256"]
        assert (target / "manifest.json.sha256").read_text().split()[0] == file_hash(target / "manifest.json")
    assert report.read_text() == '{"status":"fixture"}'


def test_export_rejects_unverified_scientific_run(tmp_path, monkeypatch):
    monkeypatch.setattr(kaggle, "inspect_run", lambda path: dict(state="invalid"))
    with pytest.raises(ValueError, match="unverified"):
        kaggle.export_bundle(tmp_path / "exports", [dict(run_dir="invalid-run")], [])


def test_training_requires_wandb_and_unsupported_mode_rejected(workflow):
    settings = dict(workflow.settings, mode="single", check_wandb=False)
    with pytest.raises(ValueError, match="Training requires"):
        kaggle.KaggleWorkflow(settings, {}, {})
    with pytest.raises(ValueError, match="execution mode"):
        kaggle.KaggleWorkflow(dict(settings, mode="unsupported"), {}, {})
    with pytest.raises(ValueError, match="distinct val"):
        kaggle.KaggleWorkflow(dict(settings, mode="evaluate", eval_splits=[]), {}, {})


def test_analysis_missing_support_sample_std_and_smoke_exclusion(workflow, cache_cfg):
    workflow.cohort = dict(identity="fixture")
    cfg = copy.deepcopy(cache_cfg)
    workflow.plan = [dict(experiment="yolo_baseline_off", cfg=cfg)]
    result = dict(state="completed", experiment="yolo_baseline_off", seed=cfg["seed"], run_dir="fixture-run",
                  cohort=workflow.cohort, evaluation_identity=dict(source="fixture"),
                  metrics=dict(val={"mAP50-95": .3}, test={"mAP50-95": .9}, extended={"AP_small": None},
                               checkpoint_sha256="fixture-checkpoint"))
    workflow.inventory = [result, dict(result, purpose="smoke")]
    analysis = workflow.analyze()
    assert len(analysis["per_seed"]) == 1 and analysis["missing"] == []
    assert analysis["conditions"]["yolo_baseline_off"]["val"]["mAP50-95"] == dict(n=1, mean=.3, sample_std=None)
    assert analysis["conditions"]["yolo_baseline_off"]["val"]["AP_small"] == dict(n=0, mean=None, sample_std=None)
    workflow.inventory.append(dict(result, seed=7, evaluation_identity=dict(source="different")))
    with pytest.raises(ValueError, match="incompatible evaluation"):
        workflow.analyze()


def test_runtime_reports_memory_and_rejects_non_t4_environment(monkeypatch):
    import types
    torch = types.ModuleType("torch")
    cuda = SimpleNamespace(device_count=lambda: 0, is_available=lambda: False,
                           get_device_name=lambda index: "Tesla T4", mem_get_info=lambda index: (8_000, 16_000))
    torch.cuda, torch.version = cuda, SimpleNamespace(cuda="fixture-cuda")
    torch.distributed = SimpleNamespace(is_nccl_available=lambda: True)
    torch.tensor = lambda data: data
    torch.ones = lambda size: [1] * size
    torchvision = types.ModuleType("torchvision")
    torchvision.ops = SimpleNamespace(nms=lambda *args: [0])
    coco = types.ModuleType("pycocotools")
    coco.__path__ = []
    coco.coco = types.ModuleType("pycocotools.coco")
    for name, module in (("torch", torch), ("torchvision", torchvision), ("pycocotools", coco),
                         ("pycocotools.coco", coco.coco), ("wandb", types.ModuleType("wandb"))):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "8.4.202" if name == "ultralytics" else "fixture")
    result = kaggle.runtime_report(require_two_t4=False)
    assert result["gpu_count"] == 0 and not result["cuda_available"]
    with pytest.raises(RuntimeError, match="GPU T4 x2"):
        kaggle.runtime_report()
    cuda.device_count, cuda.is_available = lambda: 2, lambda: True
    result = kaggle.runtime_report()
    assert result["gpus"][0]["free_bytes"] == 8_000 and result["gpus"][1]["total_bytes"] == 16_000


def test_diagnostic_matrix_continues_after_failure_and_exports_evidence(workflow, cache_cfg, monkeypatch):
    import zipfile
    from vn_tsd.utils.io import load_yaml, save_json
    workflow.mode = 'diagnostic_smoke'
    cfg = copy.deepcopy(cache_cfg)
    cfg['train']['epochs'] = 50
    cfg['seed'] = 7
    cfg['online_preprocess']['enabled'] = True
    workflow.plan = [dict(experiment='yolo_refine_on', cfg=cfg, overrides=dict(seed=7))]
    workflow.settings.update(smoke_epochs=2, smoke_images_per_split=32,
                             smoke_precisions=['fp32', 'amp'], smoke_variants=['baseline', 'refine'])
    calls = []
    before = {p: file_hash(p) for p in workflow.cache.root.rglob('*') if p.is_file()}
    def launch(command, console, **kwargs):
        run = Path(command[command.index('--run-dir')+1])
        assert not (run/'logs').exists(), 'Launcher output must not invalidate the fresh-run claim'
        overrides = load_yaml(command[command.index('--overrides')+1])
        assert overrides['train']['close_mosaic'] == 0 and overrides['train']['epochs'] == 2
        assert overrides['seed'] == 7
        amp = overrides['train']['amp']
        refine = overrides['model']['refine']['enabled']
        calls.append((amp, refine, run))
        console.write_text('native bar 1/4\r4/4\nfixture console\n')
        save_json(overrides, run/'resolved_config.yaml')
        save_json({'python':'fixture', 'torch':'fixture'}, run/'logs/runtime_rank0.json')
        (run/'logs/optimizer_rank1.jsonl').write_text('{"event":"optimizer","updates":0}\n')
        (run/'.env').write_text('must not export')
        (run/'checkpoints').mkdir()
        (run/'checkpoints/checkpoint_best.pt').write_bytes(b'must not export in diagnostic ZIP')
        if amp and refine:
            raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(kaggle, 'run_logged', launch)
    monkeypatch.setattr(kaggle, 'inspect_run', lambda run: dict(state='completed'))
    result = workflow.execute()
    assert result['status'] == 'failed' and result['scientific_result'] is False
    assert [(a,r) for a,r,_ in calls] == [(False,False),(False,True),(True,False),(True,True)]
    assert len({run for _,_,run in calls}) == 4
    assert cfg['train']['epochs'] == 50 and cfg['train']['close_mosaic'] == 10
    for attempt in result['attempts']:
        archive = Path(attempt['diagnostic_zip'])
        assert archive.is_file() and archive.with_suffix('.zip.sha256').is_file()
        with zipfile.ZipFile(archive) as stream:
            assert stream.testzip() is None
            names = stream.namelist()
            assert any(n.endswith('_console.log') for n in names)
            assert any(n.endswith('/optimizer_rank1.jsonl') for n in names)
            assert any(n.endswith('/runtime_rank0.json') for n in names)
            assert not any(n.endswith(('.pt','.env','.zip')) or '/cache/' in n for n in names)
            if attempt['status'] == 'failed':
                assert any(n.endswith('/traceback_ranklauncher.txt') for n in names)
    assert before == {p: file_hash(p) for p in before}
    assert workflow.export()['status'] == 'completed'  # Failed smoke evidence remains downloadable.


def test_diagnostic_settings_are_available_in_first_cell():
    settings = configuration()['SETTINGS']
    assert settings['smoke_precision'] in ('fp32','amp')
    assert settings['smoke_precisions'] == ['fp32','amp']
    assert settings['smoke_variants'] == ['baseline','refine']


def test_wandb_team_entity_required_and_concise_filter_keeps_standard_lines(workflow, monkeypatch):
    import io
    import types
    from vn_tsd.pipelines.yolo import tracking
    from vn_tsd.pipelines.yolo.diagnostics import ConciseTrainingFilter

    class FakeApi:
        def __init__(self, **kwargs):
            self.viewer = {"entity": "personal-user-entity"}
            self.default_entity = "personal-user-entity"

        def create_project(self, project, entity=None):
            if entity == "HCMUT_DL":
                raise PermissionError("API key cannot write to HCMUT_DL")

    fake_wandb = types.ModuleType("wandb")
    fake_wandb.Api = FakeApi
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.setenv("WANDB_API_KEY", "fixture-key")
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    workflow.settings["check_wandb"] = True
    workflow.settings["runtime_overrides"].pop("wandb_entity", None)
    workflow.base_cfg["runtime_cfg"].pop("wandb_entity", None)

    # No silent fallback to the key's personal entity: the team destination is mandatory.
    with pytest.raises(RuntimeError, match="cannot write to entity 'HCMUT_DL'"):
        workflow.tracking()
    assert "wandb_entity" not in workflow.settings["runtime_overrides"]
    assert "wandb_entity" not in workflow.base_cfg["runtime_cfg"]

    epoch = ("[train] Epoch  1/50 | train_loss: 1.5000 | val_loss: 2.2500 | mAP50-95: 0.3123 | mAP50: 0.4567 "
             "| mAP75: 0.2000 | AR100: 0.4000 | lr: 1.00e-04 -> [BEST VAL mAP50-95: 0.3123]")
    sink = io.StringIO()
    filt = ConciseTrainingFilter(sink)
    filt.write("1/50 2.77G 1.186 8.667: 100% 333/333\n")
    filt.write("wandb: View run at https://app.forge.coreweave.com/u/BTL/runs/abc123\n")
    filt.write("[Native validation] START | elapsed 0.0s\n")
    filt.write(epoch + "\n")
    filt.write("[Profile rank=0] epoch=1 wall=75.0s stages={'train_batch': 60.0}\n")
    filt.write("[train] early stopping at epoch 11 (patience=10)\n")
    filt.finish()

    rendered = sink.getvalue().strip().splitlines()
    assert len(rendered) == 3
    assert "[W&B] https://app.forge.coreweave.com/u/BTL/runs/abc123" in rendered[0]
    assert rendered[1] == epoch  # train_log.py format, verbatim
    assert rendered[2] == "[train] early stopping at epoch 11 (patience=10)"
    assert "Profile" not in sink.getvalue() and "Native validation" not in sink.getvalue()


def test_analysis_of_sixteen_run_factorial_uses_three_complete_seeds(workflow, cache_cfg):
    workflow.cohort = dict(identity="fixture")
    pairs = kaggle.factorial_pairs([42, 7, 21, 123, 2026])
    workflow.plan = [dict(experiment=e, cfg=dict(copy.deepcopy(cache_cfg), seed=s)) for e, s in pairs]
    workflow.inventory = [dict(state="completed", experiment=e, seed=s, run_dir=f"{e}_{s}", cohort=workflow.cohort,
                               evaluation_identity=dict(source="fixture"),
                               metrics=dict(val={"mAP50-95": .3 + .01 * kaggle.EXPERIMENTS.index(e)}, extended={},
                                            checkpoint_sha256=f"{e}_{s}"))
                          for e, s in pairs]
    analysis = workflow.analyze()
    assert analysis["missing"] == []
    summary = analysis["factorial"]["mAP50-95"]
    assert summary["complete_seeds"] == [42, 7, 21] and summary["missing"] == []
    assert summary["effects"]["refinement"]["n"] == 3
    assert analysis["conditions"]["yolo_refine_on"]["val"]["mAP50-95"]["n"] == 5
    assert analysis["conditions"]["yolo_refine_off"]["val"]["mAP50-95"]["n"] == 3
