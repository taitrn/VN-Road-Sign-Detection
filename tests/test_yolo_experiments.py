import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from vn_tsd.data.dataset_contract import content_hash, file_hash
from vn_tsd.pipelines.yolo.config import validate_config
from vn_tsd.pipelines.yolo.experiments import (
    EXPERIMENTS, claim_attempt, config_identity, discover_runs, factorial_summary,
    inspect_run, recover_run, verify_export,
)
from vn_tsd.pipelines.yolo.predict import PREDICTION_POLICY
from vn_tsd.utils.io import save_json, save_yaml


def test_fresh_attempts_and_collision_preserve_old_files(cache_cfg, tmp_path, monkeypatch):
    cfg = validate_config(cache_cfg)
    identifiers = iter([SimpleNamespace(hex="a" * 32), SimpleNamespace(hex="a" * 32), SimpleNamespace(hex="b" * 32)])
    monkeypatch.setattr("vn_tsd.pipelines.yolo.experiments.uuid.uuid4", lambda: next(identifiers))
    first = claim_attempt(tmp_path, EXPERIMENTS[0], cfg, {"source": "fixture"})
    save_json({"status": "failed"}, first / "failure.json")
    second = claim_attempt(tmp_path, EXPERIMENTS[0], cfg, {"source": "fixture"})
    assert first != second and (first / "failure.json").is_file()
    states = {Path(r["run_dir"]).name: r["state"] for r in discover_runs(tmp_path)}
    assert states == {first.name: "failed", second.name: "interrupted"}
    with pytest.raises(ValueError, match="resume is unsupported"):
        recover_run(first)


def test_config_identity_retains_budget_but_ignores_locations(cache_cfg):
    original = config_identity(cache_cfg)
    cfg = copy.deepcopy(cache_cfg)
    cfg["data"]["root"] = "relocated"
    cfg["train"]["run_name"] = "retry"
    assert config_identity(cfg) == original
    cfg["train"]["batch_size"] += 1
    assert config_identity(cfg) != original


def _completion_fixture(cache_cfg, tmp_path, monkeypatch):
    cfg = validate_config(cache_cfg)
    cfg["outputs"]["zip_after_train"] = True
    run = claim_attempt(tmp_path, EXPERIMENTS[0], cfg, {"source": "fixture"})
    save_yaml(cfg, run / "resolved_config.yaml")
    checkpoint = run / "checkpoints/checkpoint_best.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"synthetic-checkpoint-for-discovery-only")
    trained = dict(config_sha256=content_hash(cfg), checkpoint_sha256=file_hash(checkpoint), best_epoch=1)
    save_json(trained, run / "training_complete.json")
    save_json(dict(status="completed", test_status="completed", checkpoint_sha256=file_hash(checkpoint)), run / "metrics.json")
    names = ["metrics.json", "resolved_config.yaml", "training_complete.json", "checkpoints/checkpoint_best.pt",
             "dataset_identity.json", "provenance.json", "metrics_val.json", "predictions_val.json",
             "metrics_test.json", "predictions_test.json", "evaluation_provenance.json"]
    for name in names:
        if not (run / name).exists():
            save_json({}, run / name)
    save_json(dict(git_commit="fixture", source_sha256="fixture", versions={}, prediction_policy=PREDICTION_POLICY),
              run / "evaluation_provenance.json")
    save_json(dict(prediction_policy=PREDICTION_POLICY,
                   artifacts={n: file_hash(run / n) for n in names}), run / "completion.json")
    monkeypatch.setattr("vn_tsd.pipelines.yolo.model.load_checkpoint", lambda *a: (object(), trained))
    return run


def test_export_recovery_preserves_failure_diagnostics(cache_cfg, tmp_path, monkeypatch):
    run = _completion_fixture(cache_cfg, tmp_path, monkeypatch)
    save_json(dict(error="export fixture failure"), run / "failure.json")
    assert inspect_run(run)["state"] == "awaiting_export"
    result = recover_run(run)
    assert result["state"] == "completed"
    assert list(run.glob("failure_previous_*.json"))
    assert (run / "recovery.json").exists()
    verify_export(run)
    (run / "run.zip").write_bytes(b"truncated")
    assert inspect_run(run)["state"] == "awaiting_export"


def test_missing_evaluation_recoverable_but_changed_checkpoint_invalid(cache_cfg, tmp_path, monkeypatch):
    run = _completion_fixture(cache_cfg, tmp_path, monkeypatch)
    (run / "metrics_test.json").unlink()
    assert inspect_run(run)["state"] == "awaiting_evaluation"
    checkpoint = run / "checkpoints/checkpoint_best.pt"
    checkpoint.write_bytes(b"changed")
    assert inspect_run(run)["state"] == "invalid"
    with pytest.raises(ValueError, match="Cannot recover invalid"):
        recover_run(run)


def test_old_results_never_silently_count_as_completed(tmp_path):
    save_json(dict(status="completed"), tmp_path / "metrics.json")
    assert inspect_run(tmp_path)["state"] == "historical_unverified"


def factorial_runs(seeds=(42, 7)):
    return [dict(state="completed", experiment=experiment, seed=seed, cohort={"source": "fixture"},
                 metrics={"val": {"mAP50-95": value}, "extended": {"AP_small": None}})
            for seed in seeds for experiment, value in zip(EXPERIMENTS, [.2, .3, .4, .7])]


def test_matched_factorial_difference_of_differences_and_sample_std():
    result = factorial_summary(factorial_runs())
    assert result["complete_seeds"] == [42, 7]
    assert result["effects"]["interaction"]["mean"] == pytest.approx(.2)
    assert result["effects"]["refinement"]["mean"] == pytest.approx(.3)
    assert result["effects"]["augmentation"]["mean"] == pytest.approx(.2)
    assert result["effects"]["interaction"]["sample_std"] == pytest.approx(0)
    assert len(result["missing"]) == 4  # Seed 21 remains missing, not zero.
    single = factorial_summary(factorial_runs((42,)))
    assert single["effects"]["interaction"]["sample_std"] is None
    assert factorial_summary(factorial_runs(), metric="AP_small")["complete_seeds"] == []


def test_factorial_rejects_duplicates_and_incompatible_cohorts():
    runs = factorial_runs()
    with pytest.raises(ValueError, match="Duplicate"):
        factorial_summary(runs + [runs[0]])
    runs[0]["cohort"] = {"source": "other"}
    with pytest.raises(ValueError, match="incompatible"):
        factorial_summary(runs)
    runs = factorial_runs()
    runs[0]["evaluation_identity"] = {"source_sha256": "different"}
    with pytest.raises(ValueError, match="evaluation revisions"):
        factorial_summary(runs)


def test_partial_seed_excluded_from_paired_effects():
    runs = factorial_runs()
    runs.pop()
    result = factorial_summary(runs)
    assert result["complete_seeds"] == [42]
    assert result["effects"]["interaction"]["n"] == 1
    assert result["effects"]["interaction"]["sample_std"] is None


def test_matrix_resolves_shared_budget_and_rejects_changed_inputs(cache_cfg, tmp_path, monkeypatch):
    from vn_tsd.pipelines.yolo import experiments
    from vn_tsd.pipelines.yolo import train
    source = dict(git_commit="a" * 40, git_status="", source_sha256="fixture-source", versions={},
                  python="fixture", prediction_policy=PREDICTION_POLICY, stopping_policy="strict")
    monkeypatch.setattr(train, "provenance", lambda cfg: source)
    weights = tmp_path / "publisher.pt"
    weights.write_bytes(b"fixture-not-real-weights")
    plan, cohort = experiments.prepare_matrix(cache_cfg["data"]["root"], weights,
                                               experiments=[EXPERIMENTS[0]], seeds=[42])
    assert plan[0]["cfg"]["train"]["batch_size"] == 8
    assert plan[0]["cfg"]["eval"]["batch_size"] == 16
    calls = []
    monkeypatch.setattr(experiments, "run_logged", lambda command, log_path, **kw: calls.append(command))
    monkeypatch.setattr(experiments, "discover_runs", lambda root: [])
    monkeypatch.setattr(experiments, "inspect_run", lambda run: {"state": "completed"})
    experiments.launch_matrix(plan, cohort, tmp_path / "runs")
    assert len(calls) == 1
    assert "torch.distributed.run" in calls[0] and "--nproc_per_node=2" in calls[0]
    assert "--overrides" in calls[0] and "--run-dir" in calls[0]
    weights.write_bytes(b"changed fixture")
    with pytest.raises(ValueError, match="weights changed"):
        experiments.launch_matrix(plan, cohort, tmp_path / "runs")
    assert len(calls) == 1


def test_direct_cli_runs_record_compatible_factorial_cohort(cache_cfg, tmp_path):
    from vn_tsd.data.dataset_contract import load_cache
    from vn_tsd.pipelines.yolo.experiments import record_cli_attempt
    cache = load_cache(cache_cfg)
    source = dict(git_commit="fixture", source_sha256="fixture-source", versions={}, python="fixture",
                  prediction_policy=PREDICTION_POLICY, stopping_policy="strict")
    records = []
    for index, (refine, online) in enumerate(((False, False), (False, True), (True, False), (True, True))):
        cfg = validate_config(cache_cfg)
        cfg["seed"] = index
        cfg["model"]["refine"]["enabled"] = refine
        cfg["online_preprocess"]["enabled"] = online
        path = tmp_path / str(index)
        record_cli_attempt(path, cfg, cache, {"initialization_sha256": "fixture-weights"}, source)
        records.append(json.loads((path / "experiment.json").read_text()))
    assert [r["experiment"] for r in records] == list(EXPERIMENTS)
    assert all(r["cohort"] == records[0]["cohort"] for r in records)


def test_matrix_reports_completed_skipped_failed_and_remaining(monkeypatch, capsys):
    from vn_tsd.pipelines.yolo import experiments
    plan = [dict(experiment=f'fixture-{index}', cfg=dict(seed=index)) for index in range(4)]
    calls = []
    def launch(item, *args, **kwargs):
        calls.append(item['cfg']['seed'])
        if len(calls) == 3:
            raise RuntimeError('fixture failed run')
        return 'completed' if len(calls) == 1 else 'skipped'
    monkeypatch.setattr(experiments, '_launch_item', launch)
    with pytest.raises(RuntimeError, match='fixture failed run'):
        experiments.launch_matrix(plan, {}, 'unused')
    assert calls == [0, 1, 2]  # Retain fail-fast behavior and account for the unattempted run.
    text = capsys.readouterr().out
    assert 'completed=0 skipped=0 failed=0 remaining=4 total=4' in text
    assert 'completed=1 skipped=1 failed=1 remaining=1 total=4' in text
    assert 'run 3/4: fixture-2 seed=2' in text and '[Experiment matrix] FAILED | 3/4' in text
    assert 'ETA' not in text


def test_matrix_success_returns_original_inventory(monkeypatch, capsys):
    from vn_tsd.pipelines.yolo import experiments
    plan = [dict(experiment='fixture', cfg=dict(seed=42))]
    inventory = [dict(state='completed')]
    monkeypatch.setattr(experiments, '_launch_item', lambda *a, **kw: 'skipped')
    monkeypatch.setattr(experiments, 'discover_runs', lambda root: inventory)
    assert experiments.launch_matrix(plan, {}, 'unused') is inventory
    text = capsys.readouterr().out
    assert 'completed=0 skipped=1 failed=0 remaining=0 total=1' in text
    assert '[Experiment matrix] DONE | 1/1' in text
