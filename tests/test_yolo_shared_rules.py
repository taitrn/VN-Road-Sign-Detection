"""Shared-rule guards: W&B run name, in-epoch train_log bar, and parity reuse."""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("experiment, expected", [
    ("yolo_refine_on", r"yolo26m_s42_ep50_bs8_online_[0-9a-f]{8}"),
    ("yolo_baseline_off", r"yolo26m_s42_ep50_bs8_[0-9a-f]{8}"),
])
def test_run_name_follows_shared_template_without_variant_token(tmp_path, monkeypatch, experiment, expected):
    from tools import run_train
    from vn_tsd.pipelines.yolo import train as train_mod
    from vn_tsd.pipelines.yolo.tracking import run_tags
    seen = {}
    monkeypatch.setattr(train_mod.YOLOPipeline, "fit", lambda self: seen.update(cfg=self.cfg) or {})
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.chdir(ROOT)
    run_train.main(["--pipeline", "yolo26m", "--runtime", "configs/runtime/cpu.yaml",
                    "--overrides", f"configs/experiments/{experiment}.yaml", "--run-dir", str(tmp_path / "run")])
    assert re.fullmatch(expected, seen["cfg"]["train"]["run_name"])
    refine, online = experiment.split("_")[1:]
    assert run_tags(seen["cfg"]) == [refine, "online" if online == "on" else "offline"]


def test_native_pbar_is_replaced_by_train_log_bar(monkeypatch):
    pytest.importorskip("ultralytics")
    import ultralytics.engine.trainer as native
    from vn_tsd.pipelines.yolo import trainer as trainer_mod
    trainer = object.__new__(trainer_mod.KhoaDetectionTrainer)
    trainer.epoch, trainer.epochs, trainer.context = 0, 50, SimpleNamespace(main=True)
    original = native.TQDM
    seen = {}

    def fake_do_train(self):
        bar = native.TQDM(enumerate([10, 20, 30]), total=3)
        bar.set_description("1/50 3.6G native")  # must be ignored
        seen.update(items=list(bar), desc=bar.bar.desc, total=bar.bar.total)

    monkeypatch.setattr(trainer_mod.DetectionTrainer, "_do_train", fake_do_train)
    trainer._do_train()
    assert seen == dict(items=[(0, 10), (1, 20), (2, 30)], desc="[train] Epoch  1/50", total=3)
    assert native.TQDM is original
    trainer.tloss = {"box": 0.25, "cls": 0.5}
    trainer.timer = SimpleNamespace(stop=lambda *a: None, start=lambda: None)
    trainer.diagnostics, trainer.batch_index = False, 0
    trainer._batch_end(trainer)
    assert trainer._bar.bar.postfix == "loss=0.7500"


def test_parity_reference_runs_once_per_variant_then_reuses_marker(tmp_path, monkeypatch):
    pytest.importorskip("ultralytics")
    from vn_tsd.pipelines.yolo import coco_eval
    from vn_tsd.pipelines.yolo import trainer as trainer_mod
    from vn_tsd.pipelines.yolo.performance import StageTimer
    measured = dict(metrics={"mAP50-95": 0.4}, extended={}, predictions=[])
    references = []
    monkeypatch.setattr(trainer_mod.DetectionTrainer, "validate", lambda self: ({}, None))
    monkeypatch.setattr(coco_eval, "assert_parity", lambda reference, candidate: None)

    def evaluate(*args, reference=False, **kwargs):
        if reference:
            references.append(kwargs["per_rank_batch_size"])
        return measured
    monkeypatch.setattr(trainer_mod, "evaluate_model", evaluate)

    def run(name):
        trainer = object.__new__(trainer_mod.KhoaDetectionTrainer)
        trainer.context = SimpleNamespace(world=1, main=True, phase=lambda f: f(), main_call=lambda f: f())
        trainer._require_epoch_update = lambda: None
        trainer.ema = SimpleNamespace(ema=SimpleNamespace(model=[SimpleNamespace(end2end=True, xyxy=True)]))
        trainer.performance = dict(single_pass_validation=False, distributed_eval=False, parity_once_per_variant=True)
        trainer.timer = StageTimer(False)
        trainer.experiment_cfg = dict(eval=dict(batch_size=16), model=dict(refine=dict(enabled=True)))
        trainer.shared_cache = SimpleNamespace(records=dict(val=[1, 2, 3]))
        trainer.run_dir = tmp_path / name
        (trainer.run_dir / "logs").mkdir(parents=True)
        trainer.epoch, trainer.coco_best, trainer._parity_verified = 0, float("-inf"), False
        trainer.validate()
        return json.loads((trainer.run_dir / "logs/performance_parity.json").read_text(encoding="utf-8"))

    first, second = run("a"), run("b")
    assert references == [16]  # the second run of the same variant reuses the passed marker
    assert first["status"] == second["status"] == "passed"
    assert second["reused_cohort_variant_parity"] is True and "reused_cohort_variant_parity" not in first


def test_factorial_plan_three_full_seeds_then_online_on_pair(cache_cfg, tmp_path, monkeypatch):
    from vn_tsd.pipelines.yolo import experiments, train as train_mod
    pairs = experiments.factorial_pairs([42, 7, 21, 123, 2026])
    assert len(pairs) == 16 and pairs[:4] == [(e, 42) for e in experiments.EXPERIMENTS]
    assert pairs[12:] == [("yolo_baseline_on", 123), ("yolo_refine_on", 123),
                          ("yolo_baseline_on", 2026), ("yolo_refine_on", 2026)]
    weights = tmp_path / "yolo26m.pt"
    weights.write_bytes(b"weights")
    monkeypatch.setattr(train_mod, "provenance", lambda cfg: dict(
        git_commit="a" * 40, git_status="", source_sha256="src", versions={},
        python="3.10", prediction_policy="p", stopping_policy="s"))
    plan, cohort = experiments.prepare_matrix(cache_cfg["data"]["root"], weights,
                                              seeds=(42, 7, 21, 123, 2026), pairs=pairs)
    assert [(p["experiment"], p["cfg"]["seed"]) for p in plan] == pairs
    assert len(cohort["configurations"]) == 16
    with pytest.raises(ValueError, match="distinct pairs"):
        experiments.prepare_matrix(cache_cfg["data"]["root"], weights, seeds=(42,), pairs=[("yolo_refine_on", 7)])


def test_wandb_summary_keeps_selected_epoch_validation():
    from vn_tsd.pipelines.yolo.tracking import Tracking
    logged, summary = [], {}
    tracking = Tracking({"train": {"require_wandb": False}}, None, True)
    tracking.run = SimpleNamespace(log=lambda payload, step=None: logged.append(step),
                                   summary=SimpleNamespace(update=summary.update))

    def row(epoch, score, best):
        return dict(epoch=epoch, train_loss=1.0, val_loss=1.0, lr=1e-4, is_best=best, patience_count=0,
                    **{"mAP50-95": score, "mAP50": score + .2, "mAP75": score, "AR100": score + .1},
                    extended={"AP_small": score / 2, "mAP_medium": None})
    tracking.log(row(1, .30, True))
    tracking.log(row(2, .40, True))
    tracking.log(row(3, .35, False))  # Later, worse epoch must not overwrite the selected one.
    assert logged == [1, 2, 3]
    assert summary == {"best_epoch": 2, "best_val/mAP50-95": .40, "best_val/mAP50": pytest.approx(.60),
                       "best_val/mAP75": .40, "best_val/AR100": pytest.approx(.50), "best_val/AP_small": .20}
