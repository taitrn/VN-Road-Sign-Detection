import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('ultralytics')
from vn_tsd.pipelines.yolo.distributed import Context
from vn_tsd.pipelines.yolo.trainer import KhoaDetectionTrainer
from vn_tsd.pipelines.yolo.diagnostics import gradient_summary, upstream_identity


def trainer_fixture(tmp_path, *, amp=True, fused=False, lr=.0002):
    trainer = object.__new__(KhoaDetectionTrainer)
    trainer.context = Context({'device': 'cpu'})
    trainer.run_dir, trainer.diagnostics = tmp_path, True
    trainer.epoch, trainer.batch_index = 0, 0
    trainer.successful_updates = trainer.skipped_updates = trainer.optimizer_attempts = trainer._last_epoch_updates = 0
    trainer.epoch_start_updates = trainer.epoch_start_attempts = trainer.epoch_start_skips = 0
    trainer.model = torch.nn.Sequential(torch.nn.Linear(2, 1))
    trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=lr, fused=fused)
    trainer.scaler = torch.amp.GradScaler('cpu', enabled=amp)
    trainer.ema = None
    trainer.accumulate = 1
    trainer.best_epoch, trainer.coco_best = None, -float('inf')
    return trainer


@pytest.mark.parametrize('amp,fused', [(False, False), (True, False), (True, True)])
def test_actual_adamw_steps_and_skips_are_observed(tmp_path, amp, fused):
    trainer = trainer_fixture(tmp_path, amp=amp, fused=fused)
    for overflow in ([True, False] if amp else [False, False]):
        trainer.loss = trainer.model(torch.ones(2, 2)).square().mean()
        trainer.scaler.scale(trainer.loss).backward()
        if overflow:
            next(trainer.model.parameters()).grad.flatten()[0] = float('inf')
        trainer.optimizer_step()
    assert trainer.optimizer_attempts == 2
    assert trainer.successful_updates == (1 if amp else 2)
    assert trainer.skipped_updates == int(amp)
    rows = [json.loads(line) for line in (tmp_path / 'logs/optimizer_rank0.jsonl').read_text().splitlines()]
    steps = [row for row in rows if row['event'] == 'optimizer']
    assert steps[-1]['actual_update'] and steps[-1]['state_step_after'] == (1 if amp else 2)
    if amp:
        skipped = steps[0]
        assert not skipped['actual_update'] and skipped['scale_decreased']
        assert skipped['scaled']['nonfinite_tensors'] == skipped['unscaled']['nonfinite_tensors'] == 1
        assert skipped['state_step_after'] == 0
        assert skipped['learning_rates'] == [.0002]
        assert skipped['rank'] == skipped['local_rank'] == 0 and skipped['world'] == 1
    assert upstream_identity()['version'] == '8.4.202'


def test_zero_learning_rate_is_reported_without_claiming_parameter_change(tmp_path):
    trainer = trainer_fixture(tmp_path, amp=False, lr=0.)
    before = next(trainer.model.parameters()).detach().clone()
    trainer.loss = trainer.model(torch.ones(2, 2)).square().mean()
    trainer.loss.backward()
    trainer.optimizer_step()
    assert trainer.successful_updates == 1  # Adam state advances at LR=0; this is an optimizer step.
    assert torch.equal(before, next(trainer.model.parameters()))
    events = [json.loads(line) for line in (tmp_path / 'logs/optimizer_rank0.jsonl').read_text().splitlines()]
    assert events[-1]['learning_rates'] == [0.]


def test_zero_update_epoch_cannot_validate_or_save_best(tmp_path, monkeypatch):
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    trainer = trainer_fixture(tmp_path)
    trainer.train_loader = SimpleNamespace(dataset=SimpleNamespace(transforms=object()))
    monkeypatch.setattr(DetectionTrainer, 'save_model', lambda self: pytest.fail('No native checkpoint may be saved'))
    for action in (lambda: trainer._epoch_complete(trainer), trainer.validate, trainer.save_model):
        with pytest.raises(RuntimeError, match='without a successful optimizer update'):
            action()
    assert trainer.best_epoch is None and trainer.coco_best == -float('inf')
    assert not (tmp_path / 'checkpoints/checkpoint_best.pt').exists()
    rows = [json.loads(line) for line in (tmp_path / 'logs/optimizer_rank0.jsonl').read_text().splitlines()]
    assert rows[-1]['event'] == 'epoch' and rows[-1]['updates'] == rows[-1]['attempts'] == 0


def test_gradient_diagnostics_identify_refinement_gate():
    class Gate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.alpha = torch.nn.Parameter(torch.zeros(()))
    model = Gate()
    model.alpha.grad = torch.tensor(float('inf'))
    measured = gradient_summary(model)
    assert measured['nonfinite_names'] == ['alpha']
    assert measured['refinement_gate_gradients'] == {'alpha': 'inf'}


def test_pinned_smoke_warmup_and_accumulation(cache_cfg, tmp_path):
    from vn_tsd.pipelines.yolo.train import training_arguments
    trainer = object.__new__(KhoaDetectionTrainer)
    for epochs, batches, expected_warmup in ((1, 1, 0), (2, 4, 4)):
        cache_cfg['train'].update(epochs=epochs, batch_size=8)
        args = training_arguments(cache_cfg, tmp_path/'data.yaml', tmp_path, 2)
        trainer.args = SimpleNamespace(**args)
        trainer.epochs = epochs
        assert trainer._get_warmup_iterations(batches) == expected_warmup
        assert max(round(args['nbs']/args['batch']), 1) == 1


@pytest.mark.parametrize('attempts', [1, 4])
@pytest.mark.parametrize('rank', [0, 1])
def test_all_skipped_smoke_epochs_keep_guard_and_rank_evidence(tmp_path, attempts, rank):
    trainer = trainer_fixture(tmp_path)
    trainer.context.rank = rank  # Isolated rank-file test; no GPU/DDP claim.
    trainer.context.local_rank = rank
    trainer.context.main = rank == 0
    trainer.train_loader = SimpleNamespace(dataset=SimpleNamespace(transforms=object()))
    for _ in range(attempts):
        trainer.loss = trainer.model(torch.ones(2,2)).square().mean()
        trainer.scaler.scale(trainer.loss).backward()
        next(trainer.model.parameters()).grad.flatten()[0] = float('inf')
        trainer.optimizer_step()
    assert trainer.optimizer_attempts == trainer.skipped_updates == attempts
    assert trainer.successful_updates == 0
    with pytest.raises(RuntimeError, match=f'rank={rank}'):
        trainer._epoch_complete(trainer)
    rows = [json.loads(line) for line in (tmp_path/f'logs/optimizer_rank{rank}.jsonl').read_text().splitlines()]
    assert rows[-1]['updates'] == 0 and rows[-1]['skipped'] == attempts
    assert all(row['rank'] == rank for row in rows)
