"""Explicit protocol locks protect test evaluation from accidental tuning."""
from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime, timezone
from vn_tsd.data.dataset_contract import content_hash, file_hash
from vn_tsd.utils.io import save_json


def verify_test_lock(path, config_hash, split_hash, checkpoint_hash=None):
    path = Path(path)
    if not path.is_file():
        raise ValueError("Test evaluation requires a locked protocol.json; use validation while tuning")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if (protocol.get("locked") is not True or protocol.get("config_sha256") != config_hash
            or protocol.get("dataset_split_hashes", {}).get("test") != split_hash
            or (checkpoint_hash is not None and protocol.get("checkpoint_sha256") != checkpoint_hash)):
        raise ValueError("Test protocol is unlocked or does not match the saved experiment")
    return protocol


def lock_run_protocol(run_dir, *, note):
    from vn_tsd.utils.io import load_yaml
    run_dir = Path(run_dir)
    if not note.strip():
        raise ValueError("Record the selection rule/design freeze in a nonempty note")
    cfg = load_yaml(run_dir / "resolved_config.yaml")
    identity = json.loads((run_dir / "dataset_identity.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if metrics.get("status") != "completed":
        raise ValueError("Only a successfully completed run can be locked")
    checkpoint_hash = file_hash(run_dir / "checkpoints/checkpoint_best.pt")
    path = run_dir / "protocol.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("locked"):
            verify_test_lock(path, content_hash(cfg), identity["splits"]["test"]["sha256"], checkpoint_hash)
            return path
    save_json(dict(locked=True, locked_at_utc=datetime.now(timezone.utc).isoformat(),
                   config_sha256=content_hash(cfg),
                   checkpoint_sha256=checkpoint_hash,
                   provenance_sha256=file_hash(run_dir / "provenance.json"),
                   dataset_split_hashes={s: data["sha256"] for s, data in identity["splits"].items()},
                   primary="mAP50-95", hypothesis_metric="AP_small", note=note,
                   seed=cfg["seed"], planned_paired_seeds=cfg.get("seeds", [42, 7, 21, 123, 2026]),
                   experiment=dict(refine=cfg["model"]["refine"]["enabled"],
                                   online=cfg.get("online_preprocess", {}).get("enabled", False)),
                   selection_rule="Select configuration using validation; highest best validation mAP50-95 selects handoff seed, smaller seed breaks ties",
                   historical_test_exposure="The supplied IPCV test benchmark was previously exposed; not a blind holdout"), path)
    return path
