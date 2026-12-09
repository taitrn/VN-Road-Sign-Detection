"""Local, streaming smoke evidence; diagnostic archives are never model handoffs."""
from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import platform
import re
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path

from vn_tsd.data.dataset_contract import file_hash
from vn_tsd.pipelines.yolo.progress import Progress, StreamSanitizer, is_notebook, message, run_streamed


def number(value):
    value = float(value)
    return value if math.isfinite(value) else str(value)


def append_event(run, rank, event, **fields):
    path = Path(run) / "logs" / f"optimizer_rank{rank}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(event=event, rank=rank, **fields), allow_nan=False) + "\n")
        stream.flush()


def gradient_summary(model):
    import torch
    pairs = [(name, param.grad) for name, param in model.named_parameters() if param.grad is not None]
    finite = torch.stack([torch.isfinite(grad).all() for _, grad in pairs]).cpu().tolist() if pairs else []
    bad = [name for (name, _), valid in zip(pairs, finite) if not valid]
    gates = {name: number(grad.detach().float().item()) for name, grad in pairs
             if name == "alpha" or name.endswith(".alpha")}
    return dict(gradient_tensors=len(pairs), nonfinite_tensors=len(bad),
                nonfinite_names=bad[:20], nonfinite_names_truncated=len(bad) > 20, refinement_gate_gradients=gates)


def augmentation_graph(transform, seen=None):
    seen = set() if seen is None else seen
    name = type(transform).__name__
    if name == "Albumentations":
        raise RuntimeError("Unexpected Albumentations in explicit YOLO augmentation graph")
    if id(transform) in seen:
        return dict(type=name, reused=True)
    seen.add(id(transform))
    result = dict(type=name)
    for key in ("p", "degrees", "translate", "scale", "hgain", "sgain", "vgain"):
        value = getattr(transform, key, None)
        if isinstance(value, (int, float, bool)):
            result[key] = value
    result["children"] = [augmentation_graph(child, seen) for child in getattr(transform, "transforms", [])]
    if getattr(transform, "pre_transform", None) is not None:
        result["pre_transform"] = augmentation_graph(transform.pre_transform, seen)
    return result


def upstream_identity():
    from ultralytics.engine.trainer import BaseTrainer
    path = Path(inspect.getfile(BaseTrainer))
    digest = hashlib.sha256(path.read_bytes()).digest()
    wheel_hash = next((f.hash.value for f in importlib.metadata.files("ultralytics")
                       if f.as_posix() == "ultralytics/engine/trainer.py" and f.hash), None)
    return dict(version=importlib.metadata.version("ultralytics"), trainer_sha256=digest.hex(),
                matches_installed_wheel_record=(base64.urlsafe_b64encode(digest).decode().rstrip("=") == wheel_hash)
                if wheel_hash else None)


def runtime_details(trainer):
    import torch
    return dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), upstream=upstream_identity(),
                rank=trainer.context.rank, local_rank=trainer.context.local_rank, world=trainer.context.world,
                device=str(trainer.device), seed=trainer.experiment_cfg["seed"],
                requested_amp=trainer.args.amp, effective_amp=bool(trainer.amp),
                scaler=type(trainer.scaler).__name__, scaler_enabled=trainer.scaler.is_enabled(),
                initial_scale=number(trainer.scaler.get_scale()), optimizer=type(trainer.optimizer).__name__,
                fused=[group.get("fused", False) for group in trainer.optimizer.param_groups],
                nominal_accumulation=trainer.accumulate, batches_per_epoch=len(trainer.train_loader),
                warmup_iterations=trainer._get_warmup_iterations(len(trainer.train_loader)),
                warmup_epochs_requested=trainer.args.warmup_epochs, close_mosaic=trainer.args.close_mosaic,
                graph=augmentation_graph(trainer.train_loader.dataset.transforms))


def save_upstream_sources(run):
    """Capture the runtime's real implementations, including Kaggle's torch version."""
    from ultralytics.engine.trainer import BaseTrainer
    import torch
    for label, obj in (("trainer", BaseTrainer), ("grad_scaler", torch.amp.GradScaler),
                       ("adamw", torch.optim.AdamW), ("adam", torch.optim.Adam)):
        source = Path(inspect.getfile(obj))
        target = Path(run) / "logs" / f"upstream_{label}.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())


def write_failure(run, rank):
    text = traceback.format_exc()
    key = os.environ.get("WANDB_API_KEY")
    if key:
        text = text.replace(key, "[REDACTED]")
    path = Path(run) / "logs" / f"traceback_rank{rank}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


DEFAULT_MAX_LOG_BYTES = 50 * 1024 * 1024

_EPOCH_RE = re.compile(
    r"\[(?P<stage>\w+)\]\s+Epoch\s+(?P<ep>\d+)\s*/\s*(?P<tot>\d+)"
    r"\s*\|\s*train_loss:\s*(?P<tl>[0-9.]+)\s*\|\s*val_loss:\s*(?P<vl>[0-9.]+)"
    r"\s*\|\s*mAP50-95:\s*(?P<map>N/A|[0-9.]+)\s*\|\s*mAP50:\s*(?P<map50>N/A|[0-9.]+)"
)
_CKPT_RE = re.compile(
    r"\[Checkpoint progress\]\s+best_epoch=(?P<best>\S+)\s+best_val_mAP50-95=(?P<bval>[0-9.]+)"
    r"\s+patience=(?P<pat>\S+)\s+elapsed=(?P<el>\S+)\s+ETA[^=]*=(?P<eta>\S+)"
)


class ConciseTrainingFilter:
    """Collapse multi-line per-epoch subprocess noise into 1 crisp line per epoch on notebook UI."""

    def __init__(self, target):
        self.target = target
        self.sanitizer = StreamSanitizer(self._Sink(self))
        self._buf = ""
        self._pending_epoch: str | None = None

    class _Sink:
        def __init__(self, owner):
            self.owner = owner

        def write(self, text: str):
            self.owner._accept(text)
            return len(text)

        def flush(self):
            pass

    def write(self, text: str):
        self.sanitizer.write(text)
        return len(text)

    def flush(self):
        self.target.flush()

    def finish(self):
        self.sanitizer.finish()
        if self._buf:
            self._handle_line(self._buf)
            self._buf = ""
        if self._pending_epoch is not None:
            self._emit(self._pending_epoch)
            self._pending_epoch = None
        self.target.flush()

    def _emit(self, line: str) -> None:
        self.target.write(line + "\n")
        self.target.flush()

    def _accept(self, text: str) -> None:
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._handle_line(line.rstrip("\r"))

    def _handle_line(self, line: str) -> None:
        stripped = line.strip()
        if not stripped:
            return
        m_ep = _EPOCH_RE.search(stripped)
        if m_ep:
            if self._pending_epoch is not None:
                self._emit(self._pending_epoch)
            star = " ★" if "[BEST VAL" in stripped else ""
            ep = int(m_ep.group("ep"))
            tot = int(m_ep.group("tot"))
            tl = float(m_ep.group("tl"))
            vl = float(m_ep.group("vl"))
            self._pending_epoch = (
                f"  [ep {ep:02d}/{tot:02d}] loss {tl:.3f}/{vl:.3f} | "
                f"val mAP50-95={m_ep.group('map')} (mAP50={m_ep.group('map50')}){star}"
            )
            return
        m_ck = _CKPT_RE.search(stripped)
        if m_ck and self._pending_epoch is not None:
            combined = (
                f"{self._pending_epoch} | best_ep={m_ck.group('best')} "
                f"({float(m_ck.group('bval')):.4f}) | pat {m_ck.group('pat')} | ETA {m_ck.group('eta')}"
            )
            self._pending_epoch = None
            self._emit(combined)
            return
        if self._pending_epoch is not None:
            self._emit(self._pending_epoch)
            self._pending_epoch = None
        if "View run at " in stripped:
            url = stripped.split("View run at ", 1)[1].strip()
            self._emit(f"  [W&B] {url}")
        elif stripped.startswith(("[train] early stopping", "[Disk guard]")):
            self._emit(f"  {stripped}")
        elif any(err in stripped for err in ("Traceback (most recent call last)", "RuntimeError:", "ValueError:", "FloatingPointError:")):
            self._emit(f"  {stripped}")


def _tail_lines(path: Path, count: int = 45) -> str:
    if not path.is_file():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-count:])
    except OSError:
        return ""


def run_logged(command, log_path, *, clean_stdout=None, concise=False, max_log_bytes=DEFAULT_MAX_LOG_BYTES, **kwargs):
    """Keep notebook streaming clean while teeing raw CR frames to disk with a size guard."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    notebook = sys.stdout
    use_clean = bool(clean_stdout) if clean_stdout is not None else is_notebook(notebook)
    if concise:
        console_out = ConciseTrainingFilter(notebook)
    else:
        console_out = StreamSanitizer(notebook) if use_clean else notebook
    cap = int(max_log_bytes) if max_log_bytes is not None else 0
    backup_path = path.with_name(path.name + ".1")
    state = {"log": path.open("w", encoding="utf-8", newline=""), "written": 0, "warned": False}

    def _rotate() -> None:
        state["log"].flush()
        state["log"].close()
        os.replace(path, backup_path)
        state["log"] = path.open("w", encoding="utf-8", newline="")
        state["written"] = 0
        if not state["warned"]:
            state["warned"] = True
            message(f"[Disk guard] {path.name} reached {cap / (1024 * 1024):.1f} MB; rotated to {backup_path.name}")

    class Tee:
        def write(self, text):
            remaining = text
            while remaining:
                if cap > 0:
                    room = cap - state["written"]
                    if room <= 0:
                        _rotate()
                        room = cap
                    encoded = remaining.encode("utf-8", errors="replace")
                    if len(encoded) > room:
                        piece = encoded[:room].decode("utf-8", errors="ignore")
                        if not piece:
                            _rotate()
                            piece = remaining[:1]
                        state["log"].write(piece)
                        state["written"] += len(piece.encode("utf-8", errors="replace"))
                        remaining = remaining[len(piece):]
                        continue
                    state["log"].write(remaining)
                    state["written"] += len(encoded)
                else:
                    state["log"].write(remaining)
                remaining = ""
            return console_out.write(text)
        def flush(self):
            state["log"].flush()
            console_out.flush()

    failed_exc: subprocess.CalledProcessError | None = None
    try:
        return run_streamed(command, stream=Tee(), sanitize=False, **kwargs)
    except subprocess.CalledProcessError as exc:
        failed_exc = exc
        raise
    finally:
        try:
            if isinstance(console_out, (StreamSanitizer, ConciseTrainingFilter)):
                console_out.finish()
        finally:
            state["log"].close()
            if concise and failed_exc is not None:
                tail = _tail_lines(path)
                if tail:
                    message(f"[Failure log tail from {path.name}]\n{tail}")


def diagnostic_zip(destination, runs, reports=()):
    """Whitelist evidence, excluding dataset staging, weights, credentials and W&B stores."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    files = []
    for index, run in enumerate(map(Path, runs)):
        for name in ("experiment.json", "resolved_config.yaml", "effective_config.json", "provenance.json",
                     "run_meta.json", "dataset_identity.json", "failure.json", "history.json"):
            files.append((run / name, f"runs/{index:03}_{run.name}/{name}"))
        for path in sorted((run / "logs").glob("*")):
            if path.suffix in (".json", ".jsonl", ".txt", ".log"):
                files.append((path, f"runs/{index:03}_{run.name}/logs/{path.name}"))
    files.extend((Path(p), f"reports/{index:03}_{Path(p).name}") for index, p in enumerate(reports))
    manifest = {}
    with Progress("Package diagnostic evidence"), zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED) as archive:
        for path, name in files:
            if path.is_file() and not path.is_symlink():
                archive.write(path, name)
                manifest[name] = dict(sha256=file_hash(path), bytes=path.stat().st_size)
        archive.writestr("diagnostic_manifest.json", json.dumps(dict(
            purpose="diagnostic-only; not a valid checkpoint handoff", files=manifest), indent=2))
    destination.with_suffix(".zip.sha256").write_text(f"{file_hash(destination)}  {destination.name}\n", encoding="utf-8")
    message(f"Diagnostic ZIP: {destination}")
    return destination
