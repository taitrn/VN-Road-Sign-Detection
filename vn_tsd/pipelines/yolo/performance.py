"""Protocol-neutral YOLO performance controls and measured stage diagnostics."""
from __future__ import annotations

import contextlib
import shutil
import subprocess
import threading
import time

DEFAULTS = dict(distributed_eval=True, single_pass_validation=False, grouped_nms=True,
                ram_cache_mb=0, profile=False, cudnn_benchmark=False,
                parity_once_per_variant=False, skip_native_checkpoints=False)


def settings(cfg):
    supplied = cfg.get("runtime_cfg", {}).get("yolo_performance", {})
    if not isinstance(supplied, dict) or set(supplied) - set(DEFAULTS):
        raise ValueError("Unsupported runtime_cfg.yolo_performance settings")
    result = dict(DEFAULTS, **supplied)
    for key, value in result.items():
        if key == "ram_cache_mb":
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 16384:
                raise ValueError("ram_cache_mb must be an integer in [0,16384], per process")
        elif not isinstance(value, bool):
            raise ValueError(f"yolo_performance.{key} must be boolean")
    return result


class StageTimer:
    """Host durations and CUDA event spans; synchronize only when reporting a profile."""
    def __init__(self, enabled=False, device=None):
        self.enabled, self.device = enabled, device
        self.reset()

    def reset(self):
        self.host, self.events = {}, {}

    def start(self):
        if not self.enabled:
            return None
        event = None
        if getattr(self.device, "type", None) == "cuda":
            import torch
            event = torch.cuda.Event(enable_timing=True)
            event.record()
        return time.perf_counter(), event

    def stop(self, stage, token):
        if token is None:
            return
        started, event = token
        self.host[stage] = self.host.get(stage, 0.0) + time.perf_counter() - started
        if event is not None:
            import torch
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.events.setdefault(stage, []).append((event, end))

    @contextlib.contextmanager
    def measure(self, stage):
        token = self.start()
        try:
            yield
        finally:
            self.stop(stage, token)

    def report(self):
        gpu = {}
        if self.events:
            import torch
            torch.cuda.synchronize(self.device)
            gpu = {key: sum(start.elapsed_time(end) for start, end in pairs) / 1000
                   for key, pairs in self.events.items()}
        return dict(host_seconds=dict(self.host), cuda_span_seconds=gpu,
                    scope="spans may overlap; host includes waits; CUDA spans are not utilization")


def gpu_snapshot():
    """A point-in-time device sample, never a claimed epoch utilization average."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return dict(status="unavailable")
    try:
        result = subprocess.run([executable, "--query-gpu=index,utilization.gpu,utilization.memory,memory.used,memory.total",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                timeout=3, check=True)
        return dict(status="sampled", scope="point-in-time device sample", columns=["index", "gpu_percent", "memory_percent",
                    "used_MiB", "total_MiB"], rows=[[value.strip() for value in line.split(",")]
                                                  for line in result.stdout.strip().splitlines()])
    except (OSError, subprocess.SubprocessError) as error:
        return dict(status="unavailable", reason=type(error).__name__)


class GPUUtilization:
    """Sample both devices off the training thread; retain the actual samples and scope."""
    def __init__(self, interval=2):
        self.interval, self.samples = interval, []
        self.done = threading.Event()
        self.started = time.perf_counter()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def _sample(self):
        while not self.done.is_set():
            sample = gpu_snapshot()
            self.samples.append(dict(elapsed_seconds=time.perf_counter()-self.started, **sample))
            if sample["status"] == "unavailable" or self.done.wait(self.interval):
                break

    def stop(self):
        self.done.set()
        self.thread.join(timeout=4)
        return dict(interval_seconds=self.interval, scope="whole epoch including validation, parity and saves",
                    samples=list(self.samples))
