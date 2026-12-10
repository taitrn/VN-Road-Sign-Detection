"""Launcher-owned process group and synchronized setup/failure boundaries."""
from __future__ import annotations
from datetime import timedelta
import os


class Context:
    def __init__(self, runtime):
        self.rank = int(os.environ.get("RANK", "0"))
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.main = self.rank == 0
        self.owns_group = False
        if self.world < 1 or not 0 <= self.rank < self.world:
            raise ValueError("Invalid distributed rank/world size")
        if self.world > 1:
            if runtime.get("device", "cuda") != "cuda":
                raise RuntimeError("YOLO DDP requires CUDA, one visible GPU per worker")
            import torch
            import torch.distributed as dist
            if not torch.cuda.is_available():
                raise RuntimeError("YOLO DDP requires CUDA, one visible GPU per worker")
            if torch.cuda.device_count() < self.world or not 0 <= self.local_rank < torch.cuda.device_count():
                raise RuntimeError("Insufficient CUDA devices for launcher ranks")
            torch.cuda.set_device(self.local_rank)
            if not dist.is_initialized():
                dist.init_process_group("nccl", timeout=timedelta(seconds=int(runtime.get("ddp_timeout_seconds", 1800))))
                self.owns_group = True
            if dist.get_world_size() != self.world or dist.get_rank() != self.rank:
                raise RuntimeError("Launcher/process group mismatch")

    def phase(self, function):
        value, error = None, None
        try:
            value = function()
        except Exception as caught:
            error = f"rank {self.rank}: {type(caught).__name__}: {caught}"
        errors = [error]
        if self.world > 1:
            import torch.distributed as dist
            errors = [None] * self.world
            dist.all_gather_object(errors, error)
        if any(errors):
            raise RuntimeError("; ".join(e for e in errors if e))
        return value

    def main_call(self, function):
        value = self.phase(lambda: function() if self.main else None)
        if self.world > 1:
            import torch.distributed as dist
            values = [value]
            dist.broadcast_object_list(values, src=0)
            value = values[0]
        return value

    def close(self):
        if not self.owns_group:
            return
        import torch.distributed as dist
        if dist.is_initialized():
            # torchrun supervises hard worker failures; no unconditional final barrier.
            dist.destroy_process_group()
