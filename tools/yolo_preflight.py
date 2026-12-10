"""Tiny two-GPU NCCL/DDP and torchvision NMS probe; no optimizer or training run."""
from __future__ import annotations

import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args(argv)
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torchvision.ops import nms
    from vn_tsd.pipelines.yolo.distributed import Context
    from vn_tsd.utils.io import save_json

    context = Context(dict(device="cuda", ddp_timeout_seconds=args.timeout))
    try:
        if context.world != 2:
            raise ValueError("Launch this preflight with torch.distributed.run --nproc_per_node=2")
        device = torch.device("cuda", context.local_rank)
        value = torch.tensor(float(context.rank + 1), device=device)
        dist.all_reduce(value)
        if value.item() != 3:
            raise RuntimeError("NCCL all-reduce produced an unexpected result")
        model = DistributedDataParallel(torch.nn.Linear(2, 1, bias=False).to(device),
                                        device_ids=[context.local_rank])
        model(torch.ones(1, 2, device=device)).sum().backward()
        if not torch.isfinite(next(model.parameters()).grad).all():
            raise RuntimeError("DDP gradient preflight failed")
        kept = nms(torch.tensor([[0., 0., 1., 1.]], device=device), torch.ones(1, device=device), .5)
        if kept.tolist() != [0]:
            raise RuntimeError("CUDA torchvision NMS preflight failed")
        from vn_tsd.pipelines.yolo.predict import postprocess
        def prediction_parity():
            raw = torch.rand(2, 56, 256, generator=torch.Generator().manual_seed(42)).to(device)
            raw[:, :2] *= 640
            raw[:, 2:4] = raw[:, 2:4] * 80 - 5
            raw[:, :4, 0] = torch.tensor([600., 600., .001, .001], device=device)
            raw[:, 4:, 0] = 0
            raw[:, 55, 0] = 1
            reference = postprocess(raw, 2, grouped_nms=False)
            candidate = postprocess(raw, 2, grouped_nms=True)
            if any(not torch.equal(a, b) for a, b in zip(reference, candidate)):
                raise RuntimeError("CUDA class-wise NMS prediction parity failed")
        context.phase(prediction_parity)
        context.main_call(lambda: save_json(dict(status="completed", world_size=context.world,
                                                 backend=dist.get_backend(), all_reduce=3,
                                                 ddp_backward=True, cuda_nms=True,
                                                 classwise_prediction_parity=True), args.output))
    finally:
        context.close()


if __name__ == "__main__":
    main()
