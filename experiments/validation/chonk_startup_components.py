"""Qualify signed Megatron startup changes without constructing a training model."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

from apertus_amd.artifacts import sha256, write_json
from apertus_amd.entrypoint import verify_imports


CAP = "APERTUS_GPU_MEM_CAP_GIB"
MIB = 1 << 20
PROFILES = {
    ("eager-nccl", "--eager-nccl-init"): ("0aa4b4f0546bbc7e3231681772ae43871ac6a9dd", 8),
    ("allocator-cap",): ("df473de1283eed0530e57aae1a402a6140d6abde", 4),
}


def profile(argv, commit, world):
    """Accept only the two reviewed component call shapes and signed source pins."""
    argv = tuple(argv)
    if PROFILES.get(argv) != (commit, world):
        raise ValueError("unreviewed startup component arguments, source, or world size")
    return argv[0]


def eager_nccl(torch, initialize, rank, local, world):
    """Initialize Megatron PP2/EP4 groups, then verify small device collectives."""
    from megatron.core import mpu
    from megatron.training.argument_utils import ArgumentGroupFactory
    from megatron.training.config import DistributedInitConfig
    from megatron.training.global_vars import set_args

    parser = argparse.ArgumentParser()
    ArgumentGroupFactory(DistributedInitConfig).build_group(parser, "distributed init")
    args = parser.parse_args(["--eager-nccl-init", "--disable-gloo-process-groups"])
    vars(args).update(
        local_rank=local, rank=rank, world_size=world, distributed_timeout_minutes=3,
        fake_process_group=False, cuda_graph_impl="none", inprocess_restart=False,
        tensor_model_parallel_size=1, pipeline_model_parallel_size=2,
        virtual_pipeline_model_parallel_size=None, pipeline_model_parallel_comm_backend=None,
        context_parallel_size=1, hierarchical_context_parallel_sizes=None, hybrid_context_parallel=False,
        expert_model_parallel_size=4, expert_tensor_parallel_size=1,
        num_distributed_optimizer_instances=1, create_all_gather_group=False,
    )
    set_args(args)
    dist = torch.distributed
    device = torch.device(f"cuda:{local}")
    start = monotonic()
    try:
        initialize._initialize_distributed(None, None, None)
        elapsed = monotonic() - start
        if dist.group.WORLD.bound_device_id != device:
            raise ValueError("default process group did not bind the selected GPU")
        sizes = {}
        for name, group, size in (
            ("world", dist.group.WORLD, world),
            ("pipeline", mpu.get_pipeline_model_parallel_group(), 2),
            ("expert", mpu.get_expert_model_parallel_group(), 4),
        ):
            ranks = dist.get_process_group_ranks(group)
            value = torch.tensor([rank + 1], device=device, dtype=torch.int32)
            if len(ranks) != size or dist.get_backend(group) != "nccl":
                raise ValueError(f"wrong {name} group")
            dist.all_reduce(value, group=group)
            if value.item() != sum(r + 1 for r in ranks):
                raise ValueError(f"wrong {name} collective sum")
            sizes[name] = size
        return {"bound_device": str(device), "groups": sizes, "init_seconds": elapsed}
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def allocator_cap(torch, initialize, rank, local):
    """Prove one above-cap request raises a Python OOM without filling device memory."""
    if os.environ.get(CAP) != "0.25" or os.environ.get("PYTORCH_HIP_ALLOC_CONF") != "expandable_segments:True":
        raise ValueError("unexpected allocator component environment")
    device = torch.device(f"cuda:{local}")
    torch.cuda.set_device(device)
    initialize._apply_gpu_memory_cap(os.environ[CAP], device, rank)
    small = torch.ones((MIB,), device=device, dtype=torch.uint8)
    if small[-1].item() != 1:
        raise ValueError("below-cap allocation failed its value check")
    before = torch.cuda.memory_stats(device)
    try:
        torch.empty((512 * MIB,), device=device, dtype=torch.uint8)
    except torch.cuda.OutOfMemoryError as error:
        message = str(error)
    else:
        raise ValueError("512 MiB allocation unexpectedly succeeded under a 256 MiB cap")
    after = torch.cuda.memory_stats(device)
    if after["num_ooms"] <= before["num_ooms"] or "allowed" not in message:
        raise ValueError("expected allocator OOM with the explicit cap in its message")
    return {"device": str(device), "cap_bytes": 256 * MIB, "rejected_bytes": 512 * MIB,
            "reserved_before": before["reserved_bytes.all.current"], "oom_message": message}


def run(output, source, argv):
    """Run exactly one component against verified imports from the frozen archive."""
    record = json.loads(Path("/apertus/source/manifest.json").read_text())
    rank, local, world = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    kind = profile(argv, record["selection"]["commit"], world)
    expected = record["files"]
    for name in ("pretrain_gpt.py", "megatron/training/initialize.py"):
        if sha256(source / name) != expected[name]:
            raise ValueError(f"changed source: {name}")
    import torch
    from megatron.training import initialize

    if not torch.version.hip or not torch.__version__.startswith("2.14.0+rocm10.1.0"):
        raise ValueError("component requires the pinned ROCm Torch build")
    if not torch.cuda.get_device_properties(local).gcnArchName.startswith("gfx942"):
        raise ValueError("component requires a gfx942 GPU")
    verify_imports(source, expected)
    if kind == "eager-nccl":
        if CAP in os.environ:
            raise ValueError("cap must be absent from the eager-init component")
        detail = eager_nccl(torch, initialize, rank, local, world)
    else:
        detail = allocator_cap(torch, initialize, rank, local)
    count = verify_imports(source, expected)
    write_json(output / f"startup-component-{rank}.json", {
        "rank": rank, "local_rank": local, "kind": kind, "torch": torch.__version__,
        "verified_modules": count, **detail,
    })


def check(directory):
    """Require evidence from all ranks; do not claim training or throughput."""
    plan = json.loads((directory / "resolved.json").read_text())
    gpus = plan["resources"]["gpus_per_node"]
    world = plan["resources"]["nodes"] * gpus
    kind = profile(plan["args"], plan["source"]["commit"], world)
    output = directory / "output"
    for rank in range(world):
        row = json.loads((output / f"startup-component-{rank}.json").read_text())
        if (row["rank"], row["local_rank"], row["kind"]) != (rank, rank % gpus, kind) or not row["verified_modules"]:
            raise ValueError(f"wrong startup component receipt on rank {rank}")
        if not (output / f"buddyinfo-{rank - rank % gpus}.txt").is_file():
            raise ValueError(f"missing node startup telemetry for rank {rank}")
        if kind == "eager-nccl":
            if row["bound_device"] != f"cuda:{rank % gpus}" or row["groups"] != {"world": world, "pipeline": 2, "expert": 4}:
                raise ValueError(f"missing device binding or collective receipt on rank {rank}")
        elif (row["cap_bytes"], row["rejected_bytes"], "allowed" in row["oom_message"]) != (256 * MIB, 512 * MIB, True):
            raise ValueError(f"missing cap rejection receipt on rank {rank}")
    write_json(output / "checks.json", {"status": "passed", "component": kind, "ranks": world,
                                       "training": "not run"})


if __name__ == "__main__":
    if sys.argv[1] == "train" and sys.argv[4] == "pretrain_gpt.py":
        run(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(), sys.argv[5:])
    elif sys.argv[1] == "check":
        check(Path(sys.argv[2]))
    else:
        raise ValueError("unknown startup component invocation")
