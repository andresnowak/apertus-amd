"""Four-update GH200 Chonk run with Nsight windows on one rank per pipeline stage.

Self-contained by contract: the runtime copies only this file into the run.

Every rank runs the verified entrypoint with the signed FLA KDA backward module
(``/apertus/auxiliary.py``, the same file as the AMD batched-P2P profile) and a
train-step wrapper that rejects skipped or nonfinite updates and records memory
and the CUDA stack limit at each update boundary. Ranks 0, 16, 32 and 48 replace
their process image with ``nsys profile`` (same PID and environment) and re-enter
this script behind a guard; they capture steady combined-1F1B calls 33-40 and the
optimizer step of updates 3 and 4 as one cudaProfilerApi range with NVTX labels,
matching the AMD ROCprof windows.

``check`` requires four finite updates on every rank, Megatron's per-stream TE
cuBLAS workspace, a released autotune stack reservation (updates 2-4 start with a
stack limit no higher than update 1 did; Megatron lowers it after each step when
APERTUS_CUDA_STACK_LIMIT_RESET is set and later kernels regrow it slightly) and a
nonempty Nsight report with complete windows for every profiled rank. It does not
validate numerics against a reference or performance.
"""

import ctypes
from contextlib import nullcontext
from functools import wraps
import hashlib
import importlib.abc
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import socket
import sys

from apertus_amd.artifacts import write_json
from apertus_amd.entrypoint import train

NSYS = os.environ.get("APERTUS_NSYS", "/usr/local/bin/nsys")  # tests override
CHILD_GUARD = "APERTUS_NSYS_CHILD"
FROZEN = Path("/apertus/resolved.json")
WORLD = 64
UPDATES = (1, 2, 3, 4)
PROFILE_RANKS = (0, 16, 32, 48)
PROFILE_UPDATES = (3, 4)
PROFILE_START_CALL = 33
PROFILE_CALLS = 8
STACK_LIMIT = 1024
NSYS_FLAGS = ["--sample=none", "--cpuctxsw=none", "--trace=cuda,nvtx",
              "--capture-range=cudaProfilerApi", "--capture-range-end=stop"]
KDA_MODULE = "fla.ops.kda.chunk_bwd"
KDA_FILE = Path("/apertus/auxiliary.py")
KDA_BASELINE_SHA = "069395c9232647f5a4b82fa2dfe7ca077423016d4b641f2696f9d6328dc2e9be"
KDA_RELEASE_SHA = "79d34bd5711a71e455a6b0346085c9431f5b224a5766ed839468a8902ead0e21"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class KDAReleaseFinder(importlib.abc.MetaPathFinder):
    """Resolve only the signed KDA backward module from the frozen auxiliary file."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname == KDA_MODULE:
            return importlib.util.spec_from_file_location(fullname, KDA_FILE)
        return None


def install_kda_release() -> None:
    if any(name == "fla" or name.startswith("fla.") for name in sys.modules):
        raise ValueError("FLA imported before the signed KDA module was selected")
    stock = Path(importlib.util.find_spec("fla").submodule_search_locations[0]) / "ops/kda/chunk_bwd.py"
    if (sha256(stock) != KDA_BASELINE_SHA or sha256(KDA_FILE) != KDA_RELEASE_SHA
            or importlib.metadata.version("flash-linear-attention") != "0.5.2"):
        raise ValueError("unexpected FLA package or KDA module bytes")
    sys.meta_path.insert(0, KDAReleaseFinder())


def stack_limit() -> int:
    value = ctypes.c_size_t()
    if ctypes.CDLL("libcuda.so.1").cuCtxGetLimit(ctypes.byref(value), ctypes.c_int(0)) != 0:
        raise RuntimeError("cuCtxGetLimit(CU_LIMIT_STACK_SIZE) failed")
    return value.value


def memory(torch) -> dict:
    free, total = torch.cuda.mem_get_info()
    return {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved(),
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "peak_reserved": torch.cuda.max_memory_reserved(), "free": free, "total": total,
            "stack_limit": stack_limit()}


def capture(update: int, rank: int, record: dict):
    """Patch the schedule and optimizer step so update 3 call 33 to update 4's step is captured."""
    import torch
    from megatron.core import parallel_state
    from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer as Optimizer
    from megatron.core.pipeline_parallel import schedules

    if parallel_state.get_pipeline_model_parallel_rank() != rank // 16:
        raise ValueError(f"profiled rank {rank} is not on pipeline stage {rank // 16}")
    name = "combined_1f1b_schedule_for_interleaved_pipelining"
    combined, step = getattr(schedules, name), Optimizer.step_after_grad_norm
    last = PROFILE_START_CALL + PROFILE_CALLS - 1
    counts = {"calls": 0, "steps": 0}

    @wraps(combined)
    def captured_call(*args, **kwargs):
        counts["calls"] += 1
        calls = counts["calls"]
        if update == PROFILE_UPDATES[0] and calls == PROFILE_START_CALL:
            torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
        label = f"apertus-update-{update}-steady-call-{calls}"
        with torch.cuda.nvtx.range(label) if PROFILE_START_CALL <= calls <= last else nullcontext():
            return combined(*args, **kwargs)

    @wraps(step)
    def captured_step(*args, **kwargs):
        counts["steps"] += 1
        if counts["calls"] < last or counts["steps"] != 1:
            raise RuntimeError("unexpected optimizer boundary during capture")
        with torch.cuda.nvtx.range(f"apertus-update-{update}-optimizer"):
            value = step(*args, **kwargs)
        if update == PROFILE_UPDATES[-1]:
            torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())
        return value

    def restore():
        setattr(schedules, name, combined)
        Optimizer.step_after_grad_norm = step
        if counts["calls"] < last or counts["steps"] != 1:
            raise RuntimeError(f"update {update} missed capture windows: {counts}")
        record["windows"].append({"update": update, **counts})

    setattr(schedules, name, captured_call)
    Optimizer.step_after_grad_norm = captured_step
    return restore


def install_update_checks(output: Path, rank: int, profiled: bool) -> dict:
    """Wrap Megatron's train_step; returns the record written after training."""
    import torch
    from megatron.training import training
    from transformer_engine.pytorch.cpp_extensions import gemm

    import megatron.core.extensions.transformer_engine  # noqa: F401  installs the per-stream workspace

    record = {"rank": rank, "hostname": socket.gethostname(), "updates": [], "windows": [],
              "per_stream_workspace": bool(getattr(gemm.get_cublas_workspace, "_megatron_per_stream", False))}
    original = training.train_step

    @wraps(original)
    def train_step(*args, iteration=None, **kwargs):
        update = iteration + 1
        if update != len(record["updates"]) + 1:
            raise RuntimeError(f"unexpected update {update}")
        entry = {"update": update, "begin": memory(torch)}
        restore = capture(update, rank, record) if profiled and update in PROFILE_UPDATES else None
        try:
            result = original(*args, iteration=iteration, **kwargs)
        finally:
            if restore is not None:
                restore()
        loss, skipped, checkpoint, exit_requested, _, grad_norm = result[:6]
        if skipped or checkpoint or exit_requested:
            raise RuntimeError(f"update {update} skipped, requested checkpoint, or requested exit")
        if not all(torch.isfinite(torch.as_tensor(v)).all() for v in loss.values()):
            raise RuntimeError(f"update {update} has a nonfinite loss")
        if grad_norm is not None and not math.isfinite(float(grad_norm)):
            raise RuntimeError(f"update {update} has a nonfinite gradient norm")
        entry.update(end=memory(torch), loss={k: float(torch.as_tensor(v).float().mean()) for k, v in loss.items()})
        record["updates"].append(entry)
        write_json(output / f"updates-{rank}.json", record)
        return result

    training.train_step = train_step
    return record


def run_train(output: Path, source: Path, entrypoint: str, argv: list[str]) -> None:
    rank = int(os.environ["RANK"])
    frozen = json.loads(FROZEN.read_text())
    if (int(os.environ["WORLD_SIZE"]) != WORLD or argv != frozen["args"]
            or os.environ.get("APERTUS_CUDA_STACK_LIMIT_RESET") != str(STACK_LIMIT)):
        raise ValueError("live inputs differ from the frozen GH200 profile")
    profiled = rank in PROFILE_RANKS
    if profiled and os.environ.get(CHILD_GUARD) != "1":
        directory = output / "nsys"
        directory.mkdir(exist_ok=True)
        inner = [sys.executable, str(Path(__file__).resolve()), "train", str(output), str(source), entrypoint, *argv]
        command = [NSYS, "profile", *NSYS_FLAGS, f"--output={directory / f'rank-{rank}'}", *inner]
        write_json(directory / f"profiled-{rank}.json", {"rank": rank, "hostname": socket.gethostname(),
                                                         "pid": os.getpid(), "argv": command})
        os.environ[CHILD_GUARD] = "1"
        os.execv(NSYS, command)
        return  # execv does not return; tests replace it
    record = {}

    def before_run():
        install_kda_release()
        record.update(install_update_checks(output, rank, profiled))

    train(output, source, entrypoint, argv, before_run=before_run)
    record["completed"] = [u["update"] for u in record["updates"]]
    write_json(output / f"complete-{rank}.json", record)


def check(run: Path) -> None:
    output = run / "output"
    problems = []
    for rank in range(WORLD):
        path = output / f"complete-{rank}.json"
        if not path.is_file():
            problems.append(f"rank {rank}: no completion record")
            continue
        record = json.loads(path.read_text())
        if tuple(record["completed"]) != UPDATES:
            problems.append(f"rank {rank}: updates {record['completed']}")
        if not record["per_stream_workspace"]:
            problems.append(f"rank {rank}: shared TE cuBLAS workspace")
        first = record["updates"][0]["begin"]["stack_limit"] if record["updates"] else 0
        if any(u["begin"]["stack_limit"] > first for u in record["updates"][1:]):
            problems.append(f"rank {rank}: autotune stack reservation not released after a step")
        if rank in PROFILE_RANKS:
            report = output / "nsys" / f"rank-{rank}.nsys-rep"
            if [w["update"] for w in record["windows"]] != list(PROFILE_UPDATES):
                problems.append(f"rank {rank}: incomplete capture windows")
            if not report.is_file() or report.stat().st_size == 0:
                problems.append(f"rank {rank}: missing Nsight report")
    peaks = {}
    for rank in range(WORLD):
        path = output / f"complete-{rank}.json"
        if path.is_file():
            updates = json.loads(path.read_text())["updates"]
            if updates:
                peaks[rank] = max(u["end"]["peak_reserved"] for u in updates)
    write_json(output / "checks.json", {
        "status": "failed" if problems else "passed",
        "scope": ("four finite updates, per-stream TE workspace, CUDA stack-limit reset and Nsight windows; "
                  "not numerical equivalence or performance"),
        "profiled_ranks": list(PROFILE_RANKS),
        "max_peak_reserved_bytes": max(peaks.values()) if peaks else None,
        "max_peak_reserved_rank": max(peaks, key=peaks.get) if peaks else None,
        "problems": problems})
    if problems:
        raise ValueError(f"GH200 profile checks failed: {problems[:8]}")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        run_train(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5:])
    elif sys.argv[1] == "check":
        check(Path(sys.argv[2]))
    else:
        raise ValueError(f"unknown operation: {sys.argv[1]}")
