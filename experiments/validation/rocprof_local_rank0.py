"""Profile local rank 0 of every node with the image's rocprofv3.

Self-contained by contract: the runtime copies only this file into the run, so it
must not import sibling validation scripts. Ranks whose Slurm local rank is not
the profiled one run the ordinary verified entrypoint unchanged. Each profiled
rank writes its launch intent, then replaces its process image with rocprofv3
(same PID and environment plus the profiler preload); the relaunched command
re-enters this script behind a guard and runs the same verified training under
the profiler, recording which optional instrumentation ran.

Three independent switches select the optional instrumentation on profiled ranks;
each records its state in ranges-<rank>.json and output/checks.json:

- MARKER_TRACE_ENABLED appends --marker-trace to the rocprofv3 command so
  NVTX/ROCTx ranges appear in the trace.
- NVTX_RANGES_ENABLED runs a before_run hook, strictly before any megatron
  import, that registers an nvtx-package shim backed by torch.cuda.nvtx (the
  image does not ship the nvtx package and Megatron's decorated sites resolve
  nvtx.annotate at import) and then calls
  megatron.core.utils.configure_nvtx_profiling(True). Only this combination
  makes Megatron's named ranges reach --marker-trace.
- CALL_SAMPLING_ENABLED starts one stdlib Python-call sampling thread per
  profiled rank, writing call-sample-<rank>.jsonl stacks every
  APERTUS_CALL_SAMPLE_INTERVAL seconds, and gates check() on that evidence.

With NVTX_RANGES_ENABLED, Megatron's nvtx_range_pop raises on stack mismatch
(fork's megatron/core/utils.py:2365-2372), and the KDA push/pop pairs are not
exception-safe: a transient exception inside a pushed region that an upstream
handler catches leaves an orphaned push, and the next schedule-level pop then
kills training with ValueError. That killed run 757060 14 seconds after the
rocprofv3 pause boundary. TOLERANT_NVTX_POP replaces the pop helper on profiled
ranks with a recovering variant: mismatched pops log a warning, pop whatever is
on the torch stack, and continue; empty-stack pops are no-ops. Orphaned pushes
still close in order, so ranges in the trace stay balanced. Only the pop helper
is replaced; push and the decorator path are untouched, and the switch applies
to profiled ranks only, so the control arm stays byte-identical.
"""

import functools
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
import types

from apertus_amd.artifacts import write_json
from apertus_amd.entrypoint import train

# Testable escape hatch; the container environment never sets this variable.
ROCPROFV3 = os.environ.get("APERTUS_ROCPROFV3", "/opt/venv/bin/rocprofv3")
PROFILED_LOCAL_RANK = 0
CHILD_GUARD = "APERTUS_ROCPROF_CHILD"

# Optional instrumentation switches; flip to True to re-enable a feature.
MARKER_TRACE_ENABLED = True   # append --marker-trace to the rocprofv3 command
NVTX_RANGES_ENABLED = True    # enable Megatron's named NVTX/ROCTx ranges
TOLERANT_NVTX_POP = True      # recover instead of raise on NVTX pop mismatch
CALL_SAMPLING_ENABLED = False  # per-rank Python call-stack sampler thread
CALL_SAMPLE_INTERVAL = 0.1

# Kernel dispatches, HIP runtime API and RCCL collectives; memory-copy tracing
# was removed because its system-memory InterceptQueue records contributed to a
# host-memory OOM kill on a profiled node. The marker flag is opt-in because it
# only carries value with ranges enabled.
TRACE_FLAGS = ["--kernel-trace", "--hip-runtime-trace", "--rccl-trace"]
if MARKER_TRACE_ENABLED:
    TRACE_FLAGS.append("--marker-trace")
# Requested perfetto budget, per profiled rank: 2 GiB buffer with discard fill
# policy and a 16 MiB shared-memory hint, so a full buffer drops later records
# instead of growing or blocking.
PERFETTO_FLAGS = ["--perfetto-buffer-size", "2097152",
                  "--perfetto-shmem-size-hint", "16384",
                  "--perfetto-buffer-fill-policy", "discard"]
# Deferred collection: both host-memory OOM kills happened 16-18 minutes in,
# during torch.compile warmup of the first iterations on the profiled rank's
# node, so collection starts after that phase and runs for a bounded window
# (start delay seconds, then collection duration seconds, once). Deferred
# collection also keeps the InterceptQueue mostly idle while compilation
# allocates, which is the headroom this wrapper needs to survive warmup.
# Calibration from five runs anchored to rocprofv3 tool init (T0 = the '-P'
# delay anchor, which is the rocprofiler init inside the profiled child; with
# ROCPROFILER_LIBRARY_CTOR=0 this equals process start on 14/16 nodes of run
# d3968c8d and lagged proc start by ~59 s on the other two). Init takes ~83 s
# (T0 to train start). Compile warmup ends at the [9/1] sssglu_back recompile:
# T0+574/610 in the 5-iter fast regime (759642/759716), T0+1164 in the 10-iter
# run d3968c8d (wall 12:58:49; regime scale-out, not a separate regime). In
# d3968c8d the first dense GPU work across pipeline stages began T0+699, the
# window 640:120 caught only the first ~20 s of iteration 1 plus pipeline
# polling (the empty-looking traces), and steady-state iterations (~24-40 s
# apart, recompiles at T0+1094/1118/1164) ran until checkpoint I/O started at
# T0+1453 (wall 13:03:18). The window below opens after the last observed
# recompile and closes ~100 s before checkpoint I/O, so it records 3-4 full
# steady iterations on every pipeline stage; buffer fill at ~7.8 MiB/s needs
# 1.17 GiB of the 2 GiB budget. In a faster regime the window simply lands
# deeper into steady iterations (harmless).
COLLECTION_START_DELAY = 1200
COLLECTION_DURATION = 150
COLLECTION_REPEAT = 1


def profiled_ranks(world: int, gpus_per_node: int) -> list[int]:
    """Global ranks holding the profiled local rank under block distribution."""
    return list(range(PROFILED_LOCAL_RANK, world, gpus_per_node))


def enable_nvtx_ranges() -> None:
    """Register the nvtx shim and enable Megatron's named ranges before imports.

    Runs as the entrypoint's before_run hook, strictly before pretrain_gpt.py and
    therefore before megatron.core.utils is imported: decorated call sites decide
    at decoration time, so late enablement would leave them inert.
    """
    import torch

    if "nvtx" not in sys.modules:
        shim = types.ModuleType("nvtx")

        def annotate(message=None, color=None):  # noqa: ARG001 - color has no ROCTx effect
            def decorator(func):
                @functools.wraps(func)
                def wrapper(*args, **kwargs):
                    torch.cuda.nvtx.range_push(message or func.__qualname__)
                    try:
                        return func(*args, **kwargs)
                    finally:
                        torch.cuda.nvtx.range_pop()
                return wrapper
            return decorator

        shim.annotate = annotate
        sys.modules["nvtx"] = shim
    from megatron.core.utils import configure_nvtx_profiling
    configure_nvtx_profiling(True)

    if TOLERANT_NVTX_POP:
        patch_nvtx_range_pop()


def patch_nvtx_range_pop() -> None:
    """Make megatron.core.utils.nvtx_range_pop recover instead of raise.

    Megatron keeps its own message stack beside the torch NVTX stack and the
    pop helper raises on mismatch (megatron/core/utils.py:2365-2372). The KDA
    push/pop pairs are not exception-safe, so one caught transient exception
    inside a pushed region desynchronizes the message stack and the next
    schedule-level pop kills training. The replacement keeps Megatron's stack
    bookkeeping (so the trace range sequence stays balanced: push and pop still
    alternate) but treats a mismatch as a warning and an empty stack as a
    no-op, matching the lenient behavior of torch.cuda.nvtx.range_pop itself.
    """
    import logging

    import torch
    import megatron.core.utils as mc_utils

    def tolerant_nvtx_range_pop(msg=None, suffix=None) -> None:
        if not mc_utils._nvtx_enabled:
            return
        if msg is None:
            msg = mc_utils._nvtx_range_get_func_path()
        if suffix is not None:
            msg = f"{msg}.{suffix}"
        if not mc_utils._nvtx_range_messages:
            logging.getLogger(__name__).warning(
                "nvtx_range_pop(%s): stack empty; skipping torch pop", msg)
            return
        last_msg = mc_utils._nvtx_range_messages.pop()
        if msg is not None and msg != last_msg:
            logging.getLogger(__name__).warning(
                "nvtx_range_pop(%s): stack mismatch (expected %s); "
                "popping %s from torch stack", msg, last_msg, last_msg)
        torch.cuda.nvtx.range_pop()

    original = mc_utils.nvtx_range_pop
    mc_utils.nvtx_range_pop = tolerant_nvtx_range_pop

    # Rebind the name in every module that imported it before this patch.
    # `from megatron.core.utils import nvtx_range_pop` (schedules.py,
    # kimi_delta_attention.py, gated_delta_net.py, mlp.py, attention.py,
    # transformer_layer.py, muon_logging.py) binds the original function
    # object directly, so replacing only the module attribute leaves those
    # call sites strict. Modules imported after this patch pick up the
    # tolerant version automatically; this walk covers the ones already
    # loaded (megatron.core's package __init__ transitively imports several).
    for module in list(sys.modules.values()):
        if module is not None and getattr(module, "nvtx_range_pop", None) is original:
            module.nvtx_range_pop = tolerant_nvtx_range_pop


def sampler_loop(path: Path, interval: float, stop: threading.Event, failures: list) -> None:
    """Sample every interpreter thread's Python call stack into JSON lines."""
    try:
        with path.open("w", buffering=1) as stream:
            while not stop.is_set():
                names = {thread.ident: thread.name for thread in threading.enumerate()}
                threads = {}
                for identifier, frame in sys._current_frames().items():
                    stack = []
                    while frame is not None and len(stack) < 200:
                        code = frame.f_code
                        stack.append([code.co_filename, frame.f_lineno, code.co_name])
                        frame = frame.f_back
                    threads[str(identifier)] = {"name": names.get(identifier), "stack": stack}
                stream.write(json.dumps({"time": time.time(), "threads": threads},
                                        separators=(",", ":")) + "\n")
                stop.wait(interval)
    except Exception as error:  # Retained as run evidence; never kills training.
        failures.append(repr(error))


def sample_python_calls(output: Path, source: Path, entrypoint: str, argv: list[str],
                        before_run=None) -> None:
    """Run verified training on a profiled rank with one call-sampling thread."""
    rank = int(os.environ["RANK"])
    interval = float(os.environ.get("APERTUS_CALL_SAMPLE_INTERVAL", str(CALL_SAMPLE_INTERVAL)))
    if not interval > 0:
        raise ValueError("APERTUS_CALL_SAMPLE_INTERVAL must be positive")
    stop, failures = threading.Event(), []
    worker = threading.Thread(target=sampler_loop,
                              args=(output / f"call-sample-{rank}.jsonl", interval, stop, failures),
                              name="python-call-sampler", daemon=True)
    worker.start()
    completed = False
    try:
        train(output, source, entrypoint, argv, before_run=before_run)
        completed = True
    finally:
        stop.set()
        worker.join(timeout=30)
        write_json(output / f"call-sample-{rank}-summary.json", {
            "rank": rank, "hostname": socket.gethostname(), "pid": os.getpid(),
            "interval_seconds": interval, "training_completed": completed,
            "sampler_errors": failures})
    if failures:
        raise RuntimeError(f"python call sampling failed: {failures}")


def run_train(output: Path, source: Path, entrypoint: str, argv: list[str]) -> None:
    """Select the ordinary or profiler-relaunched execution path for this rank."""
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if local != PROFILED_LOCAL_RANK:
        train(output, source, entrypoint, argv)
        return
    if os.environ.get(CHILD_GUARD) == "1":
        def before_run():
            if NVTX_RANGES_ENABLED:
                enable_nvtx_ranges()
            write_json(output / f"ranges-{rank}.json", {
                "rank": rank, "hostname": socket.gethostname(), "pid": os.getpid(),
                "nvtx_ranges": "enabled" if NVTX_RANGES_ENABLED else "disabled",
                "configure": "megatron.core.utils.configure_nvtx_profiling(True)"
                             if NVTX_RANGES_ENABLED else "not requested",
                "nvtx_shim": "sys.modules['nvtx'] backed by torch.cuda.nvtx"
                             if NVTX_RANGES_ENABLED else "not registered",
                "call_sampling": "enabled" if CALL_SAMPLING_ENABLED else "disabled"})
        if CALL_SAMPLING_ENABLED:
            sample_python_calls(output, source, entrypoint, argv, before_run=before_run)
        else:
            train(output, source, entrypoint, argv, before_run=before_run)
        return
    directory = output / "rocprof"
    directory.mkdir(exist_ok=True)
    inner = [sys.executable, str(Path(__file__).resolve()), "train",
             str(output), str(source), entrypoint, *argv]
    command = [ROCPROFV3, *TRACE_FLAGS, *PERFETTO_FLAGS, "-d", str(directory),
               "-P", f"{COLLECTION_START_DELAY}:{COLLECTION_DURATION}:{COLLECTION_REPEAT}",
               "--", *inner]
    # Written before exec so the launch intent exists even if execv fails.
    write_json(directory / f"profiled-{rank}.json", {
        "rank": rank, "local_rank": local, "hostname": socket.gethostname(),
        "pid": os.getpid(), "rocprofv3": ROCPROFV3, "argv": command})
    os.environ[CHILD_GUARD] = "1"
    os.execv(ROCPROFV3, command)


def check(run: Path) -> None:
    """Require profiler launch intent, hook evidence and trace output per profiled rank."""
    settings = json.loads((run / "resolved.json").read_text())
    gpus = settings["resources"]["gpus_per_node"]
    world = settings["resources"]["nodes"] * gpus
    profiled = profiled_ranks(world, gpus)
    output = run / "output"
    missing = []
    for rank in profiled:
        if not (output / "rocprof" / f"profiled-{rank}.json").is_file():
            missing.append(f"profiled-{rank}.json")
        if not (output / f"ranges-{rank}.json").is_file():
            missing.append(f"ranges-{rank}.json")
        if CALL_SAMPLING_ENABLED:
            samples = output / f"call-sample-{rank}.jsonl"
            if not samples.is_file() or samples.stat().st_size == 0:
                missing.append(f"call-sample-{rank}.jsonl")
    traces = sorted(path for path in (output / "rocprof").rglob("*")
                    if path.is_file() and not path.name.startswith("profiled-")) \
        if (output / "rocprof").is_dir() else []
    if len(traces) < len(profiled):
        missing.append(f"rocprof trace files {len(traces)} < {len(profiled)} profiled ranks")
    write_json(output / "checks.json", {
        "status": "failed" if missing else "passed",
        "scope": "rocprofv3 per-node launch evidence and instrumentation-switch states; "
                 "not numerical, checkpoint or memory validation",
        "profiled_ranks": profiled, "trace_file_count": len(traces),
        "trace_files": [str(path.relative_to(output)) for path in traces[:256]],
        "marker_trace": "enabled" if MARKER_TRACE_ENABLED else "disabled",
        "nvtx_ranges": "enabled" if NVTX_RANGES_ENABLED else "disabled",
        "call_sampling": "enabled" if CALL_SAMPLING_ENABLED else "disabled",
        "missing": missing})
    if missing:
        raise ValueError(f"rocprof evidence incomplete: {missing[:8]}")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        run_train(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5:])
    elif sys.argv[1] == "check":
        check(Path(sys.argv[2]))
    else:
        raise ValueError(f"unknown operation: {sys.argv[1]}")
