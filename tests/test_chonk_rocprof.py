"""CPU checks for the balanced Chonk ROCm profile and its capture gates."""

from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace

import pytest

from apertus_amd import cache, experiment_inputs, runtime
from apertus_amd.config import require_launchable, resolve
from apertus_amd.runs import edf


ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(ROOT / "experiments/validation/chonk_fnuz_oom.py")


def _snapshot(profile):
    pins = (V["FUSED_LCE_NOPAD_SNAPSHOT"] if profile == V["VPP2_FUSED_LCE_NOPAD_XCD6"]
            else V["FUSED_LCE_SNAPSHOT"] if profile in (V["VPP2_FUSED_LCE_ROCPROF"], V["VPP2_FUSED_LCE_XCD6_ROCPROF"])
            else V["RELAXED_SNAPSHOT"] if profile == V["VPP2_RELAXED_ROCPROF"]
            else V["FC2_PAD_SNAPSHOT"] if profile in V["FC2_PAD_PROFILES"] else V["UPDATE2_EAGER_SNAPSHOT"])
    return dict(zip(("tree", "sha256", "manifest_sha256"), pins))


def _cache_and_binding(profile):
    """Select each profile's cache mode, memory binding, and optional matched hosts."""
    generation = V["FC2_PAD_GENERATION"] if profile in V["FC2_PAD_PROFILES"] else V["UPDATE2_EAGER_GENERATION"]
    options = (dict(cache_mode="cold") if profile in (V["VPP2_FC2_PAD"], V["VPP2_FC2_PAD_REPRO"],
                                                    V["VPP2_RELAXED_ROCPROF"], V["VPP2_FUSED_LCE_ROCPROF"],
                                                    V["VPP2_FUSED_LCE_XCD6_ROCPROF"], V["VPP2_FUSED_LCE_NOPAD_XCD6"])
               else dict(cache_mode="warm", cache_generation=generation))
    if profile == V["VPP2_FC2_PAD_REPRO"]:
        options.update(nodelist=V["FC2_PAD_REPRO_HOSTS"], reservation="cscs", cpus_per_task=48,
                       cpu_bind="map_ldom:0,1,2,3")
    return dict(options, mem_bind="local" if profile in V["MEM_BIND_PROFILES"] else None)


@pytest.mark.parametrize("profile", V["WARM_LAYOUT_PROFILES"])
def test_profiler_layout_and_launch_guards(profile):
    vpp4 = profile in V["VPP4_PROFILES"]
    time = V["VPP4_TIME"] if vpp4 else V["PROFILE_TIME"]
    settings = resolve(ROOT / "experiments" / profile, site=ROOT / "config.toml", submit=True, time=time,
                       **_cache_and_binding(profile))
    settings["source_snapshot"] = _snapshot(profile)
    assert V["timing_screen_profile"](settings)
    layout = settings["args"][settings["args"].index("--pipeline-model-parallel-layout") + 1].split("|")
    chunks = [part.count("t") for part in layout]
    if vpp4:
        assert chunks == [2, 2, 2, 2, 3, 2, 3, 3, 2, 3, 3, 3, 3, 3, 3, 3]
        assert [sum(chunks[stage::4]) for stage in range(4)] == [10, 10, 11, 11]
        assert settings["args"][settings["args"].index("--train-iters") + 1] == "4"
        changed = deepcopy(settings)
        changed["args"][changed["args"].index("--train-iters") + 1] = "3"
        with pytest.raises(ValueError, match="update count"):
            V["timing_screen_profile"](changed)
        assert settings["resources"]["time"] == "02:00:00"
        assert settings["procedure"]["timeout"] == 6600
        short = deepcopy(settings)
        short["procedure"]["timeout"] = 2700
        with pytest.raises(ValueError, match="unexpected full-layout timing screen inputs"):
            V["timing_screen_profile"](short)
    else:
        assert chunks == [4, 4, 5, 5, 6, 6, 6, 6]
    assert (profile in V["ROCPROF_PROFILES"]) == (profile not in (*V["VPP4_FITS"], *V["VPP2_FITS"]))
    assert layout[0].startswith("E") and layout[-1].endswith("L")
    assert V["verify_ck_prewarm_inputs"](settings, 16, {
        "LOCAL_RANK": "0", "SLURM_NODEID": "4", "XDG_CACHE_HOME": "/dev/shm/apertus-amd/test/cache-16/xdg",
    })[0] == 0

    pinned = deepcopy(settings)
    pinned["resources"]["nodelist"] = V["UPDATE2_MATCHED_HOSTS"]
    with pytest.raises(ValueError, match="recorded hosts" if profile == V["VPP2_FC2_PAD_REPRO"] else "profiler allocation"):
        V["timing_screen_profile"](pinned)
    changed = deepcopy(settings)
    changed["args"].remove("--moe-router-force-load-balancing")
    with pytest.raises(ValueError, match="random routing"):
        V["timing_screen_profile"](changed)

    eager = V["UPDATE2_EAGER_FLAG"]
    lazy = profile in V["LAZY_NCCL_PROFILES"]
    assert settings["args"].count(eager) == int(not lazy)
    changed = deepcopy(settings)
    if lazy:
        changed["args"].append(eager)
    else:
        changed["args"].remove(eager)
    with pytest.raises(ValueError, match="eager NCCL flag count"):
        V["timing_screen_profile"](changed)

    flag = V["BATCHED_P2P_FLAG"]
    overlapped = profile in (V["EAGER_ROCPROF"], *V["OVERLAP_P2P_PROFILES"])
    changed = deepcopy(settings)
    if overlapped:
        changed["args"].append(flag)
    else:
        changed["args"].remove(flag)
    with pytest.raises(ValueError, match="P2P batching policy"):
        V["timing_screen_profile"](changed)


def test_stream_workspaces_are_keyed_by_current_stream(monkeypatch):
    current = {"stream": 11}
    torch = ModuleType("torch")
    torch.uint8 = "uint8"
    torch.cuda = ModuleType("torch.cuda")
    torch.cuda.current_stream = lambda device: type("S", (), {"cuda_stream": current["stream"]})()
    torch.empty = lambda size, dtype, device: object()
    gemm = ModuleType("gemm")
    gemm.get_cublas_workspace = lambda device, ub, grouped: ("shared", device, ub, grouped)
    gemm.get_cublas_workspace_size_bytes = lambda: 32
    gemm.tex = type("Tex", (), {"get_num_cublas_streams": staticmethod(lambda: 3)})
    cpp = ModuleType("transformer_engine.pytorch.cpp_extensions")
    cpp.gemm = gemm
    for name, module in (("torch", torch), ("transformer_engine", ModuleType("transformer_engine")),
                         ("transformer_engine.pytorch", ModuleType("transformer_engine.pytorch")),
                         ("transformer_engine.pytorch.cpp_extensions", cpp),
                         ("transformer_engine.pytorch.cpp_extensions.gemm", gemm)):
        monkeypatch.setitem(sys.modules, name, module)

    count = V["install_stream_workspaces"]()
    first = gemm.get_cublas_workspace(0, False, False)
    assert gemm.get_cublas_workspace(0, False, False) is first
    current["stream"] = 12
    second = gemm.get_cublas_workspace(0, False, False)
    assert second is not first and count() == dict(general=2, grouped=0)
    assert gemm.get_cublas_workspace(0, True, False) == ("shared", 0, True, False)
    assert gemm.get_cublas_workspace(0, False, True) == ("shared", 0, False, True)
    assert count() == dict(general=2, grouped=0)


def test_grouped_stream_workspaces_are_split_per_caller_stream(monkeypatch):
    current = {"stream": 21}
    torch = ModuleType("torch")
    torch.uint8 = "uint8"
    torch.cuda = ModuleType("torch.cuda")
    torch.cuda.current_stream = lambda device: type("S", (), {"cuda_stream": current["stream"]})()
    torch.empty = lambda size, dtype, device: object()
    gemm = ModuleType("gemm")
    gemm.get_cublas_workspace = lambda device, ub, grouped: ("shared", device, ub, grouped)
    gemm.get_cublas_workspace_size_bytes = lambda: 32
    gemm.tex = type("Tex", (), {"get_num_cublas_streams": staticmethod(lambda: 3)})
    cpp = ModuleType("transformer_engine.pytorch.cpp_extensions")
    cpp.gemm = gemm
    for name, module in (("torch", torch), ("transformer_engine", ModuleType("transformer_engine")),
                         ("transformer_engine.pytorch", ModuleType("transformer_engine.pytorch")),
                         ("transformer_engine.pytorch.cpp_extensions", cpp),
                         ("transformer_engine.pytorch.cpp_extensions.gemm", gemm)):
        monkeypatch.setitem(sys.modules, name, module)

    count = V["install_stream_workspaces"](grouped=True)
    comp = gemm.get_cublas_workspace(0, False, True)
    assert len(comp) == 3 and gemm.get_cublas_workspace(0, False, True) is comp
    general = gemm.get_cublas_workspace(0, False, False)
    assert general not in comp
    current["stream"] = 22
    comm = gemm.get_cublas_workspace(0, False, True)
    assert not set(map(id, comm)) & set(map(id, comp))
    assert count() == dict(general=1, grouped=2)
    assert gemm.get_cublas_workspace(0, True, False) == ("shared", 0, True, False)


def test_stall_capture_arms_from_update_two_and_beats_per_call(monkeypatch, tmp_path):
    schedules = ModuleType("schedules")
    name = "combined_1f1b_schedule_for_interleaved_pipelining"
    calls = []

    def combined():
        calls.append(beat.read_bytes())
        return "scheduled"

    setattr(schedules, name, combined)
    for module in ("megatron", "megatron.core", "megatron.core.pipeline_parallel"):
        monkeypatch.setitem(sys.modules, module, ModuleType(module))
    sys.modules["megatron.core.pipeline_parallel"].schedules = schedules
    beat = tmp_path / "beat"
    capture = V["StallCapture"](tmp_path, 7, beat, spawn=False)
    with capture.observe(1, None):
        assert getattr(schedules, name) is combined and beat.read_bytes() == b""
    os.utime(beat, (0, 0))
    with pytest.raises(RuntimeError, match="boom"), capture.observe(2, None):
        assert getattr(schedules, name)() == "scheduled"
        assert calls == [b"armed"] and beat.stat().st_mtime > 0
        raise RuntimeError("boom")
    assert getattr(schedules, name) is combined and beat.read_bytes() == b""

    capture.dump_flight_recorder(91.0)  # torch is absent on the CPU suite: failure is recorded
    record = json.loads((tmp_path / "stall" / "stall-rank-7.json").read_text())
    assert record["rank"] == 7 and record["flight_recorder"].startswith("failed")


def test_stall_helper_captures_once_and_exits_with_parent(tmp_path):
    import subprocess
    import time

    beat, out = tmp_path / "beat", tmp_path / "signal.txt"
    beat.write_bytes(b"armed")
    os.utime(beat, (0, 0))
    memory = tmp_path / "mem.jsonl"
    parent_code = """
import os, signal, subprocess, sys, time
from pathlib import Path
signal.signal(signal.SIGUSR1, lambda *a: Path(sys.argv[1]).write_text("usr1"))
helper = subprocess.Popen([sys.executable, "-I", "-c", sys.argv[2], str(os.getpid()), *sys.argv[3:]])
print(helper.pid, flush=True)
time.sleep(60)
"""
    with subprocess.Popen([sys.executable, "-c", parent_code, str(tmp_path / "usr1"), V["STALL_HELPER"],
                           str(beat), str(out), "1", str(memory), "1", "0.2"],
                          stdout=subprocess.PIPE, text=True) as parent:
        try:
            helper_pid = int(parent.stdout.readline())
            deadline = time.monotonic() + 10
            while not (tmp_path / "usr1").exists() or (
                memory.exists() and len(memory.read_text().splitlines()) < 2
            ):
                assert time.monotonic() < deadline
                time.sleep(0.05)
            assert (tmp_path / "usr1").read_text() == "usr1"
        finally:
            parent.kill()
            parent.wait(timeout=5)
    deadline = time.monotonic() + 5
    while Path(f"/proc/{helper_pid}/status").exists():
        try:
            if "\nState:\tZ" in Path(f"/proc/{helper_pid}/status").read_text():
                break
        except FileNotFoundError:
            break
        assert time.monotonic() < deadline
        time.sleep(0.05)
    text = out.read_text()
    assert text.startswith("stall: no pipeline call for") and text.count("stall:") == 1
    assert "capture failed" not in text
    samples = [json.loads(line) for line in memory.read_text().splitlines()]
    assert len(samples) >= 2 and all(s["armed"] for s in samples)
    assert samples[0]["status_kib"]["VmRSS"] > 0 and samples[0]["meminfo_kib"]["MemTotal"] > 0
    numa = samples[0]["numa_kib"]
    assert isinstance(numa, str) or all(n["MemTotal"] > 0 for n in numa.values())
    # Missing sources (no KFD on the CPU suite) are recorded per field instead of stopping sampling.
    assert all(isinstance(s["kfd"], (dict, str)) and "shm_used_kib" in s for s in samples)


def test_stall_capture_stops_helper_before_removing_signal_handler(tmp_path, monkeypatch):
    import subprocess

    cls = V["StallCapture"]
    globals_ = cls.__init__.__globals__
    calls = []

    class Helper:
        def terminate(self):
            calls.append("terminate")

        def wait(self, timeout):
            calls.append(("wait", timeout))
            if calls.count(("wait", timeout)) == 1:
                raise subprocess.TimeoutExpired("helper", timeout)

        def kill(self):
            calls.append("kill")

    helper = Helper()
    monkeypatch.setattr(subprocess, "Popen", lambda args: helper)
    monkeypatch.setitem(globals_, "faulthandler", SimpleNamespace(
        register=lambda *a, **k: calls.append("register"),
        unregister=lambda *a: calls.append("unregister"),
    ))
    capture = cls(tmp_path, 0, tmp_path / "beat")
    capture.close()
    capture.close()
    assert calls == ["register", "terminate", ("wait", 2), "kill", ("wait", 2), "unregister"]
    assert capture.python_stacks.closed and not capture.watcher.is_alive()


def test_vpp4_profile_entrypoint_execs_rocprof(monkeypatch, tmp_path):
    validator = ROOT / "experiments/validation/chonk_fnuz_oom.py"
    settings = resolve(ROOT / "experiments" / V["VPP4_ROCPROF"], site=ROOT / "config.toml",
                       submit=True, time=V["VPP4_TIME"], cache_mode="warm",
                       cache_generation=V["UPDATE2_EAGER_GENERATION"])
    settings["source_snapshot"] = dict(zip(("tree", "sha256", "manifest_sha256"), V["UPDATE2_EAGER_SNAPSHOT"]))
    (tmp_path / "resolved.json").write_text(json.dumps(settings))
    argv = [str(validator), "train", str(tmp_path / "output"), "/fake-source", settings["entrypoint"], *settings["args"]]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setenv("RANK", "16")
    monkeypatch.setenv(V["PROFILE_CHILD"], "")
    monkeypatch.delenv(V["PROFILE_CHILD"])
    command = []

    def stop_at_exec(path, args):
        assert path == "/opt/venv/bin/rocprofv3"
        assert os.environ[V["PROFILE_CHILD"]] == "1"
        command.extend(args)
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", stop_at_exec)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(validator), run_name="__main__")
    assert result.value.code == 0
    assert command[1:7] == ["--kernel-trace", "--hip-runtime-trace", "--rccl-trace", "--marker-trace",
                            "--selected-regions", "--selected-regions-ref-count"]
    assert command[command.index("--") + 1:] == [sys.executable, *argv]
    receipt = tmp_path / "output/rocprof/rank-16/launch.json"
    assert json.loads(receipt.read_text())["argv"] == command


def test_capture_after_warmup_covers_optimizer_and_unwinds(monkeypatch):
    for name in ("megatron", "megatron.core", "megatron.core.optimizer",
                 "megatron.core.optimizer.layer_wise_optimizer", "megatron.core.pipeline_parallel"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))

    class Optimizer:
        def step_after_grad_norm(self, _grad_norm):
            return "updated"

    def combined():
        return "scheduled"

    opt_original = Optimizer.step_after_grad_norm
    sys.modules["megatron.core.optimizer.layer_wise_optimizer"].LayerWiseDistributedOptimizer = Optimizer
    parallel_state = ModuleType("parallel_state")
    parallel_state.get_pipeline_model_parallel_rank = lambda: 1
    sys.modules["megatron.core"].parallel_state = parallel_state
    schedules = ModuleType("schedules")
    name = "combined_1f1b_schedule_for_interleaved_pipelining"
    setattr(schedules, name, combined)
    sys.modules["megatron.core.pipeline_parallel"].schedules = schedules
    probe = object.__new__(V["RocprofWindows"])
    probe.rank = 16
    markers = []

    @contextmanager
    def window(label):
        markers.append(("resume", label))
        try:
            yield
        finally:
            markers.append(("pause", label))

    probe.window = window
    for update in range(1, 5):
        with probe.observe(update, None):
            for _ in range(41):
                assert getattr(schedules, name)() == "scheduled"
            assert Optimizer().step_after_grad_norm(1.0) == "updated"
    assert markers == [(event, f"apertus-update-{update}-{region}") for update in (3, 4)
                       for region in ("steady", "optimizer") for event in ("resume", "pause")]

    with pytest.raises(ValueError, match="incomplete capture"), probe.observe(3, None):
        for _ in range(33):
            getattr(schedules, name)()
    assert markers[-1] == ("pause", "apertus-update-3-steady")
    assert Optimizer.step_after_grad_norm is opt_original
    assert getattr(schedules, name) is combined


@pytest.mark.parametrize("profile", V["STALL_CAPTURE_PROFILES"])
def test_stall_capture_environment_is_pinned(profile):
    time = V["VPP4_TIME"] if profile in V["VPP4_PROFILES"] else V["PROFILE_TIME"]
    settings = resolve(ROOT / "experiments" / profile, site=ROOT / "config.toml", submit=True, time=time,
                       **_cache_and_binding(profile))
    settings["source_snapshot"] = _snapshot(profile)
    declared = experiment_inputs.declared_execution_environment(settings)
    assert declared["TORCH_FR_BUFFER_SIZE"] == "20000"
    assert declared["TORCH_NCCL_DUMP_ON_TIMEOUT"] == "1"
    assert settings["environment"]["NCCL_RUNTIME_CONNECT"] == "0"
    if profile == V["VPP2_FC2_PAD_REPRO"]:
        assert settings["environment"]["TORCH_FR_BUFFER_SIZE"] == "20000"
    else:
        assert "TORCH_FR_BUFFER_SIZE" not in settings["environment"]
    if profile in (V["VPP2_GEMM_TUNE"], V["VPP2_TUNED"], V["VPP2_FC2_PAD"]):
        with pytest.raises(ValueError, match="launch blocked"):
            require_launchable(settings)
    else:
        require_launchable(settings)
    assert V["timing_screen_profile"](settings)
    changed = deepcopy(settings)
    changed["environment"]["OMP_NUM_THREADS"] = "19"
    with pytest.raises(ValueError, match="unexpected full-layout timing screen inputs"):
        V["timing_screen_profile"](changed)
    changed = deepcopy(settings)
    changed.get("execution_environment", changed["environment"])["TORCH_FR_BUFFER_SIZE"] = "10000"
    if "legacy_cache_inputs_sha256" in changed:
        changed["legacy_cache_inputs_sha256"] = experiment_inputs.identity_digest(changed)
    with pytest.raises(ValueError, match="unexpected timing screen execution inputs"):
        V["timing_screen_profile"](changed)


def test_memory_mark_records_without_gpu(monkeypatch, tmp_path):
    fused = ModuleType("megatron.core.transformer.moe.fused_a2a")
    fused._buffer = SimpleNamespace(num_nvl_bytes=7, num_rdma_bytes=9)
    monkeypatch.setitem(sys.modules, fused.__name__, fused)
    V["memory_mark"](tmp_path, 3, "update_enter", 2)
    V["memory_mark"](tmp_path, 3, "update_exit", 2)
    rows = [json.loads(line) for line in (tmp_path / "stall" / "mem-marks-rank-3.jsonl").read_text().splitlines()]
    assert [(r["event"], r["update"], r["rank"]) for r in rows] == [("update_enter", 2, 3), ("update_exit", 2, 3)]
    # torch and KFD are absent on the CPU suite: recorded per field, never raised.
    assert rows[0]["uccl_buffer"] == dict(nvl=7, rdma=9) and isinstance(rows[0]["kfd_vram"], (int, str))


def test_stall_capture_marks_every_update(monkeypatch, tmp_path):
    schedules = ModuleType("schedules")
    schedules.combined_1f1b_schedule_for_interleaved_pipelining = lambda: None
    for module in ("megatron", "megatron.core", "megatron.core.pipeline_parallel"):
        monkeypatch.setitem(sys.modules, module, ModuleType(module))
    sys.modules["megatron.core.pipeline_parallel"].schedules = schedules
    capture = V["StallCapture"](tmp_path, 5, tmp_path / "beat", spawn=False)
    for update in (1, 2):
        with capture.observe(update, None):
            pass
    rows = [json.loads(line) for line in (tmp_path / "stall" / "mem-marks-rank-5.jsonl").read_text().splitlines()]
    assert [(r["event"], r["update"]) for r in rows] == [
        ("update_enter", 1), ("update_exit", 1), ("update_enter", 2), ("update_exit", 2)]


def _recipe_input(profile):
    return resolve(ROOT / "experiments" / profile, site=ROOT / "config.toml", submit=True,
                   time=V["PROFILE_TIME"], **_cache_and_binding(profile))


def test_memory_relief_env_overrides_runtime_connect():
    settings = _recipe_input(V["VPP4_OVERLAP_RELIEF"])
    assert settings["execution_environment"]["NCCL_RUNTIME_CONNECT"] == "1"
    assert settings["procedure"]["empty_cache_after_update"] is True
    assert V["VPP4_OVERLAP_RELIEF"] in V["STALL_CAPTURE_PROFILES"]
    assert V["VPP4_OVERLAP_RELIEF"] in V["LAZY_NCCL_PROFILES"]


def test_owner_profile_env_and_snapshot_ranks():
    assert _recipe_input(V["VPP4_OVERLAP_OWNERS"])["execution_environment"]["NCCL_DEBUG_SUBSYS"] == "INIT,BOOTSTRAP,ENV,ALLOC"
    assert V["VPP4_OVERLAP_OWNERS"] in V["STALL_CAPTURE_PROFILES"]
    assert set(V["MEMORY_SNAPSHOT_RANKS"]) == {0, 4, 16, 60}


def test_smaps_summary_groups_by_mapping():
    text = """7f00-7f10 rw-p 00000000 00:00 0
Rss:                 100 kB
Anonymous:           100 kB
7f10-7f20 rw-s 00000000 00:05 12 /memfd:uccl-ipc (deleted)
Rss:                  40 kB
Shared_Dirty:         40 kB
7f20-7f30 rw-s 00000000 00:05 13 /dev/shm/apertus-amd/job/cache/x.bin
Rss:                  30 kB
7f30-7f40 rw-p 00000000 00:00 0
Rss:                  20 kB
Anonymous:            20 kB
"""
    summary = V["smaps_summary"](text)
    groups = {g["name"]: g for g in summary["groups"]}
    assert summary["total_rss_kib"] == 190
    assert groups["[anon]"]["Rss"] == 120 and groups["[anon]"]["mappings"] == 2
    assert groups["/memfd:uccl-ipc"]["Shared_Dirty"] == 40
    assert groups["/dev/shm/apertus-amd/..."]["Rss"] == 30


def test_host_memory_record_and_snapshot_failure_are_recorded(tmp_path):
    (tmp_path / "shm").mkdir()
    (tmp_path / "shm" / "a.bin").write_bytes(b"x" * 8192)
    assert V["largest_files"](tmp_path / "shm")["files"][0]["path"].endswith("a.bin")
    V["record_host_memory"](tmp_path, 4, 1)
    record = json.loads((tmp_path / "host-memory-rank-4.json").read_text())
    assert record["smaps"]["total_rss_kib"] > 0 and "dev_shm" not in record
    V["dump_memory_snapshot"](tmp_path, 4, "update1-exit")  # torch is absent on the CPU suite
    row = json.loads((tmp_path / "memory-history-rank-4.jsonl").read_text().splitlines()[-1])
    assert row["tag"] == "update1-exit" and row["note"].startswith("failed")


def test_nccl16_profile_caps_channels_in_execution_inputs():
    assert V["VPP4_OVERLAP_NCCL16"] in V["STALL_CAPTURE_PROFILES"]
    settings = resolve(ROOT / "experiments" / V["VPP4_OVERLAP_NCCL16"], site=ROOT / "config.toml",
                       submit=True, time=V["VPP4_TIME"], cache_mode="warm",
                       cache_generation=V["UPDATE2_EAGER_GENERATION"])
    env = settings["execution_environment"]
    assert env["NCCL_MAX_NCHANNELS"] == env["NCCL_MAX_P2P_NCHANNELS"] == "16"
    assert not set(env) & set(settings["environment"])


def test_vpp2_overlap_profile_uses_vpp2_layout_and_bounds():
    name = V["VPP2_OVERLAP_NCCL16"]
    settings = resolve(ROOT / "experiments" / name, site=ROOT / "config.toml", submit=True, time=V["PROFILE_TIME"],
                       cache_mode="warm", cache_generation=V["UPDATE2_EAGER_GENERATION"])
    settings["source_snapshot"] = dict(zip(("tree", "sha256", "manifest_sha256"), V["UPDATE2_EAGER_SNAPSHOT"]))
    assert V["timing_screen_profile"](settings)
    args = settings["args"]
    assert args[args.index("--pipeline-model-parallel-layout") + 1] == V["PROFILE_LAYOUT"]
    assert V["BATCHED_P2P_FLAG"] not in args and V["UPDATE2_EAGER_FLAG"] not in args
    assert args[args.index("--train-iters") + 1] == "4"
    assert V["timing_child_timeout"](name) == V["PROFILE_TIMEOUT"]
    assert not set(settings["execution_environment"]) & set(settings["environment"])


def test_vpp2_overlap_rocprof_matches_batched_profile_except_p2p():
    common = dict(site=ROOT / "config.toml", submit=True, time=V["PROFILE_TIME"], cache_mode="warm",
                  cache_generation=V["UPDATE2_EAGER_GENERATION"])
    new = resolve(ROOT / "experiments" / V["VPP2_OVERLAP_ROCPROF"], **common)
    old = resolve(ROOT / "experiments" / V["BATCHED_P2P_ROCPROF"], **common)
    assert [a for a in old["args"] if a not in new["args"]] == [V["UPDATE2_EAGER_FLAG"], V["BATCHED_P2P_FLAG"]]
    assert [a for a in new["args"] if a not in old["args"]] == []
    assert new["environment"] == old["environment"] and new["procedure"] == old["procedure"]
    assert V["VPP2_OVERLAP_ROCPROF"] not in V["STALL_CAPTURE_PROFILES"]  # would replace the ROCprof windows


def test_gemm_tune_profile_times_candidates_without_touching_experiment_env():
    settings = resolve(ROOT / "experiments" / V["VPP2_GEMM_TUNE"], site=ROOT / "config.toml", submit=True,
                       time=V["PROFILE_TIME"], cache_mode="warm", cache_generation=V["UPDATE2_EAGER_GENERATION"])
    settings["source_snapshot"] = dict(zip(("tree", "sha256", "manifest_sha256"), V["UPDATE2_EAGER_SNAPSHOT"]))
    assert V["timing_screen_profile"](settings)
    assert settings["gemm_tuning"] == dict(mode="record", te_run_count=3, te_algo_count=64)
    assert settings["execution_environment"]["NCCL_MAX_NCHANNELS"] == "16"
    with pytest.raises(ValueError, match="launch blocked"):
        require_launchable(settings)


def test_kernarg_profile_sets_pool_before_hip():
    assert _recipe_input(V["VPP2_KERNARG"])["execution_environment"]["HSA_KERNARG_POOL_SIZE"] == "12582912"
    assert V["VPP2_KERNARG"] in V["VPP2_FITS"] and V["VPP2_KERNARG"] in V["STALL_CAPTURE_PROFILES"]


def test_tuned_profile_enables_both_tunings():
    cfg = _recipe_input(V["VPP2_TUNED"])
    env = experiment_inputs.gemm_environment(cfg, Path("/apertus/output"), 1)
    assert env["PYTORCH_TUNABLEOP_ENABLED"] == env["PYTORCH_TUNABLEOP_TUNING"] == "1"
    assert env["TE_HIPBLASLT_TUNING_ALGO_COUNT"] == "1000"
    assert cfg["execution_environment"]["NCCL_MAX_NCHANNELS"] == "16"
    assert V["VPP2_TUNED"] in V["VPP2_FITS"] and V["VPP2_TUNED"] in V["STALL_CAPTURE_PROFILES"]


def test_tuned_rocprof_matches_untuned_rocprof_inputs():
    common = dict(site=ROOT / "config.toml", submit=True, time=V["PROFILE_TIME"], cache_mode="warm",
                  cache_generation=V["UPDATE2_EAGER_GENERATION"])
    new = resolve(ROOT / "experiments" / V["VPP2_TUNED_ROCPROF"], **common)
    old = resolve(ROOT / "experiments" / V["VPP2_OVERLAP_ROCPROF"], **common)
    assert new["args"] == old["args"] and new["environment"] == old["environment"]
    assert V["VPP2_TUNED_ROCPROF"] in V["ROCPROF_PROFILES"] and V["VPP2_TUNED_ROCPROF"] not in V["STALL_CAPTURE_PROFILES"]


def test_batched_tuned_rocprof_matches_batched_profile_and_loads_777797_choices():
    common = dict(site=ROOT / "config.toml", submit=True, time=V["PROFILE_TIME"], cache_mode="warm",
                  cache_generation=V["UPDATE2_EAGER_GENERATION"])
    new = resolve(ROOT / "experiments" / V["VPP2_BATCHED_TUNED_ROCPROF"], **common)
    old = resolve(ROOT / "experiments" / V["BATCHED_P2P_ROCPROF"], **common)
    assert new["args"] == old["args"] and new["environment"] == old["environment"]
    assert new["procedure"] == old["procedure"] and new["resources"] == old["resources"]
    name = V["VPP2_BATCHED_TUNED_ROCPROF"]
    assert name in V["ROCPROF_PROFILES"] and name not in V["STALL_CAPTURE_PROFILES"]
    assert name not in V["OVERLAP_P2P_PROFILES"] and name not in V["LAZY_NCCL_PROFILES"]
    assert new["gemm_tuning"]["mode"] == "load-only"
    new["source_snapshot"] = dict(zip(("tree", "sha256", "manifest_sha256"), V["UPDATE2_EAGER_SNAPSHOT"]))
    assert V["timing_screen_profile"](new)
    tunable = [line.split(",") for line in Path(new["gemm_tuning"]["tunableop"]["path"]).read_text().splitlines()]
    assert [r[1] for r in tunable if r[0] == "Validator"] == [
        "PT_VERSION", "HIP_VERSION", "HIPBLASLT_VERSION", "GCN_ARCH_NAME", "ROCBLAS_VERSION"]
    assert len({(r[0], r[1]) for r in tunable if r[0] != "Validator"}) == 38
    assert all(len(r) == (3 if r[0] == "Validator" else 4) for r in tunable)
    te = [line.split(",") for line in Path(new["gemm_tuning"]["hipblaslt"]["path"]).read_text().splitlines()]
    assert te[0][-2:] == ["algo_id", "aidx"] and len(te) == 36 and {len(r) for r in te} == {len(te[0])}


def test_calls_profile_matches_batched_tuned_and_profiles_every_pp3_rank():
    common = dict(site=ROOT / "config.toml", submit=True, time=V["PROFILE_TIME"], cache_mode="warm",
                  cache_generation=V["UPDATE2_EAGER_GENERATION"])
    name = V["VPP2_CALLS_ROCPROF"]
    new = resolve(ROOT / "experiments" / name, **common)
    old = resolve(ROOT / "experiments" / V["VPP2_BATCHED_TUNED_ROCPROF"], **common)
    assert new["args"] == old["args"] and new["environment"] == old["environment"]
    assert new["procedure"] == old["procedure"] and new["resources"] == old["resources"]
    assert name in V["ROCPROF_PROFILES"] and name in V["LOADED_TUNING_PROFILES"]
    assert name not in V["STALL_CAPTURE_PROFILES"] and name not in V["LAZY_NCCL_PROFILES"]
    assert V["profile_ranks"](name) == (0, 16, 32, *range(48, 64))
    assert V["profile_ranks"](V["VPP2_BATCHED_TUNED_ROCPROF"]) == V["PROFILE_RANKS"]
    new["source_snapshot"] = dict(zip(("tree", "sha256", "manifest_sha256"), V["UPDATE2_EAGER_SNAPSHOT"]))
    assert V["timing_screen_profile"](new)


def test_training_child_checks_frozen_execution_settings_before_prewarm(tmp_path, monkeypatch):
    cfg = _recipe_input(V["VPP2_CALLS_ROCPROF"])
    runner = V["run_timing_screen"]
    settings = cfg["environment"] | cfg["execution_environment"] | experiment_inputs.gemm_environment(cfg, tmp_path, 0)
    for k, value in settings.items():
        monkeypatch.setenv(k, value)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "64")
    monkeypatch.delenv("APERTUS_GPU_MEM_CAP_GIB", raising=False)
    monkeypatch.setitem(runner.__globals__, "sha256", lambda _: V["UPDATE2_EAGER_SNAPSHOT"][2])
    def prewarm(*args):
        raise RuntimeError("reached prewarm")

    monkeypatch.setitem(runner.__globals__, "prewarm_ck", prewarm)
    args = (tmp_path, tmp_path / "source", cfg["entrypoint"], cfg["args"], cfg)
    with pytest.raises(RuntimeError, match="reached prewarm"):
        runner(*args)
    monkeypatch.setenv("PYTORCH_TUNABLEOP_TUNING", "1")
    with pytest.raises(ValueError, match="live and frozen timing screen inputs disagree"):
        runner(*args)


def test_call_timer_records_event_and_host_times_and_tokens(tmp_path, monkeypatch):
    import contextlib
    import sys as _sys
    import types

    class Event:
        clock = 0.0

        def __init__(self, enable_timing):
            self.t = None

        def record(self):
            Event.clock += 1.5
            self.t = Event.clock

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return other.t - self.t

    cuda = types.SimpleNamespace(Event=Event, current_device=lambda: 0,
                                 get_device_properties=lambda d: types.SimpleNamespace(pci_bus_id=2))
    # One call dispatches once through each path, looked up at call time like Megatron's module globals.
    schedules = types.SimpleNamespace(combined_1f1b_schedule_for_interleaved_pipelining=lambda: (
        Dispatch.forward(), token_dispatcher.fused_fp8_dispatch_fwd(), "ok")[-1])

    class Dispatch:
        @staticmethod
        def forward(*args):
            return (types.SimpleNamespace(shape=(7, 3584)),)

    def fp8_dispatch(*args):
        return (types.SimpleNamespace(shape=(5, 3584)), None)

    token_dispatcher = types.SimpleNamespace(fused_fp8_dispatch_fwd=fp8_dispatch)
    moe = types.ModuleType("megatron.core.transformer.moe")
    moe.token_dispatcher = token_dispatcher
    mods = {"torch": types.SimpleNamespace(cuda=cuda),
            "megatron.core.transformer": types.ModuleType("megatron.core.transformer"),
            "megatron.core.transformer.moe": moe,
            "megatron.core.transformer.moe.token_dispatcher": token_dispatcher,
            "megatron": types.ModuleType("megatron"), "megatron.core": types.ModuleType("megatron.core"),
            "megatron.core.parallel_state": types.SimpleNamespace(get_pipeline_model_parallel_rank=lambda: 3),
            "megatron.core.pipeline_parallel": types.SimpleNamespace(schedules=schedules),
            "megatron.core.pipeline_parallel.schedules": schedules,
            "megatron.core.transformer.moe.fused_a2a": types.SimpleNamespace(FusedDispatch=Dispatch)}
    mods["megatron.core"].parallel_state = mods["megatron.core.parallel_state"]
    for key, value in mods.items():
        monkeypatch.setitem(_sys.modules, key, value)
    monkeypatch.setenv("LOCAL_RANK", "1")
    timer = V["CallTimer"](tmp_path, 49)
    with contextlib.ExitStack() as stack:
        stack.enter_context(timer.observe(4, None))
        for _ in range(3):
            assert schedules.combined_1f1b_schedule_for_interleaved_pipelining() == "ok"
    assert "forward" in vars(Dispatch) and Dispatch.forward()[0].shape[0] == 7
    assert token_dispatcher.fused_fp8_dispatch_fwd is fp8_dispatch
    import json as _json
    row = _json.loads((tmp_path / "calls" / "update-4-rank-49.json").read_text())
    assert row["pipeline_rank"] == 3 and [c["call"] for c in row["calls"]] == [1, 2, 3]
    assert [c["gpu_end_ms"] - c["gpu_start_ms"] for c in row["calls"]] == [1.5, 1.5, 1.5]
    assert [c["tokens"] for c in row["calls"]] == [12, 12, 12] and "pages" in row["numa"]
    with timer.observe(2, None):  # unprofiled update: nothing patched or written
        pass
    assert not (tmp_path / "calls" / "update-2-rank-49.json").exists()


def test_per_call_ranges_cover_the_longer_window(monkeypatch):
    for name in ("megatron", "megatron.core", "megatron.core.optimizer",
                 "megatron.core.optimizer.layer_wise_optimizer", "megatron.core.pipeline_parallel"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))

    class Optimizer:
        def step_after_grad_norm(self, _grad_norm):
            return "updated"

    sys.modules["megatron.core.optimizer.layer_wise_optimizer"].LayerWiseDistributedOptimizer = Optimizer
    parallel_state = ModuleType("parallel_state")
    parallel_state.get_pipeline_model_parallel_rank = lambda: 3
    sys.modules["megatron.core"].parallel_state = parallel_state
    schedules = ModuleType("schedules")
    name = "combined_1f1b_schedule_for_interleaved_pipelining"
    setattr(schedules, name, lambda: "scheduled")
    sys.modules["megatron.core.pipeline_parallel"].schedules = schedules
    probe = object.__new__(V["RocprofWindows"])
    probe.rank, probe.calls, probe.per_call = 50, V["CALLS_PROFILE_CALLS"], True
    ranges, windows = [], []
    probe.push = lambda label: ranges.append(label.decode()) or 0
    probe.pop = lambda: ranges.append("pop") or 0

    @contextmanager
    def window(label):
        windows.append(label)
        yield

    probe.window = window
    with probe.observe(4, None):
        for _ in range(60):
            getattr(schedules, name)()
        Optimizer().step_after_grad_norm(1.0)
    last = 33 + V["CALLS_PROFILE_CALLS"] - 1
    assert ranges == [x for call in range(33, last + 1) for x in (f"apertus-update-4-call-{call}", "pop")]
    assert windows == ["apertus-update-4-steady", "apertus-update-4-optimizer"]


def test_mem_bind_profile_requires_srun_mem_bind_local():
    from apertus_amd.runs import step_command

    common = dict(site=ROOT / "config.toml", submit=True, time=V["PROFILE_TIME"], cache_mode="warm",
                  cache_generation=V["UPDATE2_EAGER_GENERATION"])
    name = V["VPP2_MEMBIND"]
    snapshot = dict(zip(("tree", "sha256", "manifest_sha256"), V["UPDATE2_EAGER_SNAPSHOT"]))
    bound = resolve(ROOT / "experiments" / name, mem_bind="local", **common)
    calls = resolve(ROOT / "experiments" / V["VPP2_CALLS_ROCPROF"], **common)
    assert bound["args"] == calls["args"] and bound["environment"] == calls["environment"]
    assert name in V["VPP2_FITS"] and name in V["STALL_CAPTURE_PROFILES"] and name in V["CALL_TIMER_PROFILES"]
    assert name in V["LOADED_TUNING_PROFILES"] and name not in V["ROCPROF_PROFILES"]
    bound["source_snapshot"] = snapshot
    assert V["timing_screen_profile"](bound)
    assert "--mem-bind=local" in step_command(bound, Path("<run>"), cpus=48)
    unbound = resolve(ROOT / "experiments" / name, mem_bind="slurm-default", **common)
    unbound["source_snapshot"] = snapshot
    with pytest.raises(ValueError, match="mem-bind"):
        V["timing_screen_profile"](unbound)
    other = resolve(ROOT / "experiments" / V["VPP2_CALLS_ROCPROF"], mem_bind="local", **common)
    other["source_snapshot"] = snapshot
    with pytest.raises(ValueError, match="mem-bind"):
        V["timing_screen_profile"](other)
    assert not any(a.startswith("--mem-bind") for a in step_command(calls, Path("<run>"), cpus=48))
    with pytest.raises(ValueError, match="mem-bind must be"):
        resolve(ROOT / "experiments" / name, mem_bind="local;rm", **common)


def test_fc2_pad_profile_differs_from_mem_bind_only_in_source_and_cold_cache():
    name = V["VPP2_FC2_PAD"]
    padded = resolve(ROOT / "experiments" / name, site=ROOT / "config.toml", submit=True, time=V["PROFILE_TIME"],
                     **_cache_and_binding(name))
    bound = resolve(ROOT / "experiments" / V["VPP2_MEMBIND"], site=ROOT / "config.toml", submit=True,
                    time=V["PROFILE_TIME"], **_cache_and_binding(V["VPP2_MEMBIND"]))
    assert padded["args"] == bound["args"] and padded["environment"] == bound["environment"]
    assert {k: v for k, v in padded["procedure"].items() if k != "launch_blocked"} == {
        k: v for k, v in bound["procedure"].items() if k != "launch_blocked"
    }
    assert padded["resources"] == bound["resources"]
    assert padded["source"]["commit"] == V["FC2_PAD_SOURCE"] != bound["source"]["commit"]
    assert padded["cache"]["mode"] == "cold" and "generation" not in padded["cache"]
    snapshot = dict(zip(("tree", "sha256", "manifest_sha256"), V["FC2_PAD_SNAPSHOT"]))
    assert V["timing_screen_profile"](dict(padded, source_snapshot=snapshot))
    with pytest.raises(ValueError):  # the old archive must not pass for the padded profile
        V["timing_screen_profile"](dict(padded, source_snapshot=dict(
            zip(("tree", "sha256", "manifest_sha256"), V["UPDATE2_EAGER_SNAPSHOT"]))))
    warm = resolve(ROOT / "experiments" / name, site=ROOT / "config.toml", submit=True, time=V["PROFILE_TIME"],
                   cache_mode="warm", cache_generation=V["UPDATE2_EAGER_GENERATION"], mem_bind="local")
    with pytest.raises(ValueError):  # the 0aa4b4f generation is keyed to the old archive
        V["timing_screen_profile"](dict(warm, source_snapshot=snapshot))


def test_fc2_pad_rocprof_profiles_the_warm_padded_run():
    name = V["VPP2_FC2_PAD_ROCPROF"]
    profiled = resolve(ROOT / "experiments" / name, site=ROOT / "config.toml", submit=True, time=V["PROFILE_TIME"],
                       **_cache_and_binding(name))
    padded = resolve(ROOT / "experiments" / V["VPP2_FC2_PAD"], site=ROOT / "config.toml", submit=True,
                     time=V["PROFILE_TIME"], **_cache_and_binding(V["VPP2_FC2_PAD"]))
    assert profiled["args"] == padded["args"] and profiled["environment"] == padded["environment"]
    assert profiled["source"] == padded["source"] and profiled["resources"] == padded["resources"]
    assert profiled["cache"]["mode"] == "warm" and profiled["cache"]["generation"] == V["FC2_PAD_GENERATION"]
    assert name in V["ROCPROF_PROFILES"] and name in V["CALLS_ROCPROF_PROFILES"] and name in V["CALL_TIMER_PROFILES"]
    assert name not in V["STALL_CAPTURE_PROFILES"] and V["profile_ranks"](name) == V["CALLS_PROFILE_RANKS"]
    assert V["timing_screen_profile"](dict(profiled, source_snapshot=_snapshot(name)))
    stale = resolve(ROOT / "experiments" / name, site=ROOT / "config.toml", submit=True, time=V["PROFILE_TIME"],
                    cache_mode="warm", cache_generation=V["UPDATE2_EAGER_GENERATION"], mem_bind="local")
    with pytest.raises(ValueError):  # the 0aa4b4f generation is keyed to the old archive
        V["timing_screen_profile"](dict(stale, source_snapshot=_snapshot(name)))


def test_fc2_pad_reproduction_is_cold_and_does_not_use_the_legacy_cache():
    def resolved(name):
        settings = resolve(ROOT / "experiments" / name, site=ROOT / "config.toml", submit=True,
                           time=V["PROFILE_TIME"], **_cache_and_binding(name))
        return dict(settings, source_snapshot=dict(_snapshot(name), directory="/review/source"))

    name = V["VPP2_FC2_PAD_REPRO"]
    settings = resolved(name)
    historical = resolved(V["VPP2_FC2_PAD"])
    assert settings["args"] == historical["args"]
    assert settings["environment"] == historical["environment"] | historical["execution_environment"]
    assert "execution_environment" not in settings
    assert experiment_inputs.identity(settings)["gemm_tuning"] == experiment_inputs.identity(historical)["gemm_tuning"]
    assert settings["source"]["commit"] == historical["source"]["commit"]
    assert settings["source"]["repository"] == "git@github.com:boeschf/Megatron-LM-MoE.git"
    assert "launch_blocked" not in settings["procedure"]
    require_launchable(settings)
    assert settings["procedure"]["kind"] == "cache_probe"
    assert settings["cache"]["mode"] == "cold" and "generation" not in settings["cache"]
    assert "legacy_cache_inputs_sha256" not in settings
    assert name in V["CALL_TIMER_PROFILES"] and name in V["STALL_CAPTURE_PROFILES"]
    assert name not in V["ROCPROF_PROFILES"]
    target = "gfx942:sramecc+:xnack-"
    descriptor = runtime.compiler_cache_descriptor(settings, target)
    old_descriptor = runtime.compiler_cache_descriptor(historical, target)
    assert descriptor["adapter"] == 4 and old_descriptor["adapter"] == 3
    assert descriptor["execution_inputs"] == experiment_inputs.identity(settings)
    assert cache.identity(descriptor) != cache.identity(old_descriptor)
    assert runtime.choose_generation(Path("/unused"), descriptor, "cold")["generation"] is None
    assert f'"{settings["data_root"]}/cache:/apertus/cache"' in edf(settings, Path("/review/run"))
    assert V["timing_screen_profile"](settings)
    recreated = deepcopy(settings)
    recreated["source_snapshot"]["manifest_sha256"] = V["FC2_PAD_REPRO_MANIFEST"]
    assert V["timing_screen_profile"](recreated)
    assert runtime.compiler_cache_descriptor(recreated, target) == descriptor
    with pytest.raises(ValueError, match="unexpected full-layout timing screen inputs"):
        V["timing_screen_profile"](dict(historical, source_snapshot=recreated["source_snapshot"]))


def test_relaxed_rocprof_profiles_the_cold_relaxed_source():
    def resolved(name):
        settings = resolve(ROOT / "experiments" / name, site=ROOT / "config.toml", submit=True,
                           time=V["PROFILE_TIME"], **_cache_and_binding(name))
        return dict(settings, source_snapshot=_snapshot(name))

    name = V["VPP2_RELAXED_ROCPROF"]
    settings = resolved(name)
    repro = resolved(V["VPP2_FC2_PAD_REPRO"])
    profiled = resolved(V["VPP2_FC2_PAD_ROCPROF"])
    # Only the source differs from the cold reproduction; the capture matches the warm padded profile (777860).
    assert settings["args"] == repro["args"] == profiled["args"]
    assert settings["environment"] == repro["environment"] and "execution_environment" not in settings
    assert experiment_inputs.identity(settings) == experiment_inputs.identity(repro)
    assert settings["source"] == dict(repro["source"], commit=V["RELAXED_SOURCE"])
    assert settings["resources"] == profiled["resources"] and settings["resources"]["mem_bind"] == "local"
    assert "launch_blocked" not in settings["procedure"]
    require_launchable(settings)
    assert settings["cache"]["mode"] == "cold" and "generation" not in settings["cache"]
    for group in ("ROCPROF_PROFILES", "CALLS_ROCPROF_PROFILES", "CALL_TIMER_PROFILES", "MEM_BIND_PROFILES"):
        assert name in V[group]
    assert name not in (*V["STALL_CAPTURE_PROFILES"], *V["FC2_PAD_PROFILES"], *V["VPP2_FITS"])
    assert V["profile_ranks"](name) == V["CALLS_PROFILE_RANKS"]
    target = "gfx942:sramecc+:xnack-"
    descriptor = runtime.compiler_cache_descriptor(settings, target)
    assert descriptor["adapter"] == 4
    assert cache.identity(descriptor) != cache.identity(runtime.compiler_cache_descriptor(repro, target))
    assert V["timing_screen_profile"](settings)
    for mutate, error in (
        (lambda v: v.update(source_snapshot=_snapshot(V["VPP2_FC2_PAD"])), "full-layout timing screen inputs"),
        (lambda v: v["source"].update(commit=V["FC2_PAD_SOURCE"]), "full-layout timing screen inputs"),
        (lambda v: v["cache"].update(mode="warm", generation=V["FC2_PAD_GENERATION"]),
         "full-layout timing screen inputs"),
        (lambda v: v["environment"].update(NCCL_MAX_NCHANNELS="15"), "execution inputs"),
        (lambda v: v["environment"].update(OMP_NUM_THREADS="19"), "full-layout timing screen inputs"),
        (lambda v: v.update(execution_environment={}), "execution inputs"),
        (lambda v: v["gemm_tuning"].update(tunableop={"sha256": "a" * 64}), "execution inputs"),
    ):
        changed = deepcopy(settings)
        mutate(changed)
        with pytest.raises(ValueError, match=error):
            V["timing_screen_profile"](changed)


def test_fused_lce_rocprof_profiles_the_cold_fused_lce_source():
    def resolved(name):
        settings = resolve(ROOT / "experiments" / name, site=ROOT / "config.toml", submit=True,
                           time=V["PROFILE_TIME"], **_cache_and_binding(name))
        return dict(settings, source_snapshot=_snapshot(name))

    name = V["VPP2_FUSED_LCE_ROCPROF"]
    settings = resolved(name)
    relaxed = resolved(V["VPP2_RELAXED_ROCPROF"])
    expected_args = list(relaxed["args"])
    idx = expected_args.index(V["HEAD_FLAG"])
    del expected_args[idx:idx + 2]
    assert settings["args"] == expected_args
    assert settings["environment"] == dict(
        relaxed["environment"], MEGATRON_FUSED_LINEAR_CE="1", FUSED_LINEAR_CE_CHUNK="4096"
    )
    assert "execution_environment" not in settings
    assert experiment_inputs.identity(settings) == experiment_inputs.identity(relaxed)
    assert settings["source"] == dict(relaxed["source"], commit=V["FUSED_LCE_SOURCE"])
    assert settings["resources"] == relaxed["resources"] and settings["resources"]["mem_bind"] == "local"
    assert "launch_blocked" not in settings["procedure"]
    require_launchable(settings)
    assert settings["cache"]["mode"] == "cold" and "generation" not in settings["cache"]
    for group in ("ROCPROF_PROFILES", "CALLS_ROCPROF_PROFILES", "CALL_TIMER_PROFILES", "MEM_BIND_PROFILES"):
        assert name in V[group]
    assert name not in (*V["STALL_CAPTURE_PROFILES"], *V["FC2_PAD_PROFILES"], *V["VPP2_FITS"])
    assert V["profile_ranks"](name) == V["CALLS_PROFILE_RANKS"]
    target = "gfx942:sramecc+:xnack-"
    descriptor = runtime.compiler_cache_descriptor(settings, target)
    assert descriptor["adapter"] == 4
    assert cache.identity(descriptor) != cache.identity(runtime.compiler_cache_descriptor(relaxed, target))
    assert V["timing_screen_profile"](settings)
    for mutate, error in (
        (lambda v: v.update(source_snapshot=_snapshot(V["VPP2_RELAXED_ROCPROF"])), "full-layout timing screen inputs"),
        (lambda v: v["source"].update(commit=V["RELAXED_SOURCE"]), "full-layout timing screen inputs"),
        (lambda v: v["args"].extend([V["HEAD_FLAG"], "512"]), "fused linear CE requires omitting"),
        (lambda v: v["environment"].update(FUSED_LINEAR_CE_CHUNK="2048"), "full-layout timing screen inputs"),
        (lambda v: v["environment"].update(NCCL_MAX_NCHANNELS="15"), "execution inputs"),
    ):
        changed = deepcopy(settings)
        mutate(changed)
        with pytest.raises(ValueError, match=error):
            V["timing_screen_profile"](changed)


def test_lce_xcd6_and_nopad_profiles_pin_preload_and_source():
    def resolved(name):
        settings = resolve(ROOT / "experiments" / name, site=ROOT / "config.toml", submit=True,
                           time=V["PROFILE_TIME"], **_cache_and_binding(name))
        return dict(settings, source_snapshot=_snapshot(name))

    fused = resolved(V["VPP2_FUSED_LCE_ROCPROF"])
    xcd6 = resolved(V["VPP2_FUSED_LCE_XCD6_ROCPROF"])
    nopad = resolved(V["VPP2_FUSED_LCE_NOPAD_XCD6"])

    expected_env = dict(
        fused["environment"],
        LD_PRELOAD="/apertus/cache/kittens-override/libkittens_cdna3_dc376f1.so",
        TE_KITTENS_PRELOAD_LOG="1",
    )
    assert xcd6["args"] == fused["args"]
    assert xcd6["source"] == fused["source"]
    assert xcd6["environment"] == expected_env
    assert xcd6["cache"]["mode"] == "cold" and "generation" not in xcd6["cache"]
    assert V["VPP2_FUSED_LCE_XCD6_ROCPROF"] in V["ROCPROF_PROFILES"]
    assert V["VPP2_FUSED_LCE_XCD6_ROCPROF"] in V["CALLS_ROCPROF_PROFILES"]
    require_launchable(xcd6)
    assert V["timing_screen_profile"](xcd6)

    assert nopad["args"] == fused["args"]
    assert nopad["source"] == dict(fused["source"], commit=V["FUSED_LCE_NOPAD_SOURCE"])
    assert nopad["environment"] == expected_env
    assert nopad["cache"]["mode"] == "cold" and "generation" not in nopad["cache"]
    assert V["VPP2_FUSED_LCE_NOPAD_XCD6"] in V["VPP2_FITS"]
    assert V["VPP2_FUSED_LCE_NOPAD_XCD6"] not in V["ROCPROF_PROFILES"]
    require_launchable(nopad)
    assert V["timing_screen_profile"](nopad)

    for mutate, error in (
        (lambda v: v["environment"].pop("LD_PRELOAD"), "full-layout timing screen inputs"),
        (lambda v: v["source"].update(commit=V["FUSED_LCE_SOURCE"]), "full-layout timing screen inputs"),
        (lambda v: v["cache"].update(mode="warm", generation="a" * 64), "full-layout timing screen inputs"),
    ):
        changed = deepcopy(nopad)
        mutate(changed)
        with pytest.raises(ValueError, match=error):
            V["timing_screen_profile"](changed)


@pytest.mark.parametrize(("section", "key", "value", "error"), [
    ("resources", "nodelist", None, "recorded hosts"),
    ("resources", "reservation", None, "recorded hosts"),
    ("resources", "cpus_per_task", 47, "48 CPUs per task"),
    ("resources", "dependency", "afterok:123", "recorded hosts"),
    ("launch", "submit", False, "new cscs allocation"),
    ("source_snapshot", "manifest_sha256", "a" * 64, "full-layout timing screen inputs"),
    ("source_snapshot", "sha256", "a" * 64, "full-layout timing screen inputs"),
    ("cache", "mode", "warm", "full-layout timing screen inputs"),
    ("environment", "NCCL_MAX_NCHANNELS", "15", "execution inputs"),
    ("gemm_tuning", "tunableop", {"sha256": "a" * 64}, "execution inputs"),
    ("procedure", "kind", "probe", "full-layout timing screen inputs"),
    ("procedure", "launch_blocked", "historical", "full-layout timing screen inputs"),
    (None, "execution_environment", {}, "execution inputs"),
    (None, "legacy_cache_inputs_sha256", V["FC2_PAD_REPRO_EXECUTION_PIN"], "execution inputs"),
])
def test_fc2_pad_reproduction_rejects_changed_inputs(section, key, value, error):
    name = V["VPP2_FC2_PAD_REPRO"]
    settings = resolve(ROOT / "experiments" / name, site=ROOT / "config.toml", submit=True,
                       time=V["PROFILE_TIME"], **_cache_and_binding(name))
    settings["source_snapshot"] = _snapshot(name)
    (settings if section is None else settings[section])[key] = value
    with pytest.raises(ValueError, match=error):
        V["timing_screen_profile"](settings)


def test_quiet_fc2_perf_is_pinned_read_only_without_training_diagnostics(tmp_path):
    name = V["FC2_QUIET_PERF"]
    experiment = ROOT / "experiments" / name
    options = dict(site=ROOT / "config.toml", submit=True, cache_image=True, time=V["EAGER_PERFORMANCE_TIME"],
                   nodelist=V["FC2_PAD_REPRO_HOSTS"], reservation="cscs", cpus_per_task=48,
                   cpu_bind="map_ldom:0,1,2,3")
    with pytest.raises(ValueError, match="exact cache generation"):
        resolve(experiment, **options, cache_mode="warm")
    settings = resolve(experiment, **options, cache_mode="warm", cache_generation=V["FC2_QUIET_GENERATION"])
    settings["source_snapshot"] = dict(_snapshot(V["VPP2_FC2_PAD"]), directory=str(tmp_path / "source"))
    assert V["timing_screen_profile"](settings)
    assert name in V["PERFORMANCE_PROFILES"] and name not in (
        *V["ROCPROF_PROFILES"], *V["CALL_TIMER_PROFILES"], *V["STALL_CAPTURE_PROFILES"], *V["VPP2_FITS"])
    assert "--moe-router-force-load-balancing" not in settings["args"]
    assert "--no-overlap-p2p-communication" in settings["args"]
    assert settings["environment"]["NCCL_DEBUG"] == "WARN"
    assert settings["environment"]["TORCH_NCCL_ENABLE_TIMING"] == "0"
    assert "TORCH_LOGS" not in settings["environment"]
    rendered_edf = edf(settings, tmp_path)
    assert "TORCH_LOGS" not in rendered_edf
    assert f'"{settings["data_root"]}/cache:/apertus/cache:ro"' in rendered_edf
    assert len(V["PERFORMANCE_WINDOWS"]) == 2
    for mutate in (
        lambda v: v["cache"].update(mode="cold"),
        lambda v: v["cache"].update(generation="a" * 64),
        lambda v: v["procedure"].update(memory_telemetry=True),
        lambda v: v["environment"].update(TORCH_LOGS="recompiles"),
        lambda v: v["environment"].update(TORCH_LOGS=""),
        lambda v: v["args"].append("--profile"),
        lambda v: v["resources"].pop("nodelist"),
        lambda v: v["resources"].update(time="13:00:00"),
    ):
        changed = deepcopy(settings)
        mutate(changed)
        with pytest.raises(ValueError, match="unexpected quiet FC2 performance inputs"):
            V["timing_screen_profile"](changed)


def test_unbatched_fc2_matches_quiet_batched_control_and_restores_the_same_cache(tmp_path):
    common = dict(site=ROOT / "config.toml", submit=True, cache_image=True, nodelist=V["FC2_PAD_REPRO_HOSTS"],
                  reservation="cscs", cpus_per_task=48, cpu_bind="map_ldom:0,1,2,3",
                  cache_mode="warm", cache_generation=V["FC2_QUIET_GENERATION"])
    control = resolve(ROOT / "experiments" / V["FC2_QUIET_PERF"], time=V["EAGER_PERFORMANCE_TIME"], **common)
    candidate = resolve(ROOT / "experiments" / V["FC2_UNBATCHED"], time=V["FC2_UNBATCHED_TIME"], **common)
    control["source_snapshot"] = candidate["source_snapshot"] = dict(
        _snapshot(V["VPP2_FC2_PAD"]), directory=str(tmp_path / "source"))
    assert V["timing_screen_profile"](control) and V["timing_screen_profile"](candidate)
    args = control["args"].copy()
    args.remove(V["BATCHED_P2P_FLAG"])
    args[args.index("--train-iters") + 1] = "26"
    assert candidate["args"] == args
    target = "gfx942:sramecc+:xnack-"
    assert runtime.compiler_cache_descriptor(candidate, target) == runtime.compiler_cache_descriptor(control, target)
    assert candidate["cache"] == control["cache"]
    assert ":/apertus/cache:ro" in edf(candidate, tmp_path)
    assert V["timing_child_timeout"](V["FC2_UNBATCHED"]) == 10200
    for flag in (V["BATCHED_P2P_FLAG"], "--async-batched-p2p", "--profile"):
        changed = deepcopy(candidate)
        changed["args"].append(flag)
        with pytest.raises(ValueError, match="unbatched FC2|unexpected quiet FC2"):
            V["timing_screen_profile"](changed)
    with pytest.raises(ValueError, match="unexpected quiet FC2"):
        V["timing_screen_profile"](dict(candidate, cache=dict(candidate["cache"], mode="cold")))
