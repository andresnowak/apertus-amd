"""Offline checkpoint writer slot source and evidence checks."""

import ast
import json
import os
from pathlib import Path
import runpy

import pytest

from apertus_amd.artifacts import sha256
from apertus_amd.cli import plan
from apertus_amd.runs import run


ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(ROOT / "experiments/validation/checkpoint_writer_slots.py")


def reviewed_plan(name="writer-slots-observers"):
    return plan(ROOT / f"experiments/chonk-ckpt-{name}-i910bfcf936d3",
                site=ROOT / "config-checkpoint.toml", submit=True, gpus_per_node=4, cpus_per_task=48,
                cpu_bind="map_ldom:0,1,2,3", time="00:35:00", cache_mode="cold",
                exclude="nid002450,nid002932,nid002966,nid002968", cache_image=True, reservation="cscs")


def test_writer_slots_recipe_is_guarded_and_has_no_training_phase():
    p = reviewed_plan()
    assert p["phases"] == [dict(name="probe", output="/apertus/output", extra_args=[])]
    assert p["source"]["commit"] == V["COMMIT"] and p["image"]["sha256"] == V["IMAGE"]
    assert p["resources"]["nodes"] == 2 and p["resources"]["gpus_per_node"] == 4
    with pytest.raises(ValueError, match="launch blocked"):
        run(p)


def test_writer_slots_live_inputs_require_signed_manifest_and_private_path(tmp_path, monkeypatch):
    p = reviewed_plan()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(selection=dict(commit=V["COMMIT"]),
                                        tree=V["TREE"], sha256=V["ARCHIVE"])))
    verify = V["verify_inputs"]
    monkeypatch.setitem(verify.__globals__, "MANIFEST", sha256(manifest))
    tmp = "/dev/shm/apa/22404-769999-20261130T120000Z-00000000-1/probe/cache-7/tmp"
    env = dict(RANK="7", WORLD_SIZE="8", GLOO_SOCKET_IFNAME="hsn0", TMPDIR=tmp)
    verify(p, manifest, V["ENTRYPOINT"], [], env)
    for change in (dict(RANK="8"), dict(WORLD_SIZE="4"), dict(GLOO_SOCKET_IFNAME="lo"),
                   dict(TMPDIR=tmp.replace("cache-7", "cache-0")),
                   dict(TMPDIR="/dev/shm/apa/" + "x" * 80 + "/cache-7/tmp")):
        with pytest.raises(ValueError, match="A/B inputs|Unix socket budget"):
            verify(p, manifest, V["ENTRYPOINT"], [], env | change)
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="manifest SHA-256"):
        verify(p, manifest, V["ENTRYPOINT"], [], env)


def test_local_results_recipe_binds_component_arg_to_its_signed_source(tmp_path, monkeypatch):
    p = reviewed_plan("local-results")
    baseline = reviewed_plan()
    assert p["args"] == [V["LOCAL_RESULTS_ARG"]]
    assert p["source"] == baseline["source"] | {"commit": V["LOCAL_RESULTS_COMMIT"]}
    for key in ("resources", "environment", "cache", "entrypoint", "image", "phases"):
        assert p[key] == baseline[key]
    with pytest.raises(ValueError, match="launch blocked"):
        run(p)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(selection=dict(commit=V["LOCAL_RESULTS_COMMIT"]),
                                        tree=V["LOCAL_RESULTS_TREE"], sha256=V["LOCAL_RESULTS_ARCHIVE"])))
    verify = V["verify_inputs"]
    monkeypatch.setitem(verify.__globals__, "LOCAL_RESULTS_MANIFEST", sha256(manifest))
    env = dict(RANK="7", WORLD_SIZE="8", GLOO_SOCKET_IFNAME="hsn0",
               TMPDIR="/dev/shm/apa/22404-769999-20261130T120000Z-00000000-1/probe/cache-7/tmp")
    verify(p, manifest, V["ENTRYPOINT"], p["args"], env)
    with pytest.raises(ValueError, match="A/B inputs"):
        verify(p | {"source": baseline["source"]}, manifest, V["ENTRYPOINT"], p["args"], env)
    with pytest.raises(ValueError, match="A/B arguments"):
        verify(p, manifest, V["ENTRYPOINT"], [*p["args"], "--unexpected"], env)


@pytest.mark.parametrize(("intervals", "peak"), [
    ([(1, 2), (2, 3), (3, 5), (5, 6)], 1),
    ([(1, 5), (2, 6), (3, 7), (4, 8)], 4),
])
def test_half_open_writer_intervals(intervals, peak):
    assert V["peak_writers"](intervals) == peak


def test_rejects_reversed_writer_interval():
    with pytest.raises(ValueError, match="unordered"):
        V["peak_writers"]([(2, 1)])


def make_arms(root, modes, fault):
    for mode in modes:
        d = root / mode
        d.mkdir()
        for name in ("common.pt", ".metadata"):
            (d / name).write_text("fixture sidecar")
        (d / "metadata.json").write_text(json.dumps(dict(sharded_backend="torch_dist", common_backend="torch")))
        for rank in range(8):
            host = f"nid{rank // 4}"
            one_at_a_time = (mode in {"one", "local", "manager"} and fault != "overlap"
                             or fault == "no_control_overlap")
            start = 100 + (rank % 4) * (100 if one_at_a_time else 1)
            mem = dict(MemAvailable=123, Dirty=4, Writeback=1)
            rows = []

            def emit(event, **fields):
                rows.append(dict(rank=rank, host=host, event=event, mem_kib=mem,
                                 monotonic_ns=start + len(rows), **fields))

            emit("save_enter")
            emit("prepare_enter", child_rss_kib={})
            emit("prepare_exit", local_results=mode == "local" and fault != "wrong_queue",
                 child_rss_kib={"321": 2000} if mode == "manager" else {})
            emit("write_enter")
            for i, size in enumerate(V["TENSOR_BYTES"], 1):
                emit("serialize_enter", item=i, bytes=size)
                emit("serialize_exit", item=i)
            emit("fsync_enter")
            if fault != "missing_fsync":
                emit("fsync_exit")
            emit("write_exit")
            emit("save_exit")
            emit("passed", metadata=V["METADATA"], default_backend="nccl")
            (root / f"{mode}-rank-{rank}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows)
            )
            (root / f"{mode}-memory-{rank}.jsonl").write_text(
                json.dumps(dict(monotonic_ns=start, mem_kib=mem)) + "\n"
            )
            with (d / f"__{rank}_0.distcp").open("wb") as f:
                f.truncate(1 if fault == "corrupt" and rank == 3 else sum(V["TENSOR_BYTES"]))


@pytest.mark.parametrize("fault", ["none", "overlap", "no_control_overlap", "corrupt", "missing_fsync"])
def test_ab_requires_real_concurrency_and_exact_receipts(tmp_path, fault):
    make_arms(tmp_path, V["ARMS"], fault)
    if fault == "none":
        assert all(arm["exact_roundtrip"] for arm in V["verify_comparison"](tmp_path).values())
    else:
        with pytest.raises(ValueError, match="concurrent|simultaneous|incomplete"):
            V["verify_comparison"](tmp_path)


@pytest.mark.parametrize("fault", ["none", "wrong_queue", "overlap", "published", "rank_failure"])
def test_local_results_ab_requires_queue_receipts_and_no_failed_publication(tmp_path, fault):
    make_arms(tmp_path, V["LOCAL_RESULTS_ARMS"], fault)
    failed = tmp_path / "injected-failure"
    failed.mkdir()
    if fault == "published":
        (failed / ".metadata").touch()
    for rank in range(8):
        (tmp_path / f"injected-failure-rank-{rank}.json").write_text(json.dumps(
            dict(rank=rank, host=f"nid{rank // 4}", failure_propagated=fault != "rank_failure" or rank != 3)
        ))
    if fault == "none":
        result = V["verify_local_results_comparison"](tmp_path)
        assert result["injected_failure_propagated"]
        for mode, expected in (("local", {}), ("manager", {"321": 2000})):
            assert result["arms"][mode]["memory_by_host"]["nid0"][0]["new_direct_child_rss_kib"] == expected
    else:
        with pytest.raises(ValueError, match="wrong results queue|cap at one|marked complete|failure receipt"):
            V["verify_local_results_comparison"](tmp_path)


def test_candidate_source_preserves_sync_barrier_and_loader():
    if not (env := os.environ.get("APERTUS_CHECKPOINT_WRITER_SLOTS_SOURCE")):
        pytest.skip("set APERTUS_CHECKPOINT_WRITER_SLOTS_SOURCE to the candidate checkout")
    root = Path(env)
    prefix = "megatron/core/dist_checkpointing/strategies/"
    files = [prefix + name for name in ("writer_slot.py", "filesystem_async.py", "torch.py", "async_utils.py")]
    files += ["megatron/training/arguments.py", "megatron/training/checkpointing.py",
              "tests/test_utils/python_scripts/qualify_checkpoint_writer_slots.py"]
    tree = {}
    for relative in files:
        path = root / relative
        text = path.read_text()
        compile(text, str(path), "exec")
        tree[path.name] = ast.parse(text)

    def fn(file, name):
        return next(node for node in ast.walk(tree[file]) if isinstance(node, ast.FunctionDef) and node.name == name)

    slot = ast.unparse(fn("writer_slot.py", "run_with_writer_slot"))
    assert all(s in slot for s in ("O_NOFOLLOW", "LOCK_EX | fcntl.LOCK_NB", "raise TimeoutError", "os.close(fd)"))
    assert all(s not in slot for s in ("distributed", "unlink"))
    writer = ast.unparse(fn("filesystem_async.py", "get_save_function_and_args"))
    assert "partial(run_with_writer_slot, self.streamed_writer_lock, write)" in writer
    execute = ast.unparse(fn("async_utils.py", "execute_sync"))
    assert execute.index("self.async_fn(*async_fn_args") < execute.index("torch.distributed.barrier()")
    assert execute.index("torch.distributed.barrier()") < execute.index("finalize_fn()")
    assert "ckpt_serialize_node_writers" in ast.unparse(fn("checkpointing.py", "save_checkpoint"))
    assert "ckpt_serialize_node_writers" not in ast.unparse(fn("checkpointing.py", "load_checkpoint"))


def test_telemetry_candidate_changes_only_optional_psi():
    if not (env := os.environ.get("APERTUS_CHECKPOINT_WRITER_TELEMETRY_SOURCE")):
        pytest.skip("set APERTUS_CHECKPOINT_WRITER_TELEMETRY_SOURCE to the fixture revision")
    case = "tests/test_utils/python_scripts/qualify_checkpoint_writer_slots.py"
    candidate_file = Path(env) / case
    base_file = Path(os.environ["APERTUS_CHECKPOINT_WRITER_SLOTS_SOURCE"]) / case
    candidate_src = candidate_file.read_text()
    compile(candidate_src, str(candidate_file), "exec")
    candidate, base = ast.parse(candidate_src), ast.parse(base_file.read_text())
    named = lambda tree: {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    functions = named(candidate)
    psi = functions["optional_memory_psi"]
    (probe,) = (node for node in psi.body if isinstance(node, ast.Try))
    (fallback,) = probe.handlers
    assert ast.unparse(fallback.type) == "(FileNotFoundError, PermissionError)"
    assert ast.unparse(fallback.body[0]) == "return dict(status='unavailable', reason=type(error).__name__)"
    assert 'path.read_text()' in ast.unparse(probe.body[0])
    assert 'memory_psi=optional_memory_psi()' in ast.unparse(functions["snapshot"])
    for node in (candidate, base):
        node.body = [n for n in node.body if getattr(n, "name", None) not in {"snapshot", "optional_memory_psi"}]
    assert ast.dump(candidate) == ast.dump(base)


def test_writer_observers_preserve_both_native_signature_probes():
    if not (env := os.environ.get("APERTUS_CHECKPOINT_WRITER_OBSERVERS_SOURCE")):
        pytest.skip("set APERTUS_CHECKPOINT_WRITER_OBSERVERS_SOURCE to the fixture revision")
    case = "tests/test_utils/python_scripts/qualify_checkpoint_writer_slots.py"
    path = Path(env) / case
    base = Path(os.environ["APERTUS_CHECKPOINT_WRITER_TELEMETRY_SOURCE"])
    source = path.read_text()
    compile(source, str(path), "exec")
    candidate, previous = ast.parse(source), ast.parse((base / case).read_text())
    imports = [node for node in candidate.body if isinstance(node, ast.ImportFrom)
               and node.module == "functools"]
    assert len(imports) == 1 and ast.unparse(imports[0]) == "from functools import wraps"
    candidate.body.remove(imports[0])
    for observer, target in (("observe_write", "write"), ("observe_item", "item")):
        node = next(n for n in ast.walk(candidate)
                    if isinstance(n, ast.FunctionDef) and n.name == observer)
        assert [ast.unparse(decorator) for decorator in node.decorator_list] == [f"wraps({target})"]
        node.decorator_list.clear()
    assert ast.dump(candidate) == ast.dump(previous)

    writer = (base / "megatron/core/dist_checkpointing/strategies/filesystem_async.py").read_text()
    assert "inspect.signature(FileSystemWriterAsync.write_preloaded_data)" in writer
    assert '"serialization_format" in inspect.signature(_write_item).parameters' in writer


def test_local_results_candidate_is_scoped_to_the_sync_gloo_writer():
    if not (env := os.environ.get("APERTUS_CHECKPOINT_LOCAL_RESULTS_SOURCE")):
        pytest.skip("set APERTUS_CHECKPOINT_LOCAL_RESULTS_SOURCE to the candidate checkout")
    root = Path(env)
    parent = Path(os.environ["APERTUS_CHECKPOINT_WRITER_OBSERVERS_SOURCE"])
    strategy = "megatron/core/dist_checkpointing/strategies/"
    paths = [strategy + f for f in ("filesystem_async.py", "torch.py", "async_utils.py", "state_dict_saver.py")]
    paths += ["megatron/training/arguments.py", "megatron/training/checkpointing.py",
              "tests/test_utils/python_scripts/qualify_checkpoint_writer_slots.py"]
    live = {}
    for relative in paths:
        path = root / relative
        source = path.read_text()
        compile(source, str(path), "exec")
        live[path.name] = ast.parse(source)
    for unchanged in ("async_utils.py", "state_dict_saver.py"):
        assert (root / strategy / unchanged).read_bytes() == (parent / strategy / unchanged).read_bytes()

    def body(name, fn):
        return ast.unparse(next(n for n in ast.walk(live[name]) if isinstance(n, ast.FunctionDef) and n.name == fn))

    assert "queue.Queue() if self.local_results_queue else get_write_results_queue()" in body(
        "filesystem_async.py", "prepare_write_data"
    )
    assert body("filesystem_async.py", "retrieve_write_results") == ast.unparse(next(
        n for n in ast.walk(ast.parse((parent / strategy / "filesystem_async.py").read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == "retrieve_write_results"
    ))
    assert "_local_results_queue=self.sync_local_results" in body("torch.py", "save")
    async_save = body("torch.py", "async_save")
    assert "_local_results_queue: bool=False" in async_save
    assert 'not self.sync_local_results or _metadata_group is None or self.staging_mode != \'streamed\'' in async_save
    assert "async_writer_kwargs['local_results_queue'] = True" in async_save
    assert "sync_local_results=getattr(args, 'ckpt_sync_local_results', False)" in body(
        "checkpointing.py", "save_checkpoint"
    )
    assert "ckpt_sync_local_results" not in body("checkpointing.py", "load_checkpoint")
    fixture = Path(paths[-1]).name
    assert "('local', 'manager')" in body(fixture, "main")
    fault = body(fixture, "check_local_results_failure")
    assert "except CheckpointException" in fault and "set(error.failures) != {0}" in fault
    assert "latest_checkpointed_iteration.txt" in fault
