"""CPU contracts for the signed full-layout replay diagnostic."""

from copy import deepcopy
import json
from pathlib import Path
from queue import Queue
import runpy
from types import SimpleNamespace

import pytest

from apertus_amd.cli import plan
from apertus_amd.runs import run


ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(ROOT / "experiments/validation/chonk_fnuz_oom.py")


def planned(name="post-combine", *, site="config.toml", exclude="nid002450"):
    return plan(ROOT / f"experiments/chonk-native-fnuz-{name}-i910bfcf936d3",
                site=ROOT / site, submit=True, gpus_per_node=4, cpus_per_task=48,
                cpu_bind="map_ldom:0,1,2,3", time="01:00:00", cache_mode="cold",
                exclude=exclude, cache_image=True, reservation="cscs")


def frozen():
    return {**planned(), "source_snapshot": dict(tree=V["POST_COMBINE_TREE"],
                                                sha256=V["POST_COMBINE_ARCHIVE"],
                                                manifest_sha256=V["POST_COMBINE_MANIFEST"])}


def test_guard_and_baseline_match():
    p, base = frozen(), planned("pp1-allocator")
    assert p["args"] == base["args"] + [V["POST_COMBINE_FLAG"]]
    assert p["resources"] == base["resources"] and p["prepare"] == base["prepare"]
    assert p["image"] == base["image"]
    assert all(base["environment"][key] == value for key, value in p["environment"].items())
    assert V["post_combine_profile"](p) is True
    assert V["post_combine_profile"](base) is False
    with pytest.raises(ValueError, match="launch blocked"):
        run(p)


@pytest.mark.parametrize("field", ["args", "source_snapshot", "environment", "procedure"])
def test_profile_rejects_unmatched_inputs(field):
    p = frozen()
    if field == "args":
        p[field].extend(["--train-iters", "2"])
    else:
        key, value = {"source_snapshot": ("tree", "mismatch"),
                      "environment": (V["PP1_ALLOCATOR_TRACE"], "1"),
                      "procedure": ("timeout", 2800)}[field]
        p[field][key] = value
    with pytest.raises(ValueError, match="unexpected full-layout"):
        V["post_combine_profile"](p)


def test_lifecycle_distinguishes_local_replay_and_drains_exactly_one():
    probe = V["PostCombineLifecycle"](16)
    queue = Queue()

    class MoE:
        layer_number = 4
        fc2_latent_proj = SimpleNamespace(wgrad_store=SimpleNamespace(context=queue))

        def local(self):
            pass

    moe = MoE()
    target = SimpleNamespace(run_function=moe.local, ctx=object(), outputs=object())
    other = SimpleNamespace(run_function=lambda: None, ctx=object(), outputs=object())

    def run_forward(m, output, shared, *, checkpoint=None):
        return output

    def run_replay(checkpoint, grad):
        checkpoint.ctx = checkpoint.outputs = None

    def run_drain(m, *, routed_experts, shared_experts):
        if routed_experts:
            queue.get_nowait()

    forward = probe.wrap_forward(run_forward)
    replay = probe.wrap_replay(run_replay, MoE.local)
    drain = probe.wrap_drain(run_drain)
    with pytest.raises(ValueError, match="did not arm"):
        forward(moe, None, None)
    assert forward(moe, "sum", None, checkpoint=target) == "sum"
    replay(other, None)
    queue.put(object())
    with pytest.raises(ValueError, match="queued exactly once"):
        drain(moe)
    replay(target, None)
    drain(moe, routed_experts=False, shared_experts=True)
    queue.put(object())
    with pytest.raises(ValueError, match="queued exactly once"):
        drain(moe)
    queue.get_nowait()
    drain(moe)
    assert probe.counts() == dict.fromkeys(("forward", "replay", "drain"), {"4": 1})


def test_scope_and_lifecycle_receipts_require_full_two_chunk_schedule():
    count = 2 * V["MICRO"]
    warmup = 9
    exits = [dict(event="schedule_exit", call=i + 1,
                  forward=i if i < count else None,
                  backward=i - warmup if i >= warmup else None)
             for i in range(count + warmup)]
    layers = V["POST_COMBINE_LAYERS"][1]
    exits[8]["post_combine_counts"] = dict(forward={str(k): 5 if k < 26 else 4 for k in layers},
                                           replay={}, drain={})
    peak = dict(allocated=100, reserved=120, first_call=10, last_call=count + warmup)
    exits[-1].update(backward_phase_peak_allocated=100, backward_phase_peak_reserved=120)
    rows = [*exits, dict(event="post_combine_backward_peak", **peak),
            dict(event="update_exit", calls=count + warmup, grad_norm=1., losses={}),
            dict(event="post_combine_lifecycle", counts=dict.fromkeys(
                ("forward", "replay", "drain"), {str(k): V["MICRO"] for k in layers}))]
    assert V["verify_post_combine_trace"](rows, 16) == peak
    nonfinite = deepcopy(rows)
    nonfinite[-2]["grad_norm"] = float("inf")
    with pytest.raises(ValueError, match="finite update"):
        V["verify_post_combine_trace"](nonfinite, 16)
    incomplete = deepcopy(rows)
    incomplete[-1]["counts"]["drain"] = {"4": V["MICRO"]}
    with pytest.raises(ValueError, match="lifecycle"):
        V["verify_post_combine_trace"](incomplete, 16)
    rows[8]["post_combine_counts"]["forward"]["4"] -= 1
    with pytest.raises(ValueError, match="54"):
        V["verify_post_combine_trace"](rows, 16)


def test_compare_retains_observed_per_rank_deltas_without_imputing_node_totals(tmp_path):
    base = tmp_path / V["PP1_REPLAY_BASELINE"]
    replay = tmp_path / "replay"
    for path, plan_data in ((base, planned("pp1-allocator")), (replay, frozen())):
        out = path / "output"
        out.mkdir(parents=True)
        (path / "resolved.json").write_text(json.dumps(plan_data))
        row = dict(event="schedule_exit", rank=16, call=9, forward=8, backward=None,
                   allocated=120 if path == base else 100, reserved=140, peak_allocated=125, peak_reserved=140)
        (out / "gpu-progress-rank-16.jsonl").write_text(json.dumps(row) + "\n{\"event\":")
    report = V["compare_post_combine_memory"](replay, base)
    fill = report["per_rank"][16]["schedule_exit:9"]
    assert fill["replay_minus_baseline"]["allocated"] == -20
    assert report["per_rank"][17]["schedule_exit:9"]["baseline"] is None
    assert report["fill_exit_node_deltas"][4] is None


def test_sync_save_plan_matches_accepted_training_and_is_guarded():
    p, base = planned("sync-save"), frozen()
    assert p["args"] == base["args"] + list(V["SYNC_SAVE_ARGS"])
    assert p["source"] == base["source"] and p["environment"] == base["environment"]
    assert p["phases"][0]["extra_args"] == ["--save", "/apertus/output/checkpoints"]
    p["source_snapshot"] = base["source_snapshot"]
    assert V["post_combine_profile"](p)
    with pytest.raises(ValueError, match="launch blocked"):
        run(p)
    p["args"][-1] = "pinned"
    with pytest.raises(ValueError, match="checkpoint options"):
        V["post_combine_profile"](p)


def gloo_save_plan():
    p = planned("sync-save-gloo", site="config-checkpoint.toml",
                exclude="nid002450,nid002932,nid002966,nid002968")
    p["source_snapshot"] = dict(tree=V["SAVE_GLOO_TREE"], sha256=V["SAVE_GLOO_ARCHIVE"],
                                manifest_sha256=V["SAVE_GLOO_MANIFEST"])
    return p


def local_results_save_plan():
    p = planned("sync-save-local-results", site="config-checkpoint.toml",
                exclude="nid002450,nid002932,nid002966,nid002968")
    p["source_snapshot"] = dict(tree=V["SAVE_LOCAL_TREE"], sha256=V["SAVE_LOCAL_ARCHIVE"],
                                manifest_sha256=V["SAVE_LOCAL_MANIFEST"])
    return p


def test_local_results_full_layout_matches_gloo_training_and_is_guarded():
    p, base = local_results_save_plan(), gloo_save_plan()
    assert p["args"] == base["args"] + list(V["SAVE_LOCAL_FLAGS"])
    assert p["source"] == base["source"] | {"commit": V["SAVE_LOCAL_SOURCE"]}
    for key in ("resources", "prepare", "image", "cache", "phases", "environment", "scratch_root"):
        assert p[key] == base[key]
    assert {k: v for k, v in p["procedure"].items() if k != "launch_blocked"} == {
        k: v for k, v in base["procedure"].items() if k != "launch_blocked"}
    assert V["post_combine_profile"](p)
    with pytest.raises(ValueError, match="launch blocked"):
        run(p)
    p["args"].pop()
    with pytest.raises(ValueError, match="checkpoint options"):
        V["post_combine_profile"](p)


def test_gloo_save_plan_changes_only_reviewed_inputs():
    p = gloo_save_plan()
    base = planned("sync-save", exclude=p["resources"]["exclude"])
    assert p["args"] == base["args"] + [V["SAVE_GLOO_FLAG"]]
    assert p["source"] == base["source"] | {"commit": V["SAVE_GLOO_SOURCE"]}
    assert p["environment"] == base["environment"] | {"GLOO_SOCKET_IFNAME": "hsn0"}
    assert p["scratch_root"] == V["SAVE_GLOO_SCRATCH"]
    for key in ("resources", "prepare", "image", "cache", "phases"):
        assert p[key] == base[key]
    assert {k: v for k, v in p["procedure"].items() if k != "launch_blocked"} == {
        k: v for k, v in base["procedure"].items() if k != "launch_blocked"}
    assert V["post_combine_profile"](p)
    with pytest.raises(ValueError, match="launch blocked"):
        run(p)


@pytest.mark.parametrize(("field", "key", "value"), [
    ("source_snapshot", "tree", "mismatch"),
    ("environment", "GLOO_SOCKET_IFNAME", "lo"),
    ("resources", "nodes", 2),
    ("cache", "mode", "warm"),
    (None, "scratch_root", "/dev/shm/apertus-amd"),
])
def test_gloo_save_rejects_unreviewed_inputs(field, key, value):
    p = gloo_save_plan()
    (p if field is None else p[field])[key] = value
    with pytest.raises(ValueError, match="unexpected full-layout"):
        V["post_combine_profile"](p)


def test_gloo_save_checks_local_manager_socket_budget():
    suffix = "22404-766889-20261127T155533Z-6b2a8f08-15/probe/cache-63/tmp"
    V["verify_checkpoint_socket_path"](f"/dev/shm/apa/{suffix}")
    for path in (f"/dev/shm/apertus-amd/{suffix}", f"/dev/shm/apa/{suffix}/overlong"):
        with pytest.raises(ValueError, match="socket path"):
            V["verify_checkpoint_socket_path"](path)


@pytest.mark.parametrize("rank", [0, 63])
def test_gloo_save_and_legacy_ck_prewarm_accept_only_their_own_scratch(rank):
    gloo = gloo_save_plan()
    local_results = local_results_save_plan()
    legacy = planned("sync-save")
    check = V["verify_ck_prewarm_inputs"]
    job = f"22404-766893-20261127T161715Z-f0dcc4d0-{rank // 4}"
    xdg = f"{job}/probe/cache-{rank}/xdg"
    env = dict(LOCAL_RANK=str(rank % 4), SLURM_NODEID=str(rank // 4))
    for plan_data, other in ((gloo, legacy), (local_results, legacy), (legacy, gloo)):
        path = f"{plan_data['scratch_root']}/{xdg}"
        assert check(plan_data, rank, env | {"XDG_CACHE_HOME": path}) == (rank % 4, Path(path))
        for change in ({"XDG_CACHE_HOME": f"{other['scratch_root']}/{xdg}"},
                       {"XDG_CACHE_HOME": path.replace(f"cache-{rank}/", "cache-64/")},
                       {"XDG_CACHE_HOME": path, "SLURM_NODEID": "16"}):
            with pytest.raises(ValueError, match="CK prewarm inputs"):
                check(plan_data, rank, env | change)


@pytest.mark.parametrize("fault", [None, "backend", "size", "group", "device", "order", "incomplete"])
def test_save_metadata_observer_requires_exact_cpu_stage_order_and_restores_wrappers(fault):
    class Plan:
        pass

    class Result:
        pass

    class Wrapper:
        group, rank, coordinator_rank = "gloo", 4, 0

        def get_world_size(self):
            return 8 if fault == "size" else V["WORLD"]

        def gather_object(self, value):
            return value

    calls = []

    def broadcast(tensor, *, src, group):
        calls.append((src, group))

    dist = SimpleNamespace(group=SimpleNamespace(WORLD="nccl"), get_rank=lambda: 4,
                           get_backend=lambda group: group, get_world_size=lambda group: V["WORLD"],
                           broadcast=broadcast)
    trace = []
    observer = V["observe_save_metadata"]
    gather = Wrapper.gather_object

    def invoke():
        with observer(dist, Wrapper, Plan, Result, lambda event, **fields: trace.append((event, fields["stage"]))):
            wrapper = Wrapper()
            if fault == "backend":
                wrapper.group = dist.group.WORLD
            assert wrapper.gather_object(Plan()) is not None
            if fault == "group":
                wrapper.group = "".join(("gl", "oo"))
            if fault != "order":
                assert len(wrapper.gather_object([Result()])) == 1
            if fault != "incomplete":
                status = SimpleNamespace(device=SimpleNamespace(type="cuda" if fault == "device" else "cpu"),
                                         numel=lambda: 1)
                dist.broadcast(status, src=0, group=wrapper.group)

    if fault is None:
        invoke()
        assert trace == [(event, stage) for stage in V["SAVE_GLOO_STAGES"]
                         for event in ("checkpoint_gloo_enter", "checkpoint_gloo_return")]
        assert calls == [(0, "gloo")]
    else:
        with pytest.raises(ValueError, match="checkpoint metadata|Gloo save"):
            invoke()
    assert Wrapper.gather_object is gather and dist.broadcast is broadcast


def test_sync_save_observer_records_full_state_and_native_return(tmp_path):
    target = tmp_path / "checkpoints"
    batch = V["BATCH"]
    args = SimpleNamespace(consumed_train_samples=batch, save=str(target), ckpt_format="torch_dist",
                           async_save=False, no_save_optim=False, no_save_rng=False,
                           ckpt_staging="streamed")
    checkpointing = SimpleNamespace(
        generate_state_dict=lambda: dict(iteration=1, args=args, model0={"a": 1}, model1={"b": 1},
                                         optimizer={0: "state"}, opt_param_scheduler={"num_steps": batch},
                                         rng_state=["state"]),
    )
    training = SimpleNamespace(get_args=lambda: args,
                               save_checkpoint_and_time=lambda iteration: checkpointing.generate_state_dict())
    trace = [dict(event="update_exit")]
    emit = lambda event, **fields: trace.append(dict(event=event, **fields))
    complete = V["observe_sync_save"](training, checkpointing, target, emit, lambda: 1)
    assert not complete()
    args.async_save = True
    with pytest.raises(ValueError, match="checkpoint boundary"):
        training.save_checkpoint_and_time(1)
    args.async_save = False
    assert training.save_checkpoint_and_time(1)["optimizer"]
    assert complete()
    with pytest.raises(ValueError, match="checkpoint boundary"):
        training.save_checkpoint_and_time(1)
    trace.append(dict(event="completed"))
    assert V["verify_sync_save_trace"](trace, 0) > 0
    with pytest.raises(ValueError, match="metadata collective evidence"):
        V["verify_sync_save_trace"](trace, 0, metadata_gloo=True)
    gloo_trace = trace[:3] + [
        dict(event=event, stage=stage) for stage in V["SAVE_GLOO_STAGES"]
        for event in ("checkpoint_gloo_enter", "checkpoint_gloo_return")
    ] + trace[3:]
    assert V["verify_sync_save_trace"](gloo_trace, 0, metadata_gloo=True) > 0
    del trace[2]
    with pytest.raises(ValueError, match="save evidence"):
        V["verify_sync_save_trace"](trace, 0)


def test_checkpoint_writer_reports_logical_and_backing_sizes_without_copying():
    class Tensor:
        dtype, shape, device = "float32", (8,), "cuda:0"

        def __init__(self, elements, storage):
            self.elements, self.storage = elements, storage

        def numel(self):
            return self.elements

        def element_size(self):
            return 4

        def untyped_storage(self):
            if self.storage is None:
                raise NotImplementedError("no backing storage")
            return SimpleNamespace(nbytes=lambda: self.storage)

    item = lambda key: SimpleNamespace(index=SimpleNamespace(fqn=key))
    values = [(item("item"), Tensor(16, 64)), (item("view"), Tensor(8, 4096)), (item("other"), Tensor(1, None))]
    result = V["checkpoint_writer_items"]([("path", "shard", ([], values))])
    assert result["tensor_items"] == 3 and result["unavailable"] == 1
    assert result["largest_item"]["key"] == "item" and result["largest_item"]["logical_bytes"] == 64
    assert result["largest_backing"]["key"] == "view" and result["largest_backing"]["backing_bytes"] == 4096
    opaque = V["checkpoint_writer_items"]([("path", "shard", ([], [(item("opaque"), Tensor(10, None))]))])
    assert opaque["largest_item"]["logical_bytes"] == 40 and opaque["largest_item"]["backing_bytes"] is None
    assert opaque["largest_backing"] is None and opaque["unavailable"] == 1


@pytest.mark.parametrize("fault", [False, True])
def test_checkpoint_setup_observer_has_no_headroom_gate_and_restores_native_writer(fault):
    notes = []

    class Writer:
        def prepare_write_data(self, plan):
            assert plan == "native"
            if fault:
                raise OSError("native writer failure")
            self.results_queue = Queue()
            self.write_buckets = []
            return plan

    native = Writer.prepare_write_data
    observer = V["observe_checkpoint_writer"]

    def invoke():
        with observer(Writer, lambda phase, **details: notes.append((phase, {"available": 0, **details}))):
            assert Writer().prepare_write_data("native") == "native"

    if fault:
        with pytest.raises(OSError, match="native writer failure"):
            invoke()
        assert [phase for phase, _ in notes] == ["writer_setup_enter"]
    else:
        invoke()
        assert [phase for phase, _ in notes] == ["writer_setup_enter", "writer_setup_return", "writer_items"]
        assert notes[1][1]["result_queue"] == "Queue"
        assert notes[2][1]["tensor_items"] == 0
    assert Writer.prepare_write_data is native


@pytest.mark.parametrize(("buckets", "queue_kind", "serialized", "ok"), [
    (1, "Queue", True, True),
    (0, "NoneType", True, True),
    (1, "AutoProxy[Queue]", True, False),
    (1, "Queue", False, False),
    (2, "Queue", True, False),
])
def test_local_results_save_evidence_checks_backend_not_memory(buckets, queue_kind, serialized, ok):
    rows = [dict(event="checkpoint_memory", phase=phase, node={"MemAvailable": "0 kB"})
            for phase in ("save_entry", "state_enter", "state_return", "plan_return",
                          "writer_setup_enter", "writer_setup_return", "writer_items")]
    rows[-2].update(result_queue=queue_kind, serialized_writers=serialized, write_buckets=buckets)
    rows[-1].update(tensor_items=0, unavailable=0, largest_item=None, largest_backing=None)
    if ok:
        assert V["verify_local_results_save_trace"](rows, 16)["tensor_items"] == 0
        with pytest.raises(ValueError, match="boundary measurements"):
            V["verify_local_results_save_trace"](rows[1:], 16)
    else:
        with pytest.raises(ValueError, match="in-process queue evidence"):
            V["verify_local_results_save_trace"](rows, 16)


def test_checkpoint_inventory_requires_valid_referenced_extents(tmp_path):
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("1\n")
    target = tmp_path / "iter_0000001"
    target.mkdir()
    (target / ".metadata").write_text("metadata")
    (target / "common.pt").write_text("common")
    (target / "metadata.json").write_text(json.dumps(dict(sharded_backend="torch_dist",
                                                           common_backend="torch")))
    shard = target / "__0_0.distcp"
    shard.write_bytes(b"abcde")
    entry = SimpleNamespace(relative_path=shard.name, offset=1, length=4)
    reader = lambda _: SimpleNamespace(read_metadata=lambda: SimpleNamespace(storage_data={0: entry}))
    result = V["checkpoint_inventory"](tmp_path, reader=reader)
    assert result["shards"] == result["metadata_extents"] == 1
    assert result["tensor_integrity"] == result["restoration"] == "not assessed"
    entry.length += 1
    with pytest.raises(ValueError, match="extent"):
        V["checkpoint_inventory"](tmp_path, reader=reader)
    entry.length -= 1
    (target / "__0_1.distcp").write_bytes(b"unfinished")
    with pytest.raises(ValueError, match="unreferenced"):
        V["checkpoint_inventory"](tmp_path, reader=reader)
