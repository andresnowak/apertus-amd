"""CPU contracts for the signed full-layout replay diagnostic."""

import ast
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
from queue import Queue
import runpy
import tarfile
import tomllib
from types import SimpleNamespace

import pytest

from apertus_amd.artifacts import sha256
from apertus_amd.cli import plan
from apertus_amd.config import option, resolve
from apertus_amd.runs import edf, run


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


def timing_screen_plan():
    p = planned("timing-screen", exclude="nid002450,nid002932,nid002966,nid002968")
    p["source_snapshot"] = frozen()["source_snapshot"]
    return p


def test_timing_screen_has_no_checkpoint_or_profiling_and_keeps_training_recipe():
    p = timing_screen_plan()
    base = planned(exclude=p["resources"]["exclude"])
    args = base["args"].copy()
    args[args.index("--train-iters") + 1] = "4"
    assert p["args"] == args
    assert p["environment"] == {k: v for k, v in base["environment"].items()
                                if k != "APERTUS_COMPILE_TRACE"}
    assert p["resources"] == base["resources"]
    assert p["phases"] == [dict(name="probe", output="/apertus/output", extra_args=[])]
    assert V["timing_screen_profile"](p)
    assert V["timing_screen_profile"]({k: v for k, v in p.items() if k != "phases"})
    with pytest.raises(ValueError, match="launch blocked"):
        run(p)
    for r in range(64):
        local, node = r % 4, r // 4
        assert V["verify_ck_prewarm_inputs"](p, r, dict(
            LOCAL_RANK=str(local), SLURM_NODEID=str(node),
            XDG_CACHE_HOME=f"/dev/shm/apertus-amd/review-{node}/probe/cache-{r}/xdg",
        ))[0] == local


def test_cache_seed_matches_cold_screen_except_for_length_and_cache_policy(tmp_path):
    cold = planned("cache-seed", exclude=timing_screen_plan()["resources"]["exclude"])
    cold["source_snapshot"] = dict(frozen()["source_snapshot"], directory=str(tmp_path / "source"))
    assert V["timing_screen_profile"](cold)
    screen = timing_screen_plan()
    assert cold["args"] == frozen()["args"]
    for key in ("phases", "source", "image", "environment", "resources"):
        assert cold[key] == screen[key]
    assert "/apertus/cache:ro" not in edf(cold, tmp_path)
    with pytest.raises(ValueError, match="launch blocked"):
        run(cold)
    path = ROOT / "experiments" / V["TIMING_CACHE_SEED"]
    with pytest.raises(ValueError, match="exact cache generation"):
        resolve(path, site=ROOT / "config.toml", submit=True, cache_mode="warm")
    warm = resolve(path, site=ROOT / "config.toml", submit=True, cache_mode="warm", cache_generation="a" * 64)
    warm["source_snapshot"] = cold["source_snapshot"]
    assert "/apertus/cache:ro" in edf(warm, tmp_path)
    with pytest.raises(ValueError, match="timing screen inputs"):
        V["timing_screen_profile"](warm)
    recipe = tmp_path / "bad-cache-probe" / "experiment.toml"
    recipe.parent.mkdir()
    recipe.write_text((path / "experiment.toml").read_text().replace(
        "../validation/chonk_fnuz_oom.py", str(ROOT / "experiments/validation/chonk_fnuz_oom.py")
    ).replace('  "--num-layers"', '  "--save-interval", "1", "--num-layers"'))
    with pytest.raises(ValueError, match="procedure owns these arguments"):
        resolve(recipe, site=ROOT / "config.toml", submit=True, cache_mode="cold")


def test_warm_repeat_admits_only_the_reviewed_placement_change():
    v = V["timing_screen_profile"]
    exclusions = timing_screen_plan()["resources"]["exclude"]
    retry_exclusions = exclusions.replace("nid002450,", "nid002450,nid002926,")
    path = ROOT / "experiments" / V["TIMING_CACHE_WARM"]
    settings = dict(site=ROOT / "config.toml", submit=True, gpus_per_node=4, cpus_per_task=48,
                    cpu_bind="map_ldom:0,1,2,3", time="01:00:00", cache_image=True, reservation="cscs",
                    cache_mode="warm", cache_generation="a" * 64)
    original = resolve(path, exclude=exclusions, **settings)
    repeat = resolve(path, exclude=retry_exclusions, **settings)
    original["source_snapshot"] = repeat["source_snapshot"] = frozen()["source_snapshot"]
    assert v(original) and v(repeat)
    assert repeat == original | {"resources": original["resources"] | {"exclude": retry_exclusions}}
    with pytest.raises(ValueError, match="launch blocked"):
        run(repeat)
    for bogus in ("nid002926", retry_exclusions + ",nid002930"):
        with pytest.raises(ValueError, match="timing screen inputs"):
            v(repeat | {"resources": repeat["resources"] | {"exclude": bogus}})
    seed = planned("cache-seed", exclude=retry_exclusions)
    seed["source_snapshot"] = repeat["source_snapshot"]
    with pytest.raises(ValueError, match="timing screen inputs"):
        v(seed)


def update2_plan(name):
    path = ROOT / "experiments" / name
    p = resolve(path, site=ROOT / "config.toml", submit=True, gpus_per_node=4, cpus_per_task=48,
                cpu_bind="map_ldom:0,1,2,3", time="01:00:00", cache_image=True, reservation="cscs",
                cache_mode="warm", cache_generation=V["UPDATE2_TRACE_GENERATION"],
                nodelist=V["UPDATE2_MATCHED_HOSTS"],
                exclude="nid002450,nid002926,nid002932,nid002966,nid002968")
    p["source_snapshot"] = frozen()["source_snapshot"]
    return p


@pytest.mark.parametrize("name", [name for name in V["UPDATE2_DIAGNOSTICS"]
                                 if name not in V["EAGER_TRAINING_PROFILES"]])
def test_update2_trace_pins_generation_and_measurement_only_recipe(name, tmp_path):
    p = update2_plan(name)
    assert V["timing_screen_profile"](p)
    assert p["procedure"]["memory_telemetry"] and p["procedure"]["scratch_telemetry"]
    p["source_snapshot"]["directory"] = str(tmp_path / "source")
    assert "/apertus/cache:ro" in edf(p, tmp_path)
    with pytest.raises(ValueError, match="launch blocked"):
        run(p)
    for mutate in (
        lambda data: data["cache"].update(generation="a" * 64),
        lambda data: data["procedure"].update(checkpoint=True),
        lambda data: data["procedure"].pop("scratch_telemetry"),
        lambda data: data["args"].append("--profile"),
        lambda data: data["resources"].pop("nodelist"),
    ):
        changed = deepcopy(p)
        mutate(changed)
        with pytest.raises(ValueError, match="timing screen inputs"):
            V["timing_screen_profile"](changed)


@pytest.mark.parametrize("name", [name for name in V["EAGER_TRAINING_PROFILES"]
                                 if name not in V["EAGER_PERFORMANCE_PROFILES"]])
def test_full_eager_training_pins_geometry_and_cache_policy(name, tmp_path):
    reference = update2_plan(V["UPDATE2_PP0_RELIEF"])
    r = reference["resources"]
    path = ROOT / "experiments" / name
    options = dict(site=ROOT / "config.toml", submit=True, gpus_per_node=4, cpus_per_task=48,
                   cpu_bind=r["cpu_bind"], time=r["time"], cache_image=True,
                   reservation=r["reservation"], exclude=r["exclude"], nodelist=r["nodelist"])
    seed = name == V["UPDATE2_EAGER_SEED"]
    warm = name == V["UPDATE2_EAGER"]
    policy = (dict(cache_mode="warm", cache_generation=V["UPDATE2_EAGER_GENERATION"])
              if warm else dict(cache_mode="cold"))
    p = resolve(path, **policy, **options)
    p["source_snapshot"] = dict(zip(("tree", "sha256", "manifest_sha256"),
                                    V["UPDATE2_EAGER_SNAPSHOT"])) | {"directory": str(tmp_path / "source")}
    assert V["timing_screen_profile"](p)
    expected_args = reference["args"] + [V["UPDATE2_EAGER_FLAG"]]
    if seed:
        expected_args[expected_args.index("--train-iters") + 1] = "1"
    assert p["args"] == expected_args
    for key in ("resources", "environment", "prepare", "image", "scratch_root"):
        assert p[key] == reference[key]
    mounts = tomllib.loads(edf(p, tmp_path))["mounts"]
    assert [m.split(":", 1)[1] for m in mounts if ":/apertus/cache" in m] == (
        ["/apertus/cache"] if seed else ["/apertus/cache:ro"] if warm else [])
    with pytest.raises(ValueError, match="launch blocked"):
        run(p)
    for change in (
        lambda x: x["args"].remove(V["UPDATE2_EAGER_FLAG"]),
        lambda x: x["args"].append(V["UPDATE2_EAGER_FLAG"]),
        lambda x: x["args"].__setitem__(x["args"].index("--train-iters") + 1, "2" if seed else "1"),
        lambda x: x["procedure"].update(kind="probe" if warm or seed else "cache_probe"),
        lambda x: x["environment"].update(APERTUS_GPU_MEM_CAP_GIB="72"),
        lambda x: x["cache"].update(generation=V["UPDATE2_TRACE_GENERATION"]),
        lambda x: x["source_snapshot"].update(manifest_sha256=V["POST_COMBINE_MANIFEST"]),
        lambda x: x["source"].update(commit=V["POST_COMBINE_SOURCE"]),
    ):
        changed = deepcopy(p)
        change(changed)
        with pytest.raises(ValueError, match="eager NCCL flag|timing screen inputs|update count"):
            V["timing_screen_profile"](changed)
    if warm or seed:
        wrong_policy = (dict(cache_mode="cold") if warm else
                        dict(cache_mode="warm", cache_generation=V["UPDATE2_EAGER_GENERATION"]))
        wrong_mode = resolve(path, **wrong_policy, **options)
        wrong_mode["source_snapshot"] = p["source_snapshot"]
        with pytest.raises(ValueError, match="timing screen inputs"):
            V["timing_screen_profile"](wrong_mode)
    else:
        with pytest.raises(ValueError, match="no comparison or shared cache"):
            resolve(path, cache_mode="warm", **options)
    if warm:
        with pytest.raises(ValueError, match="exact cache generation"):
            resolve(path, cache_mode="warm", **options)
    for rank in range(64):
        local, node = rank % 4, rank // 4
        assert V["verify_ck_prewarm_inputs"](p, rank, dict(
            LOCAL_RANK=str(local), SLURM_NODEID=str(node),
            XDG_CACHE_HOME=f"/dev/shm/apertus-amd/review-{node}/probe/cache-{rank}/xdg",
        ))[0] == local


@pytest.mark.parametrize("name", V["EAGER_PERFORMANCE_PROFILES"])
def test_eager_performance_pins_warm_generation_and_disables_step_diagnostics(name, tmp_path):
    reference = update2_plan(V["UPDATE2_PP0_RELIEF"])
    r = reference["resources"]
    path = ROOT / "experiments" / name
    p = resolve(path, site=ROOT / "config.toml", submit=True, gpus_per_node=4, cpus_per_task=48,
                cpu_bind=r["cpu_bind"], time=V["EAGER_PERFORMANCE_TIME"], cache_image=True,
                reservation=r["reservation"], exclude=r["exclude"], nodelist=r["nodelist"],
                cache_mode="warm", cache_generation=V["UPDATE2_EAGER_GENERATION"])
    p["source_snapshot"] = dict(zip(("tree", "sha256", "manifest_sha256"), V["UPDATE2_EAGER_SNAPSHOT"]))
    p["source_snapshot"]["directory"] = str(tmp_path / "source")
    assert V["timing_screen_profile"](p)
    args = reference["args"] + [V["UPDATE2_EAGER_FLAG"]]
    args[args.index("--train-iters") + 1] = "60"
    fc1_off = name == V["EAGER_PERFORMANCE_FC1_OFF"]
    if fc1_off:
        args.remove(V["REPLAY_FLAG"])
    assert p["args"] == args
    assert p["resources"] == r | {"time": "12:00:00"}
    assert not ({"memory_telemetry", "scratch_telemetry", "checkpoint"} & p["procedure"].keys())
    assert "/apertus/cache:ro" in edf(p, tmp_path)
    with pytest.raises(ValueError, match="launch blocked"):
        run(p)
    for change in (
        lambda x: x["args"].append("--profile"),
        lambda x: x["procedure"].update(memory_telemetry=True),
        lambda x: x["procedure"].update(timeout=2700),
        lambda x: x["resources"].update(time="01:00:00"),
        lambda x: x["resources"].pop("nodelist"),
        lambda x: x["cache"].update(generation=V["UPDATE2_TRACE_GENERATION"]),
        lambda x: x["cache"].update(mode="cold"),
        lambda x: x["args"].remove(V["POST_COMBINE_FLAG"]),
        lambda x: (x["args"].append(V["REPLAY_FLAG"]) if fc1_off else x["args"].remove(V["REPLAY_FLAG"])),
    ):
        changed = deepcopy(p)
        change(changed)
        with pytest.raises(ValueError, match="timing screen inputs|performance allocation bound|FC1-off performance"):
            V["timing_screen_profile"](changed)
    for rank in range(64):
        local, node = rank % 4, rank // 4
        assert V["verify_ck_prewarm_inputs"](p, rank, dict(
            LOCAL_RANK=str(local), SLURM_NODEID=str(node),
            XDG_CACHE_HOME=f"/dev/shm/apertus-amd/review-{node}/probe/cache-{rank}/xdg",
        ))[0] == local


@pytest.mark.parametrize(("reference", "name", "layout"), [
    (V["UPDATE2_TRACE"], V["UPDATE2_REBALANCE"], "Ettt|ttttt|tttttt|ttttt|tttttt|ttttt|tttttt|ttttttL"),
    (V["UPDATE2_REBALANCE"], V["UPDATE2_PP0_RELIEF"], "Ettt|ttttt|tttttt|ttttt|ttttt|tttttt|tttttt|ttttttL"),
])
def test_update2_recipes_differ_only_in_pipeline_layout(reference, name, layout):
    base, candidate = map(update2_plan, (reference, name))
    flag = "--pipeline-model-parallel-layout"
    args = base["args"].copy()
    slot = args.index(flag) + 1
    args[slot] = layout
    assert candidate["args"] == args
    for key in base.keys() | candidate.keys():
        if key not in {"args", "experiment", "procedure"}:
            assert base[key] == candidate[key], key
    assert {k: v for k, v in base["procedure"].items() if k != "launch_blocked"} == {
        k: v for k, v in candidate["procedure"].items() if k != "launch_blocked"}
    other_layouts = set(V["UPDATE2_LAYOUT_OVERRIDES"].values()) | {V["FULL_LAYOUT"]}
    for wrong in other_layouts - {layout}:
        args = candidate["args"].copy()
        args[slot] = wrong
        with pytest.raises(ValueError, match="unexpected update-2 pipeline layout"):
            V["timing_screen_profile"](candidate | {"args": args})


def test_update2_pp0_relief_moves_only_layer_25_in_signed_pipeline_parser():
    archive = ROOT / "artifacts/experiment-data/sources" / V["POST_COMBINE_SOURCE"] / "source.tar"
    if not archive.is_file():
        pytest.skip("retained signed archive unavailable")
    assert sha256(archive) == V["POST_COMBINE_ARCHIVE"]
    with tarfile.open(archive) as source:
        prefix = "megatron/core/transformer/"
        enums = source.extractfile(prefix + "enums.py").read()
        parser = ast.parse(source.extractfile(prefix + "pipeline_parallel_layer_layout.py").read())
    # Use the archived parser and enum, replacing only Megatron's imports with CPU stand-ins.
    parser.body = [n for n in parser.body
                   if not (isinstance(n, ast.ImportFrom) and n.module.startswith("megatron."))]
    scope = {"parallel_state": SimpleNamespace(get_virtual_pipeline_model_parallel_world_size=lambda: 2)}
    exec(compile(enums, "<signed-layer-enums>", "exec"), scope)
    exec(compile(parser, "<signed-pipeline-parser>", "exec"), scope)
    layer_type = scope["LayerType"]

    def placement(name):
        args = update2_plan(name)["args"]
        pp = int(option(args, "--pipeline-model-parallel-size"))
        layers = int(option(args, "--num-layers"))
        layout = scope["PipelineParallelLayerLayout"](option(args, "--pipeline-model-parallel-layout"), pp)
        layout.validate_layer_layout(layers, None)
        assert pp == 4 and layout.virtual_pipeline_model_parallel_size == 2
        assert layout.layout[0][0][0] == layer_type.embedding
        assert layout.layout[3][1][-1] == layer_type.loss
        owners = [(layer + 1, (stage, chunk))
                  for chunk in range(2) for stage in range(pp)
                  for layer in layout.get_layer_id_list(pp_rank=stage, vp_stage=chunk)]
        assert [layer for layer, _ in owners] == list(range(1, 43))
        return dict(owners)

    before, after = map(placement, (V["UPDATE2_REBALANCE"], V["UPDATE2_PP0_RELIEF"]))
    assert [(layer, owner, after[layer]) for layer, owner in before.items() if owner != after[layer]] == [
        (25, (0, 1), (1, 1))]


def test_update2_wrapper_binds_model_config_from_signed_train_step():
    archive = ROOT / "artifacts/experiment-data/sources" / V["POST_COMBINE_SOURCE"] / "source.tar"
    if not archive.is_file():
        pytest.skip("retained signed archive unavailable")
    with tarfile.open(archive) as source:
        tree = ast.parse(source.extractfile("megatron/training/training.py").read())
    step = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "train_step")
    outer_train = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "train")
    call = next(node for node in ast.walk(outer_train) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name) and node.func.id == "train_step")
    # Execute only a CPU stand-in with the signed signature and call site.
    result = (object(), False, False, False, None, object(), None, None)
    step.body = ast.parse("return result").body
    step.decorator_list = []
    scope = {"result": result}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[step], type_ignores=[])), "<signed-signature>", "exec"), scope)
    config = SimpleNamespace(finalize_model_grads_func=lambda: None)
    scheduler = object()
    scope.update({arg.id: object() for arg in call.args})
    scope.update(config=config, opt_param_scheduler=scheduler, iteration=0)
    training = SimpleNamespace(train_step=scope["train_step"])
    live = SimpleNamespace(save=None, load=None, train_iters=2, consumed_train_samples=0)
    rerun = SimpleNamespace(rerun_count=0, discarded_batches=0)
    seen = []

    @contextmanager
    def trace(update, bound_config):
        assert bound_config is config and bound_config is not scheduler
        assert callable(bound_config.finalize_model_grads_func)
        seen.append(update)
        yield

    count = V["timing_update_counter"](training, lambda: live, lambda: rerun, 2, trace)
    scope["train_step"] = training.train_step
    assert eval(compile(ast.Expression(call), "<signed-call-site>", "eval"), scope) is result
    assert training.train_step(*(object() for _ in range(4)), opt_param_scheduler=scheduler,
                               config=config, forward_backward_func=object(), iteration=1) is result
    assert count() == 2 and seen == [1, 2]


@pytest.mark.parametrize("fails", [False, True])
def test_update2_trace_preserves_static_methods_schedule_args_and_failed_boundary(fails):
    sentinel = object()
    records = []
    tracer = V["Update2Trace"](63, lambda event, **row: records.append((event, row)),
                               lambda: {"num_ooms": 0})

    class Dispatch:
        @staticmethod
        def backward(value):
            assert value is sentinel
            return value

    class Combine(Dispatch):
        @staticmethod
        def backward(value):
            if fails:
                raise RuntimeError("native failure")
            return value

    class Optimizer:
        def prepare_grad_norm(self):
            return sentinel

        def step_after_grad_norm(self):
            return sentinel

    class Resident:
        pass

    def forward(self, value):
        self._version = ((1, 2, 3),)
        return value

    Resident._forward = forward
    Resident.drain = lambda self: sentinel
    adapter = Resident()
    adapter._version, adapter._pending, adapter._outstanding = ((1, 1, 3),), [], 0

    def combined(**kwargs):
        assert kwargs == {"f_virtual_microbatch_id": 4, "b_virtual_microbatch_id": 0}
        assert adapter._forward(sentinel) is sentinel
        assert Dispatch.backward(sentinel) is sentinel
        return Combine.backward(sentinel)

    name = "combined_1f1b_schedule_for_interleaved_pipelining"
    schedules = SimpleNamespace(**{name: combined})
    config = SimpleNamespace(finalize_model_grads_func=lambda: sentinel)
    train = SimpleNamespace(logical_and_across_model_parallel_group=lambda value: value)
    native = vars(Combine)["backward"]

    def invoke():
        with tracer.observe(2, config, train, schedules, Optimizer, Dispatch, Combine, Resident):
            assert getattr(schedules, name)(f_virtual_microbatch_id=4, b_virtual_microbatch_id=0) is sentinel

    if fails:
        with pytest.raises(RuntimeError, match="native failure"):
            invoke()
    else:
        invoke()
    assert vars(Combine)["backward"] is native
    assert getattr(schedules, name) is combined
    assert tracer.active_call is None
    events = {event: row for event, row in records}
    assert events["resident_forward_enter"]["cached_version"] == 1
    assert events["resident_forward_return"]["cache_changed"] is True
    assert events["schedule_enter"]["device_allocator"]["num_ooms"] == 0
    assert "reverse_dispatch_enter" in events
    for event in ("reverse_dispatch_return", "schedule_return", "update_return"):
        assert (event in events) is not fails


@pytest.mark.parametrize("change", [
    lambda p: p["args"].extend(["--save", "/tmp/unexpected"]),
    lambda p: p["args"].append("--profile"),
    lambda p: p["procedure"].update(checkpoint=True),
    lambda p: p["procedure"].update(memory_telemetry=True),
    lambda p: p["cache"].update(mode="warm"),
    lambda p: p["environment"].update(NCCL_P2P_DISABLE="1"),
    lambda p: p["resources"].update(time="01:30:00"),
    lambda p: p["args"].extend(["--load", "/tmp/unexpected"]),
])
def test_timing_screen_rejects_unmatched_inputs(change):
    p = timing_screen_plan()
    change(p)
    with pytest.raises(ValueError, match="unexpected full-layout timing screen"):
        V["timing_screen_profile"](p)


def timing_sample(i, seconds, *, skip=0, loss="12.7", steps=4):
    return (f" iteration {i:8d}/{steps:8d} | consumed samples: {4096*i} |"
            f" elapsed time per iteration (ms): {1000*seconds:.1f} |"
            f" tokens per sec per GPU: {262144/seconds:.2f} | global batch size: 4096 |"
            f" lm loss: {loss} | grad norm: 2.683 | number of skipped iterations: {skip} |"
            " number of nan iterations: 0 |")


def test_timing_screen_retains_slow_samples_and_rejects_bad_records():
    lines = [timing_sample(i, s) for i, s in enumerate((893, 218, 451, 225), 1)]
    parse = V["timing_screen_samples"]
    assert [row["seconds"] for row in parse("\n".join(lines))] == [893, 218, 451, 225]
    for bad in (lines[:-1], lines + lines[:1], [lines[0], lines[2], lines[1], lines[3]],
                [lines[0], timing_sample(2, 218, skip=1), *lines[2:]],
                [lines[0], timing_sample(2, 218, loss="nan"), *lines[2:]]):
        with pytest.raises(ValueError, match="timing"):
            parse("\n".join(bad))


def test_performance_windows_keep_both_endpoints_and_slow_samples():
    slow = {11: 1200, 26: 1000, 45: 1400, 60: 1300}
    lines = [timing_sample(i, slow.get(i, 500), steps=60) for i in range(1, 61)]
    rows = V["timing_screen_samples"]("\n".join(lines), 60)
    assert len(rows) == 60
    result = V["performance_windows"](rows)
    assert set(result) == {"11-26", "45-60"}
    for name, total, maximum in (("11-26", 14 * 500 + 1200 + 1000, 1200),
                                 ("45-60", 14 * 500 + 1400 + 1300, 1400)):
        w = result[name]
        assert w["updates"] == 16 and w["seconds_per_update"]["max"] == maximum
        assert w["seconds_per_update"]["mean"] == total / 16
        assert w["aggregate_tokens_per_second_per_gpu"] == 16 * 262144 / total
    with pytest.raises(ValueError, match="all 60 samples"):
        V["performance_windows"](rows[:-1])


@pytest.mark.parametrize("failure", [None, "skip", "save", "exit", "rerun", "discard", "load"])
def test_timing_counter_does_not_read_loss_or_change_update_result(failure):
    rerun = SimpleNamespace(rerun_count=0, discarded_batches=0)
    live = SimpleNamespace(train_iters=4, save=None, load="bad" if failure == "load" else None,
                           consumed_train_samples=0)
    result = object(), failure == "skip", failure == "save", failure == "exit", None, object(), None, None

    def step():
        rerun.rerun_count += failure == "rerun"
        rerun.discarded_batches += failure == "discard"
        return result

    training = SimpleNamespace(train_step=step)
    count = V["timing_update_counter"](training, lambda: live, lambda: rerun)
    if failure:
        with pytest.raises(ValueError, match="timing screen"):
            training.train_step()
        assert count() == 0
    else:
        assert training.train_step() is result
        assert count() == 1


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
