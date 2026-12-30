"""Keep the Primus refresh review recipe an image-only workload comparison."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import tomllib

import pytest

from apertus_amd import cache, experiment_inputs, runtime
from apertus_amd.config import require_launchable, resolve


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "experiments/chonk-vpp2-fc2pad-quiet-perf-m804dfd1abd3c-i910bfcf936d3"
NEW = ROOT / "experiments/chonk-vpp2-fc2pad-quiet-perf-m07e5bd2a4001-ic6430be1510f"
V = runpy.run_path(ROOT / "experiments/validation/chonk_fnuz_oom.py")


def test_fused_wgrad_uses_signed_source_and_does_not_change_the_old_cache(monkeypatch, tmp_path):
    resources = dict(site=ROOT / "config.toml", submit=True, reservation="cscs",
                     nodelist=V["FC2_PAD_REPRO_HOSTS"], cache_image=True,
                     cpus_per_task=48, cpu_bind="map_ldom:0,1,2,3")
    warm_options = dict(time=V["FC2_UNBATCHED_TIME"], cache_mode="warm", cache_generation=V["WGRAD_WARM_PIN"][0])
    seed = resolve(ROOT / "experiments" / V["WGRAD_SEED"], **resources,
                   time=V["PROFILE_TIME"], cache_mode="cold")
    warm = resolve(ROOT / "experiments" / V["WGRAD_TIMING"], **resources, **warm_options)
    old = resolve(ROOT / "experiments" / V["CE_STATS_TIMING"], **resources, **warm_options)
    keys = ("tree", "sha256", "manifest_sha256")
    old["source_snapshot"] = dict(zip(keys, V["CE_STATS_SNAPSHOT"], strict=True))
    target = "gfx942:sramecc+:xnack-"
    assert cache.identity(runtime.compiler_cache_descriptor(old, target)) == (
        "dee959ca35c902c9797d46a6635295ff8af4ee309592c57f9ce799d9aad4e074"
    )
    assert warm["args"] == old["args"]
    assert all(warm[k] == old[k] for k in ("image", "environment", "entrypoint", "resources"))
    table = experiment_inputs.WGRAD_TABLE
    assert {k: v for k, v in warm["gemm_tuning"].items() if k != table} == old["gemm_tuning"]
    assert warm["gemm_tuning"][table]["sha256"] == V["WGRAD_TABLE_SHA"]
    assert seed["source"] == warm["source"]
    assert seed["source"]["commit"] == V["WGRAD_SOURCE_PIN"][0]
    require_launchable(seed)
    require_launchable(warm)
    validation = V["timing_screen_profile"].__globals__
    signed_snapshot = dict(zip(keys, V["WGRAD_SOURCE_PIN"][1:], strict=True))
    seed["source_snapshot"] = warm["source_snapshot"] = signed_snapshot
    assert V["timing_screen_profile"](seed)
    assert V["timing_screen_profile"](warm)
    changed = deepcopy(warm)
    changed["cache"]["generation"] = "0" * 64
    with pytest.raises(ValueError, match="unexpected quiet"):
        V["timing_screen_profile"](changed)
    monkeypatch.setitem(validation, "WGRAD_SOURCE_PIN", None)
    for settings in (seed, warm):
        settings["source"]["commit"] = "4" * 40
        settings["source_snapshot"] = dict(zip(keys, ("5" * 40, "6" * 64, "8" * 64), strict=True))
        with pytest.raises(ValueError, match="signed source"):
            V["timing_screen_profile"](settings)
    monkeypatch.setitem(validation, "WGRAD_SOURCE_PIN",
                        (warm["source"]["commit"], *(warm["source_snapshot"][k] for k in keys)))
    for settings in (seed, warm):
        assert V["timing_screen_profile"](settings)
        changed = deepcopy(settings)
        changed["gemm_tuning"][table]["sha256"] = "0" * 64
        with pytest.raises(ValueError, match="table"):
            V["timing_screen_profile"](changed)
    assert runtime.compiler_cache_descriptor(seed, target) == runtime.compiler_cache_descriptor(warm, target)
    assert runtime.compiler_cache_descriptor(warm, target) != runtime.compiler_cache_descriptor(old, target)
    output = tmp_path / "output"
    output.mkdir()
    experiment_inputs.freeze(warm, tmp_path)
    assert len(list((tmp_path / "gemm-inputs").glob("*.csv"))) == 3
    env = experiment_inputs.prepare_gemm(warm, tmp_path, output, 48, 0)
    assert experiment_inputs.WGRAD_ENV not in experiment_inputs.gemm_environment(old, output, 48)
    assert Path(env[experiment_inputs.WGRAD_ENV]).read_bytes() == Path(warm["gemm_tuning"][table]["path"]).read_bytes()
    with pytest.raises(ValueError, match="checksum"):
        (tmp_path / "gemm-inputs" / experiment_inputs.WGRAD_FILE).write_text("drift")
        experiment_inputs.prepare_gemm(warm, tmp_path, output, 49, 1)
    experiment_inputs.require_warm_helpers(old, {})
    with pytest.raises(ValueError, match="no rebuild"):
        experiment_inputs.require_warm_helpers(warm, {})
    experiment_inputs.require_warm_helpers(warm, {f"helpers/{experiment_inputs.WGRAD_HELPER}": {}})


def test_fused_wgrad_logs_reject_wrong_ids_and_fallback(tmp_path, monkeypatch):
    helper = "a" * 64
    monkeypatch.setitem(V["timing_screen_profile"].__globals__, "WGRAD_WARM_PIN", ("7" * 64, "9" * 64, helper))
    for node in range(16):
        (tmp_path / f"prepare-{node}-1.log").write_text(f"Restored LM-head hipBLASLt bridge {helper}\n")
    bridges = V["fused_wgrad_bridges"](tmp_path, True)
    line = f"LM_HEAD_FP32_WGRAD full=95991 tail=96167 workspace=0 table={V['WGRAD_TABLE_SHA']} bridge={helper}\n"
    V["verify_fused_wgrad_log"](line, 48, bridges)
    V["verify_fused_wgrad_log"]("", 47, bridges)
    for text, rank in ((line, 0), ("", 48), (line.replace("95991", "95986"), 48)):
        with pytest.raises(ValueError, match="pinned algorithms"):
            V["verify_fused_wgrad_log"](text, rank, bridges)
    (tmp_path / "prepare-0-1.log").write_text(f"Built LM-head hipBLASLt bridge {helper}\n")
    with pytest.raises(ValueError, match="missing approved restored"):
        V["fused_wgrad_bridges"](tmp_path, True)


def test_primus_recipe_keeps_workload():
    old, new = [tomllib.loads((p / "experiment.toml").read_text()) for p in (OLD, NEW)]
    assert new["source"]["commit"] == "07e5bd2a400162d5a5f9e78253ec398fd59af90d"
    assert new["image"]["sha256"] == "c6430be1510f190e634ac34add34aa20259ac6b2f82edb5b0d7de668d4e6d868"
    new["source"]["commit"] = old["source"]["commit"]
    new["image"]["sha256"] = old["image"]["sha256"]
    assert new == old


def planned_pair():
    p = resolve(ROOT / "experiments" / V["FC2_IMAGE_PARITY"], site=ROOT / "config.toml", submit=True,
                reservation="cscs", nodelist=V["FC2_PAD_REPRO_HOSTS"], cache_image=True, cpus_per_task=48,
                cpu_bind="map_ldom:0,1,2,3", time="01:45:00", cache_mode="cold")
    p["source_snapshot"] = dict(zip(("tree", "sha256", "manifest_sha256"), V["FC2_SIGNED_SNAPSHOT"], strict=True))
    q = deepcopy(p)
    for key in ("image_path", "registry_image_path"):
        q[key] = q[key].replace(V["CK_IMAGE"], V["PRIMUS268_IMAGE"])
    q["image"]["sha256"] = V["PRIMUS268_IMAGE"]
    return p, q


def test_image_parity_admits_only_stock_signed_matched_pair():
    old, new = planned_pair()
    V["verify_image_pair"](old, new)
    old_args = tomllib.loads((OLD / "experiment.toml").read_text())["args"]
    old_args[old_args.index("--train-iters") + 1] = "4"
    assert old["args"] == new["args"] == old_args
    for key in ("args", "environment", "source_snapshot", "tooling", "cache"):
        changed = deepcopy(new)
        if key == "args":
            changed[key].append(V["FC2_STREAM_WAIT_FLAG"])
        else:
            changed.setdefault(key, {})["mismatch"] = True
        with pytest.raises(ValueError):
            V["verify_image_pair"](old, changed)
    with pytest.raises(ValueError):
        V["verify_p2p_pair"](old, new)


def test_primus_seed_and_warm_timing_have_identical_cache_identity():
    snapshot = dict(zip(("tree", "sha256", "manifest_sha256"), V["FC2_SIGNED_SNAPSHOT"], strict=True))
    resources = dict(site=ROOT / "config.toml", submit=True, reservation="cscs",
                     nodelist=V["FC2_PAD_REPRO_HOSTS"], cache_image=True, cpus_per_task=48,
                     cpu_bind="map_ldom:0,1,2,3")
    seed = resolve(ROOT / "experiments" / V["FC2_PRIMUS_SEED"], **resources,
                   time=V["PROFILE_TIME"], cache_mode="cold")
    warm = resolve(NEW, **resources, time=V["EAGER_PERFORMANCE_TIME"],
                   cache_mode="warm", cache_generation=V["FC2_PRIMUS_GENERATION"])
    for plan in (seed, warm):
        plan["source_snapshot"] = snapshot
        assert V["timing_screen_profile"](plan)
        assert plan["environment"]["NCCL_P2P_DISABLE"] == "0"
    assert seed["args"] == ["4" if i == warm["args"].index("--train-iters") + 1 else a
                            for i, a in enumerate(warm["args"])]
    descriptors = [runtime.compiler_cache_descriptor(plan, "gfx942:sramecc+:xnack-")
                   for plan in (seed, warm)]
    assert descriptors[0] == descriptors[1]
    assert cache.identity(descriptors[0]) == "554e29026be135118e6c844ab1ba8de1826a4ae3c31db2ad542da2fb2efdf4ea"
    for plan in (seed, warm):
        changed = deepcopy(plan)
        changed["environment"]["NCCL_P2P_DISABLE"] = "1"
        with pytest.raises(ValueError):
            V["timing_screen_profile"](changed)
    for cache_change in ({"mode": "cold", "generation": None}, {"generation": "a" * 64}):
        changed = deepcopy(warm)
        changed["cache"].update(cache_change)
        with pytest.raises(ValueError):
            V["timing_screen_profile"](changed)


def test_layer37_screen_pins_layout_routing_and_warm_cache():
    candidate = resolve(ROOT / "experiments" / V["FC2_PRIMUS_LAYER37"],
                        site=ROOT / "config.toml", submit=True, reservation="cscs",
                        nodelist=V["FC2_PAD_REPRO_HOSTS"], cache_image=True, cpus_per_task=48,
                        cpu_bind="map_ldom:0,1,2,3", time="03:00:00",
                        cache_mode="warm", cache_generation=V["FC2_PRIMUS_GENERATION"])
    candidate["source_snapshot"] = dict(zip(
        ("tree", "sha256", "manifest_sha256"), V["FC2_SIGNED_SNAPSHOT"], strict=True
    ))
    assert V["timing_screen_profile"](candidate)
    assert "--moe-router-force-load-balancing" in candidate["args"]
    assert "--no-overlap-p2p-communication" in candidate["args"]
    layout = candidate["args"][candidate["args"].index("--pipeline-model-parallel-layout") + 1]
    chunks = [part.count("t") for part in layout.split("|")]
    assert chunks == [4, 4, 5, 5, 6, 6, 7, 5]
    assert sum(chunks[:7]) == 37 and layout.endswith("L")
    descriptor = runtime.compiler_cache_descriptor(candidate, "gfx942:sramecc+:xnack-")
    assert cache.identity(descriptor) == "554e29026be135118e6c844ab1ba8de1826a4ae3c31db2ad542da2fb2efdf4ea"

    for flag in ("--moe-router-force-load-balancing", "--no-overlap-p2p-communication"):
        changed = deepcopy(candidate)
        changed["args"].remove(flag)
        with pytest.raises(ValueError, match="unexpected quiet FC2"):
            V["timing_screen_profile"](changed)
    changed = deepcopy(candidate)
    changed["args"][changed["args"].index("--pipeline-model-parallel-layout") + 1] = layout.replace(
        "|ttttttt|tttttL", "|tttttt|ttttttL"
    )
    with pytest.raises(ValueError, match="unexpected quiet FC2"):
        V["timing_screen_profile"](changed)
    rows = [dict(update=i, seconds=150, tokens_per_second_per_gpu=262144 / 150) for i in range(1, 27)]
    assert list(V["performance_windows"](rows, early_only=True)) == ["11-26"]


def resolve_forced_arm(name):
    result = resolve(ROOT / "experiments" / name, site=ROOT / "config.toml", submit=True,
                     reservation="cscs", nodelist=V["FC2_PAD_REPRO_HOSTS"], cache_image=True,
                     cpus_per_task=48, cpu_bind="map_ldom:0,1,2,3", time="03:00:00",
                     cache_mode="warm", cache_generation=V["FC2_PRIMUS_GENERATION"])
    result["source_snapshot"] = dict(zip(
        ("tree", "sha256", "manifest_sha256"), V["FC2_SIGNED_SNAPSHOT"], strict=True
    ))
    assert V["timing_screen_profile"](result)
    return result


def test_forced_801165_control_matches_layer37_screen_except_layout():
    control = resolve_forced_arm(V["FC2_PRIMUS_FORCED_CONTROL"])
    candidate = resolve_forced_arm(V["FC2_PRIMUS_LAYER37"])
    historical_args = tomllib.loads((NEW / "experiment.toml").read_text())["args"]
    index = control["args"].index("--pipeline-model-parallel-layout") + 1
    assert control["args"][index] == historical_args[historical_args.index("--pipeline-model-parallel-layout") + 1]
    assert control["args"][index] != candidate["args"][index]
    assert all(control[key] == candidate[key] for key in control.keys() - {"args", "experiment"})
    control["args"][index] = candidate["args"][index]
    assert control["args"] == candidate["args"]
    with pytest.raises(ValueError, match="unexpected quiet FC2"):
        V["timing_screen_profile"](control)


@pytest.mark.parametrize("stock", [V["FC2_PRIMUS_LAYER37"], V["FC2_PRIMUS_FORCED_CONTROL"]])
def test_ep24_keeps_verified_layout_and_warm_cache(stock):
    baseline = resolve_forced_arm(stock)
    args = baseline["args"] + ["--moe-deepep-num-sms", "24"]
    tuned = dict(baseline, experiment=V["FC2_PRIMUS_EP24"], args=args)
    assert V["timing_screen_profile"](tuned)
    assert runtime.compiler_cache_descriptor(tuned, "gfx942:sramecc+:xnack-") == (
        runtime.compiler_cache_descriptor(baseline, "gfx942:sramecc+:xnack-")
    )
    for wrong_args in (baseline["args"], args[:-1] + ["20"], args + args[-2:],
                       [arg for arg in args if arg != "--moe-router-force-load-balancing"]):
        with pytest.raises(ValueError):
            V["timing_screen_profile"](dict(tuned, args=wrong_args))
    for key in V["UCCL_EP_TUPLE_OVERRIDES"]:
        with pytest.raises(ValueError):
            V["timing_screen_profile"](dict(tuned, environment=dict(tuned["environment"], **{key: "24,4,288,12,128"})))


def test_ep24_recipe_uses_the_measured_winning_layout():
    baseline = resolve_forced_arm(V["FC2_PRIMUS_LAYER37"])
    tuned = resolve_forced_arm(V["FC2_PRIMUS_EP24"])
    assert tuned["args"] == [*baseline["args"], "--moe-deepep-num-sms", "24"]
    assert all(baseline[k] == tuned[k] for k in baseline.keys() - {"args", "experiment", "validation"})


def test_saved_ce_seed_and_timing_preserve_the_ep24_workload():
    stock = resolve_forced_arm(V["FC2_PRIMUS_EP24"])
    cold = resolve(ROOT / "experiments" / V["CE_STATS_SEED"], site=ROOT / "config.toml", submit=True,
                   reservation="cscs", nodelist=V["FC2_PAD_REPRO_HOSTS"], cache_image=True,
                   cpus_per_task=48, cpu_bind="map_ldom:0,1,2,3", time=V["PROFILE_TIME"], cache_mode="cold")
    cold["source_snapshot"] = dict(zip(
        ("tree", "sha256", "manifest_sha256"), V["CE_STATS_SNAPSHOT"], strict=True))
    assert V["timing_screen_profile"](cold)
    expected = [*stock["args"], V["CE_STATS_FLAG"]]
    expected[expected.index("--train-iters") + 1] = "4"
    assert cold["args"] == expected
    assert cold["source"]["commit"] == V["CE_STATS_SOURCE"]
    assert all(cold[k] == stock[k] for k in ("image", "environment", "prepare", "entrypoint", "gemm_tuning"))
    assert V["CE_STATS_SEED"] not in V["PERFORMANCE_PROFILES"]

    warm = resolve(ROOT / "experiments" / V["CE_STATS_TIMING"], site=ROOT / "config.toml", submit=True,
                   reservation="cscs", nodelist=V["FC2_PAD_REPRO_HOSTS"], cache_image=True,
                   cpus_per_task=48, cpu_bind="map_ldom:0,1,2,3", time=stock["resources"]["time"],
                   cache_mode="warm", cache_generation="f" * 64)
    warm["source_snapshot"] = cold["source_snapshot"]
    assert V["timing_screen_profile"](warm)
    assert warm["args"] == [*stock["args"], V["CE_STATS_FLAG"]]
    target = "gfx942:sramecc+:xnack-"
    assert runtime.compiler_cache_descriptor(cold, target) == runtime.compiler_cache_descriptor(warm, target)
    assert runtime.compiler_cache_descriptor(cold, target) != runtime.compiler_cache_descriptor(stock, target)
    for drift in (dict(warm, args=stock["args"]), dict(warm, args=warm["args"] + [V["CE_STATS_FLAG"]]),
                  dict(warm, source_snapshot=stock["source_snapshot"]),
                  dict(warm, cache=dict(warm["cache"], generation=V["FC2_PRIMUS_GENERATION"]))):
        with pytest.raises(ValueError):
            V["timing_screen_profile"](drift)


@pytest.mark.parametrize("name", V["FC2_PRIMUS_REPLAY_OFF"])
def test_replay_off_keeps_ep24_control_except_one_flag(name):
    control = resolve_forced_arm(V["FC2_PRIMUS_EP24"])
    candidate = resolve_forced_arm(name)
    removed = V["FC2_PRIMUS_REPLAY_OFF"][name][0]
    assert candidate["args"] == [arg for arg in control["args"] if arg != removed]
    assert all(control[k] == candidate[k] for k in control.keys() - {"args", "experiment"})
    assert runtime.compiler_cache_descriptor(candidate, "gfx942:sramecc+:xnack-") == (
        runtime.compiler_cache_descriptor(control, "gfx942:sramecc+:xnack-")
    )
    assert name in V["PERFORMANCE_PROFILES"] and name not in V["CALL_TIMER_PROFILES"]
    for other_args in (control["args"], [arg for arg in candidate["args"]
                                        if arg not in (V["REPLAY_FLAG"], V["POST_COMBINE_FLAG"])]):
        with pytest.raises(ValueError):
            V["timing_screen_profile"](dict(candidate, args=other_args))


def test_stage_ep_profile_pins_winning_layout_and_24_sms():
    name = V["FC2_PRIMUS_STAGE_EP"]
    profile = resolve(ROOT / "experiments" / name, site=ROOT / "config.toml", submit=True,
                      reservation="cscs", nodelist=V["FC2_PAD_REPRO_HOSTS"], cache_image=True,
                      cpus_per_task=48, cpu_bind="map_ldom:0,1,2,3", time=V["PROFILE_TIME"],
                      cache_mode="warm", cache_generation=V["FC2_PRIMUS_GENERATION"])
    baseline = resolve_forced_arm(V["FC2_PRIMUS_EP24"])
    profile["source_snapshot"] = baseline["source_snapshot"]
    baseline["args"][baseline["args"].index("--train-iters") + 1] = "4"
    assert profile["args"] == baseline["args"]
    assert V["timing_screen_profile"](profile)
    assert V["profile_ranks"](name) == (0, 16, 32, *range(48, 64))
    assert name in V["CALLS_ROCPROF_PROFILES"] and name not in V["PERFORMANCE_PROFILES"]
    assert name not in V["CALL_TIMER_PROFILES"]
    assert runtime.compiler_cache_descriptor(profile, "gfx942:sramecc+:xnack-") == (
        runtime.compiler_cache_descriptor(baseline, "gfx942:sramecc+:xnack-")
    )
    with pytest.raises(ValueError, match="exact appended EP SM override"):
        V["timing_screen_profile"](dict(profile, args=profile["args"][:-2]))
    for flag, value in (("--train-iters", "5"), ("--pipeline-model-parallel-layout", "Et|t|t|tL")):
        other = deepcopy(profile)
        other["args"][other["args"].index(flag) + 1] = value
        with pytest.raises(ValueError):
            V["timing_screen_profile"](other)


def test_stage_ep_trace_requires_every_nested_call_range(tmp_path):
    sqlite3 = pytest.importorskip("sqlite3")
    rank, pid = 48, 123
    root = tmp_path / "rocprof" / f"rank-{rank}"
    root.mkdir(parents=True)
    labels = [f"apertus-update-{u}-{kind}" for u in (3, 4) for kind in ("steady", "optimizer")]
    calls = [f"apertus-update-{u}-call-{c}" for u in (3, 4) for c in range(33, 49)]
    for label in labels:
        (tmp_path / f"{label}-rank-{rank}.json").write_text(json.dumps(
            dict(rank=rank, pid=pid, start_ns=1, end_ns=2)
        ))
    with sqlite3.connect(root / f"{pid}_results.db") as db:
        db.execute("CREATE TABLE regions (name TEXT)")
        db.executemany("INSERT INTO regions VALUES (?)", [(label,) for label in labels + calls[:-1]])
        db.execute("CREATE TABLE rocpd_kernel_dispatch (id INTEGER)")
        db.execute("INSERT INTO rocpd_kernel_dispatch VALUES (1)")
    with pytest.raises(ValueError, match="incomplete ROCpd trace"):
        V["profile_artifacts"](tmp_path, (rank,), require_calls=True)
    with sqlite3.connect(root / f"{pid}_results.db") as db:
        db.execute("INSERT INTO regions VALUES (?)", (calls[-1],))
    assert V["profile_artifacts"](tmp_path, (rank,), require_calls=True) == [f"rocprof/rank-{rank}/{pid}_results.db"]


def test_stage_ep_operator_trace_checks_counts_calls_and_hip_links(tmp_path):
    sqlite3 = pytest.importorskip("sqlite3")
    rank, pid = 48, 123
    state = V["StageOperatorRanges"]
    path = tmp_path / f"operator-ranges-rank-{rank}.json"
    windows, rows, launch_ids = [], [], []
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            CREATE TABLE regions (pid, tid, name, start, end, stack_id, category);
            CREATE TABLE rocpd_kernel_dispatch (guid, event_id, start);
            CREATE TABLE rocpd_event (guid, id, parent_stack_id);
            CREATE TABLE hip_events (pid, name, source_queue_id);
        """)
        db.execute("INSERT INTO hip_events VALUES (?, 'HIP_EVENT_WAIT', 4)", (pid,))
        for u in (3, 4):
            labels, identities = {}, {}
            for c in range(33, 49):
                f, b = c - 1, c - 6
                identities[str(c)] = {"f": [f, f // 4 % 2], "b": [b, 1 - b // 4 % 2]}
                lo = u * 1_000_000 + c * 1000
                rows.append((pid, 1, f"apertus-update-{u}-call-{c}", lo, lo + 1000, 0, "MARKER"))
                ops = {"ep.dispatch-fwd.layout": 5, "expert.forward": 5, "expert.backward": 5,
                       "replay.post-combine": 5, **dict.fromkeys(
                           ("replay.fc1", "replay.layernorm", "replay.shared-expert", "replay.kda-core",
                            "kda.core", "kda.backward", "attention.forward", "expert.delayed-wgrad"), 1)}
                for leg in state.EP:
                    ops.update({leg: 5, f"{leg}.buffer": 5, f"{leg}.consumer-wait": 5})
                if f // 4 % 2:
                    ops.update({"lm-head.forward": 1, "lm-head.forward.loss": 16})
                if not b // 4 % 2:
                    ops.update({"lm-head.backward": 1, "lm-head.backward.loss": 16, "lm-head.backward.loss-grad": 16})
                start = lo + 1
                for op, n in ops.items():
                    label = f"apertus-ops-u{u}-c{c}.{op}"
                    labels[label] = n
                    for i in range(n):
                        rows.append((pid, 2, label, start, start + 4, 0, "MARKER"))
                        if i == 0 and op.endswith(".consumer-wait"):
                            rows.append((pid, 2, "hipStreamWaitEvent", start + 1, start + 2, 0, "HIP_RUNTIME_API_EXT"))
                        elif i == 0:
                            launch_ids.append(start)
                            rows.append((pid, 2, "hipLaunchKernel", start + 1, start + 2, start, "HIP_RUNTIME_API_EXT"))
                        start += 5
            windows.append(dict(update=u, calls=identities, labels=labels))
        receipt = dict(rank=rank, windows=windows)
        path.write_text(json.dumps(receipt))
        db.executemany("INSERT INTO regions VALUES (?,?,?,?,?,?,?)", rows)
        db.executemany("INSERT INTO rocpd_event VALUES ('trace',?,?)", ((s, s) for s in launch_ids))
        db.executemany("INSERT INTO rocpd_kernel_dispatch VALUES ('trace',?,?)", ((s, s + 5) for s in launch_ids))
        V["operator_receipt"](tmp_path, db, rank, pid)

        identities = receipt["windows"][0]["calls"]
        identities["33"]["b"][0] += 1
        path.write_text(json.dumps(receipt))
        with pytest.raises(ValueError, match="unexpected virtual microbatch"):
            V["operator_receipt"](tmp_path, db, rank, pid)
        identities["33"]["b"][0] -= 1
        path.write_text(json.dumps(receipt))

        db.execute("UPDATE regions SET end=end+1000 WHERE name='apertus-ops-u3-c33.replay.kda-core'")
        with pytest.raises(ValueError, match="outside its owning call"):
            V["operator_receipt"](tmp_path, db, rank, pid)
        db.execute("UPDATE regions SET end=end-1000 WHERE name='apertus-ops-u3-c33.replay.kda-core'")
        db.execute("DELETE FROM rocpd_event")
        with pytest.raises(ValueError, match="missing HIP launch/event evidence"):
            V["operator_receipt"](tmp_path, db, rank, pid)


def test_image_parity_requires_final_identity_and_each_incremental_sample(tmp_path):
    rank = 0
    hosts = V["FC2_PAD_REPRO_HOSTS"].split(",")
    image = V["PRIMUS268_IMAGE"]
    names = ["0/module.self_attention.weight", "1/module.router.weight", "1/module.experts.linear_fc2.weight0"]
    def samples(dtype):
        return {"tensors": [[key, dtype, [2]] for key in names], "values": [1] * 6}
    initial = samples("torch.bfloat16")
    def write(path, value):
        (tmp_path / path).write_text(json.dumps(value))
    write("image-parity-rank-0-update-0.json", initial)
    step = {"loss": {}, "grad_norm": 1.0, "delayed_counts": [{}, {"128": 160}],
            "grads": samples("torch.float32"), "weights": initial}
    for update in (1, 2, 3, 4):
        write(f"image-parity-rank-0-update-{update}.json", dict(step, update=update))
    receipt = dict(rank=rank, host=hosts[0], stream_only=False, image=image, initial=0,
                   updates=[1, 2, 3, 4], components=V["image_parity_components"](image, rank))
    with pytest.raises(FileNotFoundError):
        V["p2p_parity_rank"](tmp_path, rank, False, hosts, image)
    write("p2p-parity-rank-0.json", receipt)
    assert V["p2p_parity_rank"](tmp_path, rank, False, hosts, image)["initial"] == initial
    with pytest.raises(ValueError, match="image identity"):
        V["p2p_parity_rank"](tmp_path, rank, False, hosts, V["CK_IMAGE"])
    (tmp_path / "image-parity-rank-0-update-2.json").unlink()
    with pytest.raises(FileNotFoundError):
        V["p2p_parity_rank"](tmp_path, rank, False, hosts, image)


def test_combined_pr138_seed_and_warm26_plan_and_cache_identity():
    keys = ("tree", "sha256", "manifest_sha256")
    snapshot = dict(zip(keys, V["COMBINED_PR138_SNAPSHOT"], strict=True))
    cold = resolve(ROOT / "experiments" / V["COMBINED_PR138_SEED"], site=ROOT / "config.toml", submit=True,
                   time=V["PROFILE_TIME"], cache_mode="cold")
    cold["source_snapshot"] = snapshot
    assert V["timing_screen_profile"](cold)
    assert cold["source"]["commit"] == V["COMBINED_PR138_SOURCE"]
    assert V["COMBINED_PR138_SEED"] not in V["PERFORMANCE_PROFILES"]
    assert V["COMBINED_PR138_SEED"] in V["CALL_TIMER_PROFILES"]

    warm4 = resolve(ROOT / "experiments" / V["COMBINED_PR138_SEED"], site=ROOT / "config.toml", submit=True,
                    time="00:40:00", cache_mode="warm", cache_generation=V["COMBINED_PR138_WARM_PIN"][0])
    warm4["source_snapshot"] = snapshot
    assert V["timing_screen_profile"](warm4)

    warm26 = resolve(ROOT / "experiments" / V["COMBINED_PR138_TIMING"], site=ROOT / "config.toml", submit=True,
                     time=V["FC2_UNBATCHED_TIME"], cache_mode="warm",
                     cache_generation=V["COMBINED_PR138_WARM_PIN"][0])
    warm26["source_snapshot"] = snapshot
    assert V["timing_screen_profile"](warm26)
    assert V["COMBINED_PR138_TIMING"] in V["PERFORMANCE_PROFILES"]
    assert V["COMBINED_PR138_TIMING"] not in V["CALL_TIMER_PROFILES"]

    target = "gfx942:sramecc+:xnack-"
    assert runtime.compiler_cache_descriptor(cold, target) == runtime.compiler_cache_descriptor(warm26, target)

    bad_layout = warm26["args"].copy()
    bad_layout[bad_layout.index("--pipeline-model-parallel-layout") + 1] = V["COMBINED_10101210_LAYOUT"]
    no_mlp = [arg for arg in warm26["args"] if arg != "mlp"]
    for drift in (
        dict(warm26, args=bad_layout),
        dict(warm26, args=no_mlp),
        dict(warm26, cache=dict(warm26["cache"], mode="cold", generation=None)),
        dict(warm26, cache=dict(warm26["cache"], generation=V["FC2_PRIMUS_GENERATION"])),
    ):
        with pytest.raises(ValueError):
            V["timing_screen_profile"](drift)


def test_combined_pr138_lce4096_nocomgr_seed_and_warm26_plan_and_cache_identity():
    keys = ("tree", "sha256", "manifest_sha256")
    snapshot = dict(zip(keys, V["COMBINED_PR138_SNAPSHOT"], strict=True))
    cold = resolve(ROOT / "experiments" / V["COMBINED_PR138_LCE4096_SEED"], site=ROOT / "config.toml", submit=True,
                   time=V["PROFILE_TIME"], cache_mode="cold")
    cold["source_snapshot"] = snapshot
    assert V["timing_screen_profile"](cold)
    assert cold["environment"]["AMD_COMGR_CACHE"] == "0"
    assert cold["gemm_tuning"]["tunableop"]["sha256"] == (
        "d021b34aae5353173ca26416104fdd3401e3705053d80ed2a756dbba664a7359"
    )
    assert V["COMBINED_PR138_LCE4096_SEED"] not in V["PERFORMANCE_PROFILES"]
    assert V["COMBINED_PR138_LCE4096_SEED"] in V["CALL_TIMER_PROFILES"]

    warm26 = resolve(ROOT / "experiments" / V["COMBINED_PR138_LCE4096_TIMING"], site=ROOT / "config.toml", submit=True,
                     time=V["FC2_UNBATCHED_TIME"], cache_mode="warm",
                     cache_generation=V["COMBINED_PR138_LCE4096_WARM_PIN"][0])
    warm26["source_snapshot"] = snapshot
    assert V["timing_screen_profile"](warm26)
    assert V["COMBINED_PR138_LCE4096_TIMING"] in V["PERFORMANCE_PROFILES"]
    assert V["COMBINED_PR138_LCE4096_TIMING"] not in V["CALL_TIMER_PROFILES"]

    target = "gfx942:sramecc+:xnack-"
    descriptor = runtime.compiler_cache_descriptor(cold, target)
    assert descriptor == runtime.compiler_cache_descriptor(warm26, target)
    assert cache.identity(descriptor) == "4e1f2f0396d3cdbf7f6d148c8d3889025f5ee71fd403ff453be265ea41984137"

    env_no_comgr = {k: v for k, v in warm26["environment"].items() if k != "AMD_COMGR_CACHE"}
    old_gemm = deepcopy(warm26["gemm_tuning"])
    old_gemm["tunableop"]["sha256"] = "039ab16f0c22ed6162568d1cffbc74b43091f755839b3db9cb0b684fcfd2aa0a"
    for drift in (
        dict(warm26, environment=env_no_comgr),
        dict(warm26, gemm_tuning=old_gemm),
        dict(warm26, cache=dict(warm26["cache"], mode="cold", generation=None)),
        dict(warm26, cache=dict(warm26["cache"], generation=V["COMBINED_PR138_WARM_PIN"][0])),
    ):
        with pytest.raises(ValueError):
            V["timing_screen_profile"](drift)
