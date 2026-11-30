"""Review a matched two-node checkpoint writer A/B without modifying its evidence."""

from collections import defaultdict
import json
import os
from pathlib import Path
import sys

from apertus_amd.artifacts import sha256, write_json
from apertus_amd.entrypoint import train as run_entrypoint


WORLD, LOCAL = 8, 4
ARMS = ("four", "one")
LOCAL_RESULTS_ARMS = ("local", "manager")
TENSOR_BYTES = sorted([3584 * 8960 * width for width in (2, 4)] * 8)
METADATA = ["plan", "write_results", "status"]
COMMIT = "201823ff6fe02791f909231dd0bb3d8cf9d0bf75"
TREE = "47d45cb33e1cf6d550c3a998ceeb47340488146f"
ARCHIVE = "7d30338ce98cfc1f35a10f4d5c53d47f54dade0adf1d948a6569226531527f17"
MANIFEST = "bc66a8f662493d31d37049e4fb9ceb20af58346d4cc1ec24c76ba6857675884f"
LOCAL_RESULTS_COMMIT = "88028be8e535c4e03108cf700b31c3b9a71a4758"
LOCAL_RESULTS_TREE = "6770c4312bc15690b8c79206c6044092ca3ac905"
LOCAL_RESULTS_ARCHIVE = "b2e62063d0cc0b124a66208373d435b11bfb30b4f2fb8fb9998dd47af20b014c"
LOCAL_RESULTS_MANIFEST = "71d3b356ad79812067d969cd9ca78ebee56fd3b63167f4e985eddd8b03025cfc"
LOCAL_RESULTS_ARG = "--compare-local-results"
IMAGE = "910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490"
ENTRYPOINT = "tests/test_utils/python_scripts/qualify_checkpoint_writer_slots.py"
OUTPUT = "writer-ab"


def fixture_pin(args):
    """Bind each component mode to its own reviewed signed source."""
    if args == []:
        return COMMIT, TREE, ARCHIVE, MANIFEST
    if args == [LOCAL_RESULTS_ARG]:
        return LOCAL_RESULTS_COMMIT, LOCAL_RESULTS_TREE, LOCAL_RESULTS_ARCHIVE, LOCAL_RESULTS_MANIFEST
    raise ValueError("unexpected checkpoint writer A/B arguments")


def verify_inputs(frozen, manifest, entrypoint, args, env):
    """Admit only the signed two-node, cold-cache fixture and its private scratch."""
    resources, procedure = frozen["resources"], frozen["procedure"]
    commit, tree, archive, manifest_hash = fixture_pin(args)
    if (
        entrypoint != ENTRYPOINT or entrypoint != frozen["entrypoint"] or args != frozen["args"]
        or (resources["nodes"], resources["gpus_per_node"]) != (2, LOCAL)
        or frozen["source"]["commit"] != commit or frozen["image"]["sha256"] != IMAGE
        or procedure["kind"] != "probe" or procedure.get("checkpoint") or procedure.get("auxiliary_source")
        or procedure["timeout"] != 1200 or procedure["gpu_identity_timeout"] != 600
        or frozen["cache"]["mode"] != "cold" or frozen["scratch_root"] != "/dev/shm/apa"
        or env.get("WORLD_SIZE") != str(WORLD) or env.get("RANK") not in map(str, range(WORLD))
        or frozen["environment"].get("GLOO_SOCKET_IFNAME") != "hsn0"
        or env.get("GLOO_SOCKET_IFNAME") != "hsn0"
    ):
        raise ValueError("unexpected checkpoint writer A/B inputs")
    tmp = Path(env.get("TMPDIR", ""))
    if (not tmp.resolve().is_relative_to(frozen["scratch_root"]) or tmp.name != "tmp"
            or tmp.parent.name != f"cache-{env['RANK']}"
            or len(os.fsencode(tmp / "pymp-XXXXXXXX/listener-XXXXXXXX")) > 107):
        raise ValueError("unexpected private writer scratch or Unix socket budget")
    if sha256(manifest) != manifest_hash:
        raise ValueError("unexpected signed source manifest SHA-256")
    identity = json.loads(manifest.read_text())
    if (identity["selection"]["commit"], identity["tree"], identity["sha256"]) != (commit, tree, archive):
        raise ValueError("unexpected signed source manifest identity")


def train(output, source, entrypoint, args):
    """Run the signed component and retain both arms under one fresh output."""
    manifest = Path("/apertus/source/manifest.json")
    frozen = json.loads((output.parent / "resolved.json").read_text())
    verify_inputs(frozen, manifest, entrypoint, args, os.environ)
    run_entrypoint(output, source, entrypoint, [str(output / OUTPUT), *args], manifest=manifest)


def read_rows(path):
    """Read an intact event stream."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def peak_writers(intervals):
    """Count concurrent writers on a single node's monotonic clock."""
    if any(end <= start for start, end in intervals):
        raise ValueError("unordered writer interval")
    running = peak = 0
    for _, delta in sorted((t, d) for start, end in intervals for t, d in ((start, 1), (end, -1))):
        running += delta
        peak = max(peak, running)
    return peak


def check_arm(root, mode):
    """Require exact reload receipts, checkpoint inventory and actual writer intervals."""
    hosts = defaultdict(list)
    memory = defaultdict(dict)
    for rank in range(WORLD):
        rows = read_rows(root / f"{mode}-rank-{rank}.jsonl")
        host = rows[0]["host"]
        if any((row["rank"], row["host"]) != (rank, host) for row in rows):
            raise ValueError(f"{mode}: mixed rank or host evidence")
        times = [row["monotonic_ns"] for row in rows]
        if times != sorted(set(times)):
            raise ValueError(f"{mode}: unordered rank events")
        expected = ["save_enter", "prepare_enter", "prepare_exit", "write_enter"] + [
            event for _ in TENSOR_BYTES for event in ("serialize_enter", "serialize_exit")
        ] + ["fsync_enter", "fsync_exit", "write_exit", "save_exit", "passed"]
        if [row["event"] for row in rows] != expected:
            raise ValueError(f"{mode}: incomplete writer lifecycle on rank {rank}")
        last = rows[-1]
        if last["metadata"] != METADATA or last["default_backend"] != "nccl":
            raise ValueError(f"{mode}: missing Gloo or unchanged default backend evidence")
        serialized = [row for row in rows if row["event"] == "serialize_enter"]
        if sorted(row["bytes"] for row in serialized) != TENSOR_BYTES:
            raise ValueError(f"{mode}: unexpected checkpoint tensor sizes")
        by_event = {row["event"]: row for row in rows}
        setup = {}
        if mode in LOCAL_RESULTS_ARMS:
            enter, done = (by_event[event] for event in ("prepare_enter", "prepare_exit"))
            if done.get("local_results") is not (mode == "local"):
                raise ValueError(f"{mode}: wrong results queue on rank {rank}")
            before_children, after_children = (row["child_rss_kib"] for row in (enter, done))
            setup = dict(
                setup_seconds=(done["monotonic_ns"] - enter["monotonic_ns"]) / 1e9,
                setup_available_kib=enter["mem_kib"]["MemAvailable"],
                after_setup_available_kib=done["mem_kib"]["MemAvailable"],
                new_direct_child_rss_kib=(
                    {pid: rss for pid, rss in after_children.items() if pid not in before_children}
                    if before_children is not None and after_children is not None else None
                ),
            )
        interval = tuple(by_event[name]["monotonic_ns"] for name in ("write_enter", "write_exit"))
        hosts[host].append(interval)
        samples = read_rows(root / f"{mode}-memory-{rank}.jsonl")
        if not samples or samples[0]["monotonic_ns"] >= interval[1]:
            raise ValueError(f"{mode}: missing memory samples")
        observed = [*rows[:-1], *samples]
        before = rows[0]["mem_kib"]["MemAvailable"]
        min_available = min(row["mem_kib"]["MemAvailable"] for row in observed)
        memory[host][rank] = dict(
            entry_available_kib=before,
            minimum_available_kib=min_available,
            maximum_dirty_writeback_kib=max(row["mem_kib"]["Dirty"] + row["mem_kib"]["Writeback"]
                                            for row in observed),
            writer_seconds=(interval[1] - interval[0]) / 1e9,
            save_seconds=(by_event["save_exit"]["monotonic_ns"] - times[0]) / 1e9,
            **setup,
        )
    if len(hosts) != 2 or any(len(ranks) != LOCAL for ranks in hosts.values()):
        raise ValueError(f"{mode}: expected two four-rank nodes")
    checkpoint = root / mode
    expected_files = {f"__{rank}_0.distcp" for rank in range(WORLD)} | {"common.pt", ".metadata", "metadata.json"}
    members = list(checkpoint.iterdir())
    if any(not p.is_file() or p.is_symlink() for p in members):
        raise ValueError(f"{mode}: unexpected checkpoint member")
    files = {p.name: p.stat().st_size for p in members}
    if set(files) != expected_files or not all(files.values()):
        raise ValueError(f"{mode}: incomplete checkpoint")
    if any(files[f"__{rank}_0.distcp"] < sum(TENSOR_BYTES) for rank in range(WORLD)):
        raise ValueError(f"{mode}: incomplete tensor shard payload")
    config = json.loads((checkpoint / "metadata.json").read_text())
    if (config.get("sharded_backend"), config.get("common_backend")) != ("torch_dist", "torch"):
        raise ValueError(f"{mode}: unexpected checkpoint format")
    return dict(maximum_active_writers={host: peak_writers(intervals) for host, intervals in hosts.items()},
                memory_by_host=dict(memory), checkpoint_bytes=sum(files.values()), exact_roundtrip=True)


def verify_comparison(root):
    """Require four-way overlap in the control and one active writer per node in treatment."""
    arms = {mode: check_arm(Path(root), mode) for mode in ARMS}
    control, bounded = (arms[mode]["maximum_active_writers"] for mode in ARMS)
    if control.keys() != bounded.keys() or set(control.values()) != {4} or set(bounded.values()) != {1}:
        raise ValueError("control must exercise four simultaneous writers; treatment must cap at one")
    if any(arms["four"]["memory_by_host"][host].keys() != arms["one"]["memory_by_host"][host].keys()
           for host in control):
        raise ValueError("A/B rank placement changed")
    return arms


def verify_local_results_comparison(root):
    """Check both serialized round-trips and the uncommitted injected save failure."""
    root = Path(root)
    arms = {mode: check_arm(root, mode) for mode in LOCAL_RESULTS_ARMS}
    local, manager = (arms[mode] for mode in LOCAL_RESULTS_ARMS)
    a, b = (arm["maximum_active_writers"] for arm in (local, manager))
    if a != b or set(a.values()) != {1}:
        raise ValueError("both queue arms must cap at one writer per node")
    expected_hosts = {}
    for host, ranks in local["memory_by_host"].items():
        if manager["memory_by_host"][host].keys() != ranks.keys():
            raise ValueError("queue A/B rank placement changed")
        expected_hosts.update({rank: host for rank in ranks})
    failed = root / "injected-failure"
    if not failed.is_dir() or failed.is_symlink() or any(
        (failed / name).exists() or (failed / name).is_symlink()
        for name in (".metadata", "metadata.json", "latest_checkpointed_iteration.txt")
    ):
        raise ValueError("missing failure fixture or failed save marked complete")
    for rank, host in expected_hosts.items():
        path = root / f"injected-failure-rank-{rank}.json"
        if json.loads(path.read_text()) != dict(rank=rank, host=host, failure_propagated=True):
            raise ValueError(f"rank {rank} missing propagated failure receipt")
    return dict(arms=arms, injected_failure_propagated=True)


def check(run):
    """Record component evidence without making a full-layout memory verdict."""
    out = run / "output"
    result = dict(status="failed", scope="two-node writer A/B; no full-layout headroom or restart verdict")
    try:
        frozen = json.loads((run / "resolved.json").read_text())
        commit, *_ = fixture_pin(frozen["args"])
        if frozen["source"]["commit"] != commit:
            raise ValueError("wrong pinned writer fixture for result check")
        if frozen["args"] == [LOCAL_RESULTS_ARG]:
            evidence = verify_local_results_comparison(out / OUTPUT)
            first = "local"
        else:
            evidence = dict(arms=verify_comparison(out / OUTPUT))
            first = "four"
        for rank in range(WORLD):
            imports = json.loads((out / f"imports-{rank}.json").read_text())
            env = json.loads((out / f"environment-{rank}.json").read_text())
            if (imports["verified_modules"] <= 0
                    or rank not in evidence["arms"][first]["memory_by_host"].get(env["hostname"], {})):
                raise ValueError(f"rank {rank} missing verified imports or matching host receipt")
        result.update(status="passed", **evidence)
    except Exception as error:
        result["error"] = str(error)
        raise
    finally:
        write_json(out / "checks.json", result)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["train", output, source, entrypoint, *args]:
            train(Path(output), Path(source), entrypoint, args)
        case ["check", run]:
            check(Path(run))
        case _:
            raise SystemExit("unexpected checkpoint writer A/B invocation")
