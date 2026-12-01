"""CPU checks for the standalone signed Megatron startup probes."""

import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

from apertus_amd.cli import plan
from apertus_amd.runs import edf, run


ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(ROOT / "experiments/validation/chonk_startup_components.py")


@pytest.mark.parametrize(("kind", "nodes"), [("eager-nccl-init", "nid002988,nid002994"), ("allocator-cap", "nid002988")])
def test_guarded_plan_does_not_mount_shared_cache(tmp_path, kind, nodes):
    frozen = plan(ROOT / "experiments" / f"chonk-{kind}-i910bfcf936d3",
                  site=ROOT / "config.toml", data_root=tmp_path, submit=True,
                  gpus_per_node=4, cpus_per_task=48, cpu_bind="map_ldom:0,1,2,3",
                  time="00:20:00", nodelist=nodes, reservation="cscs", cache_mode="cold")
    frozen["source_snapshot"] = {"directory": str(tmp_path / "source")}
    world = 4 * frozen["resources"]["nodes"]
    assert V["profile"](frozen["args"], frozen["source"]["commit"], world)
    with pytest.raises(ValueError, match="unreviewed"):
        V["profile"](frozen["args"], frozen["source"]["commit"], world + 1)
    assert frozen["phases"] == [dict(name="probe", output="/apertus/output", extra_args=[])]
    assert "/apertus/cache" not in edf(frozen, tmp_path / "run")
    with pytest.raises(ValueError, match="launch blocked"):
        run(frozen)


@pytest.mark.parametrize("reject", [True, False])
def test_allocator_probe_requires_a_reported_oom(monkeypatch, reject):
    monkeypatch.setenv(V["CAP"], "0.25")
    monkeypatch.setenv("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")

    class OutOfMemoryError(RuntimeError):
        pass

    stats = {"num_ooms": 0, "reserved_bytes.all.current": 2 * V["MIB"]}
    calls = []

    def empty(shape, *, device, dtype):
        assert shape == (512 * V["MIB"],) and device == "cuda:3" and dtype == "uint8"
        if reject:
            stats["num_ooms"] += 1
            raise OutOfMemoryError("256 MiB allowed")

    torch = SimpleNamespace(
        uint8="uint8", device=str, empty=empty,
        ones=lambda *a, **k: [SimpleNamespace(item=lambda: 1)],
        cuda=SimpleNamespace(set_device=calls.append, memory_stats=lambda _: dict(stats),
                             OutOfMemoryError=OutOfMemoryError),
    )
    source = SimpleNamespace(_apply_gpu_memory_cap=lambda *a: calls.append(a))
    if reject:
        row = V["allocator_cap"](torch, source, 3, 3)
        assert row["cap_bytes"] == 256 * V["MIB"] and row["rejected_bytes"] == 512 * V["MIB"]
    else:
        with pytest.raises(ValueError, match="unexpectedly succeeded"):
            V["allocator_cap"](torch, source, 3, 3)
    assert calls == ["cuda:3", ("0.25", "cuda:3", 3)]


def test_checks_require_receipts_and_node_telemetry(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    commit, _ = V["PROFILES"][("eager-nccl", "--eager-nccl-init")]
    (tmp_path / "resolved.json").write_text(json.dumps({
        "args": ["eager-nccl", "--eager-nccl-init"], "source": {"commit": commit},
        "resources": {"nodes": 2, "gpus_per_node": 4},
    }))
    for rank in range(8):
        (output / f"startup-component-{rank}.json").write_text(json.dumps({
            "rank": rank, "local_rank": rank % 4, "kind": "eager-nccl", "verified_modules": 1,
            "bound_device": f"cuda:{rank % 4}", "groups": {"world": 8, "pipeline": 2, "expert": 4},
        }))
    (output / "buddyinfo-0.txt").write_text("# fixture\n")
    with pytest.raises(ValueError, match="missing node startup telemetry"):
        V["check"](tmp_path)
    (output / "buddyinfo-4.txt").write_text("# fixture\n")
    V["check"](tmp_path)
    assert json.loads((output / "checks.json").read_text()) == {
        "status": "passed", "component": "eager-nccl", "ranks": 8, "training": "not run",
    }
