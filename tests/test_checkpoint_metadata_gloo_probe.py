"""CPU checks for the guarded checkpoint writer component and result gate."""

import json
import os
from pathlib import Path
import runpy

import pytest

from apertus_amd.artifacts import sha256
from apertus_amd.cli import plan
from apertus_amd.runs import run


ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(ROOT / "experiments/validation/checkpoint_metadata_gloo.py")


def planned(site="config.toml"):
    return plan(
        ROOT / "experiments/chonk-ckpt-metadata-gloo-i910bfcf936d3",
        site=ROOT / site, submit=True, gpus_per_node=4, cpus_per_task=48,
        cpu_bind="map_ldom:0,1,2,3", time="00:35:00", cache_mode="cold",
        exclude="nid002450,nid002932,nid002966,nid002968", cache_image=True, reservation="cscs",
    )


def test_writer_probe_is_guarded_and_has_no_training_or_checkpoint_phase():
    p = planned()
    assert p["source"]["commit"] == V["COMMIT"]
    assert p["image"]["sha256"] == V["IMAGE"]
    assert p["args"] == [] and p["entrypoint"] == V["ENTRYPOINT"]
    assert p["phases"] == [{"name": "probe", "output": "/apertus/output", "extra_args": []}]
    with pytest.raises(ValueError, match="launch blocked"):
        run(p)


def test_checkpoint_site_changes_only_scratch_root_and_fits_manager_socket():
    standard, checkpoint = planned(), planned("config-checkpoint.toml")
    assert checkpoint == standard | {"scratch_root": "/dev/shm/apa"}
    # Use double-digit ranks and nodes so the path check also covers the full layout.
    suffix = "22404-766749-20261127T153445Z-496175db-15/probe/cache-63/tmp/pymp-12345678/listener-12345678"
    assert len(os.fsencode(Path(standard["scratch_root"]) / suffix)) > 107
    assert len(os.fsencode(Path(checkpoint["scratch_root"]) / suffix)) <= 107


def test_writer_probe_rejects_other_world_interface_and_manifest(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(tree=V["TREE"], sha256=V["ARCHIVE"],
                                        selection=dict(commit=V["COMMIT"]))))
    verify = V["verify_inputs"]
    monkeypatch.setitem(verify.__globals__, "MANIFEST", sha256(manifest))
    p = planned()
    env = dict(WORLD_SIZE="8", RANK="7", GLOO_SOCKET_IFNAME="hsn0")
    verify(p, manifest, V["ENTRYPOINT"], [], env)
    for change in (dict(WORLD_SIZE="4"), dict(RANK="8"), dict(GLOO_SOCKET_IFNAME="lo")):
        with pytest.raises(ValueError, match="probe inputs"):
            verify(p, manifest, V["ENTRYPOINT"], [], env | change)
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="manifest SHA-256"):
        verify(p, manifest, V["ENTRYPOINT"], [], env)


@pytest.mark.parametrize("fault", [None, "duplicate", "host", "shard", "backend"])
def test_check_requires_all_rank_receipts_and_complete_checkpoint(tmp_path, fault):
    out = tmp_path / "output"
    checkpoint = out / V["CHECKPOINT"]
    checkpoint.mkdir(parents=True)
    for rank in range(V["WORLD"]):
        host = f"nid{rank // 4}" if fault != "host" else "nid0"
        marker = f"CKPT_METADATA_GLOO_PASS rank={rank} world=8 host={host}\n"
        (out / f"rank-{rank}.log").write_text(marker * (2 if rank == 7 and fault == "duplicate" else 1))
        (out / f"imports-{rank}.json").write_text('{"verified_modules": 10}')
        if rank != 7 or fault != "shard":
            (checkpoint / f"__{rank}_0.distcp").write_bytes(b"shard")
    (checkpoint / "common.pt").write_bytes(b"common")
    (checkpoint / ".metadata").write_bytes(b"metadata")
    (checkpoint / "metadata.json").write_text(
        json.dumps(dict(sharded_backend="wrong" if fault == "backend" else "torch_dist",
                        common_backend="torch")))
    if fault is None:
        V["check"](tmp_path)
    else:
        with pytest.raises(ValueError):
            V["check"](tmp_path)
    result = json.loads((out / "checks.json").read_text())
    assert result["status"] == ("failed" if fault else "passed")
    assert result.get("exact_roundtrip", False) == (fault is None)


@pytest.mark.parametrize(("log", "ok"), [
    ("{marker}\n", True),
    ("NET/OFI fi_open_ops for EFA {marker}\nfeatures failed. RC: -38, ERROR: Function not implemented\n", True),
    ("NET/OFI fi_open_ops for EFA {marker}\n", False),
    ("unexpected prefix {marker}\n", False),
    ("{marker} suffix\n", False),
    ("{marker}\nother {marker}\n", False),
])
def test_rank_receipt_for_known_ofi_interleave_only(log, ok):
    verify = V["verify_receipt"]
    log = log.format(marker="CKPT_METADATA_GLOO_PASS rank=0 world=8 host=nid002774")
    if ok:
        assert verify(log, 0) == "nid002774"
    else:
        with pytest.raises(ValueError, match="missing unique signed"):
            verify(log, 0)
