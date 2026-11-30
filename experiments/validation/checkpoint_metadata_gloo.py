"""Run the signed checkpoint writer fixture and verify all cross-node receipts."""

from collections import Counter
import json
import os
from pathlib import Path
import re
import sys

from apertus_amd.artifacts import sha256, write_json
from apertus_amd.entrypoint import train as run_entrypoint


COMMIT = "3dc64dcdc88860f3ca6bd160e526dd38abc7a561"
TREE = "afca813f7f49023396d93c8dbd6c8c8418b32d32"
ARCHIVE = "4ed58b1db3fee448092739c8c9863e139ee08a56875904bb2626d2328906d620"
MANIFEST = "b533549a0081d8986b086fdbd210dcf3df1c7aebb4f5014c15b2de10d4258d2d"
IMAGE = "910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490"
ENTRYPOINT = "tests/test_utils/python_scripts/qualify_checkpoint_metadata_gloo.py"
CHECKPOINT = "component-checkpoint"
NODES, LOCAL, WORLD = 2, 4, 8
MARKER = re.compile(r"CKPT_METADATA_GLOO_PASS rank=(\d+) world=(\d+) host=([A-Za-z0-9._-]+)")
MARKER_TOKEN = "CKPT_METADATA_GLOO_PASS"
OFI_PREFIX = "NET/OFI fi_open_ops for EFA "
OFI_CONTINUATION = "features failed. RC: -38, ERROR: Function not implemented"


def verify_inputs(frozen, manifest, entrypoint, args, env):
    """Admit only the reviewed image, signed archive and multi-node fixture."""
    resource = frozen["resources"]
    if (
        entrypoint != ENTRYPOINT or frozen["entrypoint"] != ENTRYPOINT or args or frozen["args"]
        or env.get("WORLD_SIZE") != str(WORLD) or env.get("RANK") not in map(str, range(WORLD))
        or (resource["nodes"], resource["gpus_per_node"]) != (NODES, LOCAL)
        or frozen["image"]["sha256"] != IMAGE or frozen["source"]["commit"] != COMMIT
        or frozen["procedure"]["kind"] != "probe" or frozen["procedure"].get("auxiliary_source")
        or frozen["procedure"].get("checkpoint") or frozen["cache"]["mode"] != "cold"
        or env.get("GLOO_SOCKET_IFNAME") != frozen["environment"].get("GLOO_SOCKET_IFNAME")
        or env.get("GLOO_SOCKET_IFNAME") != "hsn0"
    ):
        raise ValueError("unexpected checkpoint metadata probe inputs")
    if sha256(manifest) != MANIFEST:
        raise ValueError("unexpected signed source manifest SHA-256")
    identity = json.loads(manifest.read_text())
    if (identity["tree"], identity["sha256"], identity["selection"]["commit"]) != (TREE, ARCHIVE, COMMIT):
        raise ValueError("unexpected signed source manifest identity")


def train(output, source, entrypoint, args):
    """Run the signed fixture with a new runner-owned shared destination."""
    frozen = json.loads((output.parent / "resolved.json").read_text())
    manifest = Path("/apertus/source/manifest.json")
    verify_inputs(frozen, manifest, entrypoint, args, os.environ)
    # The signed rank-zero fixture creates the directory exclusively, then barriers.
    run_entrypoint(output, source, entrypoint, [str(output / CHECKPOINT)], manifest=manifest)


def verify_receipt(log, rank):
    """Verify the signed marker even if it interrupted one known OFI diagnostic."""
    if log.count(MARKER_TOKEN) == 1:
        lines = log.splitlines()
        index = next(i for i, line in enumerate(lines) if MARKER_TOKEN in line)
        line = lines[index]
        if line.startswith(OFI_PREFIX) and lines[index + 1:index + 2] == [OFI_CONTINUATION]:
            line = line.removeprefix(OFI_PREFIX)
        match = MARKER.fullmatch(line)
        if match and match.groups()[:2] == (str(rank), str(WORLD)):
            return match[3]
    raise ValueError(f"rank {rank} missing unique signed round-trip receipt")


def verify_roundtrip(run):
    """Require exact receipts on both nodes and a complete tiny checkpoint."""
    out = run / "output"
    hosts = []
    for rank in range(WORLD):
        imports = json.loads((out / f"imports-{rank}.json").read_text())
        if imports["verified_modules"] <= 0:
            raise ValueError(f"rank {rank} missing verified imports")
        hosts.append(verify_receipt((out / f"rank-{rank}.log").read_text(), rank))
    if len(set(hosts)) != NODES or Counter(hosts) != {hosts[0]: LOCAL, hosts[-1]: LOCAL}:
        raise ValueError("checkpoint fixture did not span two four-rank nodes")
    checkpoint = out / CHECKPOINT
    if checkpoint.is_symlink() or not checkpoint.is_dir():
        raise ValueError("missing component checkpoint directory")
    files = {}
    for path in checkpoint.iterdir():
        if path.is_symlink() or not path.is_file() or not (size := path.stat().st_size):
            raise ValueError(f"invalid component checkpoint member: {path.name}")
        files[path.name] = size
    if len([name for name in files if name.endswith(".distcp")]) != WORLD or not {
        "common.pt", "metadata.json", ".metadata"
    } <= files.keys():
        raise ValueError("incomplete toy torch_dist checkpoint")
    meta = json.loads((checkpoint / "metadata.json").read_text())
    if (meta.get("sharded_backend"), meta.get("common_backend")) != ("torch_dist", "torch"):
        raise ValueError("unexpected component checkpoint format")
    return dict(ranks=WORLD, hosts=sorted(set(hosts)), files=files,
                save_metadata_backend="gloo", default_backend="nccl", exact_roundtrip=True)


def check(run):
    """Write the in-job validation result."""
    result = dict(status="failed", scope="two-node checkpoint writer component; no training restart verdict")
    try:
        result.update(status="passed", **verify_roundtrip(run))
    except Exception as exc:
        result["error"] = str(exc)
        raise
    finally:
        write_json(run / "output/checks.json", result)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["train", output, source, entrypoint, *args]:
            train(Path(output), Path(source), entrypoint, args)
        case ["check", run]:
            check(Path(run))
        case _:
            raise SystemExit("unexpected checkpoint metadata probe invocation")
