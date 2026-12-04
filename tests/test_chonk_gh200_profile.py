import json
from pathlib import Path
import runpy

import pytest

from apertus_amd import runs
from apertus_amd.cli import plan


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/chonk-gh200-batched-p2p-nsys-mc9a43e7d5250-id04ec8ab6bd1"
PROBE = runpy.run_path(ROOT / "experiments/validation/chonk_gh200_profile.py")
LIVE = PROBE["run_train"].__globals__  # run_path returns a copy; patch the functions' globals


def test_plan_uses_gh200_site_image_and_megatron_switches():
    settings = plan(EXPERIMENT, site=ROOT / "daint-gh200.toml", submit=True, cache_mode="cold")
    resources = settings["resources"]
    assert (resources["nodes"], resources["gpus_per_node"], resources["cpus_per_node"]) == (16, 4, 288)
    assert resources["partition"] == "normal" and resources["cpu_bind"] == "map_ldom:0,1,2,3"
    assert settings["image_path"].endswith(
        "/objects/sha256/d04ec8ab6bd17f0af468ffe76f33ae690cbebda726bcf883192d6e47a8d28bc5/image.sqsh")
    assert settings["source"]["commit"] == "c9a43e7d52501905596d35693b57ecf03bd7912f"
    env = settings["environment"]
    assert env["APERTUS_CUDA_STACK_LIMIT_RESET"] == "1024" and env["NCCL_CUMEM_ENABLE"] == "0"
    assert not {"PYTORCH_HIP_ALLOC_CONF", "HSA_ENABLE_IPC_MODE_LEGACY", "APERTUS_CHONK_CK_PREWARM"} & env.keys()
    assert "--moe-fp8-dispatch-fnuz" not in settings["args"] and "--moe-resident-fp8-fnuz" in settings["args"]
    assert settings["procedure"]["auxiliary_source"]["sha256"] == PROBE["KDA_RELEASE_SHA"]
    assert ":/apertus/auxiliary.py:ro" in runs.edf(settings, Path("/run"))


def completed_run(tmp_path, *, stack=1856, report=True):
    output = tmp_path / "output"
    (output / "nsys").mkdir(parents=True)
    for rank in range(PROBE["WORLD"]):
        updates = [{"update": u, "begin": {"stack_limit": 1968 if u == 1 else stack},
                    "end": {"peak_reserved": 1000 + rank}} for u in PROBE["UPDATES"]]
        record = {"completed": list(PROBE["UPDATES"]), "per_stream_workspace": True, "updates": updates,
                  "windows": [{"update": u} for u in PROBE["PROFILE_UPDATES"]] if rank in PROBE["PROFILE_RANKS"] else []}
        (output / f"complete-{rank}.json").write_text(json.dumps(record))
        if report and rank in PROBE["PROFILE_RANKS"]:
            (output / "nsys" / f"rank-{rank}.nsys-rep").write_bytes(b"report")
    return tmp_path


def test_check_passes_for_a_complete_run(tmp_path):
    PROBE["check"](completed_run(tmp_path))
    checks = json.loads((tmp_path / "output/checks.json").read_text())
    assert checks["status"] == "passed" and checks["max_peak_reserved_rank"] == 63


@pytest.mark.parametrize("broken", ["stack", "report"])
def test_check_rejects_missing_reset_or_report(tmp_path, broken):
    run = completed_run(tmp_path, stack=14576 if broken == "stack" else 1856, report=broken != "report")
    with pytest.raises(ValueError, match="GH200 profile checks failed"):
        PROBE["check"](run)
    assert json.loads((run / "output/checks.json").read_text())["status"] == "failed"


def test_profiled_rank_relaunches_itself_under_nsys(tmp_path, monkeypatch):
    frozen = tmp_path / "resolved.json"
    frozen.write_text(json.dumps({"args": ["--train-iters", "4"]}))
    calls = []
    monkeypatch.setitem(LIVE, "FROZEN", frozen)
    monkeypatch.setattr(PROBE["os"], "execv", lambda path, argv: calls.append((path, argv)))
    monkeypatch.delenv(PROBE["CHILD_GUARD"], raising=False)
    for name, value in (("RANK", "16"), ("WORLD_SIZE", "64"), ("APERTUS_CUDA_STACK_LIMIT_RESET", "1024")):
        monkeypatch.setenv(name, value)
    monkeypatch.setitem(LIVE, "train", lambda *args, **kwargs: pytest.fail("profiled parent must not train"))
    PROBE["run_train"](tmp_path, Path("/src"), "pretrain_gpt.py", ["--train-iters", "4"])
    (path, argv), = calls
    assert path == PROBE["NSYS"] and argv[1] == "profile" and "--capture-range=cudaProfilerApi" in argv
    assert argv[argv.index("train") + 1:] == [str(tmp_path), "/src", "pretrain_gpt.py", "--train-iters", "4"]
    assert json.loads((tmp_path / "nsys/profiled-16.json").read_text())["rank"] == 16


def test_frozen_inputs_must_match(tmp_path, monkeypatch):
    frozen = tmp_path / "resolved.json"
    frozen.write_text(json.dumps({"args": ["--train-iters", "4"]}))
    monkeypatch.setitem(LIVE, "FROZEN", frozen)
    for name, value in (("RANK", "1"), ("WORLD_SIZE", "64")):
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("APERTUS_CUDA_STACK_LIMIT_RESET", raising=False)
    with pytest.raises(ValueError, match="live inputs differ"):
        PROBE["run_train"](tmp_path, Path("/src"), "pretrain_gpt.py", ["--train-iters", "4"])
