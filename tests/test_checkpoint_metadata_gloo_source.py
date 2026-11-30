"""Offline source contracts for the unsigned checkpoint-only Gloo candidate."""

import ast
import os
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def tree():
    if not (checkout := os.environ.get("APERTUS_CHECKPOINT_GLOO_SOURCE")):
        pytest.skip("set APERTUS_CHECKPOINT_GLOO_SOURCE to the checkout under review")

    def parse(relative):
        path = Path(checkout) / relative
        text = path.read_text()
        compile(text, str(path), "exec")  # Never import or execute the candidate.
        return ast.parse(text)

    return parse


def named(node, name):
    return next(x for x in node.body if getattr(x, "name", None) == name)


def calls(node, function):
    return [x for x in ast.walk(node) if isinstance(x, ast.Call) and ast.unparse(x.func) == function]


def test_explicit_opt_in_and_checkpoint_only_wiring(tree):
    args = tree("megatron/training/arguments.py")
    cli = named(args, "_add_checkpointing_args")
    (flag,) = (x for x in calls(cli, "group.add_argument") if x.args
               and ast.unparse(x.args[0]) == "'--ckpt-save-metadata-gloo'")
    assert {k.arg: ast.unparse(k.value) for k in flag.keywords}["action"] == "'store_true'"
    validate = named(args, "validate_args")
    (guard,) = (x for x in ast.walk(validate) if isinstance(x, ast.If)
                and "args.ckpt_save_metadata_gloo" in ast.unparse(x.test))
    assert isinstance(guard.body[0], ast.Raise)
    assert all(field in ast.unparse(guard.test) for field in (
        "args.async_save", "args.ckpt_staging", "args.ckpt_assume_constant_structure",
        "args.non_persistent_save_interval", "args.ckpt_format",
    ))
    checkpoint = tree("megatron/training/checkpointing.py")
    (strategy,) = calls(named(checkpoint, "save_checkpoint"), "TorchDistSaveShardedStrategy")
    assert ast.unparse(strategy.keywords[0].value) == "getattr(args, 'ckpt_save_metadata_gloo', False)"
    assert "ckpt_save_metadata_gloo" not in ast.unparse(named(checkpoint, "load_checkpoint"))


def test_sync_group_brackets_native_plan_write_and_finalize(tree):
    strategy = named(tree("megatron/core/dist_checkpointing/strategies/torch.py"),
                     "TorchDistSaveShardedStrategy")
    save = named(strategy, "save")
    branch = next(x for x in save.body if isinstance(x, ast.If))
    assert ast.unparse(branch.test) == "self.metadata_gloo"
    (new,) = calls(branch, "torch.distributed.new_group")
    assert {k.arg: ast.unparse(k.value) for k in new.keywords} == {
        "backend": "'gloo'", "timeout": "timedelta(minutes=5)",
    }
    (scope,) = (x for x in branch.body if isinstance(x, ast.Try))
    request = scope.body[0].value
    assert ast.unparse(request.func) == "self.async_save"
    assert {k.arg: ast.unparse(k.value) for k in request.keywords} == {
        "async_strategy": "'mcore'", "_metadata_group": "group",
    }
    assert ast.unparse(scope.body[1]) == "request.execute_sync()"
    assert ast.unparse(scope.finalbody[0]) == "torch.distributed.destroy_process_group(group)"
    assert ast.unparse(save.body[-2]) == "async_request.execute_sync()"
    async_save = named(strategy, "async_save")
    (plan,) = calls(async_save, "save_state_dict_async_plan")
    assert ast.unparse(plan.args[2]) == "_metadata_group"
    assert any(
        isinstance(x, ast.If) and ast.unparse(x.test) == "self.metadata_gloo and _metadata_group is None"
        and isinstance(x.body[0], ast.Raise) for x in async_save.body
    )


def test_plan_and_finalize_share_group_and_status_is_cpu_for_gloo(tree):
    saver = tree("megatron/core/dist_checkpointing/strategies/state_dict_saver.py")
    plan = named(saver, "save_state_dict_async_plan")
    (build,) = calls(plan, "_DistWrapper")
    assert ast.unparse(build.args[0]) == "process_group"
    assert any(
        isinstance(x, ast.Return) and "storage_writer, global_metadata, dist_wrapper" in ast.unparse(x)
        for x in plan.body
    )
    finalize = named(saver, "save_state_dict_async_finalize")
    (gather,) = calls(finalize, "dist_wrapper.gather_object")
    (broadcast,) = calls(finalize, "torch.distributed.broadcast")
    assert ast.unparse(gather.args[0]) == "write_results"
    assert {k.arg: ast.unparse(k.value) for k in broadcast.keywords} == {
        "src": "dist_wrapper.coordinator_rank", "group": "dist_wrapper.group",
    }
    (status_device,) = (x.value for x in finalize.body if isinstance(x, ast.Assign)
                        and ast.unparse(x.targets[0]) == "device")
    assert ast.unparse(status_device) == (
        "'cpu' if group is not None and dist.get_backend(group) == 'gloo' "
        "else torch.cuda.current_device()"
    )


def test_fixture_checks_exact_read_only_roundtrip_and_default_backend(tree):
    script = named(tree("tests/test_utils/python_scripts/qualify_checkpoint_metadata_gloo.py"), "main")
    (load,) = calls(script, "load")
    (save,) = calls(script, "save")
    assert save.lineno < load.lineno
    assert all(f'restored[\"{key}\"]' in ast.unparse(script).replace("'", '"')
               for key in ("weight", "optimizer_moment", "rng", "iteration"))
    assert calls(script, "dist.get_backend") and calls(script, "torch.equal")
