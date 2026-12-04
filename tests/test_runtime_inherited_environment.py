from pathlib import Path

from apertus_amd.runtime import inherited_environment


def test_host_paths_missing_from_the_container_are_dropped(tmp_path):
    (tmp_path / "usr").mkdir()
    (tmp_path / "dev").mkdir()
    environ = {
        "TORCH_HOME": "/ritom/scratch/cscs/user/cache/torch",
        "HF_HOME": "/ritom/scratch/cscs/user/cache/hf",
        "CUDA_CACHE_PATH": "/dev/shm/user/cuda_cache",
        "BASH_ENV": "/usr/local/env.sh",
        "PATH": "/ritom/bin:/usr/bin",
        "HOME": "/users/user",
        "NCCL_DEBUG": "INFO",
    }
    kept, dropped = inherited_environment(environ, root=tmp_path)
    assert dropped == ["HF_HOME", "TORCH_HOME"]
    assert kept == {k: v for k, v in environ.items() if k not in dropped}


def test_nothing_is_dropped_when_every_path_is_visible():
    environ = {"BASH_ENV": "/usr/local/env.sh", "TMP": "/tmp"}
    assert inherited_environment(environ, root=Path("/")) == (environ, [])
