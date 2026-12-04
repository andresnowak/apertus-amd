from types import SimpleNamespace

from apertus_amd.runtime import gpu_target


def test_rocm_target_is_the_unchanged_gfx_name():
    torch = SimpleNamespace(version=SimpleNamespace(hip="7.0", cuda=None))
    gpu = SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-", major=9, minor=4)
    assert gpu_target(torch, gpu) == "gfx942:sramecc+:xnack-"


def test_cuda_target_is_the_compute_capability():
    torch = SimpleNamespace(version=SimpleNamespace(hip=None, cuda="13.0"))
    assert gpu_target(torch, SimpleNamespace(major=9, minor=0)) == "sm_90"
