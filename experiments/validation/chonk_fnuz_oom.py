"""Stream full-layout schedule and device memory evidence before a possible kill."""

from bisect import bisect_right
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from functools import partial, wraps
from hashlib import sha256 as sha256_bytes
from heapq import heappush, heapreplace
import importlib
import importlib.abc
import importlib.metadata
import importlib.util
import ctypes
import faulthandler
from inspect import signature, unwrap
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import stat
from statistics import mean, median
import subprocess
import sys
from threading import Event as ThreadEvent, Lock, Thread
from time import monotonic, monotonic_ns, process_time_ns, sleep, time, time_ns
from weakref import ref

from apertus_amd import experiment_inputs
from apertus_amd.artifacts import sha256, write_json
from apertus_amd.config import CACHE_PATHS, option, phases
from apertus_amd.entrypoint import train


WORLD, MICRO, BATCH = 64, 128, 4096
SEQ, MBS = 4096, 2
GEOMETRY = dict(tensor_model=1, pipeline_model=4, virtual_pipeline_model=2,
                expert_model=16, expert_tensor=1, context=1, data=16, expert_data=1)
COMPILE_THREADS = 4
SERIAL_BUILD_ENV = {"MAX_JOBS": "1", "CMAKE_BUILD_PARALLEL_LEVEL": "1", "MAKEFLAGS": "-j1"}
TRACE_RANKS = range(48, WORLD)
TRACE_CALL_LIMIT = 8
HEAD_CHUNK = 512
HEAD_VOCAB = 200064
FIRST_HEAD_CALL = 5
HEAD_FLAG = "--lm-head-token-chunk-size"
REPLAY_FLAG = "--moe-resident-fp8-fnuz-recompute-fc1"
REPLAY_FIELD = "moe_resident_fp8_fnuz_recompute_fc1"
PRESSURE_RANKS = range(16, 32)
PRESSURE_CALL = 9
REDUCED_LAYERS = 24
REDUCED_LAYOUT = "Ettt|(ttt|)*6,tttL"
REDUCED_KDA = "([1,1,1,0]*6)"
REDUCED_MOE = "([0]*3+[1]*21)"
REDUCED_DRAIN_TRACE = "APERTUS_CHONK_REDUCED_DRAIN_TRACE"
OWNERSHIP_TRACE = "APERTUS_CHONK_OWNERSHIP_TRACE"
PP1_ALLOCATOR_TRACE = "APERTUS_CHONK_PP1_ALLOCATOR_TRACE"
PP1_LIFETIME_TRACE = "APERTUS_CHONK_PP1_LIFETIME_TRACE"
PP1_COMPLETION_TRACE = "APERTUS_CHONK_PP1_COMPLETION_TRACE"
POST_COMBINE_FLAG = "--moe-recompute-post-combine"
POST_COMBINE_FIELD = "moe_recompute_post_combine"
POST_COMBINE_SOURCE = "2988ed82702cb97eef6e23c1cfa263c69f594d9a"
POST_COMBINE_TREE = "d10bc1e1e764cd5da916011a32bb895071aea5b3"
POST_COMBINE_ARCHIVE = "d6ddcfaa036b6be5d0ca3dd691e20d83cc7061b252f31614f3605ffc86563348"
POST_COMBINE_MANIFEST = "6b8165598bf892c22ea847d7e8b08e3ada3cc53b23bfb71b06b4d3e238bb5090"
POST_COMBINE_ARGS = "2c6914ef575d19938376a5869830b82fa770ab7761c29312b6e00d609a57c267"
TIMING_SCREEN = "chonk-native-fnuz-timing-screen-i910bfcf936d3"
TIMING_CACHE_SEED = "chonk-native-fnuz-cache-seed-i910bfcf936d3"
TIMING_CACHE_WARM = "chonk-native-fnuz-cache-warm-i910bfcf936d3"
UPDATE2_TRACE = "chonk-native-fnuz-update2-trace-i910bfcf936d3"
UPDATE2_REBALANCE = "chonk-native-fnuz-update2-rebalance-i910bfcf936d3"
UPDATE2_PP0_RELIEF = "chonk-native-fnuz-update2-pp0-relief-i910bfcf936d3"
UPDATE2_EAGER = "chonk-native-fnuz-update2-eager-i910bfcf936d3"
UPDATE2_EAGER_SEED = "chonk-native-fnuz-update2-eager-seed-i910bfcf936d3"
UPDATE2_EAGER_COLD = "chonk-native-fnuz-update2-eager-cold-i910bfcf936d3"
EAGER_PERFORMANCE = "chonk-native-fnuz-eager-performance-i910bfcf936d3"
EAGER_PERFORMANCE_FC1_OFF = "chonk-native-fnuz-eager-performance-fc1-off-i910bfcf936d3"
EAGER_PERFORMANCE_PROFILES = (EAGER_PERFORMANCE, EAGER_PERFORMANCE_FC1_OFF)
FC2_QUIET_PERF = "chonk-vpp2-fc2pad-quiet-perf-m804dfd1abd3c-i910bfcf936d3"
FC2_UNBATCHED = "chonk-vpp2-fc2pad-unbatched-m804dfd1abd3c-i910bfcf936d3"
FC2_PRIMUS_PERF = "chonk-vpp2-fc2pad-quiet-perf-m07e5bd2a4001-ic6430be1510f"
FC2_PRIMUS_SEED = "chonk-vpp2-fc2pad-perf-seed-m07e5bd2a4001-ic6430be1510f"
FC2_PRIMUS_LAYER37 = "chonk-vpp2-layer37-warm26-primus268"
FC2_PRIMUS_FORCED_CONTROL = "chonk-vpp2-801165-layout-forced-warm26-primus268"
FC2_PRIMUS_EP24 = "chonk-vpp2-uccl-ep24-warm26-primus268"
FC2_PRIMUS_REPLAY_OFF = {
    "chonk-vpp2-ep24-fc1-off-warm26-primus268": (REPLAY_FLAG, POST_COMBINE_FLAG),
    "chonk-vpp2-ep24-post-combine-off-warm26-primus268": (POST_COMBINE_FLAG, "--eager-nccl-init"),
}
FC2_PRIMUS_STAGE_EP = "chonk-vpp2-stage-ep-rocprof-primus268"
FC2_PRIMUS_EP24_FLAGS = ("--moe-deepep-num-sms", "24")
CE_STATS_FLAG = "--lm-head-ce-save-stats"
CE_STATS_SEED = "chonk-vpp2-ep24-ce-stats-seed-primus268"
CE_STATS_TIMING = "chonk-vpp2-ep24-ce-stats-warm26-primus268"
WGRAD_SEED = "chonk-vpp2-ep24-fused-wgrad-seed-primus268"
WGRAD_TIMING = "chonk-vpp2-ep24-fused-wgrad-warm26-primus268"
COMBINED_PR138_SEED = "chonk-vpp2-combined-pr138-55556664-mlprecomp-primus268"
COMBINED_PR138_TIMING = "chonk-vpp2-combined-pr138-55556664-mlprecomp-warm26-primus268"
COMBINED_PR138_LCE4096_SEED = "chonk-vpp2-pr138-55556664-lce4096-nocomgr-primus268"
COMBINED_PR138_LCE4096_TIMING = "chonk-vpp2-pr138-55556664-lce4096-nocomgr-warm26-primus268"
COMBINED_PR138_LCE4096_PROFILES = (COMBINED_PR138_LCE4096_SEED, COMBINED_PR138_LCE4096_TIMING)
COMBINED_PR138_SEEDS = (COMBINED_PR138_SEED, COMBINED_PR138_LCE4096_SEED)
COMBINED_PR138_PROFILES = (COMBINED_PR138_SEED, COMBINED_PR138_TIMING, *COMBINED_PR138_LCE4096_PROFILES)
COMBINED_PR138_LAYOUT = "Ettttt|ttttt|ttttt|ttttt|tttttt|tttttt|tttttt|ttttL"
COMBINED_10101210_LAYOUT = "Etttt|tttt|ttttt|ttttt|tttttt|tttttt|ttttttt|tttttL"
COMBINED_PR138_FLAGS = (
    "--fused-linear-cross-entropy",
    "--fused-linear-cross-entropy-chunk-size", "4096",
    "--fused-linear-cross-entropy-mode", "forward",
    "--layer-wise-param-layout", "compact",
)
COMBINED_PR138_SOURCE = "22db10c85a5e61e251753598680704020be52ac4"
COMBINED_PR138_SNAPSHOT = (
    "2dfe3416868d37f33c89da36902d2980e81325d2",
    "6e44c3a99f26cd8b8b7e4e1d6dc5ff70ddee6826b03c771ec7835d4f9e18c623",
    "b42d848445e0c09ae06da868b7344192d41687e6f7b7bd913d0b39999ef34b4c",
)
COMBINED_PR138_WARM_PIN = (
    "6b5e738a6638aa338444a9f554f3b3a27ff91334dd2a63ee971eaa29eeb08109",
    "09b34e19747ee18a79e1e4c5f574e1a3ec53cca5459034697ed3df9312fe92c1",
)
COMBINED_PR138_LCE4096_WARM_PIN = (
    "5ea8fc7c69c12111f093c62616ac286bcaac59b7796360109e258e2f111c1718",
    "006806b291a319217301be76684e060769499ddf5e87e1c9d594633938085f41",
)
COMBINED_PR138_ENV = "bb28a237cbafa61e0c39bc5e2186b218d53a0fd395a2ee920a6f8e0e24273cec"
COMBINED_PR138_LCE4096_ENV = "ea0216d90424e24af982ebca9f0a4d3ec8ac815563b35189323fee82e6e0ae61"
COMBINED_PR138_LCE4096_EXECUTION_PIN = "9358be3290de5240bfe0a075a19a9c7c8a7de202e1e48ae9773825deef4e9e1d"
WGRAD_PROFILES = (WGRAD_SEED, WGRAD_TIMING)
CE_STATS_SEEDS = (CE_STATS_SEED, WGRAD_SEED, *COMBINED_PR138_SEEDS)
CE_STATS_PROFILES = (CE_STATS_SEED, CE_STATS_TIMING, *WGRAD_PROFILES, *COMBINED_PR138_PROFILES)
WGRAD_SOURCE_PIN = (
    "febe20685c799f38a82fe4487962366f51282f02",
    "92026297d7cf9443cd64dbc2fd90473177d7c810",
    "3fef017eba9a1a531977491cfc938b9ff1ea6a750653f23533cc53700a4fbe84",
    "7817d3886aeb8ba33735873320cd90357fe59d78fb05e5b137b87262699733b2",
)
# Seed 808000: generation, payload SHA-256, and selected native helper SHA-256.
WGRAD_WARM_PIN = (
    "2a808ac41cb43630666e84e959c8a84c095d7e5a9887b6ef6223f4a32e65e49f",
    "1aa5e93a264af82f493110109890cea4a8ae54f0488996be916b53d89bdc0887",
    "4e8063b0b29dc888b6adf71558083746e25eea90e6e87cc4c14474f1653fc499",
)
WGRAD_TABLE_SHA = "fe109d9ec1f6c990d398930cf8b222812978156b1647d6d5153078a5f4f50fcd"
WGRAD_PREPARE = ["python3", "megatron/core/models/gpt/lm_head_wgrad_hipblaslt.py", "--build"]
CE_STATS_SOURCE = "da176f7e69dbe85f3c8da92a352aa7e619521e71"
CE_STATS_SNAPSHOT = (
    "6cba4c017c269a069f402f5ffffa797c9e53687e",
    "e7061a122df0344e1faf65e127b59d03b05a4490d611161ec8af0b6712895f2d",
    "de814a892c6a6e79e26ba3515e73422c9792323ff317817655297f794561584b",
)
FC2_EP24_PROFILES = (FC2_PRIMUS_EP24, *FC2_PRIMUS_REPLAY_OFF, FC2_PRIMUS_STAGE_EP, *CE_STATS_PROFILES)
UCCL_EP_TUPLE_OVERRIDES = ("UCCL_EP_DISPATCH_CONFIG", "UCCL_EP_COMBINE_CONFIG")
FC2_PRIMUS_FORCED_PROFILES = (FC2_PRIMUS_LAYER37, FC2_PRIMUS_FORCED_CONTROL, FC2_PRIMUS_EP24,
                             *FC2_PRIMUS_REPLAY_OFF, FC2_PRIMUS_STAGE_EP, *CE_STATS_PROFILES)
FC2_PRIMUS_PROFILES = (FC2_PRIMUS_SEED, FC2_PRIMUS_PERF, *FC2_PRIMUS_FORCED_PROFILES)
FC2_PRIMUS_GENERATION = "fa21471d9cc70515d25075b92b4f82022629e77336ff15c2c8c6f2296dd9fbae"
FC2_PRIMUS_PAYLOAD = "b1b93d3b40758bdfb50c861186f4c464e5a2c9f86f65312c353981e6307e60d6"
FC2_QUIET_PROFILES = (FC2_QUIET_PERF, FC2_UNBATCHED, FC2_PRIMUS_PERF, *FC2_PRIMUS_FORCED_PROFILES)
FC2_STREAM_WAIT = "chonk-vpp2-fc2pad-stream-wait-mac1d1ec701d2-i910bfcf936d3"
FC2_STREAM_WAIT_SOURCE = "ac1d1ec701d2f2f3cd043c800520f3f5c00ad6ab"
FC2_STREAM_WAIT_SNAPSHOT = (
    "4f3293ef5f58c31319caf03906e295f9fbdb55d8",
    "caa53543b2e2fa5735d461136c72b1243659d0e142c488c66278375994d7caa7",
    "37be14da5c3ce7918f4f7a54b99329466af5fc3e7269b18472e1220e534bb32e",
)
FC2_STREAM_WAIT_FLAG = "--batch-p2p-stream-wait-only"
FC2_STREAM_WAIT_PARITY = "chonk-vpp2-fc2pad-p2p-parity-mac1d1ec701d2-i910bfcf936d3"
FC2_STREAM_WAIT_PROFILES = (FC2_STREAM_WAIT, FC2_STREAM_WAIT_PARITY)
FC2_IMAGE_PARITY = "chonk-vpp2-fc2pad-image-parity-m07e5bd2a4001"
FC2_SIGNED_SOURCE = "07e5bd2a400162d5a5f9e78253ec398fd59af90d"
FC2_SIGNED_SNAPSHOT = (
    "d3a578aff9a063e85f9ca46744b9a54bfc6ead72",
    "3678a14723412b26d9df2c2af063c55c36599d29665163fffa5e39c8ef8b580a",
    "6035039866598c759d46089d97b368d2b270944a388b7f890c771c0f4a139b6a",
)
FC2_COLD_SCREENS = (*FC2_STREAM_WAIT_PROFILES, FC2_IMAGE_PARITY, FC2_PRIMUS_SEED, *CE_STATS_SEEDS)
PERFORMANCE_PROFILES = (*EAGER_PERFORMANCE_PROFILES,
                        *(p for p in FC2_QUIET_PROFILES if p not in (FC2_PRIMUS_STAGE_EP, *CE_STATS_SEEDS)))
EAGER_ROCPROF = "chonk-pp-balance-rocprof-m0aa4b4f0546b-i910bfcf936d3"
BATCHED_P2P_ROCPROF = "chonk-pp-balance-batched-p2p-rocprof-m0aa4b4f0546b-i910bfcf936d3"
VPP4_FIT = "chonk-vpp4-batched-p2p-fit-m0aa4b4f0546b-i910bfcf936d3"
VPP4_ROCPROF = "chonk-vpp4-batched-p2p-rocprof-m0aa4b4f0546b-i910bfcf936d3"
# Same VPP4 workload with overlapped (unbatched) pipeline P2P and lazy NCCL initialization.
VPP4_OVERLAP_FIT = "chonk-vpp4-overlap-p2p-lazy-nccl-fit-m0aa4b4f0546b-i910bfcf936d3"
# Same as VPP4_OVERLAP_FIT, with one TE GEMM workspace per stream and a stall stack dump.
VPP4_OVERLAP_WS = "chonk-vpp4-overlap-p2p-ws-per-stream-m0aa4b4f0546b-i910bfcf936d3"
# Same workload; per-stream general and grouped TE workspaces plus stall capture.
VPP4_OVERLAP_STALL = "chonk-vpp4-overlap-p2p-stall-capture-m0aa4b4f0546b-i910bfcf936d3"
VPP4_OVERLAP_RELIEF = "chonk-vpp4-overlap-p2p-mem-relief-m0aa4b4f0546b-i910bfcf936d3"
VPP4_OVERLAP_OWNERS = "chonk-vpp4-overlap-p2p-mem-owners-m0aa4b4f0546b-i910bfcf936d3"
VPP4_OVERLAP_NCCL16 = "chonk-vpp4-overlap-p2p-nccl16ch-m0aa4b4f0546b-i910bfcf936d3"
VPP2_OVERLAP_NCCL16 = "chonk-vpp2-overlap-p2p-nccl16ch-m0aa4b4f0546b-i910bfcf936d3"
# Unprofiled 4-update fits on the VPP2 layout (PROFILE_LAYOUT) with VPP2 time bounds.
# TE hipBLASLt tuning run: job 777546 workload plus online algorithm timing; only its CSVs are kept.
VPP2_GEMM_TUNE = "chonk-vpp2-ovl-gemm-tune-m0aa4b4f0546b-i910bfcf936d3"
# Primus sets a 12 MB HSA kernel-argument pool "to avoid launch stalls"; job 777546 workload plus that setting.
VPP2_KERNARG = "chonk-vpp2-ovl-kernarg12m-m0aa4b4f0546b-i910bfcf936d3"
# GEMM tuning in training: PyTorch TunableOp (torch GEMMs incl. the chunked LM head) and TE hipBLASLt tuning
# over 1000 candidates (TE dense GEMMs); job 777546 workload otherwise. Both save their choices per rank.
VPP2_TUNED = "chonk-vpp2-ovl-tuned-m0aa4b4f0546b-i910bfcf936d3"
# VPP2_CALLS_ROCPROF workload (job 777817) without ROCprof and with --mem-bind=local. Job 777822 showed that this
# sets the preferred-local policy (numa_maps "prefer:N"), not a strict bind. Memory samples, allocator records, per-call
# timing (with the FP8 dispatch token count) and GPU telemetry show placement, headroom and speed.
VPP2_MEMBIND = "chonk-vpp2-bat16-membind-m0aa4b4f0546b-i910bfcf936d3"
# VPP2_MEMBIND (job 777822) on fork commit 804dfd1 (0aa4b4f plus zero-padded FC2 dgrad/wgrad output, because TE's
# blockwise FP8 GEMM is 3-4x slower at width 1920). The new archive keys a new compiler cache, so it starts cold.
VPP2_FC2_PAD = "chonk-vpp2-fc2pad-m804dfd1abd3c-i910bfcf936d3"
FC2_PAD_SOURCE = "804dfd1abd3c61ca0938b099d64f436d3c9bff8b"
FC2_PAD_SNAPSHOT = (
    "d3a578aff9a063e85f9ca46744b9a54bfc6ead72",
    "1e6ab5db94228d41f85944413af47a10356477ba1105d9f88a289a9363ce7fcc",
    "c3836a245cc2104860df1e2d0525a261aec8698b44fac53ed673b97a4dae38f3",
)
# The retained manifest names the original fork. Recreating it from the new recipe
# changes only the repository URL, not the tree or archive.
VPP2_FC2_PAD_REPRO = "chonk-vpp2-fc2pad-repro-777846-m804dfd1abd3c-i910bfcf936d3"
FC2_PAD_REPRO_MANIFEST = "550c8b3d0ca2cb82cee7c24932d7e8f6bba4e76244b36e45c73c5ed55e1bdaa3"
FC2_PAD_REPRO_HOSTS = (
    "nid002920,nid002922,nid002924,nid002926,nid002928,nid002930,nid002932,nid002934,"
    "nid002956,nid002960,nid002962,nid002964,nid002966,nid002968,nid002984,nid002986"
)
FC2_PAD_REPRO_ENV = "85fa22f097bb797fbcae0e2ef9e4eed31765d75b9dcd08a69b3fa628838abc11"
FC2_PAD_REPRO_EXECUTION_PIN = "9bb1c7ff56f5e0ad800c890e96cd720e17a7052ef65c4e96ff2046f69fdf0939"
FC2_QUIET_GENERATION = "46facc48be5c668ecc7c124a580e2e9810776c100b97304ab28d8e919b4a189e"
FC2_QUIET_PAYLOAD = "ba56f6e758c40b7c302c3a580ef57437d34dba61229ab3aff9793598b371b77e"
FC2_QUIET_ARGS = "417f408d3fe7cd07ef7f417a1b8bd8f1d6b0748148fc6ad3bded267d3639524b"
FC2_PRIMUS_LAYER37_ARGS = "9401c9110ca0a7c1f287a1a0a2386af8dafb1527124fe3f69a07562e21345d9e"
FC2_PRIMUS_FORCED_CONTROL_ARGS = "feabac2b8b52d87c33fe44c153846b14b358456d78abf72c5c60de7ee4a1ed2c"
FC2_QUIET_ENV = "c007b4e5747776df138027976e441c52776383dc52c44006dacc6d5d2351ad88"
FC2_QUIET_EXECUTION_PIN = "8bda575fd6ed3de769ef56aeb362d19e5461622c2d05030ba88fa58eeb00a068"
# Compiler cache published by job 777846 for the padded source, and its payload.
FC2_PAD_GENERATION = "8e09f47d5d9d0063d43223f9059fbb288d732f76259e3614b813f6707fae05e1"
FC2_PAD_PAYLOAD = "61d4c244047923488b17cc45f067598b3873f92162c5a0ea2f5d1db23c107027"
# Job 777846 profiled like VPP2_CALLS_ROCPROF (every PP3 rank plus one per other stage, per-call ROCTx ranges),
# starting from the warm padded-source cache.
VPP2_FC2_PAD_ROCPROF = "chonk-vpp2-fc2pad-calls-rocprof-m804dfd1abd3c-i910bfcf936d3"
FC2_PAD_PROFILES = (VPP2_FC2_PAD, VPP2_FC2_PAD_ROCPROF, VPP2_FC2_PAD_REPRO)
MEM_BIND_PROFILES = (VPP2_MEMBIND, *FC2_PAD_PROFILES)
VPP2_FITS = (VPP2_OVERLAP_NCCL16, VPP2_GEMM_TUNE, VPP2_KERNARG, VPP2_TUNED, VPP2_MEMBIND, VPP2_FC2_PAD,
             VPP2_FC2_PAD_REPRO)
# Profiled match of BATCHED_P2P_ROCPROF (job 775429): only overlapped P2P, lazy NCCL and the RCCL cap differ.
VPP2_OVERLAP_ROCPROF = "chonk-vpp2-ovl-nccl16-rocprof-m0aa4b4f0546b-i910bfcf936d3"
# Profiled match of VPP2_OVERLAP_ROCPROF (job 777583) plus active GEMM tuning.
VPP2_TUNED_ROCPROF = "chonk-vpp2-ovl-tuned-rocprof-m0aa4b4f0546b-i910bfcf936d3"
# Profiled match of BATCHED_P2P_ROCPROF (job 775429) that loads the GEMM choices tuned in job 777797; no tuning.
VPP2_BATCHED_TUNED_ROCPROF = "chonk-vpp2-bat-tuned-rocprof-m0aa4b4f0546b-i910bfcf936d3"
# Call-to-call variation on the job 777813 workload: ROCprof on one rank per stage plus every PP3 rank (the EP group
# of the slowest stage) with one ROCTx range per call; every rank records per-call GPU and host times and received
# expert tokens; local rank 0 samples GPU power, clocks and temperatures. RCCL is capped at 16 channels because four
# profiled processes share each PP3 node's RAM.
VPP2_CALLS_ROCPROF = "chonk-vpp2-pp3-calls-rocprof-m0aa4b4f0546b-i910bfcf936d3"
LOADED_TUNING_PROFILES = (VPP2_BATCHED_TUNED_ROCPROF, VPP2_CALLS_ROCPROF, *MEM_BIND_PROFILES)
CALL_TIMER_PROFILES = (VPP2_CALLS_ROCPROF, *MEM_BIND_PROFILES, *COMBINED_PR138_SEEDS)
ROCPROF_PROFILES = (EAGER_ROCPROF, BATCHED_P2P_ROCPROF, VPP4_ROCPROF, VPP2_OVERLAP_ROCPROF, VPP2_TUNED_ROCPROF,
                    VPP2_BATCHED_TUNED_ROCPROF, VPP2_CALLS_ROCPROF, VPP2_FC2_PAD_ROCPROF, FC2_PRIMUS_STAGE_EP)
# ROCprof on every PP3 rank plus one per other stage, with per-call ranges over CALLS_PROFILE_CALLS calls.
CALLS_ROCPROF_PROFILES = (VPP2_CALLS_ROCPROF, VPP2_FC2_PAD_ROCPROF, FC2_PRIMUS_STAGE_EP)
VPP4_FITS = (VPP4_FIT, VPP4_OVERLAP_FIT, VPP4_OVERLAP_WS, VPP4_OVERLAP_STALL, VPP4_OVERLAP_RELIEF,
             VPP4_OVERLAP_OWNERS, VPP4_OVERLAP_NCCL16)
VPP4_PROFILES = (*VPP4_FITS, VPP4_ROCPROF)
WARM_LAYOUT_PROFILES = (*ROCPROF_PROFILES, *VPP4_FITS, *VPP2_FITS)
OVERLAP_P2P_PROFILES = (VPP4_OVERLAP_FIT, VPP4_OVERLAP_WS, VPP4_OVERLAP_STALL, VPP4_OVERLAP_RELIEF,
                        VPP4_OVERLAP_OWNERS, VPP4_OVERLAP_NCCL16, VPP2_OVERLAP_NCCL16, VPP2_OVERLAP_ROCPROF,
                        VPP2_GEMM_TUNE, VPP2_KERNARG, VPP2_TUNED, VPP2_TUNED_ROCPROF)
# Warm layout probes that run the eager-init source without requesting eager NCCL.
LAZY_NCCL_PROFILES = OVERLAP_P2P_PROFILES
STREAM_WORKSPACE_PROFILES = (VPP4_OVERLAP_WS, VPP4_OVERLAP_STALL, VPP4_OVERLAP_RELIEF, VPP4_OVERLAP_OWNERS,
                             VPP4_OVERLAP_NCCL16, VPP2_OVERLAP_NCCL16, VPP2_GEMM_TUNE, VPP2_KERNARG, VPP2_TUNED)
STALL_CAPTURE_PROFILES = (VPP4_OVERLAP_STALL, VPP4_OVERLAP_RELIEF, VPP4_OVERLAP_OWNERS, VPP4_OVERLAP_NCCL16,
                          VPP2_OVERLAP_NCCL16, VPP2_GEMM_TUNE, VPP2_KERNARG, VPP2_TUNED, VPP2_MEMBIND,
                          VPP2_FC2_PAD, VPP2_FC2_PAD_REPRO)
# Verify the historical declarations but leave all library configuration to the runner.
HISTORICAL_EXECUTION_PINS = {
    VPP2_BATCHED_TUNED_ROCPROF: "bd1a1ac842badb98a6f000bf03f5b4122a28f0e6b223af4e7c5befb2b7946878",
    VPP2_MEMBIND: "8803ec29ef6da5667d110aca6e4387fd21c1f4a7b1d65cbcb1dd1f2cc788bddc",
    VPP2_FC2_PAD: "8803ec29ef6da5667d110aca6e4387fd21c1f4a7b1d65cbcb1dd1f2cc788bddc",
    VPP2_CALLS_ROCPROF: "2161e84583155d185499e6789c935f543972066d5d306aeef81cf90a53afa343",
    VPP2_FC2_PAD_ROCPROF: "2161e84583155d185499e6789c935f543972066d5d306aeef81cf90a53afa343",
    VPP2_OVERLAP_NCCL16: "4eb3a85f38c4a71041019d519d44b61640d53df56f93addba1a75d6666fbaf46",
    VPP4_OVERLAP_NCCL16: "4eb3a85f38c4a71041019d519d44b61640d53df56f93addba1a75d6666fbaf46",
    VPP2_GEMM_TUNE: "88508c5a6317298a9b015bff2df88682d7e77865ce09f7d08c04c6eee86e8476",
    VPP2_KERNARG: "cd4ecd0891410877feea9df95a1ed1e290b2d217ab99ed82d3ee1e129ffd3d9e",
    VPP2_OVERLAP_ROCPROF: "b8cad117e3ae7bbd1608c4ffd7b700ebc87e31a7bb83fca125b89ab1b102d67b",
    VPP2_TUNED: "4024bdd02cc3fb67229a657fbdf7b3e184e7a81e64af23f8bd6900130c3cea33",
    VPP2_TUNED_ROCPROF: "20e9a43bbb5fd9e48e5625e1667e9390a81f1db1d5322b20e5b549c57391728e",
    VPP4_OVERLAP_OWNERS: "ab5295e7c8236736e6716fcc88e87144ec8c2723f5f80541a0bc1b4334a626a5",
    VPP4_OVERLAP_RELIEF: "7b4f15794254c8b4e420a54923884459e567ed2f6aaccb024c71fb33f5177b4d",
    VPP4_OVERLAP_STALL: "764e5f05fb5dc9644bc79b541703a6e22ab2344156495feeebed2d2a057a35e1",
}
# PyTorch allocation history and snapshots only on these ranks: PP0 typical, PP0 embedding owner,
# PP1, PP3 LM-head owner. Snapshots are large, so not every rank writes them.
MEMORY_SNAPSHOT_RANKS = (0, 4, 16, 60)
MEMORY_HISTORY_ENTRIES = 200_000
UPDATE_STALL_DUMP_SECS = 900
STALL_CAPTURE_SECS = 90
MEMORY_SAMPLE_SECS = 2
VPP4_LAYOUT = "Ett|tt|tt|tt|ttt|tt|ttt|ttt|tt|ttt|ttt|ttt|ttt|ttt|ttt|tttL"
VPP4_TIME = "02:00:00"
VPP4_TIMEOUT = 6_600
BATCHED_P2P_FLAG = "--no-overlap-p2p-communication"
EAGER_TRAINING_PROFILES = (UPDATE2_EAGER, UPDATE2_EAGER_SEED, UPDATE2_EAGER_COLD, *PERFORMANCE_PROFILES)
PROFILE_LAYOUT = "Etttt|tttt|ttttt|ttttt|tttttt|tttttt|tttttt|ttttttL"
PROFILE_RANKS = (0, 16, 32, 48)
PROFILE_UPDATES = (3, 4)
PROFILE_START_CALL = 33
PROFILE_CALLS = 8
CALLS_PROFILE_RANKS = (0, 16, 32, *range(48, 64))
CALLS_PROFILE_CALLS = 16
TELEMETRY_SECS = 0.25
# Per-card sysfs values sampled for VPP2_CALLS_ROCPROF; files a card lacks are skipped.
TELEMETRY_FILES = ("gpu_busy_percent", "power1_average", "power1_input", "freq1_input", "freq2_input",
                   "temp1_input", "temp2_input", "temp3_input")


def profile_ranks(name):
    """Return the ranks that run under ROCprof for a profiled experiment."""
    return CALLS_PROFILE_RANKS if name in CALLS_ROCPROF_PROFILES else PROFILE_RANKS
PROFILE_STEPS = 4
PROFILE_TIMEOUT = 5_400
PROFILE_TIME = "01:45:00"
PROFILE_CHILD = "APERTUS_CHONK_ROCPROF_CHILD"
PROFILE_ROUTER = [
    "--moe-router-load-balancing-type", "none",
    "--moe-aux-loss-coeff", "0",
    "--moe-router-force-load-balancing",
]
TIMING_ROUTER = [
    "--moe-router-load-balancing-type", "quantile_balancing",
    "--moe-aux-loss-coeff", "0.001",
    "--moe-router-quantile-balancing-method", "histogram",
    "--moe-router-quantile-balancing-ema", "0",
    "--moe-router-quantile-balancing-num-bins", "1000",
]
EAGER_PERFORMANCE_STEPS = 60
EAGER_PERFORMANCE_TIMEOUT = 41_400
EAGER_PERFORMANCE_TIME = "12:00:00"
PERFORMANCE_WINDOWS = ((11, 26), (45, 60))
FC2_UNBATCHED_TIME = "03:00:00"
FC2_UNBATCHED_TIMEOUT = 10_200
UPDATE2_EAGER_FLAG = "--eager-nccl-init"
UPDATE2_EAGER_SOURCE = "0aa4b4f0546bbc7e3231681772ae43871ac6a9dd"
UPDATE2_EAGER_SNAPSHOT = (
    "c02a22a0e560766f4429524ee1acccbaf77c4d3d",
    "c0da5e99c0e8008ab266405399822e209626e4ba044fe9091aecdfee07e0790e",
    "eb8b9b83ee589a78ef6cb4aa3b6967aeabe16848de00f8bf643dc9c36c637e59",
)
# Verified immutable compiler cache published by job 771588.
UPDATE2_EAGER_GENERATION = "c8c6a9da570a0897de638e795da0a4f8bf82fd5a48939b4134a6c30c27562362"
UPDATE2_EAGER_PAYLOAD = "8869f6f633c135f8cc0e9d817bf2d5230eaf3cde09831433d01a8620c082257f"
UPDATE2_REBALANCED_LAYOUT = "Ettt|ttttt|tttttt|ttttt|tttttt|ttttt|tttttt|ttttttL"
UPDATE2_PP0_RELIEF_LAYOUT = "Ettt|ttttt|tttttt|ttttt|ttttt|tttttt|tttttt|ttttttL"
UPDATE2_LAYOUT_OVERRIDES = {
    UPDATE2_REBALANCE: UPDATE2_REBALANCED_LAYOUT,
    UPDATE2_PP0_RELIEF: UPDATE2_PP0_RELIEF_LAYOUT,
    UPDATE2_EAGER: UPDATE2_PP0_RELIEF_LAYOUT,
    UPDATE2_EAGER_SEED: UPDATE2_PP0_RELIEF_LAYOUT,
    UPDATE2_EAGER_COLD: UPDATE2_PP0_RELIEF_LAYOUT,
}
UPDATE2_DIAGNOSTICS = (UPDATE2_TRACE, *UPDATE2_LAYOUT_OVERRIDES)
UPDATE2_MATCHED_HOSTS = (
    "nid002920,nid002922,nid002924,nid002928,nid002930,nid002934,nid002956,nid002960,"
    "nid002962,nid002964,nid002984,nid002986,nid002988,nid002994,nid002996,nid003000"
)
UPDATE2_MATCHED_RESOURCES = "da318622b0bf295f44e42ec5aa585d6d0422a63d62496ab86567cc1966a3ca77"
UPDATE2_TRACE_GENERATION = "dafb8f2fc57cda767df3109ab230e37b549c09895f7eb78b67d3441a36e27b36"
UPDATE2_DETAIL_RANKS = (16, 20, 24, 28, 48, 52, 56, 60, 63)
UPDATE2_DETAIL_LIMIT = 8192
TIMING_SCREEN_STEPS = 4
TIMING_SCREEN_ENV = "b1b0c9e311389c74ea10fb962cd4d5d9da4827fe25e15f4ac2b74ad69e3f50fa"
TIMING_SCREEN_RESOURCES = "0e19c848cdcdc1b646d5b3c5e4998b17a4e0981c6b6c9400797a9ee430987b89"
# Warm repeat of 769842: add only nid002926 to the existing exclusions.
TIMING_WARM_REPEAT_RESOURCES = "6e156709b6944e67beb037657fcd526e96249ee814c9c7586245d43c314e9aca"
SYNC_SAVE_ARGS = ("--save-interval", "1", "--ckpt-staging", "streamed")
SAVE_GLOO_FLAG = "--ckpt-save-metadata-gloo"
SAVE_GLOO_SOURCE = "3dc64dcdc88860f3ca6bd160e526dd38abc7a561"
SAVE_GLOO_TREE = "afca813f7f49023396d93c8dbd6c8c8418b32d32"
SAVE_GLOO_ARCHIVE = "4ed58b1db3fee448092739c8c9863e139ee08a56875904bb2626d2328906d620"
SAVE_GLOO_MANIFEST = "b533549a0081d8986b086fdbd210dcf3df1c7aebb4f5014c15b2de10d4258d2d"
SAVE_LOCAL_SOURCE = "88028be8e535c4e03108cf700b31c3b9a71a4758"
SAVE_LOCAL_TREE = "6770c4312bc15690b8c79206c6044092ca3ac905"
SAVE_LOCAL_ARCHIVE = "b2e62063d0cc0b124a66208373d435b11bfb30b4f2fb8fb9998dd47af20b014c"
SAVE_LOCAL_MANIFEST = "71d3b356ad79812067d969cd9ca78ebee56fd3b63167f4e985eddd8b03025cfc"
SAVE_LOCAL_FLAGS = ("--ckpt-serialize-node-writers", "--ckpt-sync-local-results")
SAVE_GLOO_SCRATCH = "/dev/shm/apa"
SAVE_GLOO_STAGES = ("plan", "write_results", "status")
SYNC_SAVE_STATE = {"model0", "model1", "optimizer", "opt_param_scheduler", "rng_state"}
FULL_LAYOUT = "Ettt|(tttttt|)*2,(ttttt|)*2,(tttttt|)*2,tttttL"
POST_COMBINE_LAYERS = (
    tuple(range(21, 26)),
    (*range(4, 10), *range(26, 32)),
    (*range(10, 16), *range(32, 38)),
    (*range(16, 21), *range(38, 43)),
)
PP1_REPLAY_BASELINE = "20261127T115947Z-c60cbe80"
KDA_MODULE = "fla.ops.kda.chunk_bwd"
KDA_IMAGE_ROOT = Path("/opt/venv/lib/python3.12/site-packages")
KDA_BASELINE_SHA = "069395c9232647f5a4b82fa2dfe7ca077423016d4b641f2696f9d6328dc2e9be"
KDA_RELEASE = {
    "commit": "6c70d55a71e7fb4fca7de990015f6a3046193762",
    "manifest_sha256": "6c383647a70e2c6f0b0fc13f14cd5e0ef6e95ca6d3b34d3e7ecdfdf7e1ba6c1b",
    "path": "fla/ops/kda/chunk_bwd.py",
    "sha256": "79d34bd5711a71e455a6b0346085c9431f5b224a5766ed839468a8902ead0e21",
}
KDA_FROZEN_FILE = Path("/apertus/auxiliary.py")
DRAIN_FIRST_CALL = 259
DRAIN_LAST_CALL = 267
NOTIFY_TRACE = "APERTUS_CHONK_NOTIFY_TRACE"
DEPENDENCY_TRACE = "APERTUS_CHONK_DEPENDENCY_TRACE"
PREFIX_TRACE = "APERTUS_CHONK_PREFIX_TRACE"
P2P_PAIR_TRACE = "APERTUS_CHONK_P2P_PAIR_TRACE"
LATER_P2P_TRACE = "APERTUS_CHONK_LATER_P2P_TRACE"
LATER_PHASE_TRACE = "APERTUS_CHONK_LATER_PHASE_TRACE"
REVERSE_READY_TRACE = "APERTUS_CHONK_REVERSE_READY_TRACE"
STALL_TRACE = "APERTUS_CHONK_STALL_TRACE"
HANDOFF_TRACE = "APERTUS_CHONK_HANDOFF_TRACE"
UCCL_CPU_TIMEOUT = "UCCL_EP_CPU_TIMEOUT_SECS"
STALL_SOURCE = "041c1d753028e4190efb342accb98a6f362ee7dd"
CK_PREWARM = "APERTUS_CHONK_CK_PREWARM"
CK_NODE_VERIFIED = "node-verified"
CK_IMAGE = "910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490"
PRIMUS268_IMAGE = "c6430be1510f190e634ac34add34aa20259ac6b2f82edb5b0d7de668d4e6d868"
IMAGE_PARITY_COMPONENTS = {
    CK_IMAGE: (
        "0.3.1", "52d4184c89deb5631be6dac6a9b1c40896c9e26e",
        "fb347417de0ebbf3b0e87a514fa7896f9dd2eaa23b72fb7ba7f86cd7fed18d89",
        "4baa5ce460e9d5b0bd54ac95e446b65f129240642941e3c23d74ca2511e6300f",
    ),
    PRIMUS268_IMAGE: (
        "0.4.0", "fdfd78fc3fc94600e11f992a6e189fd589bc4849",
        "b8937437b0fcf0c5674b12a71b4ed15b87a558627ab1e4c070e4ed19058bd438",
        "7aff70ec81f7d0727aca7b461130c5400b02d00db12bf9ddd2d7e4f20560637d",
    ),
}
CK_STEM = ("fmha_bwd_d128_bf16_batch_b16x128x128x16x128x16x32x128x128_r1x4x1_r4x1x1_"
           "r1x4x1_w16x16x32_w16x16x16_o1_maxq0_npad_nbias_ndbias_mask_ndropout_ndeterministic_ntrload_gfx9")
CK_OBJECT = CK_STEM + ".so.40ee1ee0"
CK_BYTES = 114880
CK_PACKAGE = Path("/opt/venv/lib/python3.12/site-packages/transformer_engine")
CK_CONSUMER = CK_PACKAGE / "pytorch/attention/dot_product_attention/dot_product_attention.py"
CK_BUILDER_SHA = "7e9906204c933e1abbc3ac0564f003c1c77b65a80d8cf3ecade1759facdbec8f"
CK_VENDOR = ("2.14.0+rocm10.1.0", "7.16.26385")
CK_BACKENDS = dict(fused_attention_backend="NVTE_Fused_Attn_Backend.NVTE_CK",
                   use_fused_attention="1", use_flash_attention="False", use_unfused_attention="False")
CK_TENSORS = ("output", "dq", "dk", "dv")
CK_NORMS = (369.9413757324219, 331.6982727050781, 333.5680847167969, 369.4879150390625)
CK_NODE_TIMEOUT = 240
PAIR_SENDERS = range(32, 48)
PAIR_SAMPLE_SECONDS, PAIR_MAX_SAMPLES = 5, 96
PAIR_SENDER_MARKERS = (
    "sender_call_entry", "sender_backward_receive_before", "sender_backward_receive_after",
    "sender_forward_chunk_wait_before", "sender_forward_chunk_wait_after", "sender_isend_ready",
)
NOTIFY_CALL = 8
NOTIFY_MARKERS = ("producer", "prior_uccl", "layout")
# Each tuple supplies direction, source/target stage and native post/wait contexts.
LATER_EDGES = {
    "f9": ("forward", 1, 2, (10, 9, 0), (9, 8, 1), (10, 9, 2)),
    "f8": ("forward", 2, 3, (9, 8, 1), (8, 7, 2), (9, 8, 3)),
    "b2": ("backward", 3, 2, (8, 7, 2), (9, 8, 1), (10, 9, 2)),
}
LATER_TARGETS = {2: (10, 9, 2), 3: (9, 8, 3)}
LATER_SENDER_CALL = LATER_EDGES["f9"][3]
CALL8_SENDER = (8, 7, 0)
SENDER_CALLBACKS = ("pre_forward", "pre_backward", "post_forward", "post_backward")
SENDER_COMPILE_LIMIT = 64
SENDER_SLOW_NODE_LIMIT = 32
SENDER_SLOW_NODE_NS = 250_000_000
READY_WAIT_MARKERS = ("backward0:before", "backward0:after")
READY_DGRAD_MARKERS = ("fc2_dgrad:before", "fc2_dgrad:after")
PREFIX_BOUNDARIES = ("forward_batch_plan", "loss_backward", "forward_receive_callback")
DEPENDENCY_NODES = (
    "pre_process forward", "post_process backward", "moe_post_combine backward",
    "moe_combine backward", "attn forward", "moe_pre_dispatch forward",
    "mlp backward", "moe_post_dispatch backward", "moe_dispatch forward",
)


def head_chunk_size(argv):
    """Accept only the traced dense reference or the separately qualified token cap."""
    if sum(arg.split("=", 1)[0] == HEAD_FLAG for arg in argv) > 1:
        raise ValueError("duplicate LM head chunk size in diagnostic inputs")
    value = option(argv, HEAD_FLAG, "0")
    if value not in ("0", str(HEAD_CHUNK)):
        raise ValueError("unexpected LM head chunk size in diagnostic inputs")
    return int(value)


def verify_head_trace(rows, chunk):
    """Prove the initial loss actually used the declared full-vocabulary tiling."""
    chunk = chunk or SEQ * MBS
    logits = {"ce_enter": ("torch.bfloat16", 2), "ce_fp32_logits_exit": ("torch.float32", 4)}
    tile = ["ce_enter", "ce_fp32_logits_exit", "ce_exit"]
    expected = ["output_head_enter", *(tile * (SEQ * MBS // chunk)), "output_head_exit"]
    traced = set(expected)
    first = [row for row in rows if row.get("call") == FIRST_HEAD_CALL and row["event"] in traced]
    if [row["event"] for row in first] != expected:
        raise ValueError("unexpected first LM-head tile count or boundary order")
    if any(row.get("forward") != FIRST_HEAD_CALL - 1 or "backward" not in row
           or row["backward"] is not None for row in first):
        raise ValueError("first LM-head chunks did not run at the forward-only warmup boundary")
    for row in first:
        event = row["event"]
        if event in logits:
            dtype, item_bytes = logits[event]
            if (row.get("shape") != [chunk // MBS, MBS, HEAD_VOCAB] or row.get("dtype") != dtype
                    or row.get("bytes") != chunk * HEAD_VOCAB * item_bytes):
                raise ValueError(f"incorrectly sized or typed LM-head evidence: {event}")


def verify_effective_head(args, config, chunk):
    """Match the native CLI and model config to the invocation; older dense source has no field."""
    effective = tuple(getattr(obj, "lm_head_token_chunk_size", 0) for obj in (args, config))
    if any(type(size) is not int or size != chunk for size in effective):
        raise ValueError(f"expected LM-head chunk size {chunk}; got args/config {effective}")
    if chunk and any(not obj.cross_entropy_loss_fusion or obj.cross_entropy_fusion_impl != "native"
                     for obj in (args, config)):
        raise ValueError("chunked LM head requires the native fused CE")


def replay_requested(argv):
    """Read the opt-in replay flag, preserving the older stored-operand recipe."""
    flags = [arg for arg in argv if arg.split("=", 1)[0] == REPLAY_FLAG]
    if flags not in ([], [REPLAY_FLAG]):
        raise ValueError("unexpected FC1 replay flag in diagnostic inputs")
    return bool(flags)


def verify_effective_replay(args, config, replay):
    """Match the native CLI and transformer config, including old pins with no field."""
    if any(getattr(obj, REPLAY_FIELD, False) is not replay for obj in (args, config)):
        raise ValueError(f"unexpected effective FC1 replay setting (requested {replay})")


def diagnostic_depth(argv, chunk, replay, reduced_drain=False):
    """Admit only the full model or one of the two exact reduced-depth recipes."""
    value = option(argv, "--num-layers", "42")
    if value == "42" and not reduced_drain:
        return 42
    expected_memory = (HEAD_CHUNK, True) if reduced_drain else (0, False)
    if (value != str(REDUCED_LAYERS) or (chunk, replay) != expected_memory
            or any(option(argv, flag) != expected for flag, expected in (
                ("--pipeline-model-parallel-layout", REDUCED_LAYOUT),
                ("--linear-attention-freq", REDUCED_KDA), ("--moe-layer-freq", REDUCED_MOE)))):
        raise ValueError("unexpected reduced diagnostic depth, topology, or memory options")
    return REDUCED_LAYERS


def verify_reduced_model(args, cfg):
    """Check the parsed layer masks, layout, and native loss on every rank."""
    for obj in (args, cfg):
        if (obj.linear_attention_freq != [1, 1, 1, 0] * 6
                or obj.moe_layer_freq != [0] * 3 + [1] * 21
                or str(obj.pipeline_model_parallel_layout) != REDUCED_LAYOUT
                or not obj.cross_entropy_loss_fusion or obj.cross_entropy_fusion_impl != "native"):
            raise ValueError("unexpected effective reduced-model layout, masks, or loss")


def verify_replay_trace(rows, rank):
    """Require one observed replay on every rank and forward warmup clearance on PP rank 1."""
    observed = [row for row in rows if row["event"] in ("fc1_replay_enter", "fc1_replay_exit")]
    if ([row["event"] for row in observed] != ["fc1_replay_enter", "fc1_replay_exit"]
            or any(observed[0].get(k) != observed[1].get(k) for k in ("call", "forward", "backward"))
            or type(observed[0].get("call")) is not int or observed[0]["call"] < 1
            or type(observed[0].get("backward")) is not int or observed[0]["backward"] < 0):
        raise ValueError(f"rank {rank} missing FC1 replay in backward")
    if rank in PRESSURE_RANKS:
        if not any(row["event"] == "schedule_exit" and row.get("call") == PRESSURE_CALL
                   and row.get("forward") == PRESSURE_CALL - 1
                   and "backward" in row and row["backward"] is None for row in rows):
            raise ValueError(f"rank {rank} did not clear forward warmup call {PRESSURE_CALL}")
        if observed[0]["call"] <= PRESSURE_CALL:
            raise ValueError(f"rank {rank} replay occurred before warmup finished")


def notify_trace_requested(environment, layers, chunk, replay, reduced_drain=False):
    """Allow dispatch markers only for the reviewed mitigated recipes."""
    flag = environment.get(NOTIFY_TRACE, "0")
    if flag not in ("0", "1") or (flag == "1" and (
            layers != (REDUCED_LAYERS if reduced_drain else 42) or chunk != HEAD_CHUNK or not replay)):
        raise ValueError("unexpected dispatch notification trace recipe")
    return flag == "1"


def dependency_trace_requested(environment, notify_trace):
    """Require the existing three-marker dispatch trace as the control."""
    flag = environment.get(DEPENDENCY_TRACE, "0")
    if flag not in ("0", "1") or (flag == "1" and not notify_trace):
        raise ValueError("dependency trace requires the full-size notification trace")
    return flag == "1"


def prefix_trace_requested(environment, dependency_trace):
    """Extend the dependency trace only for its already-qualified input shape."""
    flag = environment.get(PREFIX_TRACE, "0")
    if flag not in ("0", "1") or (flag == "1" and not dependency_trace):
        raise ValueError("prefix trace requires the call-8 dependency trace")
    return flag == "1"


def pair_trace_requested(environment, prefix_trace):
    """Use the matched-pair observer only on the full prefix diagnostic."""
    flag = environment.get(P2P_PAIR_TRACE, "0")
    if flag not in ("0", "1") or (flag == "1" and not prefix_trace):
        raise ValueError("P2P pair trace requires the call-8 prefix trace")
    return flag == "1"


def ck_prewarm_requested(environment, pair_trace):
    """Keep this prewarm specific to the reviewed full-layout diagnostic."""
    flag = environment.get(CK_PREWARM, "0")
    if flag not in ("0", CK_NODE_VERIFIED) or (flag == CK_NODE_VERIFIED and not pair_trace):
        raise ValueError("node-verified CK prewarm requires the matched full-layout P2P trace")
    return flag == CK_NODE_VERIFIED


def later_trace_requested(environment, ck_prewarm):
    """Keep later-call capture specific to the node-verified full-layout retest."""
    flag = environment.get(LATER_P2P_TRACE, "0")
    if flag not in ("0", "1") or (flag == "1" and not ck_prewarm):
        raise ValueError("later P2P trace requires node-verified CK prewarm")
    return flag == "1"


def later_phase_requested(environment, later_trace):
    """Only extend the reviewed later P2P capture, never the workload itself."""
    flag = environment.get(LATER_PHASE_TRACE, "0")
    if flag not in ("0", "1") or (flag == "1" and not later_trace):
        raise ValueError("later phase trace requires the matched later P2P trace")
    return flag == "1"


def reverse_ready_requested(environment, later_phase):
    """Use this trace only atop the complete reviewed later-phase observer."""
    flag = environment.get(REVERSE_READY_TRACE, "0")
    if flag not in ("0", "1") or (flag == "1" and not later_phase):
        raise ValueError("reverse-ready trace requires the later-phase diagnostic")
    return flag == "1"


def stall_trace_requested(environment, reverse_ready):
    """Keep the stall observer on the reviewed full-layout trace and source path."""
    flag = environment.get(STALL_TRACE, "0")
    if flag not in ("0", "1") or (flag == "1" and not reverse_ready):
        raise ValueError("stall trace requires the reverse-readiness diagnostic")
    return flag == "1"


def handoff_trace_requested(environment, stall_trace):
    flag = environment.get(HANDOFF_TRACE, "0")
    if flag not in ("0", "1") or (flag == "1" and not stall_trace):
        raise ValueError("handoff trace requires the full-layout stall diagnostic")
    return flag == "1"


def extended_timeout_requested(environment, handoff_trace):
    """Enable timed snapshots only for the one reviewed 600-second diagnostic."""
    timeout = environment.get(UCCL_CPU_TIMEOUT)
    if timeout is not None and (timeout != "600" or not handoff_trace):
        raise ValueError("600-second UCCL host timeout requires the full-layout handoff diagnostic")
    return timeout is not None


def reduced_drain_requested(environment):
    """Require the original extended-timeout trace chain for the depth control."""
    flag = environment.get(REDUCED_DRAIN_TRACE, "0")
    if flag not in ("0", "1") or (flag == "1" and environment.get(UCCL_CPU_TIMEOUT) != "600"):
        raise ValueError("reduced drain control requires the 600-second UCCL host timeout")
    return flag == "1"


def ck_training_mapping_required(rank, reduced_drain):
    """PP0 owns layers 1–3 and 13–15 in the depth control, all of them KDA."""
    return not reduced_drain or rank >= 16


def observe_ck_object(path):
    """Report rejected size/ELF/digest evidence without following nonregular files."""
    info = path.lstat()
    record = dict(key=path.name, bytes=info.st_size, regular=stat.S_ISREG(info.st_mode))
    if record["regular"]:
        with path.open("rb") as stream:
            record["elf"] = stream.read(4) == b"\x7fELF"
        record["sha256"] = sha256(path)
    return record


def ck_artifact(record):
    """Admit the exact key and qualified size, not a universal digest."""
    if (record.get("key") != CK_OBJECT or record.get("regular") is not True
            or record.get("elf") is not True or record.get("bytes") != CK_BYTES
            or not re.fullmatch(r"[a-f0-9]{64}", record.get("sha256", ""))):
        raise ValueError(f"invalid native CK artifact: {record}")
    return {k: record[k] for k in ("key", "bytes", "sha256")}


def ck_file_identity(path):
    """Retain inode and mutation identity independently of the digest."""
    info = path.lstat()
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns


def verify_ck_object(path, expected):
    """Verify this particular node's bytes and return the unchanged file identity."""
    before = ck_file_identity(path)
    if ck_artifact(observe_ck_object(path)) != expected or ck_file_identity(path) != before:
        raise ValueError(f"CK object differs from the qualified node artifact: {path}")
    return before


def ck_executable_mapping(path, identity, maps):
    """Reject a same-name replacement or deleted mapping."""
    dev, inode, *_ = identity
    device = os.major(dev), os.minor(dev)
    for line in maps.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5] == str(path) and "x" in fields[1]:
            if int(fields[4]) == inode and tuple(int(n, 16) for n in fields[3].split(":")) == device:
                return True
    return False


def install_ck_object(source, target, expected):
    """Verify the node-local source and copy without replacing any cache object."""
    source_identity = verify_ck_object(source, expected)
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as original, target.open("xb") as copy:
        shutil.copyfileobj(original, copy)
    target.chmod(0o444)
    if verify_ck_object(source, expected) != source_identity:
        raise ValueError("qualified CK source changed during copy")
    return verify_ck_object(target, expected)


def ck_prewarm_worker(report):
    """Run the component-qualified native TE B2/S4096 fixture in a fresh process."""
    from apertus_amd.runtime import preserve_affinity, require_affinity

    record = dict(status="failed", pid=os.getpid(), pgid=os.getpgrp(), hostname=socket.gethostname())
    try:
        record["builder_sha256"] = sha256(CK_PACKAGE / "lib/ck_jit/ck_jit_compile.sh")
        if record["builder_sha256"] != CK_BUILDER_SHA:
            raise ValueError("CK build script differs from the component fixture")
        with preserve_affinity(record.setdefault("affinity", {})) as affinity:
            import torch

            record.update(torch=torch.__version__, hip=torch.version.hip, visible_gpus=torch.cuda.device_count())
            if ((record["torch"], record["hip"]) != CK_VENDOR or record["visible_gpus"] != 4
                    or os.environ["LOCAL_RANK"] != "0"):
                raise ValueError("CK worker requires the qualified Torch/HIP and four visible GPUs on local rank zero")
            torch.cuda.set_device(0)
            record["target"] = torch.cuda.get_device_properties(0).gcnArchName
            if record["target"].split(":")[0] != "gfx942":
                raise ValueError("CK worker requires gfx942")
            module = importlib.import_module(
                "transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention")
            record["te_consumer"] = str(Path(module.__file__).resolve())
        require_affinity(affinity, "CK worker")
        if len(affinity) != 48 or record["te_consumer"] != str(CK_CONSUMER):
            raise ValueError("CK worker CPU binding or TE consumer differs from qualification")
        rng = torch.Generator(device="cuda").manual_seed(123)
        values = [torch.randn((SEQ, MBS, n, 128), device="cuda", dtype=torch.bfloat16, generator=rng)
                  .requires_grad_() for n in (28, 7, 7)]
        grad = torch.randn((SEQ, MBS, 3584), device="cuda", dtype=torch.bfloat16, generator=rng)
        model = module.DotProductAttention(28, 128, num_gqa_groups=7, attention_dropout=0.0,
                                          qkv_format="sbhd", attn_mask_type="causal", tp_size=1).train()
        if model.deterministic:
            raise ValueError("unexpected deterministic CK worker route")
        torch.cuda.synchronize()
        out = model(*values)
        torch.cuda.synchronize()
        record["backends"] = {k: str(module._attention_backends[k]) for k in CK_BACKENDS}
        if tuple(out.shape) != tuple(grad.shape) or out.dtype != torch.bfloat16 or record["backends"] != CK_BACKENDS:
            raise ValueError("unexpected CK output or backend")
        start = monotonic()
        out.backward(grad)
        torch.cuda.synchronize()
        record["backward_seconds"] = monotonic() - start
        tensors = [out, *(x.grad for x in values)]
        shapes = [grad.shape, *(x.shape for x in values)]
        valid = [t is not None and t.shape == shape and t.dtype == torch.bfloat16 and t.isfinite().all().item()
                 for t, shape in zip(tensors, shapes)]
        norms = [float(t.float().norm().item()) if ok else None for t, ok in zip(tensors, valid)]
        record.update(finite_bf16=dict(zip(CK_TENSORS, valid)),
                      norms=[n if n is not None and math.isfinite(n) else None for n in norms])
        target = Path(os.environ["XDG_CACHE_HOME"]) / "te_ck_jit" / CK_OBJECT
        identity = ck_file_identity(target)
        record["observed_object"] = observe_ck_object(target)
        record["mapped"] = ck_executable_mapping(target, identity, Path("/proc/self/maps").read_text())
        if ck_file_identity(target) != identity:
            raise ValueError("CK object changed while worker checked its mapping")
        require_affinity(affinity, "CK worker completion")
        verify_ck_worker(record, ck_artifact(record["observed_object"]))
        record["status"] = "passed"
    except BaseException as error:
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_json(report, record)


def verify_ck_worker(record, expected):
    """Require the component-qualified route, mapping, and output/gradient norms."""
    if (record["visible_gpus"] != 4 or record["target"].split(":")[0] != "gfx942"
            or (record["torch"], record["hip"]) != CK_VENDOR or record["builder_sha256"] != CK_BUILDER_SHA
            or record["te_consumer"] != str(CK_CONSUMER) or record["backends"] != CK_BACKENDS
            or record["mapped"] is not True or ck_artifact(record["observed_object"]) != expected
            or record["finite_bf16"] != dict.fromkeys(CK_TENSORS, True)
            or len(record["norms"]) != len(CK_NORMS)
            or any(type(n) not in (int, float) or not math.isclose(n, ref, rel_tol=0.005)
                   for n, ref in zip(record["norms"], CK_NORMS))):
        raise ValueError("CK worker differs from the native component qualification")


def ck_builder_quiescent():
    """Confirm no descendant compiler survives in this rank's training PGID."""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if int(fields[2]) == os.getpgrp() and fields[0] not in ("Z", "X"):
            return False
    return True


def ck_worker_phase(cache_root, output, node, phase, deadline, phase_evidence):
    """Run one fresh native worker and inspect its object only after quiescence."""
    env = dict(os.environ)
    for name, relative in CACHE_PATHS.items():
        path = cache_root / relative
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    target = cache_root / "xdg/te_ck_jit" / CK_OBJECT
    log = output / f"ck-prewarm-node-{node}-{phase}.log"
    report = output / f"ck-prewarm-node-{node}-{phase}.json"
    phase_evidence.update(log=log.name, report=report.name, object_path=str(target))
    try:
        with log.open("x") as stream:
            timeout = deadline - monotonic()
            if timeout <= 0:
                raise TimeoutError("node CK prewarm deadline exhausted")
            subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "ck-prewarm-worker", str(report)],
                           stdout=stream, stderr=subprocess.STDOUT, env=env, timeout=timeout, check=True)
    finally:
        phase_evidence["quiescent"] = ck_builder_quiescent()
        if not phase_evidence["quiescent"]:
            raise ValueError(f"CK {phase} descendants remain")
        try:
            phase_evidence["observed_object"] = observe_ck_object(target)
        except OSError as error:
            phase_evidence["observation_error"] = str(error)
    worker = json.loads(report.read_text())
    expected = ck_artifact(phase_evidence["observed_object"])
    if (worker["status"] != "passed" or worker["pgid"] != os.getpgrp()
            or worker["hostname"] != socket.gethostname()):
        raise ValueError(f"CK {phase} did not pass in the owned local process group")
    verify_ck_worker(worker, expected)
    return worker, log.read_text(errors="replace"), expected


def require_ck_cold_compile(log, source):
    """Reject unproven cold objects before making even the verification copy."""
    lines = log.splitlines()
    if (lines.count(f"[CK-JIT] JIT-compiling blob: {CK_STEM}.cpp") != 1
            or f"[CK-JIT-BUILD] SUCCESS: {source}" not in lines):
        raise ValueError("missing exact CK cold-build success evidence")


def verify_ck_pair(cold, warm, cold_log, warm_log, source, expected):
    """Gate handoff on exact cold compilation and fresh-process reuse of the verified copy."""
    verify_ck_worker(cold, expected)
    verify_ck_worker(warm, expected)
    require_ck_cold_compile(cold_log, source)
    if (cold["status"] != "passed" or warm["status"] != "passed"
            or cold["pid"] == warm["pid"] or cold["pgid"] != warm["pgid"] or cold["hostname"] != warm["hostname"]
            or "[CK-JIT] JIT-compiling" in warm_log or "[CK-JIT-BUILD]" in warm_log
            or any(not math.isclose(a, b, rel_tol=0.005) for a, b in zip(cold["norms"], warm["norms"]))):
        raise ValueError("CK node build did not pass cold-build and fresh-process reuse gates")


def qualify_ck_node(build, output, node):
    """Build once, verify one warm copy, and retain node evidence before any handoff."""
    start = monotonic()
    deadline = start + CK_NODE_TIMEOUT
    report_path = output / f"ck-prewarm-node-{node}.json"
    report = dict(status="failed", node=node, hostname=socket.gethostname(), cold={})
    source = build / "cold/xdg/te_ck_jit" / CK_OBJECT
    target = build / "warm/xdg/te_ck_jit" / CK_OBJECT
    try:
        build.mkdir()
        cold, cold_log, expected = ck_worker_phase(build / "cold", output, node, "cold", deadline, report["cold"])
        require_ck_cold_compile(cold_log, source)
        source_identity = verify_ck_object(source, expected)
        before = install_ck_object(source, target, expected)
        report["warm"] = {}
        write_json(report_path, report)
        warm, warm_log, actual = ck_worker_phase(build / "warm", output, node, "warm", deadline, report["warm"])
        if (actual != expected or verify_ck_object(target, expected) != before
                or verify_ck_object(source, expected) != source_identity):
            raise ValueError("CK node object changed across warm verification")
        verify_ck_pair(cold, warm, cold_log, warm_log, source, expected)
        if monotonic() >= deadline:
            raise TimeoutError("node CK prewarm deadline exhausted")
        report.update(status="passed", artifact=expected, seconds=monotonic() - start)
        return ck_handoff(report, node)
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(report_path, report)


def ck_handoff(report, node):
    """Bind the two qualified identities to their originating node."""
    if (report.get("status") != "passed" or report.get("node") != node
            or not report.get("hostname") or not 0 < report["seconds"] <= CK_NODE_TIMEOUT
            or any(report[phase]["quiescent"] is not True
                   or ck_artifact(report[phase]["observed_object"]) != report["artifact"] for phase in ("cold", "warm"))):
        raise ValueError(f"node {node} missing a qualified CK handoff")
    return dict(node=node, hostname=report["hostname"], **report["artifact"])


def ck_rank_seed(handoff, rank):
    """Select only the artifact from the rank's own block-placed node."""
    if handoff["node"] != rank // 4:
        raise ValueError(f"rank {rank} received a CK handoff from the wrong node")
    return dict(rank=rank, node=handoff["node"], key=handoff["key"], bytes=handoff["bytes"], sha256=handoff["sha256"])


def verify_ck_handoffs(handoffs):
    """Validate all node identities without requiring identical bytes across nodes."""
    if len(handoffs) != WORLD // 4 or len({row["hostname"] for row in handoffs}) != WORLD // 4:
        raise ValueError("unexpected CK node handoff count or host placement")
    for node, row in enumerate(handoffs):
        artifact = ck_artifact({**row, "elf": True, "regular": True})
        if not row["hostname"] or row != dict(node=node, hostname=row["hostname"], **artifact):
            raise ValueError(f"invalid CK handoff for node {node}")


def timing_child_timeout(name):
    """Return the pinned child-process budget for a timing probe."""
    if name in VPP4_PROFILES:
        return VPP4_TIMEOUT
    if name in (*ROCPROF_PROFILES, *VPP2_FITS, *FC2_COLD_SCREENS):
        return PROFILE_TIMEOUT
    if name in (FC2_UNBATCHED, *FC2_PRIMUS_FORCED_PROFILES):
        return FC2_UNBATCHED_TIMEOUT
    if name in PERFORMANCE_PROFILES:
        return EAGER_PERFORMANCE_TIMEOUT
    return 2700


def verify_ck_prewarm_inputs(settings, rank, env):
    """Check the frozen CK profile and the rank-private scratch path."""
    local = int(env["LOCAL_RANK"])
    xdg = Path(env["XDG_CACHE_HOME"])
    scratch = "/dev/shm/apertus-amd"
    if settings["source"]["commit"] in (SAVE_GLOO_SOURCE, SAVE_LOCAL_SOURCE):
        if not post_combine_profile(settings):
            raise ValueError("unexpected full-layout CK prewarm inputs")
        scratch = SAVE_GLOO_SCRATCH
    name = settings.get("experiment")
    # Warm layout probes use the pinned image directly from the immutable registry.
    ck_image_ok = (fc2_quiet_performance_profile(settings) if name in (FC2_IMAGE_PARITY, *FC2_PRIMUS_PROFILES)
                   else settings["image"]["sha256"] == CK_IMAGE)
    if (not ck_image_ok
            or (name not in (*WARM_LAYOUT_PROFILES, *COMBINED_PR138_PROFILES) and not settings.get("registry_image_path"))
            or settings["scratch_root"] != scratch
            or (settings["cache"]["mode"] != "cold" and not timing_screen_profile(settings))
            or settings["procedure"]["timeout"] != timing_child_timeout(name)
             or settings["cache"]["timeout"] != 300
            or settings["resources"]["nodes"] != WORLD // 4 or settings["resources"]["gpus_per_node"] != 4
            or rank % 4 != local or rank // 4 != int(env["SLURM_NODEID"])
            or xdg.name != "xdg" or xdg.parent.name != f"cache-{rank}"
            or not xdg.resolve().is_relative_to(scratch)):
        raise ValueError("unexpected full-layout CK prewarm inputs")
    return local, xdg


def prewarm_ck(output, rank, emit):
    """Build once per node, seed one private object per rank, then gate training."""
    from apertus_amd.runtime import exchange, wait

    settings = json.loads((output.parent / "resolved.json").read_text())
    local, xdg = verify_ck_prewarm_inputs(settings, rank, os.environ)
    node = rank // 4
    build = xdg.parent.parent / "ck-prewarm"
    source = build / "cold/xdg/te_ck_jit" / CK_OBJECT
    session = output / ".runtime"
    ready = [session / f"ck-prewarm-ready-{n}.json" for n in range(WORLD // 4)]
    timeout = settings["cache"]["timeout"]
    if local == 0:
        emit("ck_prewarm_build_enter", node=node)
        record = qualify_ck_node(build, output, node)
        write_json(ready[node], record)
        emit("ck_prewarm_build_exit", **record)
    handoffs = wait(ready, session, timeout)
    verify_ck_handoffs(handoffs)
    if (settings["experiment"] in (FC2_UNBATCHED, *FC2_COLD_SCREENS, FC2_PRIMUS_PERF, *FC2_PRIMUS_FORCED_PROFILES)
            and settings["experiment"] not in COMBINED_PR138_PROFILES):
        # The ordered node receipts from job 789768 and block placement pin each PP rank's host.
        if [row["hostname"].split(".", 1)[0] for row in handoffs] != FC2_PAD_REPRO_HOSTS.split(","):
            raise ValueError("P2P screen rank placement differs from job 789768")
    own = handoffs[node]
    if own["hostname"] != socket.gethostname():
        raise ValueError("CK source is not on this rank's node")
    rank_seed = ck_rank_seed(own, rank)
    artifact = {k: own[k] for k in ("key", "bytes", "sha256")}
    target = xdg / "te_ck_jit" / CK_OBJECT
    identity = install_ck_object(source, target, artifact)
    records = exchange(session, "ck-prewarm-rank", rank, WORLD, rank_seed, timeout)
    if records != [ck_rank_seed(handoffs[r // 4], r) for r in range(WORLD)]:
        raise ValueError("invalid CK rank handoff")
    fields = {k: v for k, v in rank_seed.items() if k != "rank"}
    emit("ck_prewarm_seed_verified", **fields)
    return target, identity, artifact, fields


def verify_ck_training(seed, emit=None, maps=None):
    """Require the actual training process to load the unchanged private seed."""
    target, identity, artifact, fields = seed
    if maps is None:
        maps = Path("/proc/self/maps").read_text()
    if verify_ck_object(target, artifact) != identity or not ck_executable_mapping(target, identity, maps):
        raise ValueError("training did not reuse the unchanged qualified CK object")
    if emit is not None:
        emit("ck_prewarm_training_mapped", **fields)


def verify_ck_rank(rows, log_text, rank, handoff, require_mapping=True):
    """Require a private seed, plus actual reuse on ranks that run CK attention."""
    names = ("ck_prewarm_seed_verified", "ck_prewarm_training_mapped")
    seed = ck_rank_seed(handoff, rank)
    expected = [dict(event=name, **seed) for name in (names if require_mapping else names[:1])]
    actual = [{k: r.get(k) for k in ("event", *seed)} for r in rows if r["event"] in names]
    if actual != expected or f"JIT-compiling blob: {CK_STEM}.cpp" in log_text:
        raise ValueError(f"rank {rank} missing unchanged CK prewarm evidence or rebuilt the seed")


class P2PPairTrace:
    """Observe one native P2P pair without replacing its operations or Work handles."""

    def __init__(self, cuda, emit, active, rank, get_comm_stream, dependencies):
        self.cuda, self.emit, self.active = cuda, emit, active
        self.sender = rank in PAIR_SENDERS
        self.peer = rank + 16 if self.sender else rank - 16
        self.get_comm_stream = get_comm_stream
        self.dependencies = dependencies
        self.active_post, self.active_wait = False, False
        self.posted = False
        self.stop = ThreadEvent()
        self.lock = Lock()
        self.events = {}

    def at(self, call, forward, backward):
        context = self.active()
        return context is not None and (context["call"], context["forward"], context["backward"]) == (
            call, forward, backward)

    def log(self, event, **detail):
        self.emit(event, **self.active(), peer=self.peer, **detail)

    def mark_sender(self, name):
        stream = self.cuda.current_stream()
        try:
            event = self.cuda.Event(enable_timing=False)
            event.record(stream)
        except (RuntimeError, OSError) as error:
            self.log("p2p_pair_record_error", marker=name, error=str(error))
            return
        with self.lock:
            self.events[name] = (str(stream.cuda_stream), event)

    def sample(self, count, context):
        with self.lock:
            events, posted = list(self.events.items()), self.posted
        markers, errors = {}, {}
        for name, (stream, event) in reversed(events):
            try:
                state = event.query()
            except (RuntimeError, OSError) as error:
                state = None
                errors[name] = str(error)
            markers[name] = dict(stream=stream, complete=state)
        if not self.stop.is_set():
            self.emit("p2p_pair_sender_sample", **context, peer=self.peer, sample=count, posted=posted,
                      markers=markers, query_errors=errors)
        return posted and bool(markers) and all(m["complete"] is True for m in markers.values())

    def begin(self):
        if not self.sender or not self.at(8, 7, 0):
            return
        self.mark_sender("sender_call_entry")
        context = dict(self.active())
        device = self.cuda.current_device()

        def observe():
            try:
                with self.cuda.device(device):
                    for count in range(1, PAIR_MAX_SAMPLES + 1):
                        if self.stop.wait(PAIR_SAMPLE_SECONDS) or self.sample(count, context):
                            return
            except (RuntimeError, OSError) as error:
                self.emit("p2p_pair_sampler_error", **context, peer=self.peer, error=str(error))

        Thread(target=observe, name="chonk-p2p-observer", daemon=True).start()

    def wrap_backward_step(self, original):
        @wraps(original)
        def step(*args, **kwargs):
            callback = kwargs.get("pre_backward")
            if self.at(8, 7, 0) and callback is not None:
                @wraps(callback)
                def pre_backward(*a, **kw):
                    self.mark_sender("sender_backward_receive_before")
                    result = callback(*a, **kw)
                    self.mark_sender("sender_backward_receive_after")
                    return result
                kwargs["pre_backward"] = pre_backward
            return original(*args, **kwargs)
        return step

    def wrap_chunk_wait(self, original):
        @wraps(original)
        def wait(plan):
            if not self.at(8, 7, 0) or self.cuda.current_stream() != self.get_comm_stream():
                return original(plan)
            self.mark_sender("sender_forward_chunk_wait_before")
            result = original(plan)
            self.mark_sender("sender_forward_chunk_wait_after")
            return result
        return wait

    def wrap_forward_post(self, original):
        @wraps(original)
        def post(*args, **kwargs):
            if not (self.at(8, 7, 0) if self.sender else self.at(7, 6, 1)):
                return original(*args, **kwargs)
            self.active_post = True
            try:
                return original(*args, **kwargs)
            finally:
                self.active_post = False
        return post

    def wrap_native_post(self, original):
        @wraps(original)
        def post(*args, **kwargs):
            peer = kwargs.get("dst" if self.sender else "src")
            if not self.active_post or peer != self.peer:
                return original(*args, **kwargs)
            operation = "isend" if self.sender else "irecv"
            tensor = kwargs["tensor"]
            if self.sender:
                self.mark_sender("sender_isend_ready")
            self.log("p2p_pair_post_enter", operation=operation, shape=list(tensor.shape), dtype=str(tensor.dtype))
            work = original(*args, **kwargs)
            self.log("p2p_pair_post_return", operation=operation, work_id=id(work) if work is not None else None)
            if self.sender:
                with self.lock:
                    self.posted = True
                self.sample(0, self.active())
            return work
        return post

    def wrap_receiver_wait(self, callback):
        @wraps(callback)
        def wait(*args, **kwargs):
            queue = self.dependencies.receive_queue(callback)
            self.log("p2p_pair_wait_enter", work_id=id(queue[0]) if queue else None)
            self.active_wait = True
            try:
                return callback(*args, **kwargs)
            finally:
                self.active_wait = False
        return wait

    def wrap_deallocation(self, original):
        @wraps(original)
        def deallocate(*args, **kwargs):
            if not self.active_wait:
                return original(*args, **kwargs)
            # This is the very next call after the existing Work.wait(). Scope
            # the marker to the outer call, not its recursive tensor teardown.
            self.active_wait = False
            self.dependencies.mark("receiver_wait_return", self.cuda.current_stream())
            self.log("p2p_pair_wait_return")
            try:
                return original(*args, **kwargs)
            finally:
                self.active_wait = True
        return deallocate


def verify_pair_trace(rows, rank):
    """Require matched local receive identity and usable sender readiness evidence on success."""
    sender = rank in PAIR_SENDERS
    operation = "isend" if sender else "irecv"
    peer = rank + 16 if sender else rank - 16
    names = ["p2p_pair_post_enter", "p2p_pair_post_return"]
    if not sender:
        names += ["p2p_pair_wait_enter", "p2p_pair_wait_return"]
    events = [d for d in rows if d["event"] in names]
    contexts = [(8, 7, 0)] * 2 if sender else [(7, 6, 1)] * 2 + [(8, 7, 2)] * 2
    if ([d["event"] for d in events] != names
            or [(d.get("call"), d.get("forward"), d.get("backward")) for d in events] != contexts
            or any(d.get("peer") != peer for d in events)
            or any(d.get("operation") != operation for d in events[:2])
            or events[0].get("dtype") != "torch.bfloat16" or events[0].get("shape") != [SEQ, MBS, 3584]
            or type(events[1].get("work_id")) is not int
            or (not sender and events[1]["work_id"] != events[2].get("work_id"))):
        raise ValueError(f"rank {rank} missing matched native P2P trace")
    if sender:
        samples = [d for d in rows if d["event"] == "p2p_pair_sender_sample" and d.get("sample") == 0]
        if (len(samples) != 1 or samples[0].get("query_errors") != {}
                or samples[0].get("posted") is not True or samples[0].get("peer") != peer
                or set(samples[0].get("markers", {})) != set(PAIR_SENDER_MARKERS)
                or any(not m.get("stream") or type(m.get("complete")) is not bool
                       for m in samples[0]["markers"].values())):
            raise ValueError(f"rank {rank} missing usable sender GPU markers")
    if any(d["event"] in ("p2p_pair_record_error", "p2p_pair_sampler_error") for d in rows):
        raise ValueError(f"rank {rank} P2P trace instrumentation error")


class DependencyTrace:
    """Record a one-call prefix on the actual streams surrounding existing waits."""

    def __init__(self, cuda, emit, get_comm_stream, target=(NOTIFY_CALL, 7, 2)):
        self.cuda, self.emit, self.get_comm_stream = cuda, emit, get_comm_stream
        self.target = target
        self.context, self.node = None, None
        self.markers = []
        self.seen = set()
        self.record_errors = {}
        self.used = False

    def mark(self, label, stream):
        if label in self.seen:
            raise ValueError(f"repeated dependency trace boundary: {label}")
        self.seen.add(label)
        try:
            if stream is None:
                raise ValueError("stream unavailable")
            event = self.cuda.Event(enable_timing=False)
            event.record(stream)
        except (RuntimeError, OSError, ValueError) as error:
            self.record_errors[label] = str(error)
        else:
            self.markers.append((label, str(stream.cuda_stream), event))

    def begin(self, context):
        if self.used or context["call"] != self.target[0]:
            return
        if (context["forward"], context["backward"]) != self.target[1:]:
            raise ValueError("unexpected schedule at dependency trace boundary")
        self.used = True
        self.context = context
        self.mark("call_entry:compute", self.cuda.current_stream())
        self.mark("call_entry:schedule_comm", self.get_comm_stream())

    def wrap_context(self, original):
        @contextmanager
        @wraps(original)
        def acquire(node, name=None):
            if self.context is None or name not in DEPENDENCY_NODES:
                with original(node, name) as value:
                    yield value
                return
            previous, self.node = self.node, name
            try:
                self.mark(f"{name}:before_wait", node.stream)
                with original(node, name) as value:
                    self.mark(f"{name}:after_wait", node.stream)
                    yield value
                    if self.context is not None:
                        self.mark(f"{name}:after_body", node.stream)
            finally:
                self.node = previous
        return acquire

    def wrap_buffer_dispatch(self, original):
        @wraps(original)
        def dispatch(buffer, *args, **kwargs):
            if self.context is None or self.node != "moe_combine backward":
                return original(buffer, *args, **kwargs)
            stream = buffer.get_comm_stream()
            self.mark("reverse_bf16:uccl_before", stream)
            result = original(buffer, *args, **kwargs)
            self.mark("reverse_bf16:uccl_after", stream)
            return result
        return dispatch

    @staticmethod
    def receive_queue(callback):
        """Read the reviewed callback's receive queue without changing it."""
        callback = unwrap(callback)
        cells = dict(zip(callback.__code__.co_freevars, callback.__closure__ or ()))
        cell = cells.get("recv_prev_wait_handles")
        if cell is None:
            return None
        handles = cell.cell_contents
        return handles if isinstance(handles, list) else None

    def wrap_prefix_step(self, original, autograd, pair=None):
        """Bracket the pinned combined step without replacing its native receive wait."""
        @wraps(original)
        def step(forward_step_func, *args, **kwargs):
            if self.context is None:
                return original(forward_step_func, *args, **kwargs)
            context = self.context
            native_backward = autograd.backward
            receive = kwargs.get("pre_forward")
            plan_returned = False
            loss_started = False
            receive_started = False

            def boundary(name, phase, **detail):
                self.mark(f"{name}:{phase}", self.cuda.current_stream())
                self.emit("prefix_boundary", **context, boundary=name, phase=phase, **detail)

            @wraps(forward_step_func)
            def forward(*a, **kw):
                nonlocal plan_returned
                boundary("forward_batch_plan", "before")
                value = forward_step_func(*a, **kw)
                boundary("forward_batch_plan", "after")
                plan_returned = True
                return value

            @wraps(native_backward)
            def backward(*a, **kw):
                nonlocal loss_started
                if not plan_returned or loss_started or receive_started:
                    return native_backward(*a, **kw)
                loss_started = True
                autograd.backward = native_backward
                boundary("loss_backward", "before")
                value = native_backward(*a, **kw)
                boundary("loss_backward", "after")
                return value

            @wraps(receive)
            def pre_forward(*a, **kw):
                nonlocal receive_started
                receive_started = True
                queue = self.receive_queue(receive)
                boundary("forward_receive_callback", "before", queued=len(queue) if queue is not None else None)
                value = (pair.wrap_receiver_wait(receive) if pair is not None else receive)(*a, **kw)
                boundary("forward_receive_callback", "after", queued=len(queue) if queue is not None else None)
                return value

            autograd.backward = backward
            try:
                if receive is not None:
                    kwargs["pre_forward"] = pre_forward
                return original(forward, *args, **kwargs)
            finally:
                autograd.backward = native_backward
        return step

    def wrap_target(self, original):
        @wraps(original)
        def dispatch(*args, **kwargs):
            if self.context is None:
                return original(*args, **kwargs)
            returned = False
            try:
                result = original(*args, **kwargs)
                returned = True
                return result
            finally:
                self.finish("target_return" if returned else "target_exception")
        return dispatch

    def finish(self, boundary):
        """Query latest-to-earliest; never wait for an event or retain tensors."""
        if self.context is None:
            return
        context, self.context = self.context, None
        results, query_errors = [], {}
        for label, stream, event in reversed(self.markers):
            complete = None
            try:
                complete = event.query()
            except (RuntimeError, OSError) as error:
                query_errors[label] = str(error)
            results.append(dict(label=label, stream=stream, complete=complete))
        self.markers.clear()
        self.emit("dependency_observation", **context, boundary=boundary, markers=results[::-1],
                  record_errors=self.record_errors, query_errors=query_errors)


def verify_dependency_trace(rows, rank, prefix=False, pair=False, target=(NOTIFY_CALL, 7, 2)):
    """Require usable markers at the known first dispatch on a passing run."""
    observations = [r for r in rows if r["event"] == "dependency_observation" and r.get("call") == target[0]]
    if len(observations) != 1:
        raise ValueError(f"rank {rank} missing dependency observation")
    row = observations[0]
    markers = row["markers"]
    expected = ["call_entry:compute", "call_entry:schedule_comm"]
    if prefix:
        pairs = [(label, phase) for label in PREFIX_BOUNDARIES for phase in ("before", "after")]
        expected += [f"{label}:{phase}" for label, phase in pairs]
        if pair:
            expected.insert(expected.index("forward_receive_callback:after"), "receiver_wait_return")
        host = [r for r in rows if r["event"] == "prefix_boundary" and r.get("call") == target[0]]
        counts = [r.get("queued") for r in host if r.get("boundary") == "forward_receive_callback"]
        if ([(r.get("boundary"), r.get("phase")) for r in host] != pairs
                or any((r.get("call"), r.get("forward"), r.get("backward")) != target for r in host)
                or len(counts) != 2 or any(type(n) is not int or n < 0 for n in counts)
                or counts[0] - counts[1] not in (0, 1)):
            raise ValueError(f"rank {rank} unusable prefix observation")
    for node in DEPENDENCY_NODES:
        expected += [f"{node}:before_wait", f"{node}:after_wait"]
        if node == "moe_combine backward":
            expected += ["reverse_bf16:uccl_before", "reverse_bf16:uccl_after"]
        if node != "moe_dispatch forward":
            expected.append(f"{node}:after_body")
    if ((row.get("call"), row.get("forward"), row.get("backward")) != target
            or row.get("boundary") != "target_return" or row.get("record_errors") != {} or row.get("query_errors") != {}
            or [m.get("label") for m in markers] != expected
            or any(type(m.get("complete")) is not bool or not m.get("stream") for m in markers)):
        raise ValueError(f"rank {rank} unusable dependency observation")


class NotifyTrace:
    """Observe the first target dispatch without changing its kernels or waiting on GPU work."""

    def __init__(self, cuda, emit, active, target=(NOTIFY_CALL, 7, 2)):
        self.cuda, self.emit, self.active = cuda, emit, active
        self.target = target
        self.used = False
        self.capture = None

    def wrap_layout(self, original):
        @wraps(original)
        def layout(buffer, *args, **kwargs):
            capture = self.capture
            if capture is None:
                return original(buffer, *args, **kwargs)
            context, markers = capture
            if markers:
                raise ValueError("multiple layout calls in the traced FNUZ dispatch")
            producer = self.cuda.current_stream()
            comm = buffer.get_comm_stream()
            self.emit("notify_layout_enter", **context, uccl_stream_is_caller=comm == producer)
            self.mark(markers, "producer", producer)
            self.mark(markers, "prior_uccl", comm)
            result = original(buffer, *args, **kwargs)
            self.mark(markers, "layout", comm)
            self.emit("notify_layout_enqueued", **context)
            return result

        return layout

    def mark(self, markers, name, stream):
        event = self.cuda.Event(enable_timing=False)
        event.record(stream)
        markers[name] = event

    def wrap_dispatch(self, original):
        @wraps(original)
        def dispatch(*args, **kwargs):
            context = self.active()
            if self.used or context is None or context["call"] != self.target[0]:
                return original(*args, **kwargs)
            if (context["forward"], context["backward"]) != self.target[1:]:
                raise ValueError("unexpected microbatches at notify trace boundary")
            self.used = True
            markers = {}
            self.capture = (context, markers)
            returned = False
            try:
                result = original(*args, **kwargs)
                returned = True
                return result
            finally:
                self.capture = None
                states, query_errors = {}, {}
                # Querying an event never waits for it. Do not mask the training
                # exception if a marker is missing or the device reports an error.
                # Query latest work first: querying an earlier marker false and a
                # later one true could otherwise just reflect progress between queries.
                for name in reversed(NOTIFY_MARKERS):
                    if name not in markers:
                        states[name] = None
                        continue
                    try:
                        states[name] = markers[name].query()
                    except (RuntimeError, OSError) as exc:
                        states[name] = None
                        query_errors[name] = str(exc)
                self.emit("notify_dispatch_observation", **context, returned=returned,
                          markers=states, query_errors=query_errors)

        return dispatch


def verify_notify_trace(rows, rank, target=(NOTIFY_CALL, 7, 2)):
    """Require one correctly scoped set of marker observations on a passing run."""
    keys = ("notify_layout_enter", "notify_layout_enqueued", "notify_dispatch_observation")
    entries = [r for r in rows if r["event"] in keys and r.get("call") == target[0]]
    if ([r["event"] for r in entries] != list(keys)
            or any((r.get("call"), r.get("forward"), r.get("backward")) != target for r in entries)
            or entries[-1].get("returned") is not True or entries[-1].get("query_errors") != {}
            or set(entries[-1].get("markers", {})) != set(NOTIFY_MARKERS)
            or any(type(v) is not bool for v in entries[-1]["markers"].values())):
        raise ValueError(f"rank {rank} missing usable dispatch notification markers")


def later_rank_edges(rank):
    """Resolve the named schedule edges to global peers with the same pipeline lane."""
    stage, lane = divmod(rank, 16)
    for edge, (direction, sender, receiver, send, post, wait) in LATER_EDGES.items():
        if stage == sender:
            yield edge, direction, "isend", receiver * 16 + lane, send, None
        elif stage == receiver:
            yield edge, direction, "irecv", sender * 16 + lane, post, wait


class LaterP2PTrace:
    """Link native posts, local Work identity and GPU wait markers at the two later dispatches."""

    def __init__(self, cuda, emit, rank, active):
        self.cuda, self.emit, self.active = cuda, emit, active
        self.edges = tuple(later_rank_edges(rank))
        self.target = LATER_TARGETS.get(rank // 16)
        self.post_edges = ()
        self.markers, self.record_errors = {}, {}
        self.done = False

    def at(self, context):
        current = self.active()
        return context is not None and current is not None and tuple(
            current[k] for k in ("call", "forward", "backward")) == context

    def wrap_post(self, callback, edges):
        @wraps(callback)
        def post(*args, **kwargs):
            previous, self.post_edges = self.post_edges, edges
            try:
                return callback(*args, **kwargs)
            finally:
                self.post_edges = previous
        return post

    def wrap_native(self, original, operation):
        @wraps(original)
        def native(*args, **kwargs):
            peer = kwargs.get("dst" if operation == "isend" else "src")
            match = next((e for e in self.post_edges if (e[2], e[3]) == (operation, peer)), None)
            if match is None:
                return original(*args, **kwargs)
            fields = dict(edge=match[0], operation=operation, peer=peer, **self.active())
            tensor = kwargs["tensor"]
            self.emit("later_p2p_post_enter", **fields, shape=list(tensor.shape), dtype=str(tensor.dtype))
            work = original(*args, **kwargs)
            self.emit("later_p2p_post_return", **fields, work_id=id(work) if work is not None else None)
            return work
        return native

    def mark(self, name):
        try:
            stream = self.cuda.current_stream()
            event = self.cuda.Event(enable_timing=False)
            event.record(stream)
            self.markers[name] = (str(stream.cuda_stream), event)
        except (RuntimeError, OSError) as exc:
            self.record_errors[name] = str(exc)

    def wrap_wait(self, callback, edge, direction, peer):
        @wraps(callback)
        def wait(*args, **kwargs):
            cell_name = "recv_prev_wait_handles" if direction == "forward" else "recv_next_wait_handles"
            cells = dict(zip(callback.__code__.co_freevars, callback.__closure__ or ()))
            cell = cells.get(cell_name)
            queue = cell.cell_contents if cell is not None else None
            is_queue = isinstance(queue, list)
            fields = dict(edge=edge, peer=peer, **self.active())
            work_id = id(queue[0]) if is_queue and queue else None
            self.mark(f"{edge}:before")
            self.emit("later_p2p_wait_enter", **fields, work_id=work_id, queued=len(queue) if is_queue else None)
            value = callback(*args, **kwargs)
            self.mark(f"{edge}:after")
            self.emit("later_p2p_wait_return", **fields, queued=len(queue) if is_queue else None)
            return value
        return wait

    def callbacks(self, kwargs):
        """Scope wrappers to specific calls/directions; keep the original callbacks and queues."""
        for direction in ("forward", "backward"):
            post = f"post_{direction}"
            edges = tuple(e for e in self.edges if e[1] == direction and self.at(e[4]))
            if edges and kwargs.get(post) is not None:
                kwargs[post] = self.wrap_post(kwargs[post], edges)
            pre = f"pre_{direction}"
            for edge, d, operation, peer, _, wait in self.edges:
                if d == direction and operation == "irecv" and self.at(wait) and kwargs.get(pre) is not None:
                    kwargs[pre] = self.wrap_wait(kwargs[pre], edge, d, peer)

    def finish(self, boundary):
        if self.done or not self.at(self.target):
            return
        self.done = True
        markers, errors = {}, {}
        for label, (stream, event) in reversed(self.markers.items()):
            try:
                complete = event.query()
            except (RuntimeError, OSError) as exc:
                complete = None
                errors[label] = str(exc)
            markers[label] = dict(stream=stream, complete=complete)
        self.markers.clear()
        self.emit("later_p2p_gpu_observation", **self.active(), boundary=boundary, markers=markers,
                  record_errors=self.record_errors, query_errors=errors)

    def wrap_dispatch(self, original):
        @wraps(original)
        def dispatch(*args, **kwargs):
            returned = False
            try:
                result = original(*args, **kwargs)
                returned = True
                return result
            finally:
                self.finish("target_return" if returned else "target_exception")
        return dispatch


class ExtendedTimeoutTrace:
    """Query existing GPU markers near the old cutoff and during the extended wait."""

    OFFSETS = (101, 150, 300, 580)

    def __init__(self, cuda, emit, later, stall):
        self.cuda, self.emit, self.later, self.stall = cuda, emit, later, stall
        self.used = False

    def observe(self, stop, lock, context, device, markers, start):
        try:
            with self.cuda.device(device):
                for offset in self.OFFSETS:
                    if stop.wait(max(0, start + offset - monotonic())):
                        return
                    states, errors = {}, {}
                    for name, (stream, event) in reversed(tuple(markers.items())):
                        try:
                            complete = event.query()
                        except (RuntimeError, OSError) as exc:
                            complete = None
                            errors[name] = str(exc)
                        states[name] = dict(stream=stream, complete=complete)
                    with lock:
                        if not stop.is_set():
                            self.emit("extended_timeout_sample", **context, offset_seconds=offset,
                                      elapsed_seconds=monotonic() - start, markers=states, query_errors=errors)
        except (RuntimeError, OSError) as exc:
            with lock:
                if not stop.is_set():
                    self.emit("extended_timeout_sampler_error", **context, error=str(exc))

    def wrap(self, original):
        @wraps(original)
        def dispatch(*args, **kwargs):
            if self.used or not self.later.at(self.later.target):
                return original(*args, **kwargs)
            self.used = True
            context = dict(self.later.active())
            markers = dict(self.later.markers)
            if self.stall is not None:
                markers.update(self.stall.markers)
            stop, lock, start = ThreadEvent(), Lock(), monotonic()
            device = self.cuda.current_device()
            self.emit("extended_timeout_enter", **context, host_timeout_seconds=600,
                      marker_labels=sorted(markers))
            Thread(target=self.observe, args=(stop, lock, context, device, markers, start),
                   name="chonk-dispatch-observer", daemon=True).start()
            returned = False
            try:
                value = original(*args, **kwargs)
                returned = True
                return value
            finally:
                stop.set()
                with lock:
                    self.emit("extended_timeout_exit", **context, returned=returned,
                              elapsed_seconds=monotonic() - start)
        return dispatch


def verify_extended_timeout_trace(rows, rank):
    """Check that the original dispatch ran with the requested observer in scope."""
    records = [r for r in rows if r["event"].startswith("extended_timeout_")]
    stage = rank // 16
    target = LATER_TARGETS[stage]
    labels = ({"b2:before", "b2:after", "f9:before", "f9:after"} if stage == 2 else
              {"f8:before", "f8:after", "producer_prefix", "uccl_prefix", "uccl_native_entry",
               "uccl_cached_return", "consumer:before", "consumer:after"})
    if (len(records) < 2 or records[0]["event"] != "extended_timeout_enter"
            or records[0]["host_timeout_seconds"] != 600 or records[-1]["event"] != "extended_timeout_exit"
            or set(records[0]["marker_labels"]) != labels
            or records[-1]["returned"] is not True
            or any(tuple(r[k] for k in ("call", "forward", "backward")) != target for r in records)):
        raise ValueError(f"rank {rank} missing extended timeout dispatch records")
    for offset, row in zip(ExtendedTimeoutTrace.OFFSETS, records[1:-1]):
        if (row["event"] != "extended_timeout_sample" or row["offset_seconds"] != offset
                or row["elapsed_seconds"] < offset or row["query_errors"]
                or set(row["markers"]) != set(records[0]["marker_labels"])
                or any(type(m["complete"]) is not bool or not m["stream"] for m in row["markers"].values())):
            raise ValueError(f"rank {rank} unusable extended timeout sample")
    if len(records) - 2 > len(ExtendedTimeoutTrace.OFFSETS):
        raise ValueError(f"rank {rank} excess extended timeout samples")


def verify_later_trace(rows, rank):
    """Require every matched edge and usable nonblocking GPU marker samples on a passing update."""
    waits = set()
    for edge, _, operation, peer, post, wait in later_rank_edges(rank):
        events = [r for r in rows if r.get("edge") == edge and r["event"].startswith("later_p2p_")]
        names = ["later_p2p_post_enter", "later_p2p_post_return"]
        contexts = [post, post]
        if wait is not None:
            names += ["later_p2p_wait_enter", "later_p2p_wait_return"]
            contexts += [wait, wait]
            waits.update((f"{edge}:before", f"{edge}:after"))
        if ([r["event"] for r in events] != names
                or [tuple(r.get(k) for k in ("call", "forward", "backward")) for r in events] != contexts
                or any(r.get("peer") != peer for r in events)
                or any(r.get("operation") != operation for r in events[:2])
                or events[0].get("shape") != [SEQ, MBS, 3584] or events[0].get("dtype") != "torch.bfloat16"
                or type(events[1].get("work_id")) is not int
                or (wait is not None and (events[1]["work_id"] != events[2].get("work_id")
                    or type(events[2].get("queued")) is not int or type(events[3].get("queued")) is not int
                    or events[2]["queued"] != events[3]["queued"] + 1 or events[3]["queued"] < 0))):
            raise ValueError(f"rank {rank} missing matched later P2P edge {edge}")
    if waits:
        target = LATER_TARGETS[rank // 16]
        observations = [r for r in rows if r["event"] == "later_p2p_gpu_observation"]
        if len(observations) != 1:
            raise ValueError(f"rank {rank} missing later P2P GPU observation")
        row = observations[0]
        if (tuple(row.get(k) for k in ("call", "forward", "backward")) != target
                or row.get("boundary") != "target_return" or row.get("record_errors") != {}
                or row.get("query_errors") != {} or set(row["markers"]) != waits
                or any(type(m.get("complete")) is not bool or not m.get("stream") for m in row["markers"].values())):
            raise ValueError(f"rank {rank} unusable later P2P GPU observation")
        verify_notify_trace(rows, rank, target)


class SenderPhaseTrace:
    """Observe CPU work and vendor Dynamo callback spans without touching compiled functions."""

    def __init__(self, emit, handler, target=LATER_SENDER_CALL, live_nodes=False):
        self.emit, self.handler = emit, handler
        self.target, self.live_nodes = target, live_nodes
        self.context, self.node = None, None
        self.compile_events = self.slow_nodes = 0
        self.node_count = 0

    def log(self, event, **detail):
        self.emit(event, **self.context, monotonic_ns=monotonic_ns(), **detail)

    def compile(self, phase, args):
        if self.context is not None and self.compile_events < 2 * SENDER_COMPILE_LIMIT:
            self.compile_events += 1
            self.log("later_sender_compile", phase=phase, trigger=args.callback_trigger.name,
                     compile_id=str(args.compile_id), node=self.node)

    @contextmanager
    def capture(self, context, kwargs):
        current = tuple(context[k] for k in ("call", "forward", "backward"))
        if current != self.target:
            yield
            return
        self.context = context
        def start(args):
            self.compile("start", args)

        def end(args):
            self.compile("end", args)

        self.handler.register_start_callback(start)
        self.handler.register_end_callback(end)
        returned = False
        try:
            self.log("later_sender_enter")
            for name in SENDER_CALLBACKS:
                if kwargs.get(name) is not None:
                    kwargs[name] = self.wrap_callback(kwargs[name], name)
            yield
            returned = True
        finally:
            self.handler.remove_end_callback(end)
            self.handler.remove_start_callback(start)
            try:
                self.log("later_sender_exit", returned=returned, compile_events=self.compile_events,
                         compile_limit_hit=self.compile_events == 2 * SENDER_COMPILE_LIMIT,
                         slow_nodes=self.slow_nodes)
            finally:
                self.context = None

    def wrap_callback(self, callback, name):
        @wraps(callback)
        def run(*args, **kwargs):
            self.log("later_sender_callback", boundary=name, phase="enter")
            returned = False
            try:
                value = callback(*args, **kwargs)
                returned = True
                return value
            finally:
                self.log("later_sender_callback", boundary=name, phase="exit", returned=returned)
        return run

    def wrap_chunk_wait(self, original, current_stream, comm_stream):
        @wraps(original)
        def wait(*args, **kwargs):
            if self.context is None or current_stream() != comm_stream():
                return original(*args, **kwargs)
            self.log("later_sender_chunk_wait", phase="enter")
            returned = False
            try:
                value = original(*args, **kwargs)
                returned = True
                return value
            finally:
                self.log("later_sender_chunk_wait", phase="exit", returned=returned)
        return wait

    def wrap_context(self, original):
        @contextmanager
        @wraps(original)
        def acquire(node, name=None):
            if self.context is None:
                with original(node, name) as value:
                    yield value
                return
            previous, self.node = self.node, name
            start = monotonic_ns()
            index = self.node_count
            self.node_count += 1
            record = self.live_nodes and index < 192
            if record:
                self.log("later_sender_node", index=index, node=name, phase="enter")
            try:
                with original(node, name) as value:
                    yield value
            finally:
                self.node = previous
                elapsed = monotonic_ns() - start
                if record:
                    self.log("later_sender_node", index=index, node=name, phase="exit", elapsed_ns=elapsed)
                if elapsed >= SENDER_SLOW_NODE_NS and self.slow_nodes < SENDER_SLOW_NODE_LIMIT:
                    self.slow_nodes += 1
                    self.log("later_sender_slow_node", node=name, elapsed_ns=elapsed)
        return acquire


class ReverseReadyTrace:
    """Observe final-stage gradient layout and stage-1's first pre-replay dgrad."""

    def __init__(self, cuda, emit, rank, active):
        self.cuda, self.emit, self.active = cuda, emit, active
        self.sender = rank in PRESSURE_RANKS
        self.target = LATER_SENDER_CALL if self.sender else LATER_TARGETS[3]
        self.markers, self.errors = {}, {}
        self.seen_dgrad = False

    def at_target(self):
        row = self.active()
        return row is not None and tuple(row[k] for k in ("call", "forward", "backward")) == self.target

    def mark(self, label):
        try:
            stream = self.cuda.current_stream()
            event = self.cuda.Event(enable_timing=False)
            event.record(stream)
            self.markers[label] = str(stream.cuda_stream), event
        except (RuntimeError, OSError) as exc:
            self.errors[label] = str(exc)

    def sample(self, boundary):
        statuses, errors = {}, {}
        for label, (stream, event) in reversed(self.markers.items()):
            try:
                complete = event.query()
            except (RuntimeError, OSError) as exc:
                complete = None
                errors[label] = str(exc)
            statuses[label] = dict(stream=stream, complete=complete)
        self.emit("ready_sender_gpu", **self.active(), boundary=boundary, markers=statuses,
                  record_errors=dict(self.errors), query_errors=errors)

    def callbacks(self, kwargs):
        if not self.sender or not self.at_target() or kwargs.get("pre_backward") is None:
            return
        callback = kwargs["pre_backward"]
        fn = unwrap(callback)

        @wraps(callback)
        def wait(*args, **kw):
            cells = dict(zip(fn.__code__.co_freevars, fn.__closure__ or ()))
            cell = cells.get("recv_next_wait_handles")
            queue = cell.cell_contents if cell is not None else None
            known_queue = isinstance(queue, list)
            self.mark(READY_WAIT_MARKERS[0])
            self.emit("ready_backward0_wait_enter", **self.active(),
                      queued=len(queue) if known_queue else None,
                      work_id=id(queue[0]) if known_queue and queue else None)
            value = callback(*args, **kw)
            self.mark(READY_WAIT_MARKERS[1])
            self.emit("ready_backward0_wait_return", **self.active(), queued=len(queue) if known_queue else None)
            return value

        kwargs["pre_backward"] = wait

    def wrap_gemm(self, original):
        @wraps(original)
        def gemm(backend, operation, a, b, out, *args, **kwargs):
            if not self.at_target() or self.seen_dgrad or operation != "fc2_dgrad" or not out:
                return original(backend, operation, a, b, out, *args, **kwargs)
            self.seen_dgrad = True
            self.mark(READY_DGRAD_MARKERS[0])
            self.sample("dgrad_enter")
            start = monotonic_ns()
            self.emit("ready_fc2_dgrad_enter", **self.active(), experts=len(out), layout=kwargs.get("layout"))
            value = original(backend, operation, a, b, out, *args, **kwargs)
            self.emit("ready_fc2_dgrad_return", **self.active(), host_ns=monotonic_ns() - start)
            self.mark(READY_DGRAD_MARKERS[1])
            self.sample("dgrad_return")
            return value
        return gemm

    def finish(self):
        if self.sender and self.at_target():
            self.sample("call_exit")
            self.markers.clear()

    def wrap_reverse(self, original, dispatch_trace):
        @wraps(original)
        def backward(ctx, grad_output, *args, **kwargs):
            if not self.at_target() or dispatch_trace.context is None or dispatch_trace.node != "moe_combine backward":
                return original(ctx, grad_output, *args, **kwargs)
            self.emit("ready_reverse_grad_enter", **self.active(), shape=list(grad_output.shape),
                      stride=list(grad_output.stride()), dtype=str(grad_output.dtype),
                      contiguous=grad_output.is_contiguous(), async_finish=ctx.async_finish,
                      stream=str(self.cuda.current_stream().cuda_stream))
            value = original(ctx, grad_output, *args, **kwargs)
            self.emit("ready_reverse_grad_return", **self.active())
            return value
        return backward


def verify_reverse_ready(rows, rank):
    """Require usable metadata at either the sender or final-stage boundary."""
    sender = rank in PRESSURE_RANKS
    target = LATER_SENDER_CALL if sender else LATER_TARGETS[3]
    evidence = [row for row in rows if row["event"].startswith("ready_")]
    if any(tuple(row.get(k) for k in ("call", "forward", "backward")) != target for row in evidence):
        raise ValueError(f"rank {rank} reverse-ready trace was out of scope")
    events = [row["event"] for row in evidence]
    if sender:
        expected = ("ready_backward0_wait_enter", "ready_backward0_wait_return", "ready_sender_gpu",
                    "ready_fc2_dgrad_enter", "ready_fc2_dgrad_return", "ready_sender_gpu", "ready_sender_gpu")
        if tuple(events) != expected:
            raise ValueError(f"rank {rank} missing backward-0 or FC2 dgrad observations")
        start, end, before, enter, returned, after, exit_row = evidence
        if (type(start["work_id"]) is not int or type(start["queued"]) is not int
                or type(end["queued"]) is not int or start["queued"] != end["queued"] + 1
                or end["queued"] < 0 or enter["layout"] != "NN" or enter["experts"] < 1 or returned["host_ns"] < 0):
            raise ValueError(f"rank {rank} unusable backward-0 or FC2 dgrad observations")
        for row, boundary, labels in ((before, "dgrad_enter", READY_WAIT_MARKERS + READY_DGRAD_MARKERS[:1]),
                                      (after, "dgrad_return", READY_WAIT_MARKERS + READY_DGRAD_MARKERS),
                                      (exit_row, "call_exit", READY_WAIT_MARKERS + READY_DGRAD_MARKERS)):
            if (row["boundary"] != boundary or row["record_errors"] or row["query_errors"]
                    or set(row["markers"]) != set(labels)
                    or any(type(m.get("complete")) is not bool or not m.get("stream") for m in row["markers"].values())):
                raise ValueError(f"rank {rank} unusable backward-0 or FC2 dgrad GPU markers")
    else:
        if events != ["ready_reverse_grad_enter", "ready_reverse_grad_return"]:
            raise ValueError(f"rank {rank} missing reverse BF16 gradient layout")
        grad = evidence[0]
        if (grad["dtype"] != "torch.bfloat16" or len(grad["shape"]) != 2 or len(grad["stride"]) != 2
                or type(grad["contiguous"]) is not bool or grad["async_finish"] is not True
                or grad["stream"] in ("", "0")):
            raise ValueError(f"rank {rank} unusable reverse BF16 gradient layout")


class StallTrace:
    """Bracket the first MLP backward and cached reverse dispatch on the pinned schedule."""

    def __init__(self, cuda, emit, active, target):
        self.cuda, self.emit, self.active, self.target = cuda, emit, active, target
        self.used = self.in_mlp = self.in_reverse = self.internode = False
        self.resident_seen = False
        self.final_sampled = False
        self.row_id = None
        self.counts = {}
        self.markers, self.record_errors = {}, {}

    def at_target(self):
        row = self.active()
        return row is not None and tuple(row[k] for k in ("call", "forward", "backward")) == self.target

    def log(self, boundary, **detail):
        self.emit("stall_span", **self.active(), boundary=boundary, monotonic_ns=monotonic_ns(), **detail)

    @contextmanager
    def span(self, boundary):
        index = self.counts.get(boundary, 0)
        self.counts[boundary] = index + 1
        # Local EP has sixteen experts; leave room for ancillary padding/recompute.
        if index >= 32:
            if index == 32:
                self.log(boundary, phase="limit", index=index)
            yield
            return
        self.log(boundary, phase="enter", index=index)
        try:
            yield
        except BaseException:
            self.log(boundary, phase="error", index=index)
            raise
        else:
            self.log(boundary, phase="return", index=index)

    def mark(self, label, stream):
        try:
            event = self.cuda.Event(enable_timing=False)
            event.record(stream)
            self.markers[label] = (str(stream.cuda_stream), event)
        except (RuntimeError, OSError) as exc:
            self.record_errors[label] = str(exc)

    def sample(self, boundary):
        statuses, errors = {}, {}
        for label, (stream, event) in reversed(self.markers.items()):
            try:
                complete = event.query()
            except (RuntimeError, OSError) as exc:
                complete = None
                errors[label] = str(exc)
            statuses[label] = dict(stream=stream, complete=complete)
        self.emit("stall_gpu", **self.active(), boundary=boundary, markers=statuses,
                  record_errors=dict(self.record_errors), query_errors=errors)

    def wrap_mlp_context(self, original):
        @contextmanager
        @wraps(original)
        def acquire(node, name=None):
            if not self.at_target() or self.used or name != "mlp backward":
                with original(node, name) as value:
                    yield value
                return
            self.used = True
            self.mark("mlp_wait:before", node.stream)
            with self.span("mlp_context"):
                with original(node, name) as value:
                    self.mark("mlp_wait:after", node.stream)
                    self.sample("mlp_body_enter")
                    self.in_mlp = True
                    try:
                        yield value
                    finally:
                        self.in_mlp = False
        return acquire

    def wrap_host(self, original, boundary, enabled):
        @wraps(original)
        def run(*args, **kwargs):
            if not enabled(*args):
                return original(*args, **kwargs)
            with self.span(boundary):
                return original(*args, **kwargs)
        return run

    def wrap_resident(self, original):
        @wraps(original)
        def backward(expert, *args, **kwargs):
            if not self.in_mlp or self.resident_seen:
                return original(expert, *args, **kwargs)
            self.resident_seen = True
            self.row_id = id(expert._backend.row)
            try:
                self.sample("resident_enter")
                with self.span("resident_backward"):
                    return original(expert, *args, **kwargs)
            finally:
                self.row_id = None
        return backward

    def wrap_sender_gemm(self, original):
        @wraps(original)
        def gemm(backend, operation, a, b, out, *args, **kwargs):
            if self.row_id == id(backend.row) and operation == "fc2_dgrad" and out:
                self.sample("fc2_entry")
                self.row_id = None
            return original(backend, operation, a, b, out, *args, **kwargs)
        return gemm

    def wrap_reverse(self, original, dependencies):
        @wraps(original)
        def backward(ctx, *args, **kwargs):
            if not self.at_target() or self.used or dependencies.node != "moe_combine backward":
                return original(ctx, *args, **kwargs)
            self.used = self.in_reverse = True
            try:
                with self.span("reverse_backward"):
                    return original(ctx, *args, **kwargs)
            finally:
                self.in_reverse = False
        return backward

    def wrap_capture(self, original):
        @wraps(original)
        def capture(*args, **kwargs):
            if not self.in_reverse:
                return original(*args, **kwargs)
            self.mark("producer_prefix", self.cuda.current_stream())
            with self.span("capture_ready_event"):
                return original(*args, **kwargs)
        return capture

    def wrap_internode(self, original):
        @wraps(original)
        def dispatch(buffer, x, handle=None, *args, **kwargs):
            if not self.in_reverse or handle is None:
                return original(buffer, x, handle, *args, **kwargs)
            stream = buffer.get_comm_stream()
            self.mark("uccl_prefix", stream)
            self.internode = True
            try:
                with self.span("cached_internode"):
                    value = original(buffer, x, handle, *args, **kwargs)
                self.mark("uccl_cached_return", stream)
                return value
            finally:
                self.internode = False
        return dispatch

    def wrap_existing_wait(self, original):
        @wraps(original)
        def wait(event, *args, **kwargs):
            if not self.in_reverse:
                return original(event, *args, **kwargs)
            stream = self.cuda.current_stream()
            self.mark("consumer:before", stream)
            with self.span("output_wait"):
                value = original(event, *args, **kwargs)
            self.mark("consumer:after", stream)
            return value
        return wait

    def wrap_native_args(self, original):
        @wraps(original)
        def stream_ptr(buffer, *args, **kwargs):
            if not self.internode:
                return original(buffer, *args, **kwargs)
            # Last argument evaluated by the pinned Python wrapper before its
            # native dispatch call. This does not observe inside the C++ call.
            with self.span("native_dispatch_args_ready"):
                value = original(buffer, *args, **kwargs)
                self.mark("uccl_native_entry", buffer.get_comm_stream())
                return value
        return stream_ptr

    def wrap_final_dispatch(self, original):
        @wraps(original)
        def dispatch(*args, **kwargs):
            if not self.at_target() or not self.used or self.final_sampled:
                return original(*args, **kwargs)
            self.final_sampled = True
            try:
                return original(*args, **kwargs)
            finally:
                self.sample("next_forward_dispatch")
                self.markers.clear()
        return dispatch


class GraphHandoffTrace:
    """Observe the actual autograd nodes without replacing the engine or custom op."""

    NODES = {"unpermute": "GeneratedBackwardFor_te_moe_unpermute_mask_map_fwd_defaultBackward",
             "resident": "_ResidentExpertFunctionBackward"}

    def __init__(self, cuda, emit, stall):
        self.cuda, self.emit, self.stall = cuda, emit, stall
        self.in_unpermute = False
        self.used = False
        self.gpu = StallTrace(cuda, lambda _, **kw: emit("handoff_gpu", **kw), stall.active, stall.target)

    @classmethod
    def find_nodes(cls, outputs):
        # Allow the viewless wrapper or a short view chain, but never walk the
        # whole model graph or keep references beyond the scoped backward.
        pending = [(getattr(t, "grad_fn", None), 0) for t in outputs]
        seen, matches = set(), {}
        while pending and len(seen) < 24:
            node, depth = pending.pop(0)
            if node is None or node in seen or depth > 6:
                continue
            seen.add(node)
            for name, expected in cls.NODES.items():
                if node.name() == expected:
                    if name in matches:
                        raise ValueError(f"ambiguous {name} autograd node")
                    matches[name] = node
            if node is not matches.get("resident"):
                pending.extend((edge[0], depth + 1) for edge in node.next_functions)
        if matches.keys() != cls.NODES.keys():
            raise ValueError("missing native unpermute or resident autograd node")
        return matches

    def log(self, boundary, phase, **detail):
        self.emit("handoff_host", **self.stall.active(), boundary=boundary, phase=phase,
                  monotonic_ns=monotonic_ns(), **detail)

    def node_hook(self, boundary):
        def observe(*_):
            self.log(boundary, "enter")
            self.in_unpermute = boundary == "unpermute_pre"
            self.gpu.mark(boundary, self.cuda.current_stream())
            if boundary == "resident_pre":
                self.gpu.sample("resident_pre")
        return observe

    def wrap_autograd(self, original):
        @wraps(original)
        def backward(node, outputs, output_grad):
            if not self.stall.in_mlp or self.used or node.name != "mlp":
                return original(node, outputs, output_grad)
            self.used = True
            handles = []
            try:
                try:
                    children = self.find_nodes(outputs)
                    handles.append(children["unpermute"].register_prehook(self.node_hook("unpermute_pre")))
                    handles.append(children["unpermute"].register_hook(self.node_hook("unpermute_post")))
                    handles.append(children["resident"].register_prehook(self.node_hook("resident_pre")))
                    self.log("bind", "return", nodes={k: v.name() for k, v in children.items()})
                    del children
                except (ValueError, RuntimeError) as exc:
                    for handle in handles:
                        handle.remove()
                    handles.clear()
                    self.log("bind", "error", error=str(exc))
                return original(node, outputs, output_grad)
            finally:
                for handle in reversed(handles):
                    handle.remove()
                self.in_unpermute = False
        return backward

    def wrap_permute(self, original):
        @wraps(original)
        def permute(*args, **kwargs):
            if not self.in_unpermute:
                return original(*args, **kwargs)
            self.log("te_permute", "enter")
            self.gpu.mark("te_permute_before", self.cuda.current_stream())
            result = original(*args, **kwargs)
            self.log("te_permute", "return")
            self.gpu.mark("te_permute_after", self.cuda.current_stream())
            return result
        return permute


def verify_handoff_trace(rows, rank):
    """Require the no-probability unpermute path and usable stream observations."""
    host = [r for r in rows if r["event"] == "handoff_host"]
    gpu = [r for r in rows if r["event"] == "handoff_gpu"]
    expected = [("bind", "return"), ("unpermute_pre", "enter"), ("te_permute", "enter"),
                ("te_permute", "return"), ("unpermute_post", "enter"), ("resident_pre", "enter")]
    if ([(r["boundary"], r["phase"]) for r in host] != expected
            or host[0].get("nodes") != GraphHandoffTrace.NODES
            or [r["monotonic_ns"] for r in host] != sorted(r["monotonic_ns"] for r in host)
            or any(tuple(r[k] for k in ("call", "forward", "backward")) != LATER_SENDER_CALL for r in host + gpu)):
        raise ValueError(f"rank {rank} missing native autograd handoff boundaries")
    labels = {"unpermute_pre", "te_permute_before", "te_permute_after", "unpermute_post", "resident_pre"}
    if (len(gpu) != 1 or gpu[0]["boundary"] != "resident_pre" or gpu[0]["record_errors"]
            or gpu[0]["query_errors"] or set(gpu[0]["markers"]) != labels
            or any(type(m["complete"]) is not bool or not m["stream"] for m in gpu[0]["markers"].values())):
        raise ValueError(f"rank {rank} unusable autograd handoff GPU evidence")


def verify_stall_trace(rows, rank):
    """Require bounded, usable subphase records on the sender or final-stage rank."""
    sender = rank in PRESSURE_RANKS
    target = LATER_SENDER_CALL if sender else LATER_TARGETS[3]
    spans = [r for r in rows if r["event"] == "stall_span"]
    samples = [r for r in rows if r["event"] == "stall_gpu"]
    if any(tuple(r.get(k) for k in ("call", "forward", "backward")) != target for r in spans + samples):
        raise ValueError(f"rank {rank} stall observation outside target call")
    times = [r.get("monotonic_ns") for r in spans]
    if any(type(t) is not int for t in times) or times != sorted(times):
        raise ValueError(f"rank {rank} invalid stall host clocks")
    required = ({"mlp_context", "mlp_autograd", "resident_backward", "weights", "padding", "destinations", "row_quantize"}
                if sender else {"reverse_backward", "capture_ready_event", "cached_internode",
                                "native_dispatch_args_ready", "output_wait"})
    counts, stack = {}, []
    for row in spans:
        name, phase, index = (row.get(k) for k in ("boundary", "phase", "index"))
        if phase == "enter" and index == counts.get(name, 0) and index < 32:
            counts[name] = index + 1
            stack.append((name, index))
        elif phase == "return" and stack and stack[-1] == (name, index):
            stack.pop()
        else:
            raise ValueError(f"rank {rank} invalid or incomplete stall host span")
    if stack or not required <= counts.keys():
        raise ValueError(f"rank {rank} missing stall host boundaries")
    labels = ({"mlp_wait:before", "mlp_wait:after"} if sender else
              {"producer_prefix", "uccl_prefix", "uccl_native_entry", "uccl_cached_return",
               "consumer:before", "consumer:after"})
    expected = ["mlp_body_enter", "resident_enter", "fc2_entry"] if sender else ["next_forward_dispatch"]
    if ([r["boundary"] for r in samples] != expected or any(
            r["record_errors"] or r["query_errors"] or set(r["markers"]) != labels
            or any(type(m["complete"]) is not bool or not m["stream"] for m in r["markers"].values())
            for r in samples)):
        raise ValueError(f"rank {rank} unusable stall GPU markers")


def verify_sender_phases(rows, rank, target=LATER_SENDER_CALL, live_nodes=False):
    """Require valid sender phase coverage, including an explicit zero-compile observation."""
    seen = [r for r in rows if r["event"].startswith("later_sender_")]
    if (not seen or seen[0]["event"] != "later_sender_enter" or seen[-1]["event"] != "later_sender_exit"
            or seen[-1].get("returned") is not True
            or any(tuple(r.get(k) for k in ("call", "forward", "backward")) != target for r in seen)):
        raise ValueError(f"rank {rank} missing later sender phase coverage")
    callbacks = [r for r in seen if r["event"] == "later_sender_callback"]
    times = [r.get("monotonic_ns") for r in seen]
    compiles = sum(r["event"] == "later_sender_compile" for r in seen)
    if ([(r.get("boundary"), r.get("phase")) for r in callbacks]
            != [(name, phase) for name in SENDER_CALLBACKS for phase in ("enter", "exit")]
            or any(r.get("returned") is not True for r in callbacks[1::2])
            or any(type(t) is not int for t in times) or times != sorted(times)
            or not 0 <= compiles <= 2 * SENDER_COMPILE_LIMIT or seen[-1].get("compile_events") != compiles):
        raise ValueError(f"rank {rank} unusable later sender phase observations")
    if live_nodes:
        waits = [r for r in seen if r["event"] == "later_sender_chunk_wait"]
        if ([r["phase"] for r in waits] != ["enter", "exit"] or waits[1].get("returned") is not True
                or waits[1]["monotonic_ns"] > next(r["monotonic_ns"] for r in callbacks
                                                    if r["boundary"] == "post_forward")):
            raise ValueError(f"rank {rank} missing call-8 sender chunk wait evidence")
        nodes = [r for r in seen if r["event"] == "later_sender_node"]
        opened, closed = {}, set()
        for r in nodes:
            index, name = r["index"], r["node"]
            if r["phase"] == "enter" and index == len(opened):
                opened[index] = name
            elif r["phase"] == "exit" and index in opened and index not in closed and opened[index] == name:
                closed.add(index)
            else:
                raise ValueError(f"rank {rank} unusable call-8 sender node order")
        if not opened or closed != set(opened):
            raise ValueError(f"rank {rank} missing call-8 sender node evidence")


class BackwardDrainTrace:
    """Bound host tracing to the last backward calls and optimizer boundaries."""

    PHASES = ("grad_finalize", "grad_norm", "optimizer_step")
    MAX_SPANS_PER_CALL = 64

    def __init__(self, emit, active):
        self.emit, self.active = emit, active
        self.counts = {}

    def context(self):
        row = self.active()
        if (row is not None and DRAIN_FIRST_CALL <= row["call"] <= DRAIN_LAST_CALL
                and row["forward"] is None and row["backward"] is not None):
            return row

    @contextmanager
    def span(self, boundary, context):
        key = context.get("call")
        index = self.counts.get(key, 0)
        self.counts[key] = index + 1
        if index >= self.MAX_SPANS_PER_CALL:
            if index == self.MAX_SPANS_PER_CALL:
                self.emit("drain_span_limit", **context)
            yield
            return
        fields = dict(context, boundary=boundary, index=index)
        self.emit("drain_enter", **fields, monotonic_ns=monotonic_ns())
        returned = False
        try:
            yield
            returned = True
        finally:
            self.emit("drain_exit", **fields, returned=returned, monotonic_ns=monotonic_ns())

    def wrap_context(self, original):
        @contextmanager
        @wraps(original)
        def acquire(node, name=None):
            context = self.context()
            if context is not None and name and name.endswith(" backward"):
                with self.span(name, context), original(node, name) as value:
                    yield value
            else:
                with original(node, name) as value:
                    yield value
        return acquire

    def wrap_wgrad(self, original):
        @wraps(original)
        def run(node, *args, **kwargs):
            context = self.context()
            if context is None:
                return original(node, *args, **kwargs)
            with self.span(f"{node.name} wgrad", context):
                return original(node, *args, **kwargs)
        return run

    def wrap_phase(self, original, name):
        @wraps(original)
        def run(*args, **kwargs):
            with self.span(name, {}):
                return original(*args, **kwargs)
        return run


def ownership_trace_requested(environment, layers, chunk, replay, extended_timeout):
    """Admit the observer only on the full-depth serial-build diagnostic."""
    setting = environment.get(OWNERSHIP_TRACE, "0")
    if setting == "0":
        return False
    if (setting != "1" or (layers, chunk, replay, extended_timeout) != (42, HEAD_CHUNK, True, True)
            or compile_threads(environment) != 1):
        raise ValueError("ownership trace requires the full-depth serial-build recipe")
    return True


class DrainOwnership:
    """Observe existing host transitions; every retained record contains only scalars."""

    FIELDS = ("allocated_bytes.all.current", "active_bytes.all.current",
              "reserved_bytes.all.current", "inactive_split_bytes.all.current",
              "num_alloc_retries", "num_ooms")
    FP8_FIELDS = ("_rowwise_data", "_rowwise_scale_inv", "_columnwise_data", "_columnwise_scale_inv")
    MAX_OPERANDS = 512
    MAX_EXAMPLES = 4
    MAX_EVENTS = 128
    DETAIL_RANKS = tuple(sorted({10, *range(0, WORLD, 4)}))

    def __init__(self, torch, emit, drain, rank):
        self.torch, self.emit, self.drain = torch, emit, drain
        self.detail = rank in self.DETAIL_RANKS
        self.layer = None
        self.counts = {}

    def summarize(self, values):
        storages, roles, examples = {}, {}, {}
        truncated = False
        for i, (role, tensor) in enumerate(values):
            if i >= self.MAX_OPERANDS:
                truncated = True
                break
            if not isinstance(tensor, self.torch.Tensor):
                continue
            storage = tensor.untyped_storage()
            key = (str(tensor.device), int(storage._cdata), storage.data_ptr())
            size = storage.nbytes()
            storages[key] = size
            owned = roles.setdefault(role, {})
            if key not in owned:
                owned[key] = size
                sample = examples.setdefault(role, [])
                if len(sample) < self.MAX_EXAMPLES:
                    sample.append(dict(device=key[0], storage_id=key[1], address=key[2], bytes=size,
                                       offset=tensor.storage_offset(), dtype=str(tensor.dtype)))
        return dict(roles={k: dict(storages=len(v), bytes=sum(v.values())) for k, v in roles.items()},
                    sampled_storage_bytes=sum(storages.values()), examples=examples, truncated=truncated)

    def record(self, boundary, *, context=None, operands=None, **extra):
        context = self.drain.context() if context is None else context
        if context is None:
            return
        call = context["call"]
        count = self.counts.get(call, 0)
        self.counts[call] = count + 1
        if count >= self.MAX_EVENTS and boundary not in ("call_begin", "call_return"):
            if count == self.MAX_EVENTS:
                self.emit("ownership_limit", **context)
            return
        detail = {}
        try:
            detail["stream"] = str(self.torch.cuda.current_stream().cuda_stream)
            if operands is None:
                stats = self.torch.cuda.memory_stats()
                detail["allocator"] = {key: stats.get(key) for key in self.FIELDS}
            else:
                detail["storage"] = self.summarize(operands)
        except Exception as error:
            detail["unavailable"] = type(error).__name__
        self.emit("ownership", **context, **extra, **detail, boundary=boundary,
                  layer=self.layer, monotonic_ns=monotonic_ns())

    def fp8(self, role, operands):
        for wrapped in operands:
            for field in self.FP8_FIELDS:
                value = getattr(wrapped, field, None)
                if value is not None:
                    yield f"{role}{field}", value

    def wrap_layer(self, original):
        @wraps(original)
        def run(f_layer, b_layer, *args, **kwargs):
            if self.drain.context() is None or b_layer is None:
                return original(f_layer, b_layer, *args, **kwargs)
            previous = self.layer
            self.layer = b_layer.layer.layer_number
            try:
                return original(f_layer, b_layer, *args, **kwargs)
            finally:
                self.layer = previous
        return run

    def wrap_release(self, original):
        @wraps(original)
        def release(plan):
            self.record("layer_release_begin", layer_released=plan.layer.layer_number)
            result = original(plan)
            self.record("layer_release_return")
            return result
        return release

    def wrap_backward(self, original):
        @wraps(original)
        def run(experts, ctx, dy):
            if self.drain.context() is None:
                return original(experts, ctx, dy)
            def saved():
                yield "output_gradient", dy
                rows, retained = ctx.saved_rows or ((), ())
                yield from self.fp8("saved_fc1_rows", rows)
                yield from self.fp8("saved_fc1_preactivation", retained or ())
                for pair in experts._weights.values():
                    yield from self.fp8("versioned_weights", pair)
            # Do not unpack saved_tensors a second time: it may run user hooks.
            self.record("expert_backward_begin", operands=saved(), adapter=id(experts),
                        pending=len(experts._pending), outstanding=experts._outstanding,
                        weight_version=[version for _, version, _ in (ctx.version or ())])
            result = original(experts, ctx, dy)
            self.record("expert_backward_return", operands=iter(zip(("input_gradient", "router_gradient"), result)),
                        adapter=id(experts), pending=len(experts._pending),
                        handoff=id(experts._pending[-1]) if experts._pending else None,
                        saved_rows_cleared=ctx.saved_rows is None)
            return result
        return run

    def wrap_gemm(self, original):
        @wraps(original)
        def run(backend, operation, a, b, out, *args, **kwargs):
            if self.drain.context() is None or operation not in ("fc1_wgrad", "fc2_wgrad"):
                return original(backend, operation, a, b, out, *args, **kwargs)
            def operands():
                yield from self.fp8("column_a", a)
                yield from self.fp8("column_b", b)
                for value in out:
                    yield "fp32_main_grad", value
            self.record(f"{operation}_begin", operands=operands())
            result = original(backend, operation, a, b, out, *args, **kwargs)
            self.record(f"{operation}_return")
            return result
        return run

    def wrap_drain(self, original):
        @wraps(original)
        def run(experts, *args, **kwargs):
            if self.drain.context() is None:
                return original(experts, *args, **kwargs)
            def queued():
                if experts._pending:
                    record = experts._pending[0]
                    for op, operands in (("fc2", record.fc2), ("fc1", record.fc1)):
                        for side, values in zip(("a", "b"), operands):
                            yield from self.fp8(f"{op}_{side}", values)
            self.record("wgrad_drain_begin", operands=queued(), adapter=id(experts),
                        pending=len(experts._pending),
                        handoff=id(experts._pending[0]) if experts._pending else None)
            result = original(experts, *args, **kwargs)
            self.record("wgrad_drain_return", adapter=id(experts), pending=len(experts._pending))
            return result
        return run

    def wrap_exchange(self, original, operation):
        @wraps(original)
        def run(buffer, x, *args, **kwargs):
            if self.drain.context() is None:
                return original(buffer, x, *args, **kwargs)
            def inputs():
                yield "bf16_input", x
                yield "router_gradient_input", kwargs.get("topk_weights")
                handle = kwargs.get("handle", args[0] if args else None)
                if isinstance(handle, (tuple, list)):
                    for i, value in enumerate(handle):
                        yield f"handle_{i}", value
            self.record(f"reverse_{operation}_begin", operands=inputs())
            result = original(buffer, x, *args, **kwargs)
            values = [("bf16_output", result[0])]
            if operation == "combine":
                values.append(("router_gradient_output", result[1]))
            self.record(f"reverse_{operation}_return", operands=iter(values))
            return result
        return run

    def wrap_p2p(self, original):
        @wraps(original)
        def post(**kwargs):
            if self.drain.context() is None:
                return original(**kwargs)
            keys = ("tensor_send_prev", "tensor_recv_prev", "tensor_send_next", "tensor_recv_next")
            self.record("p2p_post_begin", operands=((k, kwargs.get(k)) for k in keys),
                        prev=kwargs.get("prev_pipeline_rank"), next=kwargs.get("next_pipeline_rank"))
            result = original(**kwargs)
            self.record("p2p_post_return", requests=len(result))
            return result
        return post


def pp1_allocator_requested(environment, ownership, kda_release):
    """Admit the allocator observer only atop the signed full-depth ownership recipe."""
    setting = environment.get(PP1_ALLOCATOR_TRACE, "0")
    if setting == "0":
        return False
    if setting != "1" or not (ownership and kda_release):
        raise ValueError("PP1 allocator trace requires the signed KDA ownership recipe")
    return True


def pp1_lifetime_requested(environment, allocator):
    """Require the stage-1 allocator probe for the narrower lifetime trace."""
    setting = environment.get(PP1_LIFETIME_TRACE, "0")
    if setting == "0":
        return False
    if setting != "1" or not allocator:
        raise ValueError("PP1 lifetime trace requires the stage-1 allocator probe")
    return True


def pp1_completion_requested(environment, lifetime):
    """Enable GPU markers only with the matched allocator history."""
    setting = environment.get(PP1_COMPLETION_TRACE, "0")
    if setting == "0":
        return False
    if setting != "1" or not lifetime:
        raise ValueError("PP1 completion trace requires the PP1 lifetime trace")
    return True


PP1_EP_LABEL = "apertus_pp1_ep:"
PP1_COMPLETION_LABEL = "apertus_pp1_completion:"


def pp1_ep_metadata(call, operation, role, *, storage_bytes=None, host_stream=None, comm_stream=None):
    """Encode scalar-only, generation-local evidence in an allocator event."""
    return PP1_EP_LABEL + json.dumps(dict(call=call, operation=operation, role=role,
                                          storage_bytes=storage_bytes, host_stream=host_stream,
                                          comm_stream=comm_stream), separators=(",", ":"))


def pp1_ep_labels(events):
    """Track EP labels only across an uninterrupted address lifetime in the ring suffix."""
    live, pending = {}, {}
    completed = Counter()
    for event in events:
        action = event["action"]
        if action not in ("alloc", "annotate", "free_requested", "free_completed"):
            continue
        address = event["addr"]
        if action == "free_completed":
            live.pop(address, None)
            request, labels = pending.pop(address, ({}, {}))
            size = event["size"]
            if labs := {k: v for k, v in labels.items()
                        if k == "scope" or v["storage_bytes"] in (size, request["size"])}:
                label_kind = next(k for k in ("output", "scope", "input") if k in labs)
                label = labs[label_kind]
                completed[label_kind, label["operation"], label["role"]] += size
        elif action == "free_requested":
            pending[address] = (event, live.pop(address, {}))
        else:
            if action == "alloc":
                live.pop(address, None)
                pending.pop(address, None)
            if address in pending:
                continue  # An annotation after the free request is not a live observation.
            metadata = event.get("user_metadata", "")
            if not isinstance(metadata, str) or not metadata.startswith(PP1_EP_LABEL):
                continue
            label = json.loads(metadata[len(PP1_EP_LABEL):])
            labels = live.setdefault(address, {})
            if action == "alloc":
                labels["scope"] = label
            else:
                # Keep input and output evidence separately; prefer the last observation of each.
                labels["output" if label["role"].startswith("out.") else "input"] = label
    return pending, completed


def bounded_frames(frames):
    """Keep raw frames for a bounded number of examples without copying full stacks."""
    return [[str(f.get("filename", ""))[-200:], f.get("line"), str(f.get("name", ""))[:100]]
             for f in frames[:12]]


def pp1_completion_lifetimes(snapshot, device, addresses):
    """Join labeled uses and frees only when their allocation starts in the retained suffix."""
    live, ended = {}, []
    for event in snapshot["device_traces"][device]:
        addr = event.get("addr")
        if addr not in addresses:
            continue
        action = event["action"]
        if action == "alloc":
            live[addr] = dict(address=addr, alloc_stream=event["stream"], alloc_size=event["size"],
                              alloc_time_us=event.get("time_us"), frames=bounded_frames(event.get("frames", ())),
                              uses=[], ep_scope_or_tag=str(event.get("user_metadata", "")).startswith(PP1_EP_LABEL))
        elif (item := live.get(addr)) is not None:
            if action == "annotate" and "free_requested" not in item:
                metadata = event.get("user_metadata", "")
                if isinstance(metadata, str) and metadata.startswith(PP1_COMPLETION_LABEL):
                    label = json.loads(metadata[len(PP1_COMPLETION_LABEL):])
                    if label["storage_bytes"] == event["size"] == item["alloc_size"]:
                        item["uses"].append(label)
                elif isinstance(metadata, str) and metadata.startswith(PP1_EP_LABEL):
                    item["ep_scope_or_tag"] = True
            elif action == "free_requested" and event["size"] == item["alloc_size"]:
                item["free_requested"] = event.get("time_us")
            elif action == "free_completed":
                if "free_requested" in item and event["size"] == item["alloc_size"] and item["uses"]:
                    item.update(state="free_completed", free_completed=event.get("time_us"))
                    ended.append(item)
                del live[addr]
    for seg in snapshot["segments"]:
        if seg["device"] != device:
            continue
        for block in seg["blocks"]:
            item = live.get(block["address"])
            if not item or not item["uses"] or block["requested_size"] != item["alloc_size"]:
                continue
            state = block["state"]
            if state == "active_allocated" and "free_requested" not in item:
                item["state"] = "live"
            elif state in ("active_pending_free", "active_awaiting_free") and "free_requested" in item:
                item["state"] = "awaiting_free"
            else:
                continue
            item["block_bytes"] = block["size"]
            ended.append(item)
    # A candidate downstream alias or KDA input alone isn't a matched cohort.
    matched = []
    for item in ended:
        roles = {use["role"] for use in item["uses"]}
        cohorts = sorted(roles & {"combine.input", "combine.output", "dispatch.output"})
        if ("combine.input" in roles and any(
                path.endswith("/transformer_engine/pytorch/triton/permutation.py")
                and name == "unpermute_with_mask_map" for path, _, name in item["frames"])
                and any(name == "moe_permute_mask_map_backward" for _, _, name in item["frames"])):
            cohorts.append("te_backward_unpermute")
        if "kda.input" in roles and not item["ep_scope_or_tag"] and roles == {"kda.input"}:
            cohorts.append("kda.input")
        if cohorts:
            item["cohorts"] = cohorts
            matched.append(item)
    return matched


class PP1CompletionTrace:
    """Bounded, nonblocking stream markers joined to the unmodified allocator history."""

    FIRST, LAST = 257, 263
    PER_CALL = 6
    NODES = ("mlp", "moe_pre_dispatch", "attn")

    def __init__(self, cuda, emit, progress, enabled):
        self.cuda, self.emit, self.progress, self.enabled = cuda, emit, progress, enabled
        self.counts = Counter()
        self.serial = 0
        self.addresses, self.outputs = set(), set()
        self.waits, self.markers = {}, {}
        self.failed = False

    def current(self):
        ctx = self.progress()
        if (not self.failed and self.enabled() and ctx and ctx["backward"] is not None and ctx["forward"] is None
                and self.FIRST <= ctx["call"] <= self.LAST):
            return ctx["call"]
        return None

    def ticket(self, call, kind):
        key = call, kind
        self.counts[key] += 1
        if self.counts[key] > self.PER_CALL:
            if self.counts[key] == self.PER_CALL + 1:
                self.emit("pp1_completion_cap", call=call, kind=kind)
            return None
        self.serial += 1
        return self.serial

    def error(self, call, boundary, error):
        self.failed = True
        self.emit("pp1_completion_error", call=call, boundary=boundary, error=str(error)[:512])

    def annotate(self, value, call, ticket, role, *, only_output_alias=False):
        if not getattr(value, "is_cuda", False):
            return False
        storage = value.untyped_storage()
        addr, size = storage.data_ptr(), storage.nbytes()
        if not addr or not size or (only_output_alias and addr not in self.outputs):
            return False
        label = dict(call=call, ticket=ticket, role=role, storage_bytes=size)
        self.cuda.memory._annotate_tensor(value, PP1_COMPLETION_LABEL + json.dumps(label, separators=(",", ":")))
        self.addresses.add(addr)
        if role.endswith(".output"):
            self.outputs.add(addr)
        return True

    def mark(self, call, ticket, kind, stream):
        event = self.cuda.Event(enable_timing=False)
        event.record(stream)
        self.markers[ticket, kind] = (event, False)
        self.emit("pp1_completion_mark", call=call, ticket=ticket, kind=kind,
                  stream=int(stream.cuda_stream), monotonic_ns=monotonic_ns())

    def wrap_exchange(self, original, operation):
        @wraps(original)
        def exchange(buffer, x, *args, **kwargs):
            call = self.current()
            h = kwargs.get("handle", args[0] if args else None)
            pos = 11 if operation == "dispatch" else 5  # index after x in the pinned internode signatures
            async_finish = kwargs.get("async_finish", args[pos] if len(args) > pos else False)
            if call is None or not async_finish or h is None or isinstance(x, (tuple, list)):
                return original(buffer, x, *args, **kwargs)
            ticket = self.ticket(call, operation)
            if ticket is not None:
                try:
                    if operation == "combine":
                        self.annotate(x, call, ticket, "combine.input")
                    self.emit("pp1_completion_exchange_enter", call=call, ticket=ticket, kind=operation)
                except Exception as exc:
                    self.error(call, "exchange_enter", exc)
            result = original(buffer, x, *args, **kwargs)
            x = h = args = kwargs = None
            if ticket is not None and not self.failed:
                try:
                    self.emit("pp1_completion_exchange_return", call=call, ticket=ticket, kind=operation)
                    if not self.annotate(result[0], call, ticket, f"{operation}.output"):
                        return result
                    overlap = result[-1]
                    if overlap.event is None:
                        raise ValueError("async internode exchange returned no native event")
                    stream = buffer.get_comm_stream()
                    if int(stream.cuda_stream) != int(buffer.runtime.get_comm_stream()):
                        raise ValueError("Python and native DeepEP communication streams differ")
                    self.waits[id(overlap)] = (ref(overlap), call, ticket)
                    self.mark(call, ticket, "producer_after_native_record", stream)
                except Exception as exc:
                    self.error(call, "exchange_return", exc)
            return result
        return exchange

    def wrap_wait(self, original):
        @wraps(original)
        def wait(overlap, *args, **kwargs):
            target = self.waits.pop(id(overlap), None)
            if self.failed or target is None or target[0]() is not overlap:
                return original(overlap, *args, **kwargs)
            _, call, ticket = target
            self.emit("pp1_completion_wait_enter", call=call, ticket=ticket)
            result = original(overlap, *args, **kwargs)
            try:
                self.emit("pp1_completion_wait_enqueued", call=call, ticket=ticket)
                self.mark(call, ticket, "caller_after_existing_wait", self.cuda.current_stream())
            except Exception as exc:
                self.error(call, "wait_return", exc)
            return result
        return wait

    def wrap_consumer(self, original, kind):
        @wraps(original)
        def consume(*args, **kwargs):
            call = self.current()
            owner = args[0] if kind != "kda" else None
            name = "kda" if kind == "kda" else getattr(owner, "name", None)
            if (call is None or (kind == "node" and name not in self.NODES)
                    or (kind == "wgrad" and name != "mlp")):
                return original(*args, **kwargs)
            boundary = f"{name}.{kind}"
            ticket, tagged = None, False
            try:
                if kind == "node":
                    value = args[1:]
                elif kind == "wgrad":
                    value = getattr(owner, "output_grads", None)
                else:
                    value = (args[8] if len(args) > 8 else kwargs.get("do"),)
                ticket = self.ticket(call, boundary)
                if ticket is not None:
                    for grad in value or ():
                        tagged |= self.annotate(grad, call, ticket,
                                                "kda.input" if kind == "kda" else boundary,
                                                only_output_alias=kind != "kda")
                    if kind == "kda":
                        self.emit("pp1_completion_kda_input", call=call, ticket=ticket, tagged=tagged)
            except Exception as exc:
                self.error(call, boundary, exc)
            finally:
                # Do not hold delayed-wgrad gradients across the original release.
                value = grad = None
            result = original(*args, **kwargs)
            args = kwargs = None
            if tagged and not self.failed:
                try:
                    stream = self.cuda.current_stream() if kind == "kda" else owner.stream
                    self.mark(call, ticket, boundary, stream)
                except Exception as exc:
                    self.error(call, boundary, exc)
            return result
        return consume

    def sample(self, call, phase):
        """Query only at existing schedule boundaries; record one receipt per state change."""
        if self.failed or not self.FIRST <= call <= self.LAST:
            return
        for key, (overlap_ref, producer_call, ticket) in tuple(self.waits.items()):
            if overlap_ref() is None:
                del self.waits[key]
                self.emit("pp1_completion_wait_unseen", call=producer_call, ticket=ticket)
        for (ticket, kind), (event, seen_not_ready) in tuple(self.markers.items()):
            try:
                complete = event.query()
            except Exception as exc:
                self.error(call, "query", exc)
                return
            if complete or not seen_not_ready:
                self.emit("pp1_completion_query", call=call, phase=phase, ticket=ticket, kind=kind,
                          state="complete" if complete else "not_ready", monotonic_ns=monotonic_ns())
            if complete:
                del self.markers[ticket, kind]
            else:
                self.markers[ticket, kind] = (event, True)

    def close(self):
        if self.markers or self.waits:
            self.emit("pp1_completion_unresolved", markers=[list(key) for key in self.markers],
                      waits=[value[2] for value in self.waits.values()])
        self.markers.clear()
        self.waits.clear()


def allocator_origin(frames):
    """Classify the innermost recognizable allocation site, not its current owner."""
    for frame in frames:
        filename = frame.get("filename", "")
        name = frame.get("name", "")
        if "/megatron/core/transformer/moe/resident_fp8.py" in filename:
            kind = "resident_weight_cache" if name == "_get_weights" else "resident_experts"
        elif ("/moe/shared_experts.py" in filename or "/moe/moe_layer.py" in filename
              and name == "shared_experts_compute"):
            kind = "shared_experts"
        elif (any(path in filename for path in ("/moe/token_dispatcher.py", "/moe/fused_a2a.py",
                                               "/moe/router.py", "/deep_ep/"))
              or filename.endswith("/fine_grained_callables.py") and name in (
                  "pre_dispatch_fwd", "post_dispatch_fwd", "submodule_dispatch_forward",
                  "submodule_combine_forward", "submodule_post_combine_forward")):
            kind = "routing_dispatch_combine"
        elif (any(path in filename for path in ("/moe/experts.py", "/moe/moe_utils.py"))
              or filename.endswith("/fine_grained_callables.py") and name == "submodule_moe_forward"):
            kind = "routed_mlp_other"
        elif any(path in filename for path in ("/kimi_delta_attention.py", "/gated_delta_net.py",
                                               "/fla/ops/kda/", "/fla/modules/convolution/")):
            kind = "kda"
        elif any(path in filename for path in ("/transformer/attention.py", "/dot_product_attention/",
                                               "/fusions/fused_rope", "/rotary_pos_embedding.py",
                                               "/rope_utils.py")):
            kind = "other_attention"
        elif (filename.endswith("/transformer_layer.py") and name == "_forward_attention"):
            kind = "attention_boundary_other"
        elif (any(path in filename for path in ("/pipeline_parallel/p2p_communication.py",
                                                "/pipeline_parallel/combined_1f1b.py",
                                                "/pipeline_parallel/schedules.py"))
              and name not in ("combined_1f1b_schedule_for_interleaved_pipelining",
                               "forward_backward_pipelining_with_interleaving")):
            kind = "pipeline_schedule"
        else:
            continue
        site = f"{filename.rsplit('/', 1)[-1]}:{frame.get('line', '?')}:{name}"
        return kind, site[:160]
    return "unattributed", "unmatched Python stack" if frames else "no Python stack"


def resident_weight_storages(chunks):
    """Read scalar metadata from the live resident cache; never keep a tensor reference."""
    found = {}
    for chunk in chunks:
        for module in chunk.modules():
            adapter = getattr(module, "_resident_fp8", None)
            if adapter is None:
                continue
            for weights in adapter._weights.values():
                for weight in weights:
                    for field in DrainOwnership.FP8_FIELDS:
                        tensor = getattr(weight, field, None)
                        if tensor is not None:
                            storage = tensor.untyped_storage()
                            if storage.nbytes():
                                found[storage.data_ptr()] = storage.nbytes()
    return found


def summarize_allocator(snapshot, device, history_limit, resident=None, *, lifetime=False):
    """Count every Torch block; keep bounded allocation sites and free-request examples."""
    states = ("active_allocated", "active_awaiting_free", "inactive")
    raw_states = Counter()
    traces = snapshot["device_traces"]
    if not 0 <= device < len(traces) or len(traces[device]) > history_limit:
        raise ValueError("unexpected allocator trace device or capacity")
    events = traces[device]
    ep, completed = pp1_ep_labels(events) if lifetime else ({}, Counter())
    ep_bytes = Counter()
    state_bytes = dict.fromkeys(states, 0)
    requested = dict.fromkeys(states[:2], 0)
    origins = {state: Counter() for state in states[:2]}
    sites = {state: Counter() for state in states[:2]}
    streams = {state: Counter() for state in states}
    latest = {}
    actions = Counter()
    for event in events:
        action = event["action"]
        actions[action] += 1
        if action in ("alloc", "free_requested", "free_completed"):
            latest[event["addr"]] = event
    pending_examples = []
    resident = resident or {}
    resident_matched = resident_blocks = 0
    matched = segments_bytes = segments = 0
    for segment in snapshot["segments"]:
        if segment["device"] != device:
            continue
        segments += 1
        segments_bytes += segment["total_size"]
        stream = segment["stream"]
        for block in segment["blocks"]:
            raw_state, size = block["state"], block["size"]
            # Image 910's libtorch_python emits this name for the documented pending state.
            state = "active_awaiting_free" if raw_state == "active_pending_free" else raw_state
            if state not in state_bytes:
                raise ValueError(f"unknown allocator block state: {raw_state!r}")
            raw_states[raw_state] += size
            state_bytes[state] += size
            streams[state][stream] += size
            if state == "inactive":
                continue
            requested[state] += block["requested_size"]
            frames = block.get("frames", ())
            kind, site = allocator_origin(frames)
            address = block["address"]
            if state == "active_allocated" and address in resident and resident[address] <= size:
                resident_matched += resident[address]
                resident_blocks += size
                kind = "resident_weight_cache"
            origins[state][kind] += size
            sites[state][kind, site] += size
            if state == "active_awaiting_free":
                event = latest.get(address, {})
                matches = (event.get("action") == "free_requested"
                           and event.get("size") in (size, block["requested_size"]))
                if matches:
                    matched += size
                labels = {}
                if matches and address in ep and ep[address][0] is event:
                    labels = {k: v for k, v in ep[address][1].items()
                              if k == "scope" or v["storage_bytes"] in (size, block["requested_size"])}
                if labels:
                    # One bucket per block; an input label is evidence of use, not where it was allocated.
                    label_kind = next(k for k in ("output", "scope", "input") if k in labels)
                    label = labels[label_kind]
                    ep_bytes[kind, label_kind, label["operation"], label["role"]] += size
                key = (size, address)
                limit = 48 if lifetime else 12
                if len(pending_examples) == limit and key <= pending_examples[0][0]:
                    continue
                example = dict(address=address, block_bytes=size, allocation_stream=stream,
                               allocation_origin=kind, allocation_site=site)
                if matches:
                    example.update(free_request_stream=event["stream"],
                                   free_request_site=allocator_origin(event.get("frames", ()))[1])
                if lifetime:
                    example.update(allocation_frames=bounded_frames(frames), ep_labels=labels)
                    if matches:
                        example["free_request_frames"] = bounded_frames(event.get("frames", ()))
                if len(pending_examples) < limit:
                    heappush(pending_examples, (key, example))
                else:
                    heapreplace(pending_examples, (key, example))
    if not segments or sum(state_bytes.values()) != segments_bytes:
        raise ValueError("allocator block bytes do not reconcile to mapped segments")
    return dict(segments=segments, segment_bytes=segments_bytes, block_bytes_by_state=state_bytes,
                block_bytes_by_raw_state=raw_states,
                requested_bytes_by_state=requested, origin_bytes_by_state=origins,
                top_sites_by_state={s: [[*key, size] for key, size in c.most_common(20)]
                                    for s, c in sites.items()},
                top_segment_streams_by_state={s: c.most_common(12) for s, c in streams.items()},
                pending_examples=[example for _, example in sorted(pending_examples, reverse=True)],
                pending_bytes_with_matching_free_request=matched,
                resident_storage_bytes=sum(resident.values()), resident_storage_bytes_matched=resident_matched,
                resident_matched_block_bytes=resident_blocks,
                history_entries=len(events), history_at_capacity=len(events) == history_limit,
                history_actions=actions,
                pending_ep_label_bytes=[[*key, value] for key, value in ep_bytes.most_common()],
                recent_ep_free_completed_bytes=[[*key, value] for key, value in completed.most_common()])


class PP1AllocatorTrace:
    """Sample Torch's CPU allocator metadata only, on two PP1 ranks."""

    RANKS = (16, 28)
    LIMIT = 4096
    LIFETIME_LIMIT = 32768
    EP_START = 248
    WINDOWS = {1: "fill", 257: "drain"}
    END = {9, 263}
    FILL = {(n, phase) for n in (1, 2, 5, 6) for phase in ("enter", "return")} | {(9, "return")}
    DRAIN = {(257, "enter"), (259, "enter"), (259, "return"), (260, "return"),
             (263, "enter"), (263, "return")}

    def __init__(self, cuda, emit, lifetime=False, completion=None):
        self.cuda, self.emit = cuda, emit
        self.memory = cuda.memory
        self.lifetime = lifetime
        self.completion = completion
        self.window = None
        self.failed = False
        self.ep_failed = False
        self.ep_counts = Counter()

    def wrap_ep(self, original, operation, progress):
        """Tag visible buffers and allocations within the pinned internode wrappers."""
        def annotate(value, role, call, host_stream, comm_stream):
            if isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    annotate(item, f"{role}.{i}", call, host_stream, comm_stream)
            elif getattr(value, "is_cuda", False):
                storage = value.untyped_storage()
                size = storage.nbytes()
                if size and storage.data_ptr():
                    self.memory._annotate_tensor(value, pp1_ep_metadata(
                        call, operation, role, storage_bytes=size, host_stream=host_stream,
                        comm_stream=comm_stream))

        @wraps(original)
        def wrapped(buffer, x, *args, **kwargs):
            ctx = progress()
            if (self.failed or self.ep_failed or self.window != "actions" or ctx is None
                    or not self.EP_START <= ctx["call"] <= 263):
                return original(buffer, x, *args, **kwargs)
            call = ctx["call"]
            previous = None
            try:
                host_stream = int(self.cuda.current_stream().cuda_stream)
                comm_stream = int(buffer.get_comm_stream().cuda_stream)
                previous = self.memory._get_memory_metadata()
                annotate(x, "in.tokens", call, host_stream, comm_stream)
                annotate(kwargs.get("handle", args[0] if args else None), "in.handle",
                         call, host_stream, comm_stream)
                self.memory._set_memory_metadata(pp1_ep_metadata(
                    call, operation, "scope", host_stream=host_stream, comm_stream=comm_stream))
            except Exception as error:
                self.ep_failed = True
                self.emit("pp1_lifetime_error", call=call, operation=operation, error=str(error)[:512])
            try:
                result = original(buffer, x, *args, **kwargs)
            finally:
                if previous is not None:
                    try:
                        self.memory._set_memory_metadata(previous)
                    except Exception as error:
                        self.ep_failed = True
                        self.emit("pp1_lifetime_error", call=call, operation=operation, error=str(error)[:512])
            if not self.ep_failed:
                try:
                    fields = ("tokens", "topk_idx", "topk_weights") if operation == "dispatch" else (
                        "tokens", "topk_weights")
                    for i, name in enumerate(fields):
                        annotate(result[i], f"out.{name}", call, host_stream, comm_stream)
                    if operation == "dispatch":
                        annotate(result[4], "out.handle", call, host_stream, comm_stream)
                    self.ep_counts[operation] += 1
                except Exception as error:
                    self.ep_failed = True
                    self.emit("pp1_lifetime_error", call=call, operation=operation, error=str(error)[:512])
            return result

        return wrapped

    def close(self):
        """Stop history in both the normal and exception paths."""
        if self.window is not None:
            self.window = None
            try:
                self.memory._record_memory_history(enabled=None)
            except Exception as error:
                self.failed = True
                self.emit("pp1_allocator_error", boundary="disable", error=str(error)[:512])

    def observe(self, phase, progress, get_chunk, get_resident):
        """Write summaries before the next training call can fail."""
        call = progress["call"]
        key = (call, phase)
        if self.completion is not None:
            self.completion.sample(call, phase)
        start_actions = self.lifetime and key == (self.EP_START, "enter")
        if self.failed or not (start_actions or key in self.FILL | self.DRAIN):
            return
        start = monotonic_ns()
        try:
            limit = self.LIFETIME_LIMIT if self.lifetime else self.LIMIT
            if start_actions:
                self.window = "actions"
                self.memory._record_memory_history(enabled="all", context="all", stacks="python",
                                                   max_entries=limit, clear_history=True)
                self.emit("pp1_lifetime_actions_begin", call=call, history_limit=limit)
                return
            if phase == "enter" and call in self.WINDOWS and (not self.lifetime or call == 1):
                self.window = self.WINDOWS[call]
                self.memory._record_memory_history(
                    enabled="state" if self.window == "fill" else "all",
                    context="state" if self.window == "fill" else "all",
                    stacks="python", max_entries=limit, clear_history=True)
            forward = key in self.FILL
            if self.window != ("fill" if forward else "actions" if self.lifetime else "drain"):
                raise ValueError("unexpected allocator history window")
            virtual_id = progress["forward" if forward else "backward"]
            opposite = progress["backward" if forward else "forward"]
            if type(virtual_id) is not int or opposite is not None:
                raise ValueError("unexpected PP1 fill/drain schedule")
            chunk = get_chunk(virtual_id, forward=forward)
            device = self.cuda.current_device()
            snapshot = self.memory._snapshot()
            data = summarize_allocator(snapshot, device, limit, get_resident(),
                                       lifetime=self.lifetime and not forward)
            stats = self.cuda.memory_stats()
            counters = {k: stats[k] for k in DrainOwnership.FIELDS}
            self.emit("pp1_allocator", call=call, phase=phase, window="fill" if forward else "drain", chunk=chunk,
                      forward=progress["forward"], backward=progress["backward"], device=device,
                       snapshot_ns=monotonic_ns() - start, allocator=counters,
                       ep_calls_annotated=dict(self.ep_counts), **data)
            if self.completion is not None and not forward:
                self.emit("pp1_completion_lifetimes", call=call, phase=phase,
                          history_at_capacity=data["history_at_capacity"],
                          lifetimes=pp1_completion_lifetimes(snapshot, device, self.completion.addresses))
        except Exception as error:
            # The diagnostic must not kill otherwise healthy peers on a private API failure.
            self.failed = True
            self.emit("pp1_allocator_error", call=call, phase=phase, error=str(error)[:512])
            self.close()
        finally:
            if phase == "return" and call in self.END and (not self.lifetime or call == 263):
                self.close()
                if self.completion is not None:
                    self.completion.close()


def verify_pp1_allocator(rows, rank, lifetime=False):
    """Require complete and reconciled allocator evidence if the training step succeeds."""
    samples = [r for r in rows if r["event"] == "pp1_allocator"]
    errors = [r for r in rows if r["event"] in ("pp1_allocator_error", "pp1_lifetime_error")]
    action_starts = [r["call"] for r in rows if r["event"] == "pp1_lifetime_actions_begin"]
    if rank not in PP1AllocatorTrace.RANKS:
        if samples or errors or action_starts:
            raise ValueError(f"unexpected PP1 allocator samples on rank {rank}")
        return
    keys = [(r["call"], r["phase"]) for r in samples]
    expected = PP1AllocatorTrace.FILL | PP1AllocatorTrace.DRAIN
    if errors or len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(f"incomplete PP1 allocator evidence on rank {rank}")
    if action_starts != ([PP1AllocatorTrace.EP_START] if lifetime else []):
        raise ValueError(f"unexpected PP1 lifetime history window on rank {rank}")
    if lifetime and not any(all(row["ep_calls_annotated"].get(op, 0) > 0
                               for op in ("dispatch", "combine")) for row in samples):
        raise ValueError(f"PP1 lifetime trace lacks annotated EP calls on rank {rank}")
    for row in samples:
        a, b, c = (row["block_bytes_by_state"][k]
                   for k in ("active_allocated", "active_awaiting_free", "inactive"))
        stats = row["allocator"]
        if (a != stats["allocated_bytes.all.current"] or a + b != stats["active_bytes.all.current"]
                or a + b + c != stats["reserved_bytes.all.current"]):
            raise ValueError(f"PP1 allocator metadata and counters differ on rank {rank}")
    if not any(r["resident_storage_bytes_matched"] for r in samples if r["window"] == "fill"):
        raise ValueError(f"PP1 allocator lacks matched resident weight storage on rank {rank}")


def verify_pp1_completion(rows, rank):
    """Validate the receipts without requiring unresolved GPU work to have completed."""
    trace = [r for r in rows if r["event"].startswith("pp1_completion_")]
    if rank not in PP1AllocatorTrace.RANKS:
        if trace:
            raise ValueError(f"unexpected PP1 completion evidence on rank {rank}")
        return

    def require(condition):
        if not condition:
            raise ValueError(f"missing or inconsistent PP1 completion evidence on rank {rank}")

    snapshots = [(r["call"], r["phase"]) for r in trace if r["event"] == "pp1_completion_lifetimes"]
    require(len(snapshots) == len(PP1AllocatorTrace.DRAIN) and set(snapshots) == PP1AllocatorTrace.DRAIN)
    entered, returned, waiting, waited, markers, states, cohorts = {}, {}, set(), set(), set(), {}, set()
    kda_inputs = set()
    for row in trace:
        event, ticket, kind = row["event"], row.get("ticket"), row.get("kind")
        key = ticket, kind
        if event == "pp1_completion_error":
            require(False)
        elif event == "pp1_completion_exchange_enter":
            require(ticket not in entered)
            entered[ticket] = kind
        elif event == "pp1_completion_exchange_return":
            require(entered.get(ticket) == kind and ticket not in returned)
            returned[ticket] = kind
        elif event == "pp1_completion_wait_enter":
            require(ticket in returned and ticket not in waiting)
            waiting.add(ticket)
        elif event == "pp1_completion_wait_enqueued":
            require(ticket in waiting and ticket not in waited)
            waited.add(ticket)
        elif event == "pp1_completion_kda_input":
            if row["tagged"]:
                require(ticket not in kda_inputs)
                kda_inputs.add(ticket)
        elif event == "pp1_completion_mark":
            require(key not in markers)
            if kind == "producer_after_native_record":
                require(ticket in returned)
            if kind == "caller_after_existing_wait":
                require(ticket in waited)
            if kind == "kda.kda":
                require(ticket in kda_inputs)
            markers.add(key)
        elif event == "pp1_completion_query":
            require(key in markers and row["state"] in ("not_ready", "complete")
                    and states.get(key) not in (row["state"], "complete"))
            states[key] = row["state"]
        elif event == "pp1_completion_lifetimes":
            for generation in row["lifetimes"]:
                cohorts.update(generation["cohorts"])
    require(entered == returned and set(returned.values()) == {"dispatch", "combine"}
            and waited == set(returned))
    require(kda_inputs and kda_inputs == {ticket for ticket, kind in markers if kind == "kda.kda"} and states)
    require({"dispatch.output", "combine.output", "te_backward_unpermute", "kda.input"} <= cohorts)


def verify_ownership(rows, rank):
    """Require interval endpoints on success; unavailable detail is explicit, not a fault finding."""
    calls = {r["call"] for r in rows if r["event"] == "schedule_exit"
             and DRAIN_FIRST_CALL <= r["call"] <= DRAIN_LAST_CALL
             and r["forward"] is None and r["backward"] is not None}
    for boundary in ("call_begin", "call_return"):
        found = [r for r in rows if r["event"] == "ownership" and r["boundary"] == boundary]
        if (not calls or len(found) != len(calls) or {r["call"] for r in found} != calls
                or any("allocator" not in r and "unavailable" not in r for r in found)):
            raise ValueError(f"rank {rank} missing ownership {boundary} evidence")


def verify_backward_drain(rows, rank):
    """A successful update must pass the tail schedule and real optimizer phases."""
    pending, seen, phases = {}, set(), []
    calls = {r["call"]: r["backward"] for r in rows if r["event"] == "schedule_exit"
             and DRAIN_FIRST_CALL <= r["call"] <= DRAIN_LAST_CALL and r["forward"] is None}
    for row in rows:
        event = row["event"]
        if event == "drain_span_limit":
            raise ValueError(f"rank {rank} exhausted drain trace budget")
        if event not in ("drain_enter", "drain_exit"):
            continue
        call, name = row.get("call"), row["boundary"]
        key = call, row["index"]
        if call is None:
            if event == "drain_enter":
                phases.append(name)
        elif call not in calls or row.get("forward") is not None or row["backward"] != calls[call]:
            raise ValueError(f"rank {rank} drain trace outside final backward")
        if event == "drain_enter" and key not in seen:
            seen.add(key)
            pending[key] = row
        elif (event == "drain_exit" and key in pending and pending[key]["boundary"] == name
              and row["monotonic_ns"] >= pending[key]["monotonic_ns"] and row["returned"] is True):
            del pending[key]
        else:
            raise ValueError(f"rank {rank} invalid drain trace span")
    if (not calls or pending or phases != list(BackwardDrainTrace.PHASES)
            or {c for c, _ in seen if c is not None} != calls.keys()):
        raise ValueError(f"rank {rank} missing backward drain or optimizer evidence")


def compile_threads(environment):
    """Read the allowed compiler profile; older frozen checks used four threads."""
    requested = environment.get("TORCHINDUCTOR_COMPILE_THREADS", str(COMPILE_THREADS))
    if requested == "1":
        if any(environment.get(key) != value for key, value in SERIAL_BUILD_ENV.items()):
            raise ValueError("one-thread Inductor requires the full serial build environment")
        return 1
    if requested != str(COMPILE_THREADS):
        raise ValueError(f"expected {COMPILE_THREADS} Inductor compile threads or serial profile, got {requested!r}")
    return COMPILE_THREADS


def verify_compile_threads(effective):
    """Reject a missing or ignored Inductor limit before the diagnostic runs."""
    expected = compile_threads(os.environ)
    requested = os.environ.get("TORCHINDUCTOR_COMPILE_THREADS")
    if requested != str(expected) or type(effective) is not int or effective != expected:
        raise ValueError(f"expected {expected} Inductor compile threads, "
                         f"requested {requested!r}, effective {effective}")
    return ({"serial_build_environment": {key: os.environ[key] for key in SERIAL_BUILD_ENV}}
            if expected == 1 else {})


def trace_boundary(original, name, observe, active, describe=None, describe_result=None):
    """Log entry and exit of a native call without synchronizing or retaining its tensors."""
    @wraps(original)
    def wrapped(*args, **kwargs):
        context = active()
        if context is None:
            return original(*args, **kwargs)
        detail = describe(*args, **kwargs) if describe is not None else {}
        observe(f"{name}_enter", **context, **detail)
        result = original(*args, **kwargs)
        detail = describe_result(result) if describe_result is not None else {}
        observe(f"{name}_exit", **context, **detail)
        return result

    return wrapped


def post_combine_profile(frozen):
    """Admit only the signed, matched one-update replay diagnostic."""
    flags = [a for a in frozen["args"] if a.split("=", 1)[0] == POST_COMBINE_FLAG]
    if not flags:
        return False
    env, procedure = frozen["environment"], frozen["procedure"]
    snapshot = frozen["source_snapshot"]
    args = frozen["args"]
    commit = frozen["source"]["commit"]
    local_results = commit == SAVE_LOCAL_SOURCE
    gloo = commit in (SAVE_GLOO_SOURCE, SAVE_LOCAL_SOURCE)
    expected_source = {
        SAVE_LOCAL_SOURCE: (SAVE_LOCAL_SOURCE, SAVE_LOCAL_TREE, SAVE_LOCAL_ARCHIVE, SAVE_LOCAL_MANIFEST),
        SAVE_GLOO_SOURCE: (SAVE_GLOO_SOURCE, SAVE_GLOO_TREE, SAVE_GLOO_ARCHIVE, SAVE_GLOO_MANIFEST),
    }.get(commit, (POST_COMBINE_SOURCE, POST_COMBINE_TREE, POST_COMBINE_ARCHIVE, POST_COMBINE_MANIFEST))
    if procedure.get("checkpoint") is True:
        suffix = SYNC_SAVE_ARGS + ((SAVE_GLOO_FLAG,) if gloo else ()) + (SAVE_LOCAL_FLAGS if local_results else ())
        if tuple(args[-len(suffix):]) != suffix:
            raise ValueError("unexpected synchronous replay checkpoint options")
        args = args[:-len(suffix)]
    if gloo and (
        procedure.get("checkpoint") is not True or env.get("GLOO_SOCKET_IFNAME") != "hsn0"
        or frozen["scratch_root"] != SAVE_GLOO_SCRATCH or frozen["cache"]["mode"] != "cold"
        or (frozen["resources"]["nodes"], frozen["resources"]["gpus_per_node"]) != (16, 4)
    ):
        raise ValueError("unexpected full-layout Gloo save inputs")
    disabled = (NOTIFY_TRACE, DEPENDENCY_TRACE, PREFIX_TRACE, P2P_PAIR_TRACE, LATER_P2P_TRACE,
                LATER_PHASE_TRACE, REVERSE_READY_TRACE, STALL_TRACE, HANDOFF_TRACE, OWNERSHIP_TRACE,
                REDUCED_DRAIN_TRACE, PP1_ALLOCATOR_TRACE, PP1_LIFETIME_TRACE, PP1_COMPLETION_TRACE)
    if (
        flags != [POST_COMBINE_FLAG]
        or sha256_bytes(json.dumps(args, separators=(",", ":")).encode()).hexdigest()
        != POST_COMBINE_ARGS
        or frozen["entrypoint"] != "pretrain_gpt.py"
        or (frozen["source"]["commit"], snapshot["tree"], snapshot["sha256"], snapshot["manifest_sha256"])
        != expected_source
        or frozen["image"]["sha256"] != CK_IMAGE
        or env.get(CK_PREWARM) != CK_NODE_VERIFIED or env.get(UCCL_CPU_TIMEOUT) != "600"
        or any(env.get(key, "0") != "0" for key in disabled)
        or procedure["kind"] != "probe" or procedure.get("checkpoint", False) not in (False, True)
        or procedure["timeout"] != 2700 or procedure["gpu_identity_timeout"] != 600
        or procedure.get("auxiliary_source") != KDA_RELEASE
        or not procedure.get("memory_telemetry")
    ):
        raise ValueError("unexpected full-layout post-combine replay inputs")
    return True


def verify_checkpoint_socket_path(tmpdir):
    """Check the pinned Python Manager address budget before starting training."""
    parent = Path(tmpdir)
    address = parent / "pymp-XXXXXXXX" / "listener-XXXXXXXX"
    if not parent.is_relative_to(SAVE_GLOO_SCRATCH) or len(os.fsencode(address)) > 107:
        raise ValueError("unexpected full-layout checkpoint socket path")


@contextmanager
def observe_save_metadata(dist, wrapper_cls, plan_cls, result_cls, emit, *, memory=None):
    """Check save collectives without moving tensors or adding collectives."""
    gather, broadcast = wrapper_cls.gather_object, dist.broadcast
    default = dist.group.WORLD
    rank = dist.get_rank()
    if dist.get_backend(default) != "nccl" or dist.get_world_size(default) != WORLD:
        raise ValueError("unexpected default checkpoint group")
    stages, group = [], None

    def enter(stage):
        if len(stages) >= len(SAVE_GLOO_STAGES) or stage != SAVE_GLOO_STAGES[len(stages)]:
            raise ValueError("unexpected Gloo save metadata order")
        emit("checkpoint_gloo_enter", stage=stage)

    def finish(stage):
        stages.append(stage)
        emit("checkpoint_gloo_return", stage=stage)
        if memory is not None and stage == "plan":
            memory("plan_return")

    @wraps(gather)
    def observed_gather(wrapper, value):
        nonlocal group
        if (wrapper.group is None or wrapper.group is default or dist.get_backend(wrapper.group) != "gloo"
                or wrapper.get_world_size() != WORLD or wrapper.rank != rank or wrapper.coordinator_rank != 0):
            raise ValueError("unexpected checkpoint metadata gather group")
        if group is None:
            group = wrapper.group
        if group is not wrapper.group:
            raise ValueError("checkpoint metadata gather switched groups")
        if isinstance(value, plan_cls):
            stage = "plan"
        elif isinstance(value, list) and all(isinstance(row, result_cls) for row in value):
            stage = "write_results"
        else:
            raise ValueError("unexpected checkpoint metadata payload")
        enter(stage)
        result = gather(wrapper, value)
        finish(stage)
        return result

    @wraps(broadcast)
    def observed_broadcast(tensor, *args, **kwargs):
        if group is None or kwargs.get("group") is not group:
            return broadcast(tensor, *args, **kwargs)
        if tensor.device.type != "cpu" or tensor.numel() != 1 or kwargs.get("src") != 0:
            raise ValueError("unexpected Gloo save status tensor")
        enter("status")
        result = broadcast(tensor, *args, **kwargs)
        finish("status")
        return result

    wrapper_cls.gather_object, dist.broadcast = observed_gather, observed_broadcast
    try:
        yield
        if (tuple(stages) != SAVE_GLOO_STAGES or dist.group.WORLD is not default
                or dist.get_backend(default) != "nccl"):
            raise ValueError("incomplete Gloo save metadata or changed default group")
    finally:
        wrapper_cls.gather_object, dist.broadcast = gather, broadcast


def checkpoint_memory_snapshot():
    """Read inexpensive Linux counters only; missing procfs data is not a save gate."""
    from apertus_amd.memory_telemetry import fields

    return dict(
        node=fields(Path("/proc/meminfo"), {
            "MemAvailable", "MemFree", "AnonPages", "Dirty", "Writeback", "Shmem", "Unevictable", "Cached",
        }),
        process=fields(Path("/proc/self/status"), {"VmRSS", "VmHWM", "RssAnon", "RssShmem", "VmPin"}),
    )


def checkpoint_writer_items(buckets):
    """Summarize staged tensor metadata without touching payloads or keeping tensor references."""
    largest_item = largest_backing = None
    tensor_items = unavailable = 0
    for _, _, (_, tensors) in buckets:
        for item, tensor in tensors:
            tensor_items += 1
            try:
                info = dict(key=item.index.fqn, dtype=str(tensor.dtype), shape=list(tensor.shape),
                            device=str(tensor.device), logical_bytes=tensor.numel() * tensor.element_size())
            except (AttributeError, NotImplementedError, RuntimeError):
                unavailable += 1
                continue
            try:
                info["backing_bytes"] = tensor.untyped_storage().nbytes()
            except (AttributeError, NotImplementedError, RuntimeError):
                info["backing_bytes"] = None
                unavailable += 1
            if largest_item is None or info["logical_bytes"] > largest_item["logical_bytes"]:
                largest_item = info
            if info["backing_bytes"] is not None and (
                largest_backing is None or info["backing_bytes"] > largest_backing["backing_bytes"]
            ):
                largest_backing = info
    return dict(tensor_items=tensor_items, unavailable=unavailable, largest_item=largest_item,
                largest_backing=largest_backing)


@contextmanager
def observe_checkpoint_writer(writer_cls, memory):
    """Report the writer's setup boundary and logical/backing sizes, without gating it."""
    prepare = writer_cls.prepare_write_data

    @wraps(prepare)
    def observe(writer, *args, **kwargs):
        memory("writer_setup_enter")
        result = prepare(writer, *args, **kwargs)
        # Capture memory before walking the write buckets.
        memory("writer_setup_return", result_queue=type(writer.results_queue).__name__,
               serialized_writers=getattr(writer, "streamed_writer_lock", None) is not None,
               write_buckets=len(writer.write_buckets))
        memory("writer_items", **checkpoint_writer_items(writer.write_buckets))
        return result

    writer_cls.prepare_write_data = observe
    try:
        yield
    finally:
        writer_cls.prepare_write_data = prepare


def observe_sync_save(training, checkpointing, target, emit, saved_updates, *,
                      metadata_gloo=False, local_results=False):
    """Record native checkpoint boundaries and state keys without examining GPU tensors."""
    generate, original_save = checkpointing.generate_state_dict, training.save_checkpoint_and_time
    active = completed = False
    generated = 0

    def memory(phase, **details):
        emit("checkpoint_memory", phase=phase, **details,
             **({} if phase == "writer_items" else checkpoint_memory_snapshot()))

    @wraps(generate)
    def state(*args, **kwargs):
        nonlocal generated
        if active and metadata_gloo:
            memory("state_enter")
        result = generate(*args, **kwargs)
        if active:
            if metadata_gloo:
                memory("state_return")
            scheduler_steps = result["opt_param_scheduler"]["num_steps"]
            if (generated or not SYNC_SAVE_STATE <= result.keys() or result["iteration"] != 1
                    or result["args"].consumed_train_samples != BATCH or scheduler_steps != BATCH
                    or any(not result[k] for k in SYNC_SAVE_STATE)):
                raise ValueError("unexpected full-layout checkpoint state")
            generated += 1
            emit("checkpoint_state", iteration=1, consumed_samples=BATCH,
                 scheduler_steps=scheduler_steps, keys=sorted(result))
        return result

    @wraps(original_save)
    def save(iteration, *args, **kwargs):
        nonlocal active, completed
        settings = training.get_args()
        if (active or completed or saved_updates() != 1 or iteration != 1
                or settings.consumed_train_samples != BATCH or settings.save != str(target)
                or settings.ckpt_format != "torch_dist" or settings.async_save
                or settings.no_save_optim or settings.no_save_rng
                or getattr(settings, "ckpt_save_metadata_gloo", False) is not metadata_gloo
                or getattr(settings, "ckpt_sync_local_results", False) is not local_results
                or getattr(settings, "ckpt_serialize_node_writers", False) is not local_results
                or settings.ckpt_staging != "streamed" or kwargs.get("non_persistent_ckpt")):
            raise ValueError("unexpected synchronous checkpoint boundary")
        emit("checkpoint_enter", iteration=iteration, consumed_samples=BATCH)
        if metadata_gloo:
            memory("save_entry")
        start = monotonic()
        active = True
        try:
            if metadata_gloo:
                from torch import distributed
                from torch.distributed.checkpoint import SavePlan
                from torch.distributed.checkpoint.storage import WriteResult
                from megatron.core.dist_checkpointing.strategies import filesystem_async, state_dict_saver

                with (
                    observe_save_metadata(distributed, state_dict_saver._DistWrapper, SavePlan, WriteResult, emit,
                                          memory=memory),
                    observe_checkpoint_writer(filesystem_async.FileSystemWriterAsync, memory),
                ):
                    result = original_save(iteration, *args, **kwargs)
            else:
                result = original_save(iteration, *args, **kwargs)
        finally:
            active = False
        if generated != 1:
            raise ValueError("synchronous save missing state generation receipt")
        completed = True
        emit("checkpoint_exit", iteration=iteration, consumed_samples=BATCH, seconds=monotonic() - start)
        return result

    checkpointing.generate_state_dict, training.save_checkpoint_and_time = state, save
    return lambda: completed


def verify_sync_save_trace(rows, rank, *, metadata_gloo=False):
    """Require one terminal save after the accepted update on every rank."""
    names = ("update_exit", "checkpoint_enter", "checkpoint_state", "checkpoint_exit", "completed")
    receipts = [row for row in rows if row["event"] in names]
    if (tuple(r["event"] for r in receipts) != names
            or any((r.get("iteration"), r.get("consumed_samples")) != (1, BATCH)
                   for r in receipts[1:4])
            or receipts[2].get("scheduler_steps") != BATCH
            or not SYNC_SAVE_STATE <= set(receipts[2].get("keys", []))
            or not 0 < receipts[3].get("seconds", 0) < math.inf):
        raise ValueError(f"rank {rank} missing completed synchronous save evidence")
    if metadata_gloo:
        events = ("checkpoint_gloo_enter", "checkpoint_gloo_return")
        sequence = [(i, row["event"], row.get("stage")) for i, row in enumerate(rows) if row["event"] in events]
        if ([(event, stage) for _, event, stage in sequence]
                != [(event, stage) for stage in SAVE_GLOO_STAGES for event in events]
                or not rows.index(receipts[2]) < sequence[0][0] < sequence[-1][0] < rows.index(receipts[3])):
            raise ValueError(f"rank {rank} missing Gloo metadata collective evidence")
    return receipts[3]["seconds"]


def verify_local_results_save_trace(rows, rank):
    """Verify writer configuration after the run, independently of measured memory."""
    phases = ("save_entry", "state_enter", "state_return", "plan_return",
              "writer_setup_enter", "writer_setup_return", "writer_items")
    samples = [row for row in rows if row["event"] == "checkpoint_memory"]
    if tuple(row["phase"] for row in samples) != phases:
        raise ValueError(f"rank {rank} missing checkpoint boundary measurements")
    setup, items = samples[-2:]
    buckets = setup.get("write_buckets")
    queue_kind = setup.get("result_queue")
    if (buckets not in (0, 1) or setup.get("serialized_writers") is not True
            or queue_kind != ("Queue" if buckets else "NoneType")):
        raise ValueError(f"rank {rank} missing serialized writer or in-process queue evidence")
    return {key: items[key] for key in ("tensor_items", "unavailable", "largest_item", "largest_backing")}


def checkpoint_inventory(root, *, reader=None):
    """Inventory the saved step and check each DCP metadata reference is in bounds."""
    target = root / "iter_0000001"
    tracker = root / "latest_checkpointed_iteration.txt"
    if (root.is_symlink() or tracker.is_symlink() or not tracker.is_file()
            or tracker.read_text().strip() != "1" or target.is_symlink() or not target.is_dir()
            or {p.name for p in root.glob("iter_*")} != {target.name}):
        raise ValueError("missing unique iteration-one checkpoint")
    files = {}
    for path in sorted(target.iterdir()):
        if path.is_symlink() or not path.is_file() or not (size := path.stat().st_size):
            raise ValueError(f"invalid checkpoint member: {path.name}")
        files[path.name] = size
    sidecars = (".metadata", "common.pt", "metadata.json")
    shards = {name for name in files if name.endswith(".distcp")}
    if not shards or not set(sidecars) <= files.keys():
        raise ValueError("incomplete torch_dist checkpoint")
    config = json.loads((target / "metadata.json").read_text())
    if (config.get("sharded_backend"), config.get("common_backend")) != ("torch_dist", "torch"):
        raise ValueError("unexpected checkpoint backend")
    if reader is None:
        from torch.distributed.checkpoint import FileSystemReader

        reader = FileSystemReader
    storage = reader(target).read_metadata().storage_data
    if not storage:
        raise ValueError("checkpoint has no shard extents")
    used = set()
    for item in storage.values():
        name, offset, length = item.relative_path, item.offset, item.length
        if name not in shards or not (0 <= offset < offset + length <= files[name]):
            raise ValueError(f"invalid torch_dist extent: {name}")
        used.add(name)
    if used != shards:
        raise ValueError("checkpoint includes unreferenced shards")
    return dict(iteration=1, bytes=sum(files.values()), shards=len(shards), files=files,
                sidecar_sha256={name: sha256(target / name) for name in sidecars},
                tracker_sha256=sha256(tracker), metadata_extents=len(storage),
                tensor_integrity="not assessed", restoration="not assessed")


class PostCombineLifecycle:
    """Count the signed local operation and its existing delayed projection drain, by layer."""

    def __init__(self, rank):
        self.layers = POST_COMBINE_LAYERS[rank // 16]
        self.live = {key: Counter() for key in ("forward", "replay", "drain")}

    def counts(self):
        return {key: {str(layer): count for layer, count in sorted(counts.items())}
                for key, counts in self.live.items()}

    def add(self, phase, moe):
        layer = moe.layer_number
        if layer not in self.layers:
            raise ValueError(f"unexpected post-combine replay layer {layer}")
        self.live[phase][layer] += 1

    def wrap_forward(self, original):
        @wraps(original)
        def forward(moe, output, shared, *, checkpoint=None):
            result = original(moe, output, shared, checkpoint=checkpoint)
            if checkpoint is None or checkpoint.ctx is None:
                raise ValueError("training forward did not arm the post-combine checkpoint")
            self.add("forward", moe)
            return result

        return forward

    def wrap_replay(self, original, local_region):
        @wraps(original)
        def replay(checkpoint, grad):
            region = checkpoint.run_function
            target = getattr(region, "__func__", None) is local_region and checkpoint.ctx is not None
            result = original(checkpoint, grad)
            if target:
                if checkpoint.ctx is not None or checkpoint.outputs is not None:
                    raise ValueError("local replay did not restore and release checkpoint state")
                self.add("replay", region.__self__)
            return result

        return replay

    def wrap_drain(self, original):
        @wraps(original)
        def drain(moe, routed_experts=True, shared_experts=False):
            if not routed_experts:
                return original(moe, routed_experts=routed_experts, shared_experts=shared_experts)
            queue = moe.fc2_latent_proj.wgrad_store.context
            layer = moe.layer_number
            if queue.qsize() != 1 or self.live["replay"][layer] != self.live["drain"][layer] + 1:
                raise ValueError(f"projection wgrad not queued exactly once after replay: layer {layer}")
            result = original(moe, routed_experts=routed_experts, shared_experts=shared_experts)
            if not queue.empty():
                raise ValueError(f"projection wgrad not drained: layer {layer}")
            self.add("drain", moe)
            return result

        return drain


def verify_post_combine_trace(rows, rank):
    """Require the full per-layer lifecycle and phase-scoped absolute peak receipts."""
    exits = [r for r in rows if r["event"] == "schedule_exit"]
    first = next((r for r in exits if r["backward"] is not None), None)
    peak = [r for r in rows if r["event"] == "post_combine_backward_peak"]
    final = [r for r in rows if r["event"] == "post_combine_lifecycle"]
    updates = [r for r in rows if r["event"] == "update_exit"]
    expected = {str(layer): MICRO for layer in POST_COMBINE_LAYERS[rank // 16]}
    if (
        first is None or len(peak) != 1 or len(final) != 1
        or (peak[0]["first_call"], peak[0]["last_call"]) != (first["call"], exits[-1]["call"])
        or exits[-1]["backward"] != 255 or exits[-1]["forward"] is not None
        or [r["backward"] for r in exits if r["backward"] is not None] != list(range(2 * MICRO))
        or [r["forward"] for r in exits if r["forward"] is not None] != list(range(2 * MICRO))
        or final[0]["counts"] != dict.fromkeys(("forward", "replay", "drain"), expected)
        or not 0 < peak[0]["allocated"] <= peak[0]["reserved"]
        or (peak[0]["allocated"], peak[0]["reserved"])
        != (exits[-1]["backward_phase_peak_allocated"], exits[-1]["backward_phase_peak_reserved"])
    ):
        raise ValueError(f"rank {rank} missing complete post-combine lifecycle or backward peak")
    if (len(updates) != 1 or updates[0]["calls"] != exits[-1]["call"]
            or not 0 < updates[0]["grad_norm"] < math.inf
            or set(updates[0]["losses"]) != ({"lm loss"} if rank in TRACE_RANKS else set())
            or not all(math.isfinite(v) for v in updates[0]["losses"].values())):
        raise ValueError(f"rank {rank} missing finite update evidence")
    if rank in PRESSURE_RANKS:
        fill = [r for r in exits if r["call"] == PRESSURE_CALL]
        if len(fill) != 1 or (fill[0]["forward"], fill[0]["backward"]) != (8, None):
            raise ValueError(f"rank {rank} missing matched PP1 fill-exit boundary")
        counts = fill[0]["post_combine_counts"]
        if counts != {"forward": {str(layer): (5 if layer < 26 else 4)
                                  for layer in POST_COMBINE_LAYERS[1]}, "replay": {}, "drain": {}}:
            raise ValueError(f"rank {rank} missing 54 post-combine checkpoints at fill exit")
    return {"allocated": peak[0]["allocated"], "reserved": peak[0]["reserved"],
            "first_call": peak[0]["first_call"], "last_call": peak[0]["last_call"]}


def compare_post_combine_memory(run, baseline):
    """Compare only observed identical PP1 call boundaries; keep missing rows explicit."""
    if baseline.name != PP1_REPLAY_BASELINE:
        raise ValueError("unexpected PP1 replay comparison baseline")
    candidate = json.loads((run / "resolved.json").read_text())
    reference = json.loads((baseline / "resolved.json").read_text())
    if (
        not post_combine_profile(candidate)
        or candidate["args"] != reference["args"] + [POST_COMBINE_FLAG]
        or candidate["resources"] != reference["resources"]
        or reference["source"]["commit"] != STALL_SOURCE
        or candidate["image"] != reference["image"]
    ):
        raise ValueError("unmatched PP1 replay comparison inputs")

    def samples(directory, rank):
        path = directory / "output" / f"gpu-progress-rank-{rank}.jsonl"
        # A killed rank may leave its final line truncated. Only parse complete receipts.
        text = path.read_text() if path.is_file() else ""
        rows = text.split("\n")[:-1]
        selected = {}
        for line in rows:
            row = json.loads(line)
            key = (row["event"], row.get("call"))
            if key in boundaries and row["rank"] == rank:
                if key in selected:
                    raise ValueError(f"duplicate PP1 boundary: rank {rank}, {key}")
                selected[key] = row
        return selected

    boundaries = (("schedule_exit", 9), ("schedule_enter", 257), ("schedule_enter", 259),
                  ("schedule_exit", 259), ("schedule_exit", 260), ("schedule_enter", 263),
                  ("schedule_exit", 263))
    fields = ("allocated", "reserved", "peak_allocated", "peak_reserved")
    per_rank = {}
    for rank in PRESSURE_RANKS:
        base, replay = (samples(d, rank) for d in (baseline, run))
        per_rank[rank] = table = {}
        for key in boundaries:
            a, b = base.get(key), replay.get(key)
            context = ("forward", "backward")
            if a and b and any(a[k] != b[k] for k in context):
                raise ValueError(f"unmatched PP1 context: rank {rank}, {key}")
            table[f"{key[0]}:{key[1]}"] = {
                "baseline": {k: a[k] for k in (*context, *fields)} if a else None,
                "replay": {k: b[k] for k in (*context, *fields)} if b else None,
                "replay_minus_baseline": {k: b[k] - a[k] for k in fields} if a and b else None,
                "replay_backward_phase_peak": (
                    {k: b[f"backward_phase_peak_{k}"] for k in ("allocated", "reserved")}
                    if b and "backward_phase_peak_allocated" in b else None),
            }
    node_totals = {}
    for rank in range(PRESSURE_RANKS.start, PRESSURE_RANKS.stop, 4):
        deltas = [per_rank[r]["schedule_exit:9"]["replay_minus_baseline"] for r in range(rank, rank + 4)]
        node_totals[rank // 4] = (
            {k: sum(row[k] for row in deltas) for k in ("allocated", "reserved")}
            if all(row is not None for row in deltas) else None)
    return dict(baseline=baseline.name, candidate=run.name, per_rank=per_rank,
                fill_exit_node_deltas=node_totals,
                scope="logical-boundary sums, not simultaneous node samples; baseline peaks are cumulative")


def install(emit, head_chunk, replay, layers, notify_trace=False, dependency_trace=False,
             prefix_trace=False, pair_trace=False, ck_seed=None, later_trace=False, later_phase=False,
             reverse_ready=False, stall_trace=False, handoff_trace=False, extended_timeout=False,
             reduced_drain=False, ownership_trace=False, pp1_allocator_trace=False,
             pp1_lifetime_trace=False, pp1_completion_trace=False, *, pp1_kda_evidence=None,
             post_combine=False, checkpoint=None):
    """Observe native overlap schedule boundaries without adding GPU synchronization."""
    import torch
    from torch._inductor import config as inductor
    from megatron.core import parallel_state as mpu
    from megatron.core.fusions import fused_cross_entropy
    from megatron.core.models.common.language_module.language_module import LanguageModule
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.num_microbatches_calculator import get_num_microbatches
    from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer
    from megatron.core.pipeline_parallel import schedules
    from megatron.core.pipeline_parallel.utils import ScheduleNode
    from megatron.core.rerun_state_machine import get_rerun_state_machine
    from megatron.core.transformer.moe import token_dispatcher
    from megatron.training import training

    compiler = verify_compile_threads(inductor.compile_threads)
    emit("compiler_config", inductor_compile_threads=inductor.compile_threads, **compiler)
    original_step = training.train_step
    original_combined = schedules.combined_1f1b_schedule_for_interleaved_pipelining
    last_hip = float("-inf")
    calls, updates = 0, 0
    rank = int(os.environ["RANK"])
    active_call = None
    post_lifecycle = PostCombineLifecycle(rank) if post_combine else None
    backward_first = backward_last = None
    fill_peaks = backward_peaks = (0, 0)
    replay_seen = False
    dependencies = None
    if dependency_trace and rank in TRACE_RANKS:
        from megatron.core.pipeline_parallel.utils import ScheduleNode, get_comm_stream

        dependencies = DependencyTrace(torch.cuda, emit, get_comm_stream)
    pair = None
    if pair_trace and (rank in PAIR_SENDERS or rank in TRACE_RANKS):
        from megatron.core.pipeline_parallel.utils import get_comm_stream

        pair = P2PPairTrace(torch.cuda, emit, lambda: active_call, rank, get_comm_stream, dependencies)
    later = LaterP2PTrace(torch.cuda, emit, rank, lambda: active_call) if later_trace and rank >= 16 else None
    sender_phases, final_phases = None, None
    if (later_phase and rank in PRESSURE_RANKS) or (handoff_trace and rank in PAIR_SENDERS):
        from torch._dynamo.callback import callback_handler
        sender_phases = (SenderPhaseTrace(emit, callback_handler) if rank in PRESSURE_RANKS else
                         SenderPhaseTrace(emit, callback_handler, CALL8_SENDER, live_nodes=True))
    if later_phase and rank in TRACE_RANKS:
        final_phases = DependencyTrace(torch.cuda, emit, get_comm_stream, target=LATER_TARGETS[3])
    readiness = (ReverseReadyTrace(torch.cuda, emit, rank, lambda: active_call)
                 if reverse_ready and (rank in PRESSURE_RANKS or rank in TRACE_RANKS) else None)
    stall = (StallTrace(torch.cuda, emit, lambda: active_call, readiness.target)
             if stall_trace and readiness is not None else None)
    handoff = GraphHandoffTrace(torch.cuda, emit, stall) if handoff_trace and rank in PRESSURE_RANKS else None
    drain = BackwardDrainTrace(emit, lambda: active_call) if reduced_drain or ownership_trace else None
    ownership = DrainOwnership(torch, emit, drain, rank) if ownership_trace else None
    pp1_allocator = completion = None
    if pp1_allocator_trace and rank in PP1AllocatorTrace.RANKS:
        pp1_allocator = PP1AllocatorTrace(torch.cuda, emit, pp1_lifetime_trace)
        if pp1_completion_trace:
            if pp1_kda_evidence is None:
                raise ValueError("PP1 comparison requires verified signed KDA")
            completion = PP1CompletionTrace(
                torch.cuda, emit, lambda: active_call,
                lambda: pp1_allocator.window == "actions" and not pp1_allocator.failed)
            pp1_allocator.completion = completion

    def snapshot(event, **extra):
        cuda = torch.cuda
        peak_allocated, peak_reserved = max(fill_peaks[0], cuda.max_memory_allocated()), max(
            fill_peaks[1], cuda.max_memory_reserved())
        emit(event, allocated=cuda.memory_allocated(), reserved=cuda.memory_reserved(),
             peak_allocated=peak_allocated, peak_reserved=peak_reserved, **extra)

    def hip():
        nonlocal last_hip
        last_hip = monotonic()
        try:
            free, total = torch.cuda.mem_get_info()
        except (RuntimeError, OSError) as exc:
            emit("hip_snapshot_unavailable", error=str(exc))
        else:
            emit("hip_snapshot", free_bytes=free, total_bytes=total)

    @wraps(original_combined)
    def combined(*args, **kwargs):
        nonlocal calls, active_call, backward_first, backward_last, fill_peaks, backward_peaks
        calls += 1
        progress = dict(call=calls, forward=kwargs["f_virtual_microbatch_id"],
                        backward=kwargs["b_virtual_microbatch_id"])
        snapshot("schedule_enter", **progress)
        if post_lifecycle is not None and progress["backward"] is not None and backward_first is None:
            cuda = torch.cuda
            fill_peaks = cuda.max_memory_allocated(), cuda.max_memory_reserved()
            backward_first = calls
            # Reset only counters, not allocations. Preserve the old high-water marks for
            # comparison to the retained run's unreset schedule snapshots.
            cuda.reset_peak_memory_stats()
        active_call = progress
        owns_drain = ownership is not None and drain.context() is not None
        if pp1_allocator is not None or owns_drain:
            # The pinned scheduler supplies one callable for both observers.
            get_chunk_id = kwargs.get("get_model_chunk_id") or args[11]
        if pp1_allocator is not None:
            def get_resident():
                return resident_weight_storages(kwargs.get("model") or args[3])

            pp1_allocator.observe("enter", progress, get_chunk_id, get_resident)
        try:
            if owns_drain:
                progress["chunk"] = get_chunk_id(progress["backward"], forward=False)
                ownership.record("call_begin")
            if pair is not None:
                pair.begin()
                if kwargs.get("post_forward") is not None and (
                    pair.at(8, 7, 0) if pair.sender else pair.at(7, 6, 1)
                ):
                    kwargs["post_forward"] = pair.wrap_forward_post(kwargs["post_forward"])
            if dependencies is not None:
                dependencies.begin(progress)
            if later is not None:
                later.callbacks(kwargs)
            if final_phases is not None:
                final_phases.begin(progress)
            if readiness is not None:
                readiness.callbacks(kwargs)
            if sender_phases is None:
                result = original_combined(*args, **kwargs)
            else:
                with sender_phases.capture(progress, kwargs):
                    result = original_combined(*args, **kwargs)
        finally:
            if dependencies is not None:
                dependencies.finish("before_target")
            if later is not None:
                later.finish("before_target")
            if final_phases is not None:
                final_phases.finish("before_target")
            if readiness is not None:
                readiness.finish()
            active_call = None
        if ownership is not None and "chunk" in progress:
            ownership.record("call_return", context=progress)
        if post_lifecycle is not None:
            if progress["backward"] is not None:
                backward_last = calls
                backward_peaks = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
                progress["backward_phase_peak_allocated"], progress["backward_phase_peak_reserved"] = (
                    backward_peaks)
            if ((rank in PRESSURE_RANKS and calls == PRESSURE_CALL)
                    or (progress["forward"] is None and progress["backward"] in (249, 253, 255))):
                progress["post_combine_counts"] = post_lifecycle.counts()
        snapshot("schedule_exit", **progress)
        if pp1_allocator is not None:
            pp1_allocator.observe("return", progress, get_chunk_id, get_resident)
        if not post_combine and monotonic() - last_hip >= 5:
            hip()
        return result

    def logits_input(tensor):
        return dict(shape=list(tensor.shape), dtype=str(tensor.dtype), bytes=tensor.numel() * tensor.element_size())

    def head_context():
        return active_call if rank in TRACE_RANKS and calls <= TRACE_CALL_LIMIT else None

    def dispatch_context():
        if replay and rank in PRESSURE_RANKS and calls == PRESSURE_CALL:
            return active_call
        return head_context()

    def observe_replay(event, **extra):
        nonlocal replay_seen
        snapshot(event, **extra)
        if event == "fc1_replay_exit":
            replay_seen = True

    targets = (
        (GPTModel, "_postprocess", "output_head", None, None, head_context),
        (LanguageModule, "compute_language_model_loss", "ce",
          lambda self, labels, logits: logits_input(logits), None, head_context),
        (fused_cross_entropy, "calculate_logits_max", "ce_fp32_logits",
          lambda vocab_parallel_logits: logits_input(vocab_parallel_logits),
          lambda result: logits_input(result[0]), head_context),
        (token_dispatcher, "fused_fp8_dispatch_fwd", "fnuz_dispatch",
          lambda x_fp8, *args, **kwargs: logits_input(x_fp8), None, dispatch_context),
    )

    @wraps(original_step)
    def step(forward, data, model, optimizer, scheduler, config, schedule, iteration=None):
        nonlocal updates
        compiler = verify_compile_threads(inductor.compile_threads)
        args = training.get_args()
        verify_effective_head(args, config, head_chunk)
        verify_effective_replay(args, config, replay)
        if post_combine and (any(
            getattr(obj, POST_COMBINE_FIELD, False) is not True
            or str(obj.pipeline_model_parallel_layout) != FULL_LAYOUT
            or obj.linear_attention_freq != [1, 1, 1, 0] * 10 + [1, 0]
            or obj.moe_layer_freq != [0] * 3 + [1] * 39
            or set(obj.recompute_modules) != {"layernorm", "linear_attn", "qkv", "shared_experts"}
            for obj in (args, config)
        ) or getattr(args, "optimizer", None) != "md_decoupling"):
            raise ValueError("unexpected effective full-layout post-combine settings")
        if layers == REDUCED_LAYERS:
            verify_reduced_model(args, config)
        geometry = {k: getattr(mpu, f"get_{k}_parallel_world_size")() for k in GEOMETRY}
        if (geometry != GEOMETRY or get_num_microbatches() != MICRO or iteration != 0 or updates
                or ((later_trace or post_combine) and mpu.get_pipeline_model_parallel_rank() != rank // 16)
                or args.train_iters != 1 or args.global_batch_size != BATCH or args.micro_batch_size != MBS
                or args.seq_length != SEQ or args.num_layers != layers or config.num_layers != layers
                or args.consumed_train_samples != 0
                or args.load is not None or args.save != (str(checkpoint) if checkpoint else None)
                or args.fp8 is not None
                or not args.overlap_grad_reduce or not args.align_grad_reduce
                or args.main_grads_dtype != torch.float32 or args.params_dtype != torch.bfloat16
                or not isinstance(optimizer, LayerWiseDistributedOptimizer)
                or schedule is not schedules.forward_backward_pipelining_with_interleaving
                or not (config.moe_fp8_dispatch_fnuz and config.moe_resident_fp8_fnuz
                        and config.delay_wgrad_compute and config.overlap_moe_expert_parallel_comm
                        and config.overlap_p2p_comm and not config.gradient_accumulation_fusion
                        and config.cuda_graph_impl == "none"
                        and config.microbatch_group_size_per_vp_stage == 4)):
            raise ValueError("unexpected one-update full-layout diagnostic recipe")
        snapshot("update_enter", pp_rank=mpu.get_pipeline_model_parallel_rank(),
                 inductor_compile_threads=inductor.compile_threads, geometry=geometry,
                 num_layers=layers, lm_head_token_chunk_size=head_chunk, **{REPLAY_FIELD: replay}, **compiler)
        hip()
        rerun = get_rerun_state_machine()
        before = rerun.rerun_count
        schedules.combined_1f1b_schedule_for_interleaved_pipelining = combined
        originals = []
        try:
            def hook(module, attr, wrap):
                if isinstance(module, type) and isinstance(module.__dict__.get(attr), staticmethod):
                    original = module.__dict__[attr]
                    replacement = staticmethod(wrap(original.__func__))
                else:
                    original = getattr(module, attr)
                    replacement = wrap(original)
                originals.append((module, attr, original))
                setattr(module, attr, replacement)

            if post_lifecycle is not None:
                from megatron.core.tensor_parallel.random import CheckpointWithoutOutput
                from megatron.core.transformer.moe.moe_layer import MoELayer

                hook(MoELayer, "postprocess", post_lifecycle.wrap_forward)
                hook(CheckpointWithoutOutput, "_recompute",
                     lambda fn: post_lifecycle.wrap_replay(fn, MoELayer._project_and_add_shared))
                hook(MoELayer, "backward_dw", post_lifecycle.wrap_drain)
                # Keep the post-schedule host boundaries, without tracing every node or
                # recording GPU events, so a partial run can still locate finalization.
                for owner, attr, name in (
                    (config, "finalize_model_grads_func", "grad_finalize"),
                    (LayerWiseDistributedOptimizer, "prepare_grad_norm", "grad_norm"),
                    (LayerWiseDistributedOptimizer, "step_after_grad_norm", "optimizer_step"),
                ):
                    hook(owner, attr, lambda fn, name=name:
                         trace_boundary(fn, name, snapshot, lambda: {}))

            if ck_seed is not None and ck_training_mapping_required(rank, reduced_drain):
                backends = importlib.import_module(
                    "transformer_engine.pytorch.attention.dot_product_attention.backends")
                original_bwd = backends.fused_attn_bwd
                ck_seen = False

                @wraps(original_bwd)
                def ck_backward(*a, **kw):
                    nonlocal ck_seen
                    value = original_bwd(*a, **kw)
                    if not ck_seen:
                        maps = Path("/proc/self/maps").read_text()
                        if str(ck_seed[0]) in maps:
                            verify_ck_training(ck_seed, emit, maps)
                            ck_seen = True
                    return value

                originals.append((backends, "fused_attn_bwd", original_bwd))
                backends.fused_attn_bwd = ck_backward
            if pair is not None:
                from megatron.core.pipeline_parallel import combined_1f1b

                hook(torch.distributed, "isend" if pair.sender else "irecv", pair.wrap_native_post)
                if pair.sender:
                    from megatron.core.models.common.model_chunk_schedule_plan import TransformerModelChunkSchedulePlan

                    hook(TransformerModelChunkSchedulePlan, "wait_current_stream", pair.wrap_chunk_wait)
                    hook(combined_1f1b, "combined_forward_backward_step", pair.wrap_backward_step)
                else:
                    hook(schedules, "deallocate_output_tensor", pair.wrap_deallocation)
            if rank in TRACE_RANKS or (replay and rank in PRESSURE_RANKS):
                for module, attr, name, describe, describe_result, context in targets:
                    if rank not in TRACE_RANKS and name != "fnuz_dispatch":
                        continue
                    fn = getattr(module, attr)
                    originals.append((module, attr, fn))
                    setattr(module, attr, trace_boundary(fn, name, snapshot, context,
                                                          describe, describe_result))
            if replay:
                from megatron.core.transformer.moe.resident_fp8 import ResidentFP8Experts

                fn = ResidentFP8Experts._replay_fc1
                originals.append((ResidentFP8Experts, "_replay_fc1", fn))
                ResidentFP8Experts._replay_fc1 = trace_boundary(
                    fn, "fc1_replay", observe_replay, lambda: None if replay_seen else active_call
                )
            if notify_trace and rank in TRACE_RANKS:
                from deep_ep import Buffer

                observer = NotifyTrace(torch.cuda, emit, lambda: active_call)
                for module, attr, wrap in (
                    (Buffer, "get_dispatch_layout", observer.wrap_layout),
                    (token_dispatcher, "fused_fp8_dispatch_fwd", observer.wrap_dispatch),
                ):
                    fn = getattr(module, attr)
                    originals.append((module, attr, fn))
                    setattr(module, attr, wrap(fn))
                if dependencies is not None:
                    for module, attr, wrap in (
                        (ScheduleNode, "stream_acquire_context", dependencies.wrap_context),
                        (Buffer, "dispatch", dependencies.wrap_buffer_dispatch),
                        (token_dispatcher, "fused_fp8_dispatch_fwd", dependencies.wrap_target),
                    ):
                        fn = getattr(module, attr)
                        originals.append((module, attr, fn))
                        setattr(module, attr, wrap(fn))
                    if prefix_trace:
                        from megatron.core.pipeline_parallel import combined_1f1b

                        hook(combined_1f1b, "combined_forward_backward_step",
                             lambda fn: dependencies.wrap_prefix_step(fn, torch.autograd, pair))
            if later is not None:
                hook(torch.distributed, "isend", lambda fn: later.wrap_native(fn, "isend"))
                hook(torch.distributed, "irecv", lambda fn: later.wrap_native(fn, "irecv"))
                if later.target is not None:
                    from deep_ep import Buffer

                    observer = NotifyTrace(torch.cuda, emit, lambda: active_call, later.target)
                    hook(Buffer, "get_dispatch_layout", observer.wrap_layout)
                    hook(token_dispatcher, "fused_fp8_dispatch_fwd", observer.wrap_dispatch)
                    hook(token_dispatcher, "fused_fp8_dispatch_fwd", later.wrap_dispatch)
            if sender_phases is not None:
                hook(ScheduleNode, "stream_acquire_context", sender_phases.wrap_context)
                if handoff_trace and rank in PAIR_SENDERS:
                    hook(TransformerModelChunkSchedulePlan, "wait_current_stream",
                         lambda fn: sender_phases.wrap_chunk_wait(fn, torch.cuda.current_stream, get_comm_stream))
            if final_phases is not None:
                hook(ScheduleNode, "stream_acquire_context", final_phases.wrap_context)
                hook(Buffer, "dispatch", final_phases.wrap_buffer_dispatch)
                hook(token_dispatcher, "fused_fp8_dispatch_fwd", final_phases.wrap_target)
                hook(combined_1f1b, "combined_forward_backward_step",
                     lambda fn: final_phases.wrap_prefix_step(fn, torch.autograd))
            if readiness is not None:
                if readiness.sender:
                    from megatron.core.transformer.moe.resident_fp8 import _NativeBackend

                    hook(_NativeBackend, "gemm", readiness.wrap_gemm)
                else:
                    from megatron.core.transformer.moe.fused_a2a import FusedCombine

                    hook(FusedCombine, "backward", lambda fn: readiness.wrap_reverse(fn, final_phases))
            if stall is not None:
                if readiness.sender:
                    from megatron.core.tensor_parallel import random
                    from megatron.core.transformer.moe.resident_fp8 import _Rows
                    from transformer_engine.pytorch.tensor.float8_blockwise_tensor import Float8BlockQuantizer

                    hook(ScheduleNode, "stream_acquire_context", stall.wrap_mlp_context)
                    hook(ScheduleNode, "default_backward_func",
                         lambda fn: stall.wrap_host(fn, "mlp_autograd", lambda node, *_: stall.in_mlp and node.name == "mlp"))
                    hook(random.CheckpointWithoutOutput, "_recompute",
                         lambda fn: stall.wrap_host(fn, "norm_recompute", lambda *_: stall.in_mlp))
                    hook(random, "_get_share_storage",
                         lambda fn: stall.wrap_host(fn, "share_storage", lambda *_: stall.in_mlp))
                    hook(ResidentFP8Experts, "_backward", stall.wrap_resident)
                    hook(ResidentFP8Experts, "_get_weights",
                         lambda fn: stall.wrap_host(fn, "weights", lambda *_: stall.row_id is not None))
                    hook(_Rows, "pad", lambda fn: stall.wrap_host(fn, "padding", lambda *_: stall.row_id is not None))
                    hook(ResidentFP8Experts, "_destinations",
                         lambda fn: stall.wrap_host(fn, "destinations", lambda *_: stall.row_id is not None))
                    hook(Float8BlockQuantizer, "quantize_impl",
                         lambda fn: stall.wrap_host(fn, "row_quantize", lambda q, *_: id(q) == stall.row_id))
                    hook(_NativeBackend, "gemm", stall.wrap_sender_gemm)
                    if handoff is not None:
                        from transformer_engine.pytorch.triton import permutation

                        hook(ScheduleNode, "default_backward_func", handoff.wrap_autograd)
                        hook(permutation, "permute_with_mask_map", handoff.wrap_permute)
                else:
                    from deep_ep.utils import EventOverlap
                    from megatron.core.transformer.moe import fused_a2a

                    hook(FusedCombine, "backward", lambda fn: stall.wrap_reverse(fn, final_phases))
                    hook(fused_a2a, "EventHandle", stall.wrap_capture)
                    hook(Buffer, "internode_dispatch", stall.wrap_internode)
                    hook(Buffer, "_ll_compute_stream_ptr", stall.wrap_native_args)
                    hook(EventOverlap, "current_stream_wait", stall.wrap_existing_wait)
                    hook(token_dispatcher, "fused_fp8_dispatch_fwd", stall.wrap_final_dispatch)
            if extended_timeout and later is not None and later.target is not None:
                timeout_trace = ExtendedTimeoutTrace(torch.cuda, emit, later, stall)
                hook(token_dispatcher, "fused_fp8_dispatch_fwd", timeout_trace.wrap)
            if ownership is not None and ownership.detail:
                from deep_ep import Buffer
                from megatron.core.models.common.model_chunk_schedule_plan import TransformerLayerSchedulePlan
                from megatron.core.pipeline_parallel import p2p_communication
                from megatron.core.transformer.moe.resident_fp8 import ResidentFP8Experts, _NativeBackend

                hook(TransformerLayerSchedulePlan, "run", ownership.wrap_layer)
                hook(TransformerLayerSchedulePlan, "release_state", ownership.wrap_release)
                hook(ResidentFP8Experts, "_backward", ownership.wrap_backward)
                hook(ResidentFP8Experts, "drain", ownership.wrap_drain)
                hook(_NativeBackend, "gemm", ownership.wrap_gemm)
                for operation in ("dispatch", "combine"):
                    hook(Buffer, operation, lambda fn, name=operation: ownership.wrap_exchange(fn, name))
                hook(p2p_communication, "_p2p_ops", ownership.wrap_p2p)
            if pp1_allocator is not None and pp1_lifetime_trace:
                from deep_ep import Buffer

                for operation in ("dispatch", "combine"):
                    hook(Buffer, f"internode_{operation}", lambda fn, op=operation:
                         pp1_allocator.wrap_ep(fn, op, lambda: active_call))
            if completion is not None:
                from deep_ep.utils import EventOverlap
                from megatron.core.models.gpt.fine_grained_callables import TransformerLayerNode

                for operation in ("dispatch", "combine"):
                    hook(Buffer, f"internode_{operation}", lambda fn, op=operation:
                         completion.wrap_exchange(fn, op))
                hook(EventOverlap, "current_stream_wait", completion.wrap_wait)
                hook(ScheduleNode, "_backward", lambda fn: completion.wrap_consumer(fn, "node"))
                hook(TransformerLayerNode, "backward_dw", lambda fn: completion.wrap_consumer(fn, "wgrad"))
                hook(sys.modules["fla.ops.kda.chunk"], "chunk_kda_bwd",
                     lambda fn: wrap_pp1_kda_backward(fn, completion, pp1_kda_evidence))
            if drain is not None:
                from megatron.core.models.gpt.fine_grained_callables import TransformerLayerNode

                hook(ScheduleNode, "stream_acquire_context", drain.wrap_context)
                hook(TransformerLayerNode, "backward_dw", drain.wrap_wgrad)
                for owner, attr, boundary in (
                    (config, "finalize_model_grads_func", "grad_finalize"),
                    (LayerWiseDistributedOptimizer, "prepare_grad_norm", "grad_norm"),
                    (LayerWiseDistributedOptimizer, "step_after_grad_norm", "optimizer_step"),
                ):
                    if not callable(getattr(owner, attr)):
                        raise ValueError(f"missing drain phase: {boundary}")
                    hook(owner, attr, lambda fn, name=boundary: drain.wrap_phase(fn, name))
            result = original_step(forward, data, model, optimizer, scheduler, config, schedule, iteration)
        finally:
            if pair is not None:
                pair.stop.set()
            if pp1_allocator is not None:
                pp1_allocator.close()
            if completion is not None:
                completion.close()
            for module, attr, fn in reversed(originals):
                setattr(module, attr, fn)
            schedules.combined_1f1b_schedule_for_interleaved_pipelining = original_combined
        loss, skip, save, early_exit, _, norm, _, _ = result
        losses = {k: float(v) for k, v in loss.items()}
        if (skip or save or early_exit or rerun.rerun_count != before or rerun.discarded_batches
                or norm is None or not math.isfinite(norm) or norm <= 0 or not calls
                or set(losses) != ({"lm loss"} if mpu.is_pipeline_last_stage(ignore_virtual=True) else set())
                or not all(math.isfinite(v) for v in losses.values())):
            raise ValueError("one-update diagnostic did not reach a qualified update")
        snapshot("update_exit", calls=calls, grad_norm=float(norm), losses=losses)
        if post_lifecycle is not None:
            emit("post_combine_backward_peak", first_call=backward_first, last_call=backward_last,
                 allocated=backward_peaks[0], reserved=backward_peaks[1])
            emit("post_combine_lifecycle", counts=post_lifecycle.counts())
        hip()
        updates += 1
        return result

    training.train_step = step
    return lambda: updates


def kda_release_requested(frozen, ownership_trace):
    """Allow only the A/B-qualified signed module in the matched full-depth run."""
    aux = frozen["procedure"].get("auxiliary_source")
    if aux is None:
        return False
    if aux != KDA_RELEASE or not ownership_trace or frozen["image"]["sha256"] != CK_IMAGE:
        raise ValueError("unexpected KDA release inputs")
    return True


class KDAReleaseFinder(importlib.abc.MetaPathFinder):
    """Resolve only the signed backward module; do not insert a package overlay."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname == KDA_MODULE:
            return importlib.util.spec_from_file_location(fullname, KDA_FROZEN_FILE)
        return None


def install_kda_release():
    if any(name == "fla" or name.startswith("fla.") for name in sys.modules):
        raise ValueError("FLA already imported before signed KDA module selection")
    if (sha256(KDA_IMAGE_ROOT / KDA_RELEASE["path"]) != KDA_BASELINE_SHA
            or sha256(KDA_FROZEN_FILE) != KDA_RELEASE["sha256"]
            or any(importlib.metadata.version(p) != "0.5.2" for p in ("flash-linear-attention", "fla-core"))):
        raise ValueError("unexpected KDA module or image package bytes")
    finder = KDAReleaseFinder()
    sys.meta_path.insert(0, finder)
    return finder


def verify_kda_release_imports():
    """Reject unexpected FLA imports or a different function in the public KDA path."""
    bwd, chunk = (sys.modules[name] for name in (KDA_MODULE, "fla.ops.kda.chunk"))
    if (Path(bwd.__file__).resolve() != KDA_FROZEN_FILE or sha256(KDA_FROZEN_FILE) != KDA_RELEASE["sha256"]
            or chunk.chunk_kda_bwd is not bwd.chunk_kda_bwd
            or any(not Path(mod.__file__).resolve().is_relative_to(KDA_IMAGE_ROOT)
                   for name, mod in list(sys.modules.items())
                   if (name == "fla" or name.startswith("fla.")) and name != KDA_MODULE
                   and getattr(mod, "__file__", None))):
        raise ValueError("signed KDA backward import verification failed")
    return {"commit": KDA_RELEASE["commit"], "sha256": KDA_RELEASE["sha256"]}


def wrap_first_kda_release(original, emit, evidence, *, on_first=None):
    """Log the first signed backward without replacing another observer's hook."""
    seen = False

    @wraps(original)
    def first(*args, **kwargs):
        nonlocal seen
        if seen:
            return original(*args, **kwargs)
        seen = True
        if on_first is not None:
            on_first(first)
        emit("kda_release_backward_enter", **evidence)
        result = original(*args, **kwargs)
        emit("kda_release_backward_return", **evidence)
        return result

    return first


def observe_first_kda_release(emit, evidence):
    """Use a self-removing observer when no scoped completion hook owns the slot."""
    chunk = sys.modules["fla.ops.kda.chunk"]
    original = chunk.chunk_kda_bwd

    def restore(wrapper):
        if chunk.chunk_kda_bwd is wrapper:
            chunk.chunk_kda_bwd = original

    chunk.chunk_kda_bwd = wrap_first_kda_release(original, emit, evidence, on_first=restore)


def wrap_pp1_kda_backward(original, completion, evidence):
    """Keep both observers in one step-scoped hook; only step cleanup restores the slot."""
    if original is not sys.modules[KDA_MODULE].chunk_kda_bwd:
        raise ValueError("PP1 comparison did not hook the signed KDA backward")
    return completion.wrap_consumer(wrap_first_kda_release(original, completion.emit, evidence), "kda")


def fc2_quiet_performance_profile(frozen):
    """Pin each quiet FC2 arm's workload, source, placement, and warm-cache identity."""
    def digest(value):
        return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    name = frozen["experiment"]
    unbatched = name == FC2_UNBATCHED
    forced = name in FC2_PRIMUS_FORCED_PROFILES
    args_digests = {
        FC2_PRIMUS_LAYER37: (FC2_PRIMUS_LAYER37_ARGS,),
        FC2_PRIMUS_FORCED_CONTROL: (FC2_PRIMUS_FORCED_CONTROL_ARGS,),
        FC2_PRIMUS_EP24: (FC2_PRIMUS_LAYER37_ARGS, FC2_PRIMUS_FORCED_CONTROL_ARGS),
        **dict.fromkeys(FC2_PRIMUS_REPLAY_OFF, (FC2_PRIMUS_LAYER37_ARGS,)),
        **dict.fromkeys(CE_STATS_PROFILES, (FC2_PRIMUS_LAYER37_ARGS,)),
        FC2_PRIMUS_STAGE_EP: (FC2_PRIMUS_LAYER37_ARGS,),
    }.get(name, (FC2_QUIET_ARGS,))
    stream_wait = name in FC2_STREAM_WAIT_PROFILES
    image_parity = name == FC2_IMAGE_PARITY
    primus = name in FC2_PRIMUS_PROFILES
    seed = name in (FC2_PRIMUS_SEED, *CE_STATS_SEEDS)
    cold = stream_wait or image_parity or seed
    args = frozen["args"].copy()
    if name in COMBINED_PR138_PROFILES:
        if tuple(args[-7:]) != COMBINED_PR138_FLAGS:
            raise ValueError("combined PR#138 arm requires exact appended LCE and compact-layout flags")
        del args[-7:]
        if HEAD_FLAG in args:
            raise ValueError("combined PR#138 arm must omit --lm-head-token-chunk-size")
        layout_idx = args.index("--pipeline-model-parallel-layout") + 1
        if args[layout_idx] != COMBINED_PR138_LAYOUT:
            raise ValueError(f"combined PR#138 arm requires exact layout {COMBINED_PR138_LAYOUT}")
        args[layout_idx] = COMBINED_10101210_LAYOUT
        mlp_idx = args.index("shared_experts") + 1
        if args[mlp_idx] != "mlp":
            raise ValueError("combined PR#138 arm requires exact 'mlp' appended to --recompute-modules")
        del args[mlp_idx]
        idx = args.index(REPLAY_FLAG)
        args[idx:idx] = [HEAD_FLAG, "512"]
        if seed:
            if option(args, "--train-iters") != str(PROFILE_STEPS):
                raise ValueError("combined PR#138 seed requires exactly four updates")
            args[args.index("--train-iters") + 1] = str(PERFORMANCE_WINDOWS[0][1])
        elif option(args, "--train-iters") != str(PERFORMANCE_WINDOWS[0][1]):
            raise ValueError("combined PR#138 warm26 screen requires exactly 26 updates")
    elif name in CE_STATS_PROFILES:
        if args[-1:] != [CE_STATS_FLAG]:
            raise ValueError("saved CE arm requires the exact appended opt-in flag")
        args.pop()
        if any(arg.split("=", 1)[0] == CE_STATS_FLAG for arg in args):
            raise ValueError("unexpected duplicate saved CE flag")
        if seed:
            if option(args, "--train-iters") != str(PROFILE_STEPS):
                raise ValueError("CE cache seed requires exactly four updates")
            args[args.index("--train-iters") + 1] = str(PERFORMANCE_WINDOWS[0][1])
    if name in FC2_EP24_PROFILES:
        if tuple(args[-2:]) != FC2_PRIMUS_EP24_FLAGS:
            raise ValueError("24-SM Chonk run requires the exact appended EP SM override")
        del args[-2:]  # The remaining argv must match the reviewed stock layout.
    if name in FC2_PRIMUS_REPLAY_OFF:
        removed, next_flag = FC2_PRIMUS_REPLAY_OFF[name]
        if any(arg.split("=", 1)[0] == removed for arg in args) or args.count(next_flag) != 1:
            raise ValueError("replay-off screen requires removal of exactly the selected replay flag")
        args.insert(args.index(next_flag), removed)
    if name == FC2_PRIMUS_STAGE_EP:
        if option(args, "--train-iters") != str(PROFILE_STEPS):
            raise ValueError("stage/EP profile requires exactly four updates")
        # Pin all other argv bytes to the measured 10/10/12/10 layout.
        args[args.index("--train-iters") + 1] = str(PERFORMANCE_WINDOWS[0][1])
    if unbatched:
        if BATCHED_P2P_FLAG in args or option(args, "--train-iters") != str(PERFORMANCE_WINDOWS[0][1]):
            raise ValueError("unbatched FC2 screen requires stock overlap and exactly 26 updates")
        # Recover the control's argv exactly, including option order.
        args[args.index("--train-iters") + 1] = str(EAGER_PERFORMANCE_STEPS)
        args.append(BATCHED_P2P_FLAG)
    if cold and name not in CE_STATS_SEEDS:
        count = args.count(FC2_STREAM_WAIT_FLAG)
        permitted = (0,) if image_parity or seed else (1,) if name == FC2_STREAM_WAIT else (0, 1)
        if (count not in permitted
                or option(args, "--train-iters") != "4"):
            if image_parity:
                raise ValueError("image parity requires four updates and stock batched PP")
            if seed:
                raise ValueError("Primus cache seed requires four updates and stock batched PP")
            raise ValueError("unexpected stream-wait FC2 smoke or parity policy/update count")
        if count:
            args.remove(FC2_STREAM_WAIT_FLAG)
        args[args.index("--train-iters") + 1] = str(EAGER_PERFORMANCE_STEPS)
    time = (PROFILE_TIME if cold or name == FC2_PRIMUS_STAGE_EP else
            FC2_UNBATCHED_TIME if unbatched or forced else EAGER_PERFORMANCE_TIME)
    resources = dict(nodes=16, gpus_per_node=4, cpus_per_node=192, cpus_per_task=48, memory_gb=0,
                      account="csstaff", partition="mi300", reservation="cscs", nodelist=FC2_PAD_REPRO_HOSTS,
                      time=time,
                     cpu_bind="map_ldom:0,1,2,3", mem_bind="local",
                     distribution="block:block", mpi="pmix", network="disable_rdzv_get", uenv_passthrough="ignore")
    if name in COMBINED_PR138_PROFILES:
        resources.pop("reservation")
        resources.pop("nodelist")
        resources.pop("cpus_per_task")
        if name in COMBINED_PR138_SEEDS and frozen["cache"].get("mode") == "warm" and frozen["resources"].get("time") in ("00:40:00", PROFILE_TIME):
            resources["time"] = frozen["resources"]["time"]
    procedure = dict(kind="probe" if cold and not seed else "cache_probe",
                     timeout=timing_child_timeout(name), gpu_identity_timeout=600,
                     validation="../validation/chonk_fnuz_oom.py", auxiliary_source=KDA_RELEASE)
    if name == FC2_PRIMUS_STAGE_EP:
        procedure["operator_ranges"] = True
    snapshots = ((FC2_SIGNED_SNAPSHOT,) if image_parity or primus else (FC2_STREAM_WAIT_SNAPSHOT,) if stream_wait else
                  (FC2_PAD_SNAPSHOT, (*FC2_PAD_SNAPSHOT[:2], FC2_PAD_REPRO_MANIFEST)))
    commit = FC2_SIGNED_SOURCE if image_parity or primus else FC2_STREAM_WAIT_SOURCE if stream_wait else FC2_PAD_SOURCE
    images = (PRIMUS268_IMAGE,) if primus else (CK_IMAGE, PRIMUS268_IMAGE) if image_parity else (CK_IMAGE,)
    snapshot = tuple(frozen["source_snapshot"][k] for k in ("tree", "sha256", "manifest_sha256"))
    expected_generation = None if cold else FC2_PRIMUS_GENERATION if primus else FC2_QUIET_GENERATION
    expected_mode = (frozen["cache"].get("mode")
                     if name in COMBINED_PR138_SEEDS and frozen["cache"].get("mode") in ("cold", "warm")
                     else ("cold" if cold else "warm"))
    if name in COMBINED_PR138_PROFILES:
        snapshots, commit = (COMBINED_PR138_SNAPSHOT,), COMBINED_PR138_SOURCE
        if name == COMBINED_PR138_TIMING:
            expected_mode = "warm"
            expected_generation = COMBINED_PR138_WARM_PIN[0]
        elif name == COMBINED_PR138_LCE4096_TIMING:
            expected_mode = "warm"
            expected_generation = COMBINED_PR138_LCE4096_WARM_PIN[0]
        elif expected_mode == "warm":
            expected_generation = frozen["cache"].get("generation")
            if not re.fullmatch(r"[a-f0-9]{64}", expected_generation or ""):
                raise ValueError("combined warm diagnostic requires an exact 64-hex cache generation")
    elif name in CE_STATS_PROFILES:
        snapshots, commit = (CE_STATS_SNAPSHOT,), CE_STATS_SOURCE
    if name == CE_STATS_TIMING:
        expected_generation = frozen["cache"].get("generation")
        if (not re.fullmatch(r"[a-f0-9]{64}", expected_generation or "")
                or expected_generation == FC2_PRIMUS_GENERATION):
            raise ValueError("CE timing requires an exact new-source cache generation")
    prepare = [["make", "-C", "megatron/core/datasets"]]
    execution_inputs = experiment_inputs.identity(frozen)
    if name in WGRAD_PROFILES:
        if WGRAD_SOURCE_PIN is None or (name == WGRAD_TIMING and WGRAD_WARM_PIN is None):
            raise ValueError("fused wgrad requires the signed source and, for timing, the verified seed pins")
        commit, *pinned_snapshot = WGRAD_SOURCE_PIN
        snapshots = (tuple(pinned_snapshot),)
        if not seed:
            expected_generation = WGRAD_WARM_PIN[0]
        if execution_inputs["gemm_tuning"].pop(experiment_inputs.WGRAD_TABLE, None) != WGRAD_TABLE_SHA:
            raise ValueError("unexpected fused LM-head wgrad table")
        prepare.append(WGRAD_PREPARE)
    expected_env = (COMBINED_PR138_LCE4096_ENV if name in COMBINED_PR138_LCE4096_PROFILES
                    else COMBINED_PR138_ENV if name in COMBINED_PR138_PROFILES else FC2_QUIET_ENV)
    expected_execution_pin = (COMBINED_PR138_LCE4096_EXECUTION_PIN
                              if name in COMBINED_PR138_LCE4096_PROFILES else FC2_QUIET_EXECUTION_PIN)
    if (frozen["resources"] != resources or frozen["launch"] != {"submit": True, "job_id": None}
            or frozen["procedure"] != procedure
            or frozen["cache"].get("mode") != expected_mode
            or frozen["cache"].get("generation") != expected_generation
            or frozen["source"]["commit"] != commit
            or snapshot not in snapshots
            or frozen["image"]["sha256"] not in images
            or (name not in COMBINED_PR138_PROFILES and not frozen.get("registry_image_path"))
            or frozen["scratch_root"] != "/dev/shm/apertus-amd"
            or frozen["entrypoint"] != "pretrain_gpt.py"
             or frozen["prepare"] != prepare
            or {"legacy_cache_inputs_sha256", "execution_environment"} & frozen.keys()
              or digest(args) not in args_digests
             or digest(frozen["environment"]) != expected_env
             or digest(execution_inputs) != expected_execution_pin):
        raise ValueError("unexpected quiet FC2 performance inputs")
    return True


def timing_screen_profile(frozen):
    """Pin the accepted one-update workload except for timing-only settings and length."""
    name = frozen.get("experiment")
    if name in (*FC2_QUIET_PROFILES, *FC2_COLD_SCREENS):
        return fc2_quiet_performance_profile(frozen)
    if name not in (TIMING_SCREEN, TIMING_CACHE_SEED, TIMING_CACHE_WARM, *EAGER_PERFORMANCE_PROFILES,
                    *UPDATE2_DIAGNOSTICS, *WARM_LAYOUT_PROFILES):
        return False

    def digest(value):
        return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    args = frozen["args"].copy()
    diagnostic = name in UPDATE2_DIAGNOSTICS
    profiled = name in ROCPROF_PROFILES
    vpp4 = name in VPP4_PROFILES
    layout_probe = name in WARM_LAYOUT_PROFILES
    eager = layout_probe or name in EAGER_TRAINING_PROFILES
    eager_flag = eager and name not in LAZY_NCCL_PROFILES
    performance = name in EAGER_PERFORMANCE_PROFILES
    seed = name in (TIMING_CACHE_SEED, UPDATE2_EAGER_SEED)
    steps = (PROFILE_STEPS if profiled else EAGER_PERFORMANCE_STEPS if performance
             else 1 if seed else 4 if name in (*VPP4_FITS, *VPP2_FITS) else 2 if diagnostic else TIMING_SCREEN_STEPS)
    padded_source = name in FC2_PAD_PROFILES
    repro_777846 = name == VPP2_FC2_PAD_REPRO
    cold_layout = name in (VPP2_FC2_PAD, VPP2_FC2_PAD_REPRO)
    warm = ((layout_probe and not cold_layout) or performance or name == TIMING_CACHE_WARM
            or (diagnostic and not seed and name != UPDATE2_EAGER_COLD))
    mode = "warm" if warm else "cold"
    kind = "probe" if name in (TIMING_SCREEN, UPDATE2_EAGER_COLD) else "cache_probe"
    generation = frozen["cache"].get("generation")
    source_commit = FC2_PAD_SOURCE if padded_source else UPDATE2_EAGER_SOURCE if eager else POST_COMBINE_SOURCE
    snapshot = (FC2_PAD_SNAPSHOT if padded_source else UPDATE2_EAGER_SNAPSHOT if eager
                else (POST_COMBINE_TREE, POST_COMBINE_ARCHIVE, POST_COMBINE_MANIFEST))
    snapshots = (snapshot, (*snapshot[:2], FC2_PAD_REPRO_MANIFEST)) if repro_777846 else (snapshot,)
    resources = {TIMING_SCREEN_RESOURCES}
    if name == TIMING_CACHE_WARM:
        resources.add(TIMING_WARM_REPEAT_RESOURCES)
    launch_resources = frozen["resources"]
    if performance:
        if launch_resources.get("time") != EAGER_PERFORMANCE_TIME:
            raise ValueError("unexpected performance allocation bound")
        launch_resources = launch_resources | {"time": "01:00:00"}
    if diagnostic or performance:
        resources = {UPDATE2_MATCHED_RESOURCES}
    if layout_probe:
        if repro_777846:
            if (not frozen["launch"]["submit"] or launch_resources.get("nodelist") != FC2_PAD_REPRO_HOSTS
                    or launch_resources.get("reservation") != "cscs" or launch_resources.get("cpus_per_task") != 48
                    or any(launch_resources.get(key) for key in ("dependency", "exclude"))):
                raise ValueError("777846 reproduction requires its recorded hosts in a new cscs allocation with 48 CPUs per task")
        elif launch_resources.get("nodelist"):
            raise ValueError("unexpected profiler allocation")
        if any(launch_resources.get(key) != expected for key, expected in {
            "nodes": 16, "gpus_per_node": 4, "cpus_per_node": 192,
            "time": VPP4_TIME if vpp4 else PROFILE_TIME,
            "account": "csstaff", "partition": "mi300", "memory_gb": 0,
            "cpu_bind": "map_ldom:0,1,2,3", "distribution": "block:block",
            "mpi": "pmix", "network": "disable_rdzv_get", "uenv_passthrough": "ignore",
        }.items()):
            raise ValueError("unexpected profiler allocation")
        if launch_resources.get("mem_bind") != ("local" if name in MEM_BIND_PROFILES else None):
            raise ValueError("srun --mem-bind=local is required for, and only for, the mem-bind profiles")
        start = args.index(PROFILE_ROUTER[0])
        end = start + len(PROFILE_ROUTER)
        if args[start:end] != PROFILE_ROUTER:
            raise ValueError("expected random routing without a balancing strategy")
        args[start:end] = TIMING_ROUTER
        batched_p2p = (vpp4 and name not in OVERLAP_P2P_PROFILES) or name in (BATCHED_P2P_ROCPROF, *LOADED_TUNING_PROFILES)
        if args.count(BATCHED_P2P_FLAG) != int(batched_p2p):
            raise ValueError("unexpected profiler P2P batching policy")
        if batched_p2p:
            args.remove(BATCHED_P2P_FLAG)
    if args.count(UPDATE2_EAGER_FLAG) != int(eager_flag):
        raise ValueError("unexpected eager NCCL flag count")
    if eager_flag:
        args.remove(UPDATE2_EAGER_FLAG)
    if name == EAGER_PERFORMANCE_FC1_OFF:
        if replay_requested(args) or args.count(POST_COMBINE_FLAG) != 1:
            raise ValueError("FC1-off performance requires no FC1 replay and unchanged post-combine replay")
        # Verify the exact one-flag difference against the canonical training argv.
        args.insert(args.index(POST_COMBINE_FLAG), REPLAY_FLAG)
    if args.count("--train-iters") != 1 or option(args, "--train-iters") != str(steps):
        raise ValueError("unexpected timing screen update count")
    args[args.index("--train-iters") + 1] = "1"
    layout = (VPP4_LAYOUT if vpp4 else PROFILE_LAYOUT if profiled or name in VPP2_FITS else UPDATE2_PP0_RELIEF_LAYOUT
              if performance else UPDATE2_LAYOUT_OVERRIDES.get(name))
    if layout is not None:
        flag = "--pipeline-model-parallel-layout"
        if args.count(flag) != 1 or option(args, flag) != layout:
            raise ValueError(f"unexpected update-2 pipeline layout for {name}")
        args[args.index(flag) + 1] = FULL_LAYOUT
    p = frozen["procedure"]
    expected = dict(kind=kind, timeout=timing_child_timeout(name), gpu_identity_timeout=600, startup_trace=True,
                    validation="../validation/chonk_fnuz_oom.py", auxiliary_source=KDA_RELEASE)
    if name == VPP4_OVERLAP_RELIEF:
        expected["empty_cache_after_update"] = True
    if diagnostic:
        expected.update(memory_telemetry=True, scratch_telemetry=True)
    legacy_pin = HISTORICAL_EXECUTION_PINS.get(name)
    pin = FC2_PAD_REPRO_EXECUTION_PIN if repro_777846 else legacy_pin
    if (repro_777846 and "execution_environment" in frozen) or frozen.get("legacy_cache_inputs_sha256") != legacy_pin or (
        experiment_inputs.identity_digest(frozen) != pin if pin is not None
        else bool(frozen.get("execution_environment") or frozen.get("gemm_tuning"))
    ):
        raise ValueError("unexpected timing screen execution inputs")
    environment_digest = FC2_PAD_REPRO_ENV if repro_777846 else TIMING_SCREEN_ENV
    if (digest(args) != POST_COMBINE_ARGS or digest(frozen["environment"]) != environment_digest
            or (not layout_probe and digest(launch_resources) not in resources)
            or frozen["source"]["commit"] != source_commit
            or frozen["entrypoint"] != "pretrain_gpt.py"
            or frozen["prepare"] != [["make", "-C", "megatron/core/datasets"]]
            or frozen["image"]["sha256"] != CK_IMAGE
            or frozen["cache"]["mode"] != mode or frozen["scratch_root"] != "/dev/shm/apertus-amd"
            or (mode == "warm" and not re.fullmatch(r"[0-9a-f]{64}", generation or ""))
            or (diagnostic and not eager and generation != UPDATE2_TRACE_GENERATION)
            or (((layout_probe and not cold_layout) or performance or name == UPDATE2_EAGER)
                and generation != (FC2_PAD_GENERATION if padded_source else UPDATE2_EAGER_GENERATION))
            or (mode == "cold" and "generation" in frozen["cache"])
            or {k: v for k, v in p.items() if k != "launch_blocked" or repro_777846} != expected
            or phases(frozen, Path("/apertus/output")) != [
                dict(name="probe", output="/apertus/output", extra_args=[])]
            or tuple(frozen["source_snapshot"][k] for k in ("tree", "sha256", "manifest_sha256"))
            not in snapshots):
        raise ValueError("unexpected full-layout timing screen inputs")
    return True


def install_stream_workspaces(grouped=False):
    """Give TE GEMMs one workspace per (device, current stream) instead of one per device.

    TE caches a single hipBLASLt workspace per device for general_gemm, and one shared list
    for general_grouped_gemm, so GEMMs on the MoE comm stream (latent FC2) and the compute
    stream can write the same buffer concurrently. With grouped=True the grouped list is
    also split per caller stream. TE looks the function up in its module at call time, so
    this must run before the first TE GEMM. Returns a callable reporting per-kind counts.
    """
    import torch
    from transformer_engine.pytorch.cpp_extensions import gemm

    original, cache = gemm.get_cublas_workspace, {}

    def per_stream(device, ub, grouped_gemm):
        if ub or (grouped_gemm and not grouped):
            return original(device, ub, grouped_gemm)
        key = (device, torch.cuda.current_stream(device).cuda_stream, grouped_gemm)
        if key not in cache:
            # Allocated while its stream is current, so the caching allocator ties it to that stream.
            size = gemm.get_cublas_workspace_size_bytes()
            make = lambda: torch.empty(size, dtype=torch.uint8, device=device)  # noqa: E731
            cache[key] = [make() for _ in range(gemm.tex.get_num_cublas_streams())] if grouped_gemm else make()
        return cache[key]

    gemm.get_cublas_workspace = per_stream
    return lambda: dict(general=sum(not k[2] for k in cache), grouped=sum(k[2] for k in cache))


STALL_HELPER = r"""
import json, os, signal, sys, time
parent, beat, out, limit = int(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4])
memory, node, period = (sys.argv[5], sys.argv[6] == "1", float(sys.argv[7])) if len(sys.argv) > 7 else (None, False, 5.0)
STATUS = ("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmPin", "VmLck", "VmSwap", "VmHWM", "VmPTE", "Threads")
VMSTAT = ("pgmajfault", "pswpout", "oom_kill", "compact_stall", "allocstall_normal", "pgscan_direct",
          "pgsteal_direct", "nr_unevictable", "nr_mlock", "nr_shmem", "nr_kernel_misc_reclaimable")

def pairs(path, keys=None):
    # /proc/meminfo, /proc/<pid>/status and cgroup memory.stat are "key value [kB]" lines.
    found = {}
    with open(path) as f:
        for line in f:
            key, _, rest = line.partition(":") if ":" in line else line.partition(" ")
            if keys is None or key in keys:
                try:
                    found[key] = int(rest.split()[0])
                except (IndexError, ValueError):
                    pass
    return found

def tried(sample, name, read):
    try:
        sample[name] = read()
    except Exception as error:  # Sampling must never stop the stall capture.
        sample[name] = f"error: {type(error).__name__}"

def used_kib(path):
    st = os.statvfs(path)
    return (st.f_blocks - st.f_bfree) * st.f_frsize // 1024

def kfd():
    root = f"/sys/class/kfd/kfd/proc/{parent}"
    vram = {}
    for name in os.listdir(root):
        if name.startswith("vram_"):
            with open(f"{root}/{name}") as f:
                vram[name] = int(f.read())
    return dict(vram=vram, queues=len(os.listdir(f"{root}/queues")))

NUMA = ("MemTotal", "MemFree", "MemUsed", "FilePages", "AnonPages", "Shmem", "Slab", "PageTables",
        "KernelStack", "Unevictable", "Mlocked", "AnonHugePages", "Active", "Inactive")

def numa():
    # Lines look like "Node 0 MemFree:  123 kB"; GPU (GTT) pages count as used without a category.
    found = {}
    root = "/sys/devices/system/node"
    for name in sorted(os.listdir(root)):
        if name.startswith("node") and name[4:].isdigit():
            values = {}
            with open(f"{root}/{name}/meminfo") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 4 and parts[2].rstrip(":") in NUMA:
                        values[parts[2].rstrip(":")] = int(parts[3])
            found[name] = values
    return found

def amdgpu():
    found = {}
    for card in sorted(os.listdir("/sys/class/drm")):
        for name in ("mem_info_vram_used", "mem_info_gtt_used"):
            try:
                with open(f"/sys/class/drm/{card}/device/{name}") as f:
                    found[f"{card}.{name}"] = int(f.read())
            except OSError:
                pass
    return found

def cgroup():
    with open("/proc/self/cgroup") as f:
        path = f.read().strip().split("::", 1)[-1]
    found = {}
    while True:  # The innermost level may hide memory files; use the first that has them.
        root = "/sys/fs/cgroup" + path.rstrip("/")
        if os.path.exists(f"{root}/memory.stat"):
            found = pairs(f"{root}/memory.stat")
            with open(f"{root}/memory.current") as f:
                found["current"] = int(f.read())
            found["path"] = path
            return found
        if path in ("", "/"):
            return found
        path = os.path.dirname(path.rstrip("/"))

def sample(armed, age):
    record = dict(unix=round(time.time(), 1), armed=armed, beat_age_s=round(age, 1))
    tried(record, "status_kib", lambda: pairs(f"/proc/{parent}/status", STATUS))
    tried(record, "kfd", kfd)
    if node:
        tried(record, "meminfo_kib", lambda: pairs("/proc/meminfo"))
        tried(record, "vmstat", lambda: pairs("/proc/vmstat", VMSTAT))
        tried(record, "cgroup", cgroup)
        tried(record, "amdgpu", amdgpu)
        tried(record, "numa_kib", numa)
        tried(record, "shm_used_kib", lambda: used_kib("/dev/shm"))
        tried(record, "tmp_used_kib", lambda: used_kib("/tmp"))
    return record

log = open(memory, "a", buffering=1) if memory else None
fired = False
while os.getppid() == parent:
    try:
        armed, age = os.path.getsize(beat) > 0, time.time() - os.path.getmtime(beat)
    except OSError:
        armed, age = False, 0.0
    if log:
        log.write(json.dumps(sample(armed, age), separators=(",", ":")) + "\n")
    if armed and age > limit and not fired:
        fired = True
        with open(out, "a") as f:
            f.write(f"stall: no pipeline call for {age:.0f} s at unix {time.time():.0f}\n")
            f.flush()
            try:
                if os.getppid() == parent:
                    os.kill(parent, signal.SIGUSR1)
            except OSError as error:
                f.write(f"capture failed: {error!r}\n")
    if not armed:
        fired = False
    time.sleep(period)
"""


def start_memory_history(directory, rank):
    """Record PyTorch allocations with Python stacks from now on; record failure instead of raising."""
    try:
        import torch

        torch.cuda.memory._record_memory_history(enabled="all", context="alloc", stacks="python",
                                                 max_entries=MEMORY_HISTORY_ENTRIES,
                                                 device=torch.cuda.current_device())
        note = "recording"
    except Exception as error:
        note = f"failed: {error!r}"
    _append_jsonl(directory / f"memory-history-rank-{rank}.jsonl", dict(event="start", unix_ns=time_ns(), note=note))


def dump_memory_snapshot(directory, rank, tag):
    """Write a PyTorch allocator snapshot (segments per stream, blocks with stacks) for pytorch.org/memory_viz."""
    path = directory / f"memory-snapshot-{tag}-rank-{rank}.pickle"
    try:
        import torch

        torch.cuda.memory._dump_snapshot(str(path))
        note = "dumped"
    except Exception as error:
        note = f"failed: {error!r}"
    _append_jsonl(directory / f"memory-history-rank-{rank}.jsonl",
                  dict(event="snapshot", tag=tag, unix_ns=time_ns(), path=path.name, note=note))


def smaps_summary(text, top=40):
    """Group /proc/<pid>/smaps by mapping name; return kiB totals for the largest groups by Rss."""
    groups, name = {}, None
    for line in text.splitlines():
        head = line.split(maxsplit=5)
        if len(head) >= 5 and "-" in head[0] and ":" not in head[0]:
            path = head[5].strip() if len(head) > 5 else "[anon]"
            if path.startswith("/memfd:"):
                path = path.replace(" (deleted)", "")
            elif "/dev/shm/" in path:
                path = "/dev/shm/" + path.split("/dev/shm/", 1)[1].split("/", 1)[0] + "/..."
            name = path
            groups.setdefault(name, dict(mappings=0))["mappings"] += 1
        elif name and line.endswith(" kB"):
            key, value = line.split(":", 1)
            if key in ("Rss", "Pss", "Shared_Clean", "Shared_Dirty", "Private_Clean", "Private_Dirty",
                       "Anonymous", "AnonHugePages", "Locked", "Swap"):
                groups[name][key] = groups[name].get(key, 0) + int(value.split()[0])
    ranked = sorted(groups.items(), key=lambda item: -item[1].get("Rss", 0))
    return dict(total_rss_kib=sum(g.get("Rss", 0) for g in groups.values()),
                groups=[dict(name=k, **v) for k, v in ranked[:top]])


def largest_files(root, top=30):
    """Return total bytes and the largest regular files under root, without following links."""
    files, total = [], 0
    for directory, _, names in os.walk(root, onerror=lambda error: None):
        for name in names:
            try:
                info = os.lstat(os.path.join(directory, name))
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode):
                used = info.st_blocks * 512
                total += used
                files.append((used, os.path.join(directory, name)))
    files.sort(reverse=True)
    return dict(total_bytes=total, files=[dict(bytes=b, path=p) for b, p in files[:top]])


def record_host_memory(directory, rank, local_rank):
    """At a quiet point, write this process's mapping breakdown; local rank 0 adds /dev/shm and SysV shm.

    Reads its own smaps (takes this process's mmap lock briefly), so call it only while healthy.
    """
    record = dict(rank=rank, unix_ns=time_ns())
    try:
        record["smaps"] = smaps_summary(Path("/proc/self/smaps").read_text())
    except Exception as error:
        record["smaps"] = f"error: {error!r}"
    if local_rank == 0:
        try:
            record["dev_shm"] = largest_files("/dev/shm")
        except Exception as error:
            record["dev_shm"] = f"error: {error!r}"
        try:
            rows = Path("/proc/sysvipc/shm").read_text().splitlines()
            record["sysv_shm"] = dict(segments=len(rows) - 1,
                                      bytes=sum(int(r.split()[3]) for r in rows[1:] if len(r.split()) > 3))
        except Exception as error:
            record["sysv_shm"] = f"error: {error!r}"
    write_json(directory / f"host-memory-rank-{rank}.json", record)


def _append_jsonl(path, record):
    try:
        with path.open("a") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
    except OSError:
        pass


def memory_mark(output, rank, event, update):
    """Append PyTorch allocator, KFD VRAM and UCCL buffer sizes to output/stall/mem-marks-rank-N.jsonl.

    KFD VRAM minus PyTorch reserved is the GPU memory held outside the caching allocator
    (RCCL, UCCL, runtime). Never raises: diagnostics must not change the training outcome.
    """
    record = dict(event=event, update=update, rank=rank, unix_ns=time_ns())
    try:
        import torch

        stats = torch.cuda.memory_stats()
        record.update(allocated=torch.cuda.memory_allocated(), peak_allocated=torch.cuda.max_memory_allocated(),
                      reserved=torch.cuda.memory_reserved(), peak_reserved=torch.cuda.max_memory_reserved(),
                      inactive_split=stats.get("inactive_split_bytes.all.current"),
                      alloc_retries=stats.get("num_alloc_retries"), ooms=stats.get("num_ooms"))
    except Exception as error:
        record["torch"] = f"error: {error!r}"
    try:
        root = Path(f"/sys/class/kfd/kfd/proc/{os.getpid()}")
        record["kfd_vram"] = sum(int(p.read_text()) for p in root.glob("vram_*"))
    except Exception as error:
        record["kfd_vram"] = f"error: {error!r}"
    try:
        fused = sys.modules.get("megatron.core.transformer.moe.fused_a2a")
        buffer = getattr(fused, "_buffer", None)
        if buffer is not None:
            record["uccl_buffer"] = dict(nvl=buffer.num_nvl_bytes, rdma=buffer.num_rdma_bytes)
    except Exception as error:
        record["uccl_buffer"] = f"error: {error!r}"
    try:
        (output / "stall").mkdir(exist_ok=True)
        with (output / "stall" / f"mem-marks-rank-{rank}.jsonl").open("a") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
    except OSError:
        pass


class StallCapture:
    """Heartbeat every combined pipeline call from update 2 on; capture state when calls stop.

    A rank-private beat file is non-empty while an update is armed and its mtime is the last
    call boundary. A separate helper process signals its parent with SIGUSR1, which
    faulthandler turns into Python stacks without needing the GIL. A daemon thread dumps the
    NCCL flight recorder when it can take the GIL. The helper also samples memory from start to
    exit into mem-rank-N.jsonl: this process's /proc status and KFD VRAM on every rank, and
    node-wide meminfo, cgroup, amdgpu and tmpfs usage on local rank 0. It reads no mmap-locked
    /proc files, so it keeps sampling while the training process is wedged. All output goes to
    output/stall/.
    """

    def __init__(self, output, rank, beat, *, local_rank=0, seconds=STALL_CAPTURE_SECS,
                 memory_period=MEMORY_SAMPLE_SECS, owners=False, spawn=True):
        self.rank, self.beat, self.seconds = rank, Path(beat), seconds
        self.local_rank, self.owners = local_rank, owners
        self.snapshots = owners and rank in MEMORY_SNAPSHOT_RANKS
        self.dir = output / "stall"
        self.dir.mkdir(exist_ok=True)
        self.beat.write_bytes(b"")
        self.helper = None
        if not spawn:
            return
        self.stop = ThreadEvent()
        # Keep the descriptor open until the signaling helper has exited.
        self.python_stacks = (self.dir / f"python-rank-{rank}.txt").open("w")
        faulthandler.register(signal.SIGUSR1, file=self.python_stacks, all_threads=True)
        try:
            self.helper = subprocess.Popen([sys.executable, "-I", "-c", STALL_HELPER, str(os.getpid()),
                                            str(self.beat), str(self.dir / f"stall-signal-rank-{rank}.txt"),
                                            str(seconds), str(self.dir / f"mem-rank-{rank}.jsonl"),
                                            str(int(local_rank == 0)), str(memory_period)])
        except BaseException:
            faulthandler.unregister(signal.SIGUSR1)
            self.python_stacks.close()
            raise
        self.watcher = Thread(target=self._watch, name="chonk-stall-watch", daemon=True)
        self.watcher.start()

    def close(self):
        """Stop the helper before removing the native signal handler."""
        if self.helper is None:
            return
        self.stop.set()
        self.helper.terminate()
        try:
            self.helper.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.helper.kill()
            self.helper.wait(timeout=2)
        self.helper = None
        self.watcher.join(timeout=1)
        faulthandler.unregister(signal.SIGUSR1)
        self.python_stacks.close()

    def _watch(self):
        dumped = False
        while not self.stop.wait(5):
            try:
                armed, age = self.beat.stat().st_size > 0, time() - self.beat.stat().st_mtime
            except OSError:
                continue
            if not armed:
                dumped = False
            elif age > self.seconds and not dumped:
                dumped = True
                self.dump_flight_recorder(age)

    def dump_flight_recorder(self, age):
        """Write this rank's NCCL flight recorder entries; record failure instead of raising."""
        note = "dumped"
        try:
            from torch._C import _distributed_c10d as c10d

            if hasattr(c10d, "_dump_nccl_trace_json"):
                (self.dir / f"flight-recorder-rank-{self.rank}.json").write_bytes(c10d._dump_nccl_trace_json(True, False))
            else:
                (self.dir / f"flight-recorder-rank-{self.rank}.pkl").write_bytes(c10d._dump_nccl_trace(True, False, False))
        except Exception as error:  # Diagnostics must never change the training outcome.
            note = f"failed: {error!r}"
        write_json(self.dir / f"stall-rank-{self.rank}.json",
                   dict(rank=self.rank, stalled_s=round(age, 1), unix_ns=time_ns(), flight_recorder=note))
        if self.snapshots:
            dump_memory_snapshot(self.dir, self.rank, "stall")

    @contextmanager
    def observe(self, update, _config):
        memory_mark(self.dir.parent, self.rank, "update_enter", update)
        if self.snapshots and update == 1:
            # Megatron has selected this rank's GPU by now; recording earlier could open a context on GPU 0.
            start_memory_history(self.dir, self.rank)
        if self.snapshots and update == 2:
            dump_memory_snapshot(self.dir, self.rank, "update2-enter")
        try:
            with self._beating(update):
                yield
        finally:
            memory_mark(self.dir.parent, self.rank, "update_exit", update)
            if self.owners and update == 1:
                record_host_memory(self.dir, self.rank, self.local_rank)
                if self.snapshots:
                    dump_memory_snapshot(self.dir, self.rank, "update1-exit")

    @contextmanager
    def _beating(self, update):
        if update < 2:  # Update 1 includes compilation pauses; failures so far start in update 2.
            yield
            return
        from megatron.core.pipeline_parallel import schedules

        name = "combined_1f1b_schedule_for_interleaved_pipelining"
        combined = getattr(schedules, name)

        @wraps(combined)
        def beating(*args, **kwargs):
            os.utime(self.beat)
            result = combined(*args, **kwargs)
            os.utime(self.beat)
            return result

        self.beat.write_bytes(b"armed")
        setattr(schedules, name, beating)
        try:
            yield
        finally:
            setattr(schedules, name, combined)
            self.beat.write_bytes(b"")


def timing_update_counter(training, get_args, get_rerun, steps=TIMING_SCREEN_STEPS, trace=None, on_update=None, on_start=None):
    """Check host update state without touching loss tensors or timing GPU work."""
    original = training.train_step
    bind = signature(original).bind if trace is not None else None
    updates = 0

    @wraps(original)
    def step(*args, **kwargs):
        nonlocal updates
        if not updates:
            live = get_args()
            if (live.save is not None or live.load is not None or live.train_iters != steps
                    or live.consumed_train_samples != 0):
                raise ValueError("timing screen must start fresh without checkpoint I/O")
            if on_start is not None:
                on_start()
        rerun = get_rerun()
        before = rerun.rerun_count
        if trace is None:
            result = original(*args, **kwargs)
        else:
            config = bind(*args, **kwargs).arguments["config"]
            with trace(updates + 1, config):
                result = original(*args, **kwargs)
        _, skip, save, early_exit, _, _, _, _ = result
        if skip or save or early_exit or rerun.rerun_count != before or rerun.discarded_batches:
            raise ValueError(f"timing screen update {updates + 1} was skipped, rerun, or interrupted")
        updates += 1
        if on_update is not None:
            on_update(updates)
        return result

    training.train_step = step
    return lambda: updates


class Update2Trace:
    """Bounded host call-through markers; no tensor retention, events, or GPU waits."""

    def __init__(self, rank, emit, memory):
        self.rank, self.emit, self.memory = rank, emit, memory
        self.update = self.call = self.detail_count = 0
        self.active_call = None

    def write(self, event, *, memory=False, **fields):
        if memory:
            try:
                fields["device_allocator"] = self.memory()
            except (RuntimeError, OSError) as error:
                fields["device_allocator_error"] = type(error).__name__
        self.emit(event, update=self.update, **fields)

    def detailed(self):
        return (self.rank in UPDATE2_DETAIL_RANKS and self.update == 2
                and self.active_call is not None
                and (self.active_call <= 16 or self.active_call >= 240 or self.active_call % 32 == 0))

    def wrap_combined(self, original):
        @wraps(original)
        def combined(*args, **kwargs):
            self.call += 1
            call = self.call
            fields = dict(call=call, forward=kwargs.get("f_virtual_microbatch_id"),
                          backward=kwargs.get("b_virtual_microbatch_id"))
            sample = call <= 16 or call >= 240 or call % 32 == 0
            self.write("schedule_enter", memory=sample, **fields)
            self.active_call = call
            try:
                result = original(*args, **kwargs)
                self.write("schedule_return", memory=sample, **fields)
                return result
            finally:
                self.active_call = None

        return combined

    def wrap_phase(self, original, name, *, detail=False, weight=False):
        @wraps(original)
        def phase(*args, **kwargs):
            # Reserve both records before the call, so a normal return is never
            # lost to the cap; a missing return otherwise stays meaningful.
            if detail and (not self.detailed() or self.detail_count + 2 > UPDATE2_DETAIL_LIMIT):
                return original(*args, **kwargs)
            fields = dict(call=self.active_call) if detail else {}
            if detail:
                self.detail_count += 2
            if weight:
                adapter = args[0]
                cached = adapter._version  # tuple of host integers, no parameter references
                fields.update(cached_version=cached[0][1] if cached else None,
                              pending=len(adapter._pending), outstanding=adapter._outstanding)
            self.write(name + "_enter", memory=not detail, **fields)
            result = original(*args, **kwargs)
            if weight:
                current = adapter._version
                fields.update(cache_changed=cached != current, cached_version=current[0][1] if current else None,
                              pending=len(adapter._pending), outstanding=adapter._outstanding)
            self.write(name + "_return", memory=not detail, **fields)
            return result

        return phase

    @contextmanager
    def observe(self, update, config, training, schedules, optimizer, dispatch, combine, resident):
        self.update = update
        self.call = self.detail_count = 0
        patches = []

        def hook(owner, attr, factory):
            value = getattr(owner, attr)
            own, raw = attr in vars(owner), vars(owner).get(attr)
            wrapped = factory(value)
            setattr(owner, attr, staticmethod(wrapped) if isinstance(raw, staticmethod) else wrapped)
            patches.append((owner, attr, raw, own))

        try:
            hook(schedules, "combined_1f1b_schedule_for_interleaved_pipelining", self.wrap_combined)
            for owner, attr, label in (
                (config, "finalize_model_grads_func", "grad_finalize"),
                (optimizer, "prepare_grad_norm", "grad_norm"),
                (optimizer, "step_after_grad_norm", "optimizer"),
                (training, "logical_and_across_model_parallel_group", "optimizer_agreement"),
            ):
                hook(owner, attr, lambda fn, label=label: self.wrap_phase(fn, label))
            if update == 2 and self.rank in UPDATE2_DETAIL_RANKS:
                for owner, attr, label, weight in (
                    (combine, "backward", "reverse_dispatch", False),
                    (dispatch, "backward", "reverse_combine", False),
                    (resident, "drain", "expert_delayed_wgrad", False),
                    (resident, "_forward", "resident_forward", True),
                ):
                    hook(owner, attr, lambda fn, label=label, weight=weight:
                         self.wrap_phase(fn, label, detail=True, weight=weight))
            self.write("update_enter", memory=True)
            yield
            self.write("update_return", memory=True, schedule_calls=self.call, detail_records=self.detail_count)
        finally:
            for owner, attr, raw, own in reversed(patches):
                if own:
                    setattr(owner, attr, raw)
                else:
                    delattr(owner, attr)
            self.active_call = None


class CallTimer:
    """Measure per-call current-stream event intervals, host times, and expert tokens.

    Synchronize the last event before reading the intervals. These intervals are not all-stream
    GPU completion times. The token count reads host tensor metadata only.
    """

    def __init__(self, output, rank, sampling=None):
        self.output, self.rank, self.sampling = output, rank, sampling

    @contextmanager
    def observe(self, update, _config):
        if update not in PROFILE_UPDATES:
            yield
            return
        import torch
        from megatron.core import parallel_state
        from megatron.core.pipeline_parallel import schedules
        from megatron.core.transformer.moe.fused_a2a import FusedDispatch

        from megatron.core.transformer.moe import token_dispatcher

        name = "combined_1f1b_schedule_for_interleaved_pipelining"
        combined = getattr(schedules, name)
        raw_forward = vars(FusedDispatch)["forward"]
        dispatch = FusedDispatch.forward
        # The FP8 wire path is a plain function that token_dispatcher imported by name; patch that reference.
        fp8_dispatch = getattr(token_dispatcher, "fused_fp8_dispatch_fwd", None)
        rows, current = [], {}

        @wraps(combined)
        def timed(*args, **kwargs):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            row = dict(call=len(rows) + 1, tokens=0, dispatches=0,
                       host_start_ns=monotonic_ns(), cpu_start_ns=process_time_ns())
            start.record()
            current["row"] = row
            try:
                return combined(*args, **kwargs)
            finally:
                end.record()
                row.update(host_end_ns=monotonic_ns(), cpu_end_ns=process_time_ns())
                rows.append((row, start, end))
                current.pop("row", None)

        def count(result):
            row = current.get("row")
            if row is not None:
                row["tokens"] += int(result[0].shape[0])
                row["dispatches"] += 1
            return result

        def counted(*args, **kwargs):
            return count(dispatch(*args, **kwargs))

        def counted_fp8(*args, **kwargs):
            return count(fp8_dispatch(*args, **kwargs))

        setattr(schedules, name, timed)
        FusedDispatch.forward = staticmethod(counted)
        if fp8_dispatch is not None:
            token_dispatcher.fused_fp8_dispatch_fwd = counted_fp8
        if self.sampling is not None:
            self.sampling.set()
        try:
            yield
        finally:
            setattr(schedules, name, combined)
            FusedDispatch.forward = raw_forward
            if fp8_dispatch is not None:
                token_dispatcher.fused_fp8_dispatch_fwd = fp8_dispatch
            if self.sampling is not None:
                self.sampling.clear()
        if not rows:
            raise ValueError(f"no combined-1F1B calls timed in update {update}")
        rows[-1][2].synchronize()
        base = rows[0][1]
        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        calls = [dict(row, gpu_start_ms=base.elapsed_time(start), gpu_end_ms=base.elapsed_time(end))
                 for row, start, end in rows]
        (self.output / "calls").mkdir(exist_ok=True)
        write_json(self.output / "calls" / f"update-{update}-rank-{self.rank}.json", dict(
            rank=self.rank, update=update, host=socket.gethostname(), local_rank=int(os.environ["LOCAL_RANK"]),
            event_scope="current-stream; waits for the last recorded event before reading",
            pipeline_rank=parallel_state.get_pipeline_model_parallel_rank(), device=device,
            pci=[getattr(props, key, None) for key in ("pci_domain_id", "pci_bus_id", "pci_device_id")],
            anchor=dict(unix_ns=time_ns(), monotonic_ns=monotonic_ns()), numa=numa_placement(), calls=calls))


def numa_placement():
    """Summarize /proc/self/numa_maps: resident pages per NUMA node and the memory policies in use.

    Device mappings without countable pages are not included; node-level samples cover those.
    """
    pages, policies, started = Counter(), Counter(), monotonic_ns()
    try:
        with open("/proc/self/numa_maps") as f:
            for line in f:
                fields = line.split()
                if len(fields) > 1:
                    policies[fields[1]] += 1
                for field in fields[2:]:
                    if field[:1] == "N" and "=" in field:
                        node, count = field[1:].split("=", 1)
                        if node.isdigit():
                            pages[f"node{node}"] += int(count)
    except OSError as error:
        return dict(error=str(error))
    return dict(pages=dict(pages), policies=dict(policies), read_ms=(monotonic_ns() - started) / 1e6)


def start_gpu_telemetry(output, sampling):
    """Sample every card's sysfs power, clocks, temperatures and busy percent while sampling is set."""
    import glob

    cards = {}
    for path in sorted(glob.glob("/sys/class/drm/card*/device")):
        files = {name: f for name in TELEMETRY_FILES
                 for f in [*glob.glob(f"{path}/{name}"), *glob.glob(f"{path}/hwmon/hwmon*/{name}")][:1]}
        cards[path.split("/")[4]] = dict(pci=os.path.basename(os.path.realpath(path)), files=files)
    (output / "telemetry").mkdir(exist_ok=True)
    stream = (output / "telemetry" / f"{socket.gethostname()}.jsonl").open("x")
    print(json.dumps(dict(cards={c: dict(pci=v["pci"], files=sorted(v["files"])) for c, v in cards.items()}),
                     separators=(",", ":")), file=stream, flush=True)

    def read(path):
        try:
            with open(path) as f:
                return int(f.read().split()[0])
        except (OSError, ValueError, IndexError):
            return None

    def loop():
        while True:
            sampling.wait()
            row = dict(monotonic_ns=monotonic_ns(), unix_ns=time_ns(),
                       cards={c: {n: read(f) for n, f in v["files"].items()} for c, v in cards.items()})
            try:
                with open("/proc/loadavg") as f:
                    row["loadavg"] = f.read().split()[:3]
            except OSError:
                pass
            print(json.dumps(row, separators=(",", ":")), file=stream, flush=True)
            sleep(TELEMETRY_SECS)

    Thread(target=loop, name="apertus-gpu-telemetry", daemon=True).start()


def exec_rocprof(output, rank):
    """Relaunch only the selected rank using the pinned image's ROCm profiler."""
    profiler = "/opt/venv/bin/rocprofv3"
    directory = output / "rocprof" / f"rank-{rank}"
    directory.mkdir(parents=True)
    command = [profiler, "--kernel-trace", "--hip-runtime-trace", "--rccl-trace",
               "--marker-trace", "--selected-regions", "--selected-regions-ref-count", "-d", str(directory),
               "--", sys.executable, *sys.argv]
    write_json(directory / "launch.json", dict(rank=rank, host=socket.gethostname(), argv=command))
    os.environ[PROFILE_CHILD] = "1"
    os.execv(profiler, command)


class RocprofWindows:
    """Capture consecutive steady calls (eight by default) and the optimizer on each measured update."""

    calls, per_call, operators = PROFILE_CALLS, False, None

    def __init__(self, output, rank, calls=PROFILE_CALLS, per_call=False):
        import ctypes

        self.calls, self.per_call = calls, per_call
        lib = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
        self.resume = lib.roctxProfilerResume
        self.pause = lib.roctxProfilerPause
        self.push = lib.roctxRangePushA
        self.pop = lib.roctxRangePop
        self.resume.argtypes = self.pause.argtypes = [ctypes.c_uint32]
        self.push.argtypes = [ctypes.c_char_p]
        self.pop.argtypes = []
        self.output, self.rank = output, rank

    @contextmanager
    def window(self, label):
        start_ns = monotonic_ns()
        if self.resume(0) != 0:
            raise RuntimeError(f"ROCTx resume failed: {label}")
        try:
            if self.push(label.encode()) < 0:
                raise RuntimeError(f"ROCTx range push failed: {label}")
            try:
                yield
            finally:
                if self.pop() < 0:
                    raise RuntimeError(f"ROCTx range pop failed: {label}")
        finally:
            if self.pause(0) != 0:
                raise RuntimeError(f"ROCTx pause failed: {label}")
        print(f"rocprof window complete: rank={self.rank} {label}", flush=True)
        write_json(self.output / f"{label}-rank-{self.rank}.json",
                   dict(rank=self.rank, label=label, pid=os.getpid(), host=socket.gethostname(),
                        start_ns=start_ns, end_ns=monotonic_ns()))

    @contextmanager
    def observe(self, update, _config):
        from contextlib import ExitStack

        if update not in PROFILE_UPDATES:
            yield
            return
        from megatron.core import parallel_state
        from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer
        from megatron.core.pipeline_parallel import schedules

        if parallel_state.get_pipeline_model_parallel_rank() != self.rank // 16:
            raise ValueError(f"unexpected profiled pipeline rank: {self.rank}")
        name = "combined_1f1b_schedule_for_interleaved_pipelining"
        combined = getattr(schedules, name)
        bind = signature(combined).bind if self.operators is not None else None
        owner = LayerWiseDistributedOptimizer
        # MD decoupling with --check-grad-norm takes this path in train_step.
        step = owner.step_after_grad_norm
        calls = steps = 0
        windows = ExitStack()
        last = PROFILE_START_CALL + self.calls - 1

        @wraps(combined)
        def combined_with_capture(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == PROFILE_START_CALL:
                windows.enter_context(self.window(f"apertus-update-{update}-steady"))
            ranged = self.per_call and PROFILE_START_CALL <= calls <= last
            if ranged and self.push(f"apertus-update-{update}-call-{calls}".encode()) < 0:
                raise RuntimeError(f"ROCTx range push failed: call {calls}")
            try:
                with (self.operators.call(update, calls, bind(*args, **kwargs).arguments)
                      if ranged and bind is not None else nullcontext()):
                    result = combined(*args, **kwargs)
            finally:
                if ranged and self.pop() < 0:
                    raise RuntimeError(f"ROCTx range pop failed: call {calls}")
            if calls == last:
                windows.close()
            return result

        @wraps(step)
        def step_with_capture(*args, **kwargs):
            nonlocal steps
            steps += 1
            if calls < last or steps != 1:
                raise ValueError("unexpected optimizer boundary during profiling")
            with self.window(f"apertus-update-{update}-optimizer"):
                return step(*args, **kwargs)

        setattr(schedules, name, combined_with_capture)
        owner.step_after_grad_norm = step_with_capture
        try:
            with windows:
                yield
                if calls < last or steps != 1:
                    raise ValueError(f"incomplete capture: update {update}, {calls} schedule calls, {steps} optimizer steps")
        finally:
            setattr(schedules, name, combined)
            owner.step_after_grad_norm = step


def replay_source_label(function):
    """Name confirmed replay sites; keep an explicit bucket for unknown callables."""
    if isinstance(function, partial):
        function = function.func
    name = getattr(function, "__qualname__", "")
    module = getattr(function, "__module__", "")
    if name.endswith("._project_and_add_shared"):
        return "replay.post-combine"
    if name.endswith(("._in_proj_to_attn_inputs", "._post_proj_to_attn_inputs")):
        return "replay.kda-qkv"
    if module == "megatron.core.transformer.attention" and name.startswith("Attention.forward."):
        return "replay.attention-qkv"
    if re.search(r"norm$", type(function).__name__, re.IGNORECASE):
        return "replay.layernorm"
    return "replay.activation-other"


class StageOperatorRanges:
    """Add rank-local host scopes to the existing trace, with no GPU synchronization."""

    LIMIT = 8192  # per rank/update; fail rather than drop events silently
    EP = ("ep.dispatch-fwd", "ep.combine-fwd", "ep.dispatch-bwd-cached", "ep.combine-bwd")
    MOE_LAYERS = ((1, 6), (4, 6), (5, 7), (5, 5))  # indexed by physical stage, then virtual chunk
    HEAD = frozenset(("lm-head.forward", "lm-head.backward", "lm-head.forward.loss",
                      "lm-head.backward.loss", "lm-head.backward.loss-grad"))

    def __init__(self, push, pop):
        self.push, self.pop = push, pop
        self.active = None
        self.calls, self.counts = {}, {}
        self.parent = ContextVar("stage_operator_parent", default=None)
        self.lock = Lock()

    @staticmethod
    def steady_identity(stage, index):
        """Expected identity for signed PP4/VPP2, groups of four and EP overlap."""
        f = index - 1
        b = f - (2 * (3 - stage) + 4 + 1)
        return {"f": [f, f // 4 % 2], "b": [b, 1 - b // 4 % 2]}

    @contextmanager
    def call(self, update, index, arguments):
        """Record the schedule's local forward and backward chunk identities."""
        if self.active is not None:
            raise ValueError("overlapping host calls on one profiled rank")
        key = (update, index)
        if key in self.calls:
            raise ValueError("duplicate profiled host call")
        self.calls[key] = {}
        for mode, forward in (("f", True), ("b", False)):
            virtual = arguments.get(f"{mode}_virtual_microbatch_id")
            if virtual is None or not 0 <= virtual < 2 * MICRO:
                raise ValueError("expected a forward and backward virtual microbatch in steady capture")
            chunk = arguments["get_model_chunk_id"](virtual, forward=forward)
            if chunk not in (0, 1):
                raise ValueError("unexpected virtual pipeline chunk")
            self.calls[key][mode] = [virtual, chunk]
        self.active = key
        try:
            yield
        finally:
            self.active = None

    def wrap(self, function, label, *, parent=False):
        """Preserve the original return, exception, arguments, stream and tensor lifetime."""
        @wraps(function)
        def marked(*args, **kwargs):
            active = self.active
            if active is None:
                return function(*args, **kwargs)
            name = label(self, args) if callable(label) else label
            if name is None:
                return function(*args, **kwargs)
            token = self.parent.set(name) if parent else None
            try:
                update, index = active
                marker = f"apertus-ops-u{update}-c{index}.{name}"
                with self.lock:
                    n, counts = self.counts.setdefault(update, (0, Counter()))
                    if n >= self.LIMIT:
                        raise ValueError("operator trace exceeded the bounded range count")
                    self.counts[update] = (n + 1, counts)
                    counts[marker] += 1
                if self.push(marker.encode()) < 0:
                    raise RuntimeError(f"ROCTx operator range push failed: {marker}")
                try:
                    return function(*args, **kwargs)
                finally:
                    if self.pop() < 0:
                        raise RuntimeError(f"ROCTx operator range pop failed: {marker}")
            finally:
                if token is not None:
                    self.parent.reset(token)
        return marked

    @staticmethod
    def child(marker, *, parents):
        """Attribute a nested API call only inside a known outer operation."""
        def label(state, _args):
            owner = state.parent.get()
            return f"{owner}.{marker}" if owner in parents else None
        return label

    def patch(self, stack, owner, attribute, label, **options):
        """Restore the exact class descriptor, including autograd staticmethods."""
        descriptor = vars(owner)[attribute]
        static = isinstance(descriptor, staticmethod)
        original = descriptor.__func__ if static else descriptor
        wrapped = self.wrap(original, label, **options)
        setattr(owner, attribute, staticmethod(wrapped) if static else wrapped)
        stack.callback(setattr, owner, attribute, descriptor)

    def kda_checkpoint(self, checkpoint, core):
        """Separate the first invocation from non-reentrant replay, including on a worker thread."""
        @wraps(checkpoint)
        def observed(function, *args, **kwargs):
            if getattr(function, "__func__", None) is not core:
                return checkpoint(function, *args, **kwargs)
            initial = self.wrap(function, "kda.core")
            replay = self.wrap(function, "replay.kda-core")
            first = True

            @wraps(function)
            def invoke(*inputs, **options):
                nonlocal first
                if first:
                    first = False
                    return initial(*inputs, **options)
                return replay(*inputs, **options)

            return checkpoint(invoke, *args, **kwargs)
        return observed

    def install(self, stack):
        """Install dormant hooks before Megatron registers any recompute callbacks."""
        import torch
        from fla.ops.kda.chunk import ChunkKDAFunction
        from megatron.core.fusions.fused_cross_entropy import _VocabParallelCrossEntropy
        from megatron.core.models.common.language_module.language_module import LanguageModule
        from megatron.core.models.gpt.chunked_lm_head import _ChunkedLMHead
        from megatron.core.ssm.kimi_delta_attention import KimiDeltaAttention
        from megatron.core.tensor_parallel.random import CheckpointFunction, CheckpointWithoutOutput
        from megatron.core.transformer.attention import Attention
        from megatron.core.transformer.mlp import MLP
        from megatron.core.transformer.moe import fused_a2a, token_dispatcher
        from megatron.core.transformer.moe.fused_a2a import Buffer, EventOverlap, FusedCombine
        from megatron.core.transformer.moe.resident_fp8 import ResidentFP8Experts, _NativeBackend
        from megatron.core.transformer.moe.shared_experts import SharedExpertMLP

        patch = partial(self.patch, stack)
        # FP8 dispatch uses a module alias in token_dispatcher; reverse dispatch
        # is imported by the schedule builder and bound in its manual backward.
        sites = ((token_dispatcher, "fused_fp8_dispatch_fwd"), (FusedCombine, "forward"),
                 (FusedCombine, "backward"), (fused_a2a, "fused_fp8_dispatch_bwd"))
        for (owner, method), name in zip(sites, self.EP, strict=True):
            patch(owner, method, name, parent=True)
        patch(Buffer, "get_dispatch_layout", self.child("layout", parents=self.EP))
        for method in ("dispatch", "combine"):
            patch(Buffer, method, self.child("buffer", parents=self.EP))
        patch(EventOverlap, "current_stream_wait", self.child("consumer-wait", parents=self.EP))

        for name in ("forward", "backward"):
            patch(_ChunkedLMHead, name, f"lm-head.{name}", parent=True)
            patch(ResidentFP8Experts, f"_{name}", f"expert.{name}")
        patch(LanguageModule, "compute_language_model_loss",
              self.child("loss", parents=("lm-head.forward", "lm-head.backward")))
        patch(_VocabParallelCrossEntropy, "backward", "lm-head.backward.loss-grad")
        patch(ResidentFP8Experts, "_replay_fc1", "replay.fc1")
        patch(ResidentFP8Experts, "drain", "expert.delayed-wgrad")
        patch(_NativeBackend, "gemm", lambda _state, args: f"expert.gemm.{args[1]}")
        patch(CheckpointWithoutOutput, "_recompute",
              lambda _state, args: replay_source_label(args[0].run_function) if args[0].ctx is not None else None)
        patch(CheckpointFunction, "backward",
              lambda _state, args: ("shared-expert.checkpoint-backward"
                                    if isinstance(args[0].run_function, SharedExpertMLP) else None),
              parent=True)
        patch(SharedExpertMLP, "forward",
              lambda state, _args: ("replay.shared-expert"
                                    if state.parent.get() == "shared-expert.checkpoint-backward" else "shared-expert.forward"))
        patch(MLP, "forward", lambda _state, args: "dense-mlp.forward" if type(args[0]) is MLP else None)
        patch(MLP, "backward_dw", lambda _state, args: "dense-mlp.delayed-wgrad" if type(args[0]) is MLP else None)
        checkpoint = torch.utils.checkpoint.checkpoint
        torch.utils.checkpoint.checkpoint = self.kda_checkpoint(checkpoint, KimiDeltaAttention._kda_core)
        stack.callback(setattr, torch.utils.checkpoint, "checkpoint", checkpoint)
        patch(ChunkKDAFunction, "backward", "kda.backward")
        patch(Attention, "forward", "attention.forward")

    def receipt(self, output, rank):
        """Persist call identity and exact expected DB labels after the run."""
        windows = []
        for update in PROFILE_UPDATES:
            count, labels = self.counts.get(update, (0, {}))
            calls = {str(call): value for (u, call), value in self.calls.items() if u == update}
            if not 0 < count <= self.LIMIT:
                raise ValueError("missing operator range coverage")
            windows.append(dict(update=update, calls=calls, labels=labels))
        write_json(output / f"operator-ranges-rank-{rank}.json", dict(rank=rank, windows=windows))


def call_timing_artifacts(output):
    """Require per-call timing from every rank for each profiled update and telemetry from every node."""
    summary = {"event_scope": "current-stream; not all-stream GPU completion"}
    for update in PROFILE_UPDATES:
        medians = []
        for rank in range(WORLD):
            row = json.loads((output / "calls" / f"update-{update}-rank-{rank}.json").read_text())
            calls = row["calls"]
            spans = [c["gpu_end_ms"] - c["gpu_start_ms"] for c in calls]
            if (row["rank"] != rank or len(calls) < 2 * PROFILE_START_CALL
                    or any(not math.isfinite(x) or x <= 0 for x in spans)):
                raise ValueError(f"invalid call timing for rank {rank}, update {update}")
            medians.append(median(spans))
        summary[f"update_{update}"] = dict(ranks=WORLD, median_call_ms=dict(min=min(medians), max=max(medians)))
    nodes = sorted((output / "telemetry").glob("*.jsonl"))
    samples = [len(path.read_text().splitlines()) - 1 for path in nodes]
    if len(nodes) != WORLD // 4 or min(samples) < 1:
        raise ValueError("missing GPU telemetry samples")
    summary["telemetry"] = dict(nodes=len(nodes), samples=dict(min=min(samples), max=max(samples)))
    return summary


def operator_receipt(output, db, rank, pid):
    """Check bounded marker counts, call ownership, and dependency/launch evidence."""
    receipt = json.loads((output / f"operator-ranges-rank-{rank}.json").read_text())
    if receipt["rank"] != rank or [w["update"] for w in receipt["windows"]] != list(PROFILE_UPDATES):
        raise ValueError(f"invalid operator receipt for rank {rank}")
    markers = list(db.execute(
        "SELECT name, tid, start, end FROM regions WHERE pid=? "
        "AND (name LIKE 'apertus-ops-%' OR name LIKE 'apertus-update-%')", (pid,)))
    actual = Counter(name for name, *_ in markers if name.startswith("apertus-ops-"))
    calls = {name: (start, end) for name, _, start, end in markers if "-call-" in name}
    if len(calls) != sum("-call-" in name for name, *_ in markers):
        raise ValueError(f"duplicate schedule call marker on rank {rank}")
    expected = Counter()
    spans = {}
    stage = rank // 16
    call_indices = range(PROFILE_START_CALL, PROFILE_START_CALL + CALLS_PROFILE_CALLS)
    for w in receipt["windows"]:
        update, labels = w["update"], w["labels"]
        if (set(w["calls"]) != set(map(str, call_indices))
                or any(type(n) is not int or n <= 0 for n in labels.values())
                or not 0 < sum(labels.values()) <= StageOperatorRanges.LIMIT):
            raise ValueError(f"invalid operator count or call inventory for rank {rank}, update {update}")
        for c in call_indices:
            identity = w["calls"][str(c)]
            if identity != StageOperatorRanges.steady_identity(stage, c):
                raise ValueError(f"unexpected virtual microbatch for rank {rank}, call {c}")
            f, b = identity["f"], identity["b"]
            prefix = f"apertus-ops-u{update}-c{c}."
            f_moe, b_moe = (StageOperatorRanges.MOE_LAYERS[stage][chunk] for _, chunk in (f, b))
            needed = {"ep.dispatch-fwd.layout": f_moe, "expert.forward": f_moe, "expert.backward": b_moe,
                      "replay.post-combine": b_moe}
            for leg, count in zip(StageOperatorRanges.EP, (f_moe, f_moe, b_moe, b_moe), strict=True):
                needed.update({leg: count, f"{leg}.buffer": count, f"{leg}.consumer-wait": count})
            for label in StageOperatorRanges.HEAD:
                head = stage == 3 and (f if label.startswith("lm-head.forward") else b)[1] == 1
                per_microbatch = SEQ * MBS // 512 if label.rsplit(".", 1)[-1] in ("loss", "loss-grad") else 1
                needed[label] = per_microbatch if head else 0
            if any(labels.get(prefix + label, 0) != count for label, count in needed.items()):
                raise ValueError(f"incomplete EP, expert, replay, or LM-head scopes for rank {rank}, update {update}, call {c}")
            spans[prefix] = calls[f"apertus-update-{update}-call-{c}"]
        expected.update(labels)
        suffixes = {key.partition(".")[2] for key in labels}
        if not {"replay.fc1", "replay.layernorm", "replay.shared-expert", "replay.kda-core",
                "kda.core", "kda.backward", "attention.forward", "expert.delayed-wgrad"} <= suffixes:
            raise ValueError(f"missing compute or replay ranges for rank {rank}, update {update}")
    if actual != expected:
        raise ValueError(f"operator receipt differs from ROCpd markers on rank {rank}")
    by_thread = {}
    for name, tid, start, end in markers:
        if name in expected:
            prefix = name.split(".", 1)[0] + "."
            lo, hi = spans[prefix]
            if not lo <= start < end <= hi:
                raise ValueError(f"operator marker outside its owning call: rank {rank}, {name}")
            by_thread.setdefault(tid, []).append((start, end, name.split(".", 1)[1]))

    # This ROCpd schema uses API stack IDs for GPU dispatch ancestry; API
    # corr_id can be zero. Never join all rows on a zero correlation ID.
    evidence = set()
    launches = {}
    for tid, regions in by_thread.items():
        interesting = [(a, b, name) for a, b, name in regions
                       if name.endswith((".buffer", ".consumer-wait"))
                       or name in ("lm-head.forward", "lm-head.backward", "replay.fc1",
                                   "replay.post-combine", "replay.kda-core")]
        by_name = {}
        for start, end, name in sorted(interesting):
            by_name.setdefault(name, []).append((start, end))
        if not by_name:
            continue
        lo, hi = min(a for a, *_ in interesting), max(b for _, b, _ in interesting)
        for name, start, end, stack in db.execute(
            "SELECT name, start, end, stack_id FROM regions WHERE pid=? AND tid=? AND start>=? AND end<=? "
            "AND category LIKE 'HIP_RUNTIME_API%' AND (name LIKE 'hip%Launch%' OR name LIKE 'hipStreamWaitEvent%')",
            (pid, tid, lo, hi),
        ):
            for op, spans_for_op in by_name.items():
                i = bisect_right(spans_for_op, (start, hi)) - 1
                if i < 0 or end > spans_for_op[i][1]:
                    continue
                if op.endswith(".consumer-wait") and name.startswith("hipStreamWaitEvent"):
                    evidence.add(op)
                elif "Launch" in name and stack and not op.endswith(".consumer-wait"):
                    launches.setdefault(stack, set()).add(op)
    first = min(a for a, _ in spans.values())
    if launches:
        for parent, in db.execute(
            "SELECT E.parent_stack_id FROM rocpd_kernel_dispatch K JOIN rocpd_event E "
            "ON E.guid=K.guid AND E.id=K.event_id WHERE K.start>=? AND E.parent_stack_id>0", (first,),
        ):
            evidence.update(launches.get(parent, ()))
    must_link = {f"{leg}.{suffix}" for leg in StageOperatorRanges.EP for suffix in ("buffer", "consumer-wait")}
    must_link.update(("replay.fc1", "replay.post-combine", "replay.kda-core"))
    if stage == 3:
        must_link.update(("lm-head.forward", "lm-head.backward"))
    if not must_link <= evidence or not db.execute(
        "SELECT 1 FROM hip_events WHERE pid=? AND name='HIP_EVENT_WAIT' AND source_queue_id>0 LIMIT 1", (pid,)
    ).fetchone():
        raise ValueError(f"missing HIP launch/event evidence on rank {rank}: {sorted(must_link - evidence)}")


def profile_artifacts(output, ranks=PROFILE_RANKS, *, require_calls=False, require_operators=False):
    """Require labeled windows and nonempty GPU dispatch evidence for each sampled rank."""
    import sqlite3

    traces = []
    labels = {f"apertus-update-{update}-{phase}" for update in PROFILE_UPDATES
              for phase in ("steady", "optimizer")}
    required = labels | ({f"apertus-update-{u}-call-{c}" for u in PROFILE_UPDATES
                          for c in range(PROFILE_START_CALL, PROFILE_START_CALL + CALLS_PROFILE_CALLS)}
                         if require_calls else set())
    for rank in ranks:
        root = output / "rocprof" / f"rank-{rank}"
        receipts = [json.loads((output / f"{label}-rank-{rank}.json").read_text()) for label in labels]
        pids = {row["pid"] for row in receipts}
        if len(pids) != 1 or any(row["rank"] != rank or row["end_ns"] <= row["start_ns"] for row in receipts):
            raise ValueError(f"invalid profile window evidence for rank {rank}")
        pid, = pids
        path, = root.rglob(f"{pid}_results.db")
        with sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
            recorded = {row[0] for row in db.execute("SELECT DISTINCT name FROM regions WHERE name LIKE 'apertus-update-%'")}
            if not required <= recorded or not db.execute("SELECT 1 FROM rocpd_kernel_dispatch LIMIT 1").fetchone():
                raise ValueError(f"empty or incomplete ROCpd trace for rank {rank}")
            if require_operators:
                operator_receipt(output, db, rank, pid)
        traces.append(str(path.relative_to(output)))
    return traces


def p2p_parity_indices(size):
    """Select up to 17 deterministic positions spanning a logical tensor."""
    if size < 1:
        raise ValueError("empty parity tensor")
    return list(range(size)) if size <= 17 else [i * (size - 1) // 16 for i in range(17)]


def p2p_parity_capture(torch, params, *, gradients=False):
    """Copy only gathered samples to the host, without flattening noncontiguous storage."""
    tensors, samples = [], []
    for name, param in params:
        value = getattr(param, "main_grad", None) if gradients else param
        dtypes = (torch.float32,) if gradients else (torch.bfloat16, torch.float32)
        if value is None or not value.is_cuda or value.shape != param.shape or value.dtype not in dtypes:
            raise ValueError(f"invalid device {'main gradient' if gradients else 'parameter'}: {name}")
        value = value.detach()
        indices = p2p_parity_indices(value.numel())
        index = torch.tensor(indices, dtype=torch.long, device=value.device)
        if value.is_contiguous():
            sample = value.view(-1).index_select(0, index)
        else:
            sample = value[torch.unravel_index(index, value.shape)]
        tensors.append([name, str(value.dtype), list(value.shape)])
        samples.append(sample.float())
    if not samples:
        raise ValueError("no parity tensors on rank")
    receipt = {"tensors": tensors, "values": torch.cat(samples).tolist()}
    p2p_parity_vectors(receipt, "grads" if gradients else "weights")
    return receipt


def p2p_parity_vectors(receipt, kind):
    """Decode and check one rank's complete sampled tensor inventory."""
    values = receipt["values"]
    vectors = {}
    offset = 0
    for name, dtype, shape in receipt["tensors"]:
        if (not isinstance(name, str) or not name or name in vectors
                or dtype not in ({"torch.float32"} if kind == "grads" else {"torch.float32", "torch.bfloat16"})
                or any(type(n) is not int or n <= 0 for n in shape)):
            raise ValueError("invalid parity tensor identity")
        count = len(p2p_parity_indices(math.prod(shape)))
        sample = values[offset:offset+count]
        if len(sample) != count or any(type(x) not in (int, float) or not math.isfinite(x) for x in sample):
            raise ValueError(f"missing or non-finite {kind} sample for {name}")
        vectors[name] = (dtype, shape, sample)
        offset += count
    if not vectors or offset != len(values):
        raise ValueError("missing parity tensors or trailing samples")
    return vectors


def p2p_parity_rank(output, rank, enabled, hosts, image=None):
    """Check sampled rank, host, update, scalar and delayed-wgrad receipts."""
    row = json.loads((output / f"p2p-parity-rank-{rank}.json").read_text())
    stage = rank // 16
    if image is not None:
        if (row.get("image") != image or row["updates"] != [1, 2, 3, 4]
                or row.get("initial") != 0 or row.get("components") != image_parity_components(image, rank)):
            raise ValueError(f"missing image identity or committed update list for rank {rank}")
        read_sample = lambda i: json.loads((output / f"image-parity-rank-{rank}-update-{i}.json").read_text())
        row["initial"] = read_sample(0)
        row["updates"] = [read_sample(i) for i in row["updates"]]
    if ((row["rank"], row["host"]) != (rank, hosts[rank // 4]) or row["stream_only"] is not enabled
            or len(row["updates"]) != 4):
        raise ValueError(f"invalid numerical receipt for rank {rank}")
    initial = p2p_parity_vectors(row["initial"], "initial")
    if not (any(".self_attention." in k for k in initial)
            and any(".router." in k for k in initial)
            and any(".experts." in k for k in initial)):
        raise ValueError(f"missing attention, router, or expert samples on rank {rank}")
    expected = [{str(MICRO): n} if n else {} for n in p2p_parity_expert_counts(stage)]
    for i, step in enumerate(row["updates"], 1):
        if (step["update"] != i or step["delayed_counts"] != expected
                or not math.isfinite(step["grad_norm"]) or step["grad_norm"] <= 0
                or set(step["loss"]) != ({"lm loss"} if stage == 3 else set())
                or not all(math.isfinite(v) for v in step["loss"].values())):
            raise ValueError(f"invalid numerical update {i} on rank {rank}")
        for kind in ("grads", "weights"):
            sampled = p2p_parity_vectors(step[kind], kind)
            if (sampled.keys() != initial.keys()
                    or any(s[1] != initial[k][1] or (kind == "weights" and s[0] != initial[k][0])
                           for k, s in sampled.items())):
                raise ValueError(f"sample tensor inventory changed on rank {rank}, update {i}")
    return row


def compare_p2p_vectors(left, right, kind, context, report):
    """Record every failing tensor using the previous EP16 parity tolerances."""
    if left["tensors"] != right["tensors"]:
        raise ValueError(f"{kind} sampled tensor identities differ: {context}")
    vectors = [p2p_parity_vectors(receipt, kind) for receipt in (left, right)]
    for name, (dtype, shape, x) in vectors[0].items():
        y = vectors[1][name][2]
        differences = [a - b for a, b in zip(x, y, strict=True)]
        delta = max(map(abs, differences))
        scale = max(map(abs, x + y))
        details = dict(max_abs=delta, scale=scale)
        if kind == "grads":
            l2 = math.hypot(*differences)
            l2_limit = 2e-2 * max(math.hypot(*x), math.hypot(*y)) + 1e-7
            limit = 5e-2 * scale + 1e-7
            ok = l2 <= l2_limit and delta <= limit
            details.update(l2=l2, l2_limit=l2_limit)
        elif kind == "weights":
            limit = (2**-7 if dtype == "torch.bfloat16" else 5e-5) * scale + 1e-6
            ok = delta <= limit
        else:
            limit = 0.0
            ok = all(float(a).hex() == float(b).hex() for a, b in zip(x, y, strict=True))
        report["tensor_checks"][kind] += 1
        report["max_abs"][kind] = max(report["max_abs"][kind], delta)
        if not ok:
            report["failures"].append(dict(context, kind=kind, tensor=name, dtype=dtype, shape=shape,
                                           samples=len(x), max_abs_limit=limit, **details))


def verify_p2p_pair(control, candidate):
    """Require identical frozen settings apart from run IDs and one appended flag."""
    for plan in (control, candidate):
        if plan["experiment"] != FC2_STREAM_WAIT_PARITY or not timing_screen_profile(plan):
            raise ValueError("not an approved-shape P2P parity experiment")
    if (candidate["args"] != control["args"] + [FC2_STREAM_WAIT_FLAG]
            or {k: v for k, v in control.items() if k not in {"id", "args"}}
            != {k: v for k, v in candidate.items() if k not in {"id", "args"}}):
        raise ValueError("P2P parity plans differ by more than the stream-wait flag")


def verify_image_pair(control, candidate):
    """Require the selected signed source and stock policy on both pinned images."""
    for plan, image in zip((control, candidate), (CK_IMAGE, PRIMUS268_IMAGE), strict=True):
        if (plan["experiment"] != FC2_IMAGE_PARITY or plan["image"]["sha256"] != image
                or not timing_screen_profile(plan)):
            raise ValueError("unexpected image parity arm")
    variant = {"id", "image", "image_path", "registry_image_path"}
    if ({k: v for k, v in control.items() if k not in variant}
            != {k: v for k, v in candidate.items() if k not in variant}):
        raise ValueError("image parity arms differ by more than image identity")


def image_parity_components(image, rank, *, live=False):
    """Pin the actual UCCL and RCCL loaded files and optimizer package."""
    optimizer, uccl_head, ep_sha, rccl_sha = IMAGE_PARITY_COMPONENTS[image]
    ep = Path("/opt/venv/lib/python3.12/site-packages/uccl/ep.abi3.so")
    rccl = Path("/opt/alps/rocm/rccl/lib/librccl.so.1.0")
    result = dict(optimizer=optimizer, uccl=uccl_head, uccl_extension=str(ep), rccl_library=str(rccl))
    if rank % 4 == 0:
        result.update(uccl_sha256=ep_sha, rccl_sha256=rccl_sha)
    if live:
        loaded = sys.modules.get("uccl.ep")
        mapped = {Path(line.split()[-1]).resolve() for line in Path("/proc/self/maps").read_text().splitlines()
                  if "/librccl.so" in line}
        if (loaded is None or Path(loaded.__file__).resolve() != ep or mapped != {rccl}
                or importlib.metadata.version("emerging-optimizers") != optimizer
                or Path("/opt/uccl/.git/HEAD").read_text().strip() != uccl_head
                or (rank % 4 == 0 and (sha256(ep), sha256(rccl)) != (ep_sha, rccl_sha))):
            raise ValueError("live optimizer, UCCL extension, or RCCL mapping differs from the pinned image")
    return result


def compare_p2p_pair(control, candidate):
    """Compare both completed arms; correctness samples are not throughput evidence."""
    paths = (control, candidate)
    plans = [json.loads((path / "resolved.json").read_text()) for path in paths]
    image_pair = plans[0]["experiment"] == FC2_IMAGE_PARITY
    (verify_image_pair if image_pair else verify_p2p_pair)(*plans)
    modes = (False, not image_pair)
    images = tuple(plan["image"]["sha256"] if image_pair else None for plan in plans)
    hosts = FC2_PAD_REPRO_HOSTS.split(",")
    job_ids = []
    for path, plan, enabled, image in zip(paths, plans, modes, images, strict=True):
        result = json.loads((path / "result.json").read_text())
        checks = json.loads((path / "output/checks.json").read_text())
        launch = json.loads((path / "launch.json").read_text())
        job = json.loads((path / "submission.json").read_text())["job_id"]
        if (result["status"] != "passed" or result["cache"]["actual"] != "cold"
                or result["cache"]["publication"] != "not applicable (probe)"
                or checks["status"] != "passed" or checks["hosts"] != hosts
                or checks["p2p_parity"] != ({"stream_only": enabled, "ranks": WORLD, "image": image}
                                            if image_pair else {"stream_only": enabled, "ranks": WORLD})
                or launch["status"] != "finished" or launch["returncode"] != 0 or launch["job_id"] != job
                or sha256(path / "validation.py") != plan["validation"]["sha256"]):
            raise ValueError(f"incomplete or mismatched parity arm: {path}")
        job_ids.append(job)
    if len(set(job_ids)) != 2:
        raise ValueError("P2P parity needs two distinct jobs")
    report = dict(status="passed", scope="four full-layout sampled updates, not throughput",
                  ranks=WORLD, updates_per_arm=4, hosts=hosts, control_job=job_ids[0], candidate_job=job_ids[1],
                  tensor_checks=Counter(), max_abs=Counter(), failures=[])
    if image_pair:
        report.update(comparison="stock batched PP across images", images=images)
    for rank in range(WORLD):
        left = p2p_parity_rank(control / "output", rank, modes[0], hosts, images[0])
        right = p2p_parity_rank(candidate / "output", rank, modes[1], hosts, images[1])
        compare_p2p_vectors(left["initial"], right["initial"], "initial", dict(rank=rank, update=0), report)
        for a, b in zip(left["updates"], right["updates"], strict=True):
            context = dict(rank=rank, update=a["update"])
            for field, x, y, rtol in [
                ("grad_norm", a["grad_norm"], b["grad_norm"], 5e-3),
                *((key, a["loss"][key], b["loss"][key], 2e-4) for key in a["loss"]),
            ]:
                if not math.isclose(x, y, rel_tol=rtol, abs_tol=1e-6):
                    report["failures"].append(dict(context, kind=field, control=x, candidate=y))
            for kind in ("grads", "weights"):
                compare_p2p_vectors(a[kind], b[kind], kind, context, report)
    if report["failures"]:
        report["status"] = "failed"
    return report


def p2p_parity_expert_counts(stage):
    """Return delayed weight owners for the two local model chunks of the fixed layout."""
    moe_layers = ((0, 5), (5, 6), (6, 6), (5, 6))
    return [layers * 2 * (256 // 16) for layers in moe_layers[stage]]


def p2p_parity_owners(model, stage, torch):
    """Check full-layout adapter coverage and keep only native owner references."""
    groups = []
    for chunk, expected in zip(model, p2p_parity_expert_counts(stage), strict=True):
        adapters = [module._resident_fp8 for module in chunk.modules()
                    if getattr(module, "_resident_fp8", None) is not None]
        owners = [(adapter, adapter._weight_version()) for adapter in adapters]
        params = [param for adapter in adapters for param in adapter.params]
        if (len(params) != expected or len({id(p) for p in params}) != expected
                or any(len(adapter.params) != 32 for adapter in adapters)
                or {id(p) for p in params} != {id(p) for p in chunk._resident_fp8_delayed_params}
                or any(not p.is_cuda or p.dtype != torch.bfloat16
                       or p.main_grad.dtype != torch.float32 or p.main_grad.device != p.device
                       or p.main_grad.shape != p.shape for p in params)):
            raise ValueError("resident BF16 weight ownership or FP32 main gradient mismatch")
        groups.append((chunk, owners, params))
    return groups


def install_p2p_parity(training, evidence, stream_only, persist=None):
    """Sample at update boundaries, never inside pipeline communication or a microbatch."""
    import torch
    from megatron.core import parallel_state as mpu
    from megatron.core.num_microbatches_calculator import get_num_microbatches
    from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer
    from megatron.core.pipeline_parallel import schedules

    if (torch.version.git_version != "11ef10939935619f2c723ba326e3808a750a924e"
            or (torch.__version__, torch.version.hip) != CK_VENDOR):
        raise ValueError("unexpected Torch/HIP for P2P parity")
    original = training.train_step

    @wraps(original)
    def step(forward_step_func, data_iterator, model, optimizer, opt_param_scheduler, config,
             forward_backward_func, iteration=None):
        live = training.get_args()
        stage = mpu.get_pipeline_model_parallel_rank()
        sizes = {k: getattr(mpu, f"get_{k}_parallel_world_size")() for k in GEOMETRY}
        if (sizes != GEOMETRY or stage != evidence["rank"] // 16
                or iteration != len(evidence["updates"]) or live.consumed_train_samples != iteration * BATCH
                or not live.mock_data or live.seed != 42 or live.fp8 is not None
                or live.moe_router_load_balancing_type != "quantile_balancing"
                or live.moe_router_quantile_balancing_method != "histogram"
                or live.moe_router_force_load_balancing or live.moe_use_offloading_experts
                or not (live.moe_use_fp8_dispatch and live.moe_fp8_dispatch_fnuz and live.moe_resident_fp8_fnuz
                        and live.moe_resident_fp8_fnuz_recompute_fc1 and live.moe_recompute_post_combine)
                or not live.check_grad_norm or live.optimizer != "md_decoupling" or not live.eager_nccl_init
                or live.params_dtype != torch.bfloat16 or live.main_grads_dtype != torch.float32
                or (live.seq_length, live.micro_batch_size, live.global_batch_size) != (SEQ, MBS, BATCH)
                or get_num_microbatches() != MICRO or type(optimizer) is not LayerWiseDistributedOptimizer
                or optimizer.async_allgather or not live.overlap_grad_reduce
                or forward_backward_func is not schedules.forward_backward_pipelining_with_interleaving
                or not config.batch_p2p_comm or config.overlap_p2p_comm or config.overlap_p2p_comm_warmup_flush
                or getattr(config, "batch_p2p_stream_wait_only", False) is not stream_only
                or not config.overlap_moe_expert_parallel_comm or not config.delay_wgrad_compute
                or not config.finalize_model_grads_func or len(config.grad_sync_func or []) != 2):
            raise ValueError("unexpected effective full-geometry P2P parity recipe")
        groups = p2p_parity_owners(model, stage, torch)
        params = [(f"{i}/{name}", p) for i, chunk in enumerate(model)
                  for name, p in chunk.named_parameters() if p.requires_grad]
        if iteration == 0:
            evidence["initial"] = p2p_parity_capture(torch, params)
            if persist is not None:
                persist(0, evidence["initial"])
                evidence["initial"] = 0
        row = {"update": iteration + 1}

        @wraps(forward_backward_func)
        def observe_finalized(*args, **kwargs):
            if "grads" in row:
                raise ValueError("P2P parity needs an update with exactly one schedule attempt")
            result = forward_backward_func(*args, **kwargs)
            # The native schedule has finalized gradients and joined delayed wgrad streams.
            # Read before train_step can sanitize, clip, or hand gradients to the optimizer.
            delayed = []
            for chunk, owners, expected in groups:
                counts = chunk._resident_fp8_grad_counts
                if (set(counts) != set(expected)
                        or any(counts[p] != MICRO or p.grad is not None for p in expected)
                        or (expected and not chunk._resident_fp8_grad_streams)
                        or any(a._outstanding or a._pending or a._version != version for a, version in owners)
                        or any(bg.grad_reduce_handle is not None
                               for bg in chunk.bucket_groups + chunk.expert_parallel_bucket_groups)):
                    raise ValueError("resident FNUZ delayed wgrad or gradient reduction did not drain")
                delayed.append(dict(Counter(str(n) for n in counts.values())))
            row["delayed_counts"] = delayed
            row["grads"] = p2p_parity_capture(torch, params, gradients=True)
            return result

        result = original(forward_step_func, data_iterator, model, optimizer, opt_param_scheduler,
                          config, observe_finalized, iteration)
        losses, skipped, checkpoint, early_exit, _, grad_norm, _, _ = result
        if skipped or checkpoint or early_exit or "grads" not in row:
            raise ValueError("missing finalized gradients or interrupted optimizer update")
        for _, owners, _ in groups:
            for adapter, version in owners:
                if not all(a == x and b < y and c == z
                           for (a, b, c), (x, y, z) in zip(version, adapter._weight_version(), strict=True)):
                    raise ValueError("resident BF16 weights were not updated in place")
        row.update(loss={k: float(v) for k, v in losses.items()}, grad_norm=float(grad_norm),
                   weights=p2p_parity_capture(torch, params))
        if persist is not None:
            persist(iteration + 1, row)
        evidence["updates"].append(row if persist is None else iteration + 1)
        return result

    training.train_step = step


def run_timing_screen(output, source, entrypoint, argv, frozen):
    """Keep only startup identity and a host-only update counter in the timing child."""
    eager = frozen["experiment"] in (*WARM_LAYOUT_PROFILES, *EAGER_TRAINING_PROFILES)
    manifest = (FC2_PAD_SNAPSHOT[2] if frozen["experiment"] in FC2_PAD_PROFILES
                else UPDATE2_EAGER_SNAPSHOT[2] if eager else POST_COMBINE_MANIFEST)
    if frozen["experiment"] in (VPP2_FC2_PAD_REPRO, *FC2_QUIET_PROFILES, *FC2_COLD_SCREENS):
        manifest = frozen["source_snapshot"]["manifest_sha256"]  # timing_screen_profile pinned this value.
    rank = int(os.environ["RANK"])
    image_parity = frozen["experiment"] == FC2_IMAGE_PARITY
    primus_perf = frozen["experiment"] in FC2_PRIMUS_PROFILES
    parity = frozen["experiment"] == FC2_STREAM_WAIT_PARITY or image_parity
    stream_only = FC2_STREAM_WAIT_FLAG in argv
    execution_env = experiment_inputs.declared_execution_environment(frozen) | experiment_inputs.gemm_environment(
        frozen, output, rank
    )
    if (argv != frozen["args"] or entrypoint != frozen["entrypoint"]
            or any(os.environ.get(k) != v for k, v in (frozen["environment"] | execution_env).items())
            or ((eager or frozen["experiment"] in FC2_COLD_SCREENS) and "APERTUS_GPU_MEM_CAP_GIB" in os.environ)
            or (frozen["experiment"] in (*FC2_QUIET_PROFILES, *FC2_COLD_SCREENS) and "TORCH_LOGS" in os.environ)
             or (frozen["experiment"] in FC2_EP24_PROFILES
                 and any(k in os.environ for k in UCCL_EP_TUPLE_OVERRIDES))
            or int(os.environ["WORLD_SIZE"]) != WORLD
            or sha256(Path("/apertus/source/manifest.json")) != manifest):
        raise ValueError("live and frozen timing screen inputs disagree")
    relief = frozen["procedure"].get("empty_cache_after_update", False)
    owners = frozen["experiment"] == VPP4_OVERLAP_OWNERS
    steps = int(option(argv, "--train-iters"))
    ck = []
    diagnostic = frozen["experiment"] in UPDATE2_DIAGNOSTICS

    def emit(event, **fields):
        ck.append(dict(event=event, rank=rank, **fields))

    seed = prewarm_ck(output, rank, emit)
    finder = install_kda_release()
    observer = {}
    numerics = dict(rank=rank, host=socket.gethostname().split(".", 1)[0], stream_only=stream_only, updates=[])
    if image_parity:
        numerics["image"] = frozen["image"]["sha256"]

    def persist(update, data):
        write_json(output / f"image-parity-rank-{rank}-update-{update}.json", data)
    stream_workspaces = frozen["experiment"] in STREAM_WORKSPACE_PROFILES
    stall_capture = frozen["experiment"] in STALL_CAPTURE_PROFILES
    trace_file = (output / f"update2-progress-rank-{rank}.jsonl").open("x") if diagnostic else nullcontext()
    with trace_file as stream, ExitStack() as profile_hooks:
        def before_run():
            from megatron.core.rerun_state_machine import get_rerun_state_machine
            from megatron.training import get_args, training

            importlib.import_module("fla.ops.kda.chunk")
            verify_kda_release_imports()
            calls_profile = frozen["experiment"] in CALLS_ROCPROF_PROFILES
            trace = None
            if frozen["experiment"] in ROCPROF_PROFILES and rank in profile_ranks(frozen["experiment"]):
                windows = RocprofWindows(output, rank, calls=CALLS_PROFILE_CALLS if calls_profile else PROFILE_CALLS,
                                         per_call=calls_profile)
                if frozen["procedure"].get("operator_ranges"):
                    windows.operators = StageOperatorRanges(windows.push, windows.pop)
                    windows.operators.install(profile_hooks)
                    observer["operators"] = windows.operators
                trace = windows.observe
            if stall_capture:
                beat = Path(os.environ["XDG_CACHE_HOME"]).parent / "stall-beat"
                observer["stall_capture"] = StallCapture(output, rank, beat, local_rank=int(os.environ["LOCAL_RANK"]),
                                                        owners=owners)
                trace = observer["stall_capture"].observe
            if frozen["experiment"] in CALL_TIMER_PROFILES:
                sampling = None
                if os.environ["LOCAL_RANK"] == "0":
                    sampling = ThreadEvent()
                    start_gpu_telemetry(output, sampling)
                timer, inner = CallTimer(output, rank, sampling).observe, trace

                def trace(update, config):
                    # The timer wraps outermost, so ROCprof call ranges and stall markers sit inside timed calls.
                    stack = ExitStack()
                    stack.enter_context(timer(update, config))
                    if inner is not None:
                        stack.enter_context(inner(update, config))
                    return stack
            if stream is not None:
                import torch
                from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer
                from megatron.core.pipeline_parallel import schedules
                from megatron.core.transformer.moe.fused_a2a import FusedCombine, FusedDispatch
                from megatron.core.transformer.moe.resident_fp8 import ResidentFP8Experts

                lock = Lock()

                def write(event, **fields):
                    with lock:
                        print(json.dumps(dict(event=event, rank=rank, pid=os.getpid(), unix_ns=time_ns(),
                                              monotonic_ns=monotonic_ns(), **fields),
                                         separators=(",", ":")), file=stream, flush=True)

                def memory():
                    stats = torch.cuda.memory_stats()
                    return {k: stats[k] for k in ("allocated_bytes.all.current", "active_bytes.all.current",
                                                  "reserved_bytes.all.current", "inactive_split_bytes.all.current",
                                                  "num_alloc_retries", "num_ooms") if k in stats}

                tracer = Update2Trace(rank, write, memory)
                def trace(update, config):
                    return tracer.observe(update, config, training, schedules, LayerWiseDistributedOptimizer,
                                          FusedDispatch, FusedCombine, ResidentFP8Experts)
            if stream_workspaces:
                observer["workspaces"] = install_stream_workspaces(grouped=stall_capture)
            if stream_workspaces and not stall_capture:
                # Dump all Python stacks to the rank log if an update stalls; re-armed per update.
                faulthandler.dump_traceback_later(UPDATE_STALL_DUMP_SECS, repeat=True)

            def _parse_kv_kib(text, wanted):
                out = {}
                for line in text.splitlines():
                    parts = line.split()
                    if len(parts) >= 2 and parts[0].rstrip(":") in wanted:
                        try:
                            out[parts[0].rstrip(":")] = int(parts[1]) * 1024
                        except ValueError:
                            pass
                return out

            def record_allocator(update):
                from torch import cuda

                stats = cuda.memory_stats()
                alloc = cuda.memory_allocated()
                peak_alloc = cuda.max_memory_allocated()
                reserved = cuda.memory_reserved()
                peak_reserved = cuda.max_memory_reserved()
                extra = {}
                if frozen["experiment"] in COMBINED_PR138_PROFILES:
                    try:
                        hip_free, hip_total = cuda.mem_get_info()
                        extra["hip_free_bytes"] = hip_free
                        extra["hip_total_bytes"] = hip_total
                        extra["non_pytorch_gpu_bytes"] = (hip_total - hip_free) - reserved
                    except Exception:
                        pass
                    try:
                        extra["proc_status"] = _parse_kv_kib(
                            Path("/proc/self/status").read_text(),
                            {"VmRSS", "RssAnon", "RssFile", "RssShmem", "VmPin", "VmLck"},
                        )
                    except Exception:
                        pass
                    if os.environ.get("LOCAL_RANK") == "0":
                        try:
                            extra["node_meminfo"] = _parse_kv_kib(
                                Path("/proc/meminfo").read_text(),
                                {"MemTotal", "MemFree", "MemAvailable", "Cached", "Shmem", "SReclaimable", "Unevictable", "AnonPages"},
                            )
                        except Exception:
                            pass
                        try:
                            extra["dev_shm_used_bytes"] = shutil.disk_usage("/dev/shm").used
                        except Exception:
                            pass
                        try:
                            numa = {}
                            for n in range(4):
                                p = Path(f"/sys/devices/system/node/node{n}/meminfo")
                                if p.exists():
                                    vals = {}
                                    for line in p.read_text().splitlines():
                                        parts = line.split()
                                        if len(parts) >= 4 and parts[2].rstrip(":") in {"MemTotal", "MemFree", "FilePages", "Shmem", "AnonPages"}:
                                            vals[parts[2].rstrip(":")] = int(parts[3]) * 1024
                                    numa[f"node{n}"] = vals
                            extra["numa_meminfo"] = numa
                        except Exception:
                            pass
                        try:
                            drm = {}
                            for card in sorted(Path("/sys/class/drm").glob("card*/device")):
                                vram = card / "mem_info_vram_used"
                                gtt = card / "mem_info_gtt_used"
                                if vram.exists() or gtt.exists():
                                    drm[card.parent.name] = {
                                        "vram_used": int(vram.read_text().strip()) if vram.exists() else None,
                                        "gtt_used": int(gtt.read_text().strip()) if gtt.exists() else None,
                                    }
                            extra["drm_mem"] = drm
                        except Exception:
                            pass
                write_json(output / f"allocator-update-{update}-rank-{rank}.json", dict(
                    rank=rank, update=update, allocated_bytes=alloc,
                    peak_allocated_bytes=peak_alloc, reserved_bytes=reserved,
                    peak_reserved_bytes=peak_reserved,
                    num_alloc_retries=stats.get("num_alloc_retries", 0),
                    num_ooms=stats.get("num_ooms", 0),
                    **extra,
                    **({"te_stream_workspaces": observer["workspaces"]()} if stream_workspaces else {}),
                ))
                if stream_workspaces and not stall_capture:
                    faulthandler.dump_traceback_later(UPDATE_STALL_DUMP_SECS, repeat=True)
                if relief:
                    # Return the allocator's free cached segments to the OS: on an APU they are node RAM.
                    cuda.empty_cache()
                    cuda.reset_peak_memory_stats()  # The next allocator sample then holds that update's peaks.
                    memory_mark(output, rank, "after_empty_cache", update)

            if parity:
                install_p2p_parity(training, numerics, stream_only, persist if image_parity else None)
            observer["updates"] = timing_update_counter(
                training, get_args, get_rerun_state_machine, steps, trace,
                on_update=record_allocator if frozen["experiment"] in (*VPP4_PROFILES, *VPP2_FITS, *COMBINED_PR138_PROFILES) else None,
                on_start=(lambda: record_allocator(0)) if frozen["experiment"] in COMBINED_PR138_PROFILES else None,
            )

        try:
            train(output, source, entrypoint, argv, before_run=before_run)
            profile_hooks.close()
            if observer["updates"]() != steps:
                raise ValueError("incomplete timing screen updates")
            if "operators" in observer:
                observer["operators"].receipt(output, rank)
            verify_ck_training(seed, emit)
            evidence = verify_kda_release_imports()
            import torch

            if parity:
                # Outside every sampled update; ensure the final device work has drained.
                torch.cuda.synchronize()
            if image_parity:
                numerics["components"] = image_parity_components(numerics["image"], rank, live=True)
            components = image_parity_components(PRIMUS268_IMAGE, rank, live=True) if primus_perf else None
            torch.distributed.destroy_process_group()
            if parity:
                write_json(output / f"p2p-parity-rank-{rank}.json", numerics)
            receipt = dict(rank=rank, ck=ck, kda=evidence, updates=observer["updates"]())
            if primus_perf:
                receipt["components"] = components
            if execution_env:
                receipt["execution_environment"] = {k: os.environ.get(k) for k in execution_env}
            if stream_workspaces:
                receipt["te_stream_workspaces"] = observer["workspaces"]()
            write_json(output / f"timing-screen-rank-{rank}.json", receipt)
        finally:
            if "stall_capture" in observer:
                observer["stall_capture"].close()
            if stream_workspaces and not stall_capture:
                faulthandler.cancel_dump_traceback_later()
            sys.meta_path.remove(finder)


def timing_screen_samples(text, steps=TIMING_SCREEN_STEPS):
    """Validate and retain every native iteration line in order."""
    rows = []
    fields = ("consumed samples", "elapsed time per iteration (ms)", "tokens per sec per GPU",
              "global batch size", "lm loss", "grad norm", "number of skipped iterations",
              "number of nan iterations")
    for line in text.splitlines():
        m = re.search(r"\biteration\s+(\d+)\s*/\s*(\d+)\s*\|", line)
        if not m:
            continue
        i, target = map(int, m.groups())
        if i != len(rows) + 1 or target != steps:
            raise ValueError("missing, duplicate, or out-of-order timing sample")
        try:
            values = [re.search(r"\|\s*" + re.escape(k) + r":\s*([^|]+)", line).group(1)
                      for k in fields]
            samples, millis, rate, batch, loss, norm, skip, nan = map(float, values)
        except (AttributeError, ValueError) as error:
            raise ValueError("incomplete timing sample") from error
        tokens_per_gpu = BATCH * SEQ // WORLD
        if (not all(map(math.isfinite, (samples, millis, rate, batch, loss, norm, skip, nan)))
                or samples != i * BATCH or batch != BATCH or min(millis, rate, loss, norm) <= 0
                or skip or nan or not math.isclose(rate, tokens_per_gpu * 1000 / millis,
                                                   rel_tol=0.0001, abs_tol=0.01)):
            raise ValueError(f"invalid timing sample for update {i}")
        rows.append(dict(update=i, consumed_samples=int(samples), seconds=millis / 1000,
                         tokens_per_second_per_gpu=rate, lm_loss=loss, grad_norm=norm))
    if len(rows) != steps:
        raise ValueError(f"timing screen lacks all {steps} samples")
    return rows


def performance_windows(rows, *, early_only=False):
    """Summarize the planned windows without removing slow updates."""
    windows = PERFORMANCE_WINDOWS[:1] if early_only else PERFORMANCE_WINDOWS
    steps = windows[-1][1]
    if [row["update"] for row in rows] != list(range(1, steps + 1)):
        raise ValueError(f"performance windows require all {steps} samples in order")

    def summarize(values):
        return dict(min=min(values), max=max(values), median=median(values), mean=mean(values))

    result = {}
    for first, last in windows:
        window = rows[first - 1:last]
        seconds = [row["seconds"] for row in window]
        rates = [row["tokens_per_second_per_gpu"] for row in window]
        result[f"{first}-{last}"] = dict(
            updates=len(window), seconds_per_update=summarize(seconds), tokens_per_second_per_gpu=summarize(rates),
            aggregate_tokens_per_second_per_gpu=len(window) * (BATCH * SEQ // WORLD) / sum(seconds),
        )
    return result


def fused_wgrad_bridges(output, warm):
    """Check the per-node helper and require seed bytes to be restored in timing."""
    expected = "Restored" if warm else "Built"
    hashes = {}
    for node in range(WORLD // 4):
        text = (output / f"prepare-{node}-1.log").read_text(errors="replace")
        rows = re.findall(rf"(?m)^{expected} LM-head hipBLASLt bridge ([a-f0-9]{{64}})$", text)
        if len(rows) != 1 or (warm and rows[0] != WGRAD_WARM_PIN[2]):
            raise ValueError(f"missing approved {expected.lower()} fused wgrad bridge on node {node}")
        hashes[node] = rows[0]
    return hashes


def verify_fused_wgrad_log(text, rank, bridges):
    """Require both exact IDs on every head rank, and nowhere else."""
    rows = re.findall(r"(?m)^LM_HEAD_FP32_WGRAD .*$", text)
    expected = []
    if rank >= 3 * WORLD // 4:
        expected.append("LM_HEAD_FP32_WGRAD full=95991 tail=96167 workspace=0 "
                        f"table={WGRAD_TABLE_SHA} bridge={bridges[rank // 4]}")
    if rows != expected:
        raise ValueError(f"fused wgrad did not match its pinned algorithms and bridge on rank {rank}")


def check_timing_screen(run):
    """Verify update evidence and any requested portable cache hydration."""
    output = run / "output"
    frozen = json.loads((run / "resolved.json").read_text())
    steps = int(option(frozen["args"], "--train-iters"))
    generation = frozen["cache"].get("generation")
    diagnostic = frozen["experiment"] in UPDATE2_DIAGNOSTICS
    stream_wait = frozen["experiment"] in FC2_STREAM_WAIT_PROFILES
    image_parity = frozen["experiment"] == FC2_IMAGE_PARITY
    primus_perf = frozen["experiment"] in FC2_PRIMUS_PROFILES
    image = frozen["image"]["sha256"] if image_parity else None
    parity = frozen["experiment"] == FC2_STREAM_WAIT_PARITY or image_parity
    policy = FC2_STREAM_WAIT_FLAG in frozen["args"]
    quiet_fc2 = frozen["experiment"] in (*FC2_QUIET_PROFILES, *FC2_COLD_SCREENS)
    unbatched = frozen["experiment"] == FC2_UNBATCHED
    forced = frozen["experiment"] in FC2_PRIMUS_FORCED_PROFILES
    performance = frozen["experiment"] in PERFORMANCE_PROFILES
    if image_parity:
        scope = "four-update stock-batched image qualification arm; offline pair comparison required"
    elif frozen["experiment"] == WGRAD_SEED:
        scope = "four-update fused-wgrad cache seed; not throughput"
    elif frozen["experiment"] == WGRAD_TIMING:
        scope = "standalone warm 26-update fused-wgrad screen; not a matched speedup"
    elif frozen["experiment"] == COMBINED_PR138_TIMING:
        scope = "standalone warm 26-update PR#138 compact [5,5,5,5,6,6,6,4] + mlp recompute + dc376f1 screen"
    elif frozen["experiment"] == COMBINED_PR138_LCE4096_TIMING:
        scope = "standalone warm 26-update PR#138 compact [5,5,5,5,6,6,6,4] + tuned LCE4096 + AMD_COMGR_CACHE=0 screen"
    elif frozen["experiment"] in (FC2_PRIMUS_SEED, CE_STATS_SEED, *COMBINED_PR138_SEEDS):
        scope = "four-update cold Primus 26.8 cache seed; not throughput"
    elif frozen["experiment"] == CE_STATS_TIMING:
        scope = "standalone warm 26-update saved-CE-statistics screen; not a matched speedup"
    elif parity:
        scope = "four-update P2P numerics arm; offline pair comparison required"
    elif stream_wait:
        scope = "four-update single-arm batched P2P stream-wait smoke; not parity or throughput"
    elif unbatched:
        scope = "unbatched FC2 result for updates 11–26 against job 789768; not parity or throughput qualification"
    elif frozen["experiment"] == FC2_PRIMUS_EP24:
        scope = "26-update forced-balanced UCCL EP24 arm; requires comparison to the same-layout stock run"
    elif frozen["experiment"] in FC2_PRIMUS_REPLAY_OFF:
        removed = FC2_PRIMUS_REPLAY_OFF[frozen["experiment"]][0]
        scope = f"26-update EP24 screen with {removed} removed; compare with replay-on 806167"
    elif frozen["experiment"] == FC2_PRIMUS_STAGE_EP:
        scope = "four-update stage/EP attribution; not throughput"
    elif forced:
        layout = "layer-37 candidate" if frozen["experiment"] == FC2_PRIMUS_LAYER37 else "801165 layout control"
        scope = f"26-update forced-balanced {layout}; not a parity or repeatability result"
    elif performance:
        scope = "first unprofiled 60-update warm measurement; repeat required for qualification"
    elif frozen["experiment"] == UPDATE2_EAGER_SEED:
        scope = "one-update cold eager cache seed; not warm reuse"
    elif frozen["experiment"] == VPP4_FIT:
        scope = f"{steps}-update VPP4 memory fit; not throughput qualification"
    elif frozen["experiment"] == VPP4_OVERLAP_FIT:
        scope = f"{steps}-update VPP4 overlapped-P2P lazy-NCCL run; not throughput qualification"
    elif frozen["experiment"] == VPP2_FC2_PAD:
        scope = (f"{steps}-update VPP2_MEMBIND run on fork commit 804dfd1 (zero-padded FC2 dgrad/wgrad output),"
                 " cold compiler cache; not throughput qualification")
    elif frozen["experiment"] == VPP2_FC2_PAD_REPRO:
        scope = f"{steps}-update cold reproduction of 777846 with forced random routing; not throughput qualification"
    elif frozen["experiment"] == VPP2_MEMBIND:
        scope = (f"{steps}-update VPP2 batched-P2P run (RCCL 16 channels, loaded GEMM choices) with srun"
                 " --mem-bind=local, memory samples and per-call timing; not throughput qualification")
    elif frozen["experiment"] == VPP2_TUNED:
        scope = (f"{steps}-update VPP2 overlapped-P2P run (RCCL 16 channels) with PyTorch TunableOp and TE hipBLASLt"
                 " tuning (1000 candidates); fault test only")
    elif frozen["experiment"] == VPP2_KERNARG:
        scope = f"{steps}-update VPP2 overlapped-P2P run (RCCL 16 channels) with HSA_KERNARG_POOL_SIZE=12 MiB; fault test only"
    elif frozen["experiment"] == VPP2_GEMM_TUNE:
        scope = (f"{steps}-update VPP2 overlapped-P2P TE hipBLASLt tuning run (RCCL 16 channels); only the saved"
                 " algorithm CSVs are a result, numerics are not")
    elif frozen["experiment"] == VPP2_OVERLAP_NCCL16:
        scope = (f"{steps}-update VPP2 overlapped-P2P run with RCCL capped at 16 ring/P2P channels, memory samples"
                 " and stall capture; fault test only")
    elif frozen["experiment"] == VPP4_OVERLAP_NCCL16:
        scope = (f"{steps}-update VPP4 overlapped-P2P run with RCCL capped at 16 ring/P2P channels, memory samples"
                 " and stall capture; fault test only")
    elif frozen["experiment"] == VPP4_OVERLAP_OWNERS:
        scope = (f"{steps}-update VPP4 overlapped-P2P memory-owner diagnosis (allocator snapshots, RCCL ALLOC"
                 " log, host mappings, NUMA) with stall capture; fault test only")
    elif frozen["experiment"] == VPP4_OVERLAP_RELIEF:
        scope = (f"{steps}-update VPP4 overlapped-P2P memory relief (lazy RCCL connect, empty_cache per update)"
                 " with stall capture; fault test only")
    elif frozen["experiment"] == VPP4_OVERLAP_STALL:
        scope = f"{steps}-update VPP4 overlapped-P2P stall capture with per-stream TE workspaces; fault test only"
    elif frozen["experiment"] == VPP4_OVERLAP_WS:
        scope = f"{steps}-update VPP4 overlapped-P2P run with per-stream TE workspaces; fault test only"
    else:
        scope = "two-update fault trace; not throughput" if diagnostic else "checkpoint-free timing screen"
    boundaries = [(event, update) for update in range(1, steps + 1)
                  for event in ("update_enter", "update_return")]
    result = dict(status="failed", scope=scope, cache_mode=frozen["cache"]["mode"])
    try:
        handoffs = [ck_handoff(json.loads((output / f"ck-prewarm-node-{node}.json").read_text()), node)
                    for node in range(WORLD // 4)]
        verify_ck_handoffs(handoffs)
        if quiet_fc2 or frozen["experiment"] == VPP2_FC2_PAD_REPRO:
            hosts = [row["hostname"].split(".", 1)[0] for row in handoffs]
            if not (stream_wait or image_parity or primus_perf):
                hosts.sort()
            if frozen["experiment"] not in COMBINED_PR138_PROFILES and hosts != FC2_PAD_REPRO_HOSTS.split(","):
                raise ValueError("777846 reproduction ran on a different host set")
            result["hosts"] = hosts
        if (output / "checkpoints").exists() or (output / "checkpoints").is_symlink():
            raise ValueError("unexpected checkpoint output")
        if sha256(run / "auxiliary.py") != KDA_RELEASE["sha256"]:
            raise ValueError("retained KDA module bytes changed")
        if frozen["experiment"] in (*WARM_LAYOUT_PROFILES, *EAGER_TRAINING_PROFILES, *FC2_COLD_SCREENS):
            rank0_log = (output / "rank-0.log").read_text(errors="replace")
            eager_logged = "> requesting eager NCCL initialization with a bound GPU" in rank0_log
            if eager_logged != (frozen["experiment"] not in LAZY_NCCL_PROFILES):
                raise ValueError("eager NCCL startup evidence does not match the profile")
            if unbatched and re.findall(r"(?m)^\s*overlap_p2p_comm\s+\.+\s+(\S+)\s*$", rank0_log) != ["True"]:
                raise ValueError("unbatched FC2 run did not report stock pipeline overlap")
            if stream_wait:
                for flag, expected in (("batch_p2p_stream_wait_only", str(policy)), ("overlap_p2p_comm", "False")):
                    if re.findall(rf"(?m)^\s*{flag}\s+\.+\s+(\S+)\s*$", rank0_log) != [expected]:
                        raise ValueError(f"stream-wait FC2 run did not report {flag}={expected}")
            if (image_parity or primus_perf) and re.findall(
                r"(?m)^\s*overlap_p2p_comm\s+\.+\s+(\S+)\s*$", rank0_log
            ) != ["False"]:
                raise ValueError("FC2 image run did not report stock batched pipeline communication")
            if forced and re.findall(
                r"(?m)^\s*moe_router_force_load_balancing\s+\.+\s+(\S+)\s*$", rank0_log
            ) != ["True"]:
                raise ValueError("Chonk run did not report forced-balanced routing")
            if frozen["experiment"] in FC2_EP24_PROFILES and re.findall(
                r"(?m)^\s*moe_deepep_num_sms\s+\.+\s+(\S+)\s*$", rank0_log
            ) != [option(frozen["args"], "--moe-deepep-num-sms", "20")]:
                raise ValueError("Chonk run did not report the requested EP SM count")
            if frozen["experiment"] in COMBINED_PR138_PROFILES:
                for flag, expected in (("fused_linear_cross_entropy", "True"),
                                       ("fused_linear_cross_entropy_mode", "forward"),
                                       ("moe_resident_fp8_fnuz_recompute_fc1", "True"),
                                       ("moe_recompute_post_combine", "True"),
                                       ("use_layer_wise_param_layout", "True"),
                                       ("layer_wise_param_layout", "compact")):
                    if re.findall(rf"(?m)^\s*{flag}\s+\.+\s+(\S+)\s*$", rank0_log) != [expected]:
                        raise ValueError(f"combined PR#138 run did not report {flag}={expected}")
            elif frozen["experiment"] in CE_STATS_PROFILES:
                for flag, expected in (("lm_head_ce_save_stats", "True"),
                                       ("moe_resident_fp8_fnuz_recompute_fc1", "True"),
                                       ("moe_recompute_post_combine", "True")):
                    if re.findall(rf"(?m)^\s*{flag}\s+\.+\s+(\S+)\s*$", rank0_log) != [expected]:
                        raise ValueError(f"CE comparison did not report {flag}={expected}")
            if any(not (output / f"buddyinfo-{rank}.txt").stat().st_size for rank in range(0, WORLD, 4)):
                raise ValueError("missing node startup telemetry")
        hydrated = []
        wgrad_bridges = (fused_wgrad_bridges(output, bool(generation))
                         if frozen["experiment"] in WGRAD_PROFILES else None)
        for rank in range(WORLD):
            receipt = json.loads((output / f"timing-screen-rank-{rank}.json").read_text())
            imports = json.loads((output / f"imports-{rank}.json").read_text())
            if (frozen["experiment"] in STREAM_WORKSPACE_PROFILES
                    and receipt.get("te_stream_workspaces", {}).get("general", 0) < 2):
                raise ValueError(f"rank {rank} did not use separate TE workspaces per stream")
            if (receipt["rank"] != rank or receipt["updates"] != steps
                    or receipt["kda"] != {k: KDA_RELEASE[k] for k in ("commit", "sha256")}
                    or imports["verified_modules"] <= 0):
                raise ValueError(f"incomplete timing screen receipt for rank {rank}")
            expected_env = experiment_inputs.declared_execution_environment(frozen) | experiment_inputs.gemm_environment(
                frozen, Path("/apertus/output"), rank
            )
            if expected_env:
                prepared = json.loads((output / f"execution-inputs-rank-{rank}.json").read_text())
                if (receipt.get("execution_environment") != expected_env
                        or prepared != {"rank": rank, "environment": expected_env,
                                        "inputs": experiment_inputs.identity(frozen)}):
                    raise ValueError(f"rank {rank} execution inputs differ from frozen inputs")
            text = (output / f"rank-{rank}.log").read_text(errors="replace")
            if wgrad_bridges is not None:
                verify_fused_wgrad_log(text, rank, wgrad_bridges)
            verify_ck_rank(receipt["ck"], text, rank, handoffs[rank // 4])
            if parity:
                p2p_parity_rank(output, rank, policy, hosts, image)
            if primus_perf and receipt.get("components") != image_parity_components(PRIMUS268_IMAGE, rank):
                raise ValueError(f"Primus component provenance mismatch on rank {rank}")
            if (image_parity or primus_perf) and not re.search(r"UCCL_EP_TRANSPORT=cxi initialized", text):
                raise ValueError(f"missing native UCCL/CXI initialization on rank {rank}")
            if frozen["experiment"] in (*VPP4_PROFILES, *VPP2_FITS, *COMBINED_PR138_PROFILES):
                for update in range(1, steps + 1):
                    allocator = json.loads((output / f"allocator-update-{update}-rank-{rank}.json").read_text())
                    if (allocator["rank"] != rank or allocator["update"] != update
                            or not 0 < allocator["allocated_bytes"] <= allocator["peak_allocated_bytes"]
                            <= allocator["peak_reserved_bytes"]
                            or not allocator["allocated_bytes"] <= allocator["reserved_bytes"]
                            <= allocator["peak_reserved_bytes"]):
                        raise ValueError(f"invalid allocator sample for rank {rank}, update {update}")
            if diagnostic:
                trace = [json.loads(line) for line in
                         (output / f"update2-progress-rank-{rank}.jsonl").read_text().splitlines()]
                if ([(row["event"], row["update"]) for row in trace
                     if row["event"] in {"update_enter", "update_return"}]
                         != boundaries
                         or not (output / f"host-memory-rank-{rank}.jsonl").stat().st_size):
                    raise ValueError(f"missing update boundary or host telemetry evidence on rank {rank}")
            if generation:
                row = json.loads((output / f"cache-hydration-rank-{rank}.json").read_text())
                if (row.pop("rank") != rank or row["generation"] != generation
                         or (primus_perf and frozen["experiment"] not in CE_STATS_PROFILES
                             and row["sha256"] != FC2_PRIMUS_PAYLOAD)
                         or (frozen["experiment"] == WGRAD_TIMING and row["sha256"] != WGRAD_WARM_PIN[1])
                         or (frozen["experiment"] == COMBINED_PR138_TIMING and row["sha256"] != COMBINED_PR138_WARM_PIN[1])
                         or (frozen["experiment"] == COMBINED_PR138_LCE4096_TIMING and row["sha256"] != COMBINED_PR138_LCE4096_WARM_PIN[1])
                        or (not primus_perf and (performance or frozen["experiment"] in (UPDATE2_EAGER, *WARM_LAYOUT_PROFILES))
                            and row["sha256"] != (FC2_QUIET_PAYLOAD if quiet_fc2
                                                  else FC2_PAD_PAYLOAD if frozen["experiment"] in FC2_PAD_PROFILES
                                                  else UPDATE2_EAGER_PAYLOAD))
                        or min(row["payload_bytes"], row["files"], row["triton_objects"]) <= 0):
                    raise ValueError(f"rank {rank} lacks verified warm cache hydration")
                hydrated.append(row)
        if hydrated:
            if any(row != hydrated[0] for row in hydrated):
                raise ValueError("ranks hydrated different cache payloads")
            result["cache_hydration"] = dict(hydrated[0], ranks=len(hydrated))
        if wgrad_bridges is not None:
            result["fused_wgrad"] = dict(full=95991, tail=96167, workspace_bytes=0,
                                        ranks=WORLD // 4, table_sha256=WGRAD_TABLE_SHA,
                                        bridge_by_node=wgrad_bridges, restored=bool(generation))
        rows = timing_screen_samples(text, steps)  # Megatron logs iterations on the last rank.
        if performance:
            result["performance_windows"] = performance_windows(rows, early_only=unbatched or forced)
        later = [row["seconds"] for row in rows[1:]]
        if frozen["experiment"] == VPP2_FC2_PAD_REPRO:
            result["comparison_777846"] = dict(cold_updates=rows[:2], settled_updates=rows[2:],
                                              reference_seconds=[922, 542, 150, 150])
        elif later:
            result["later_seconds"] = dict(min=min(later), max=max(later), median=median(later), mean=mean(later))
        if frozen["experiment"] in ROCPROF_PROFILES:
            result.update(scope="bounded ROCm traces; not throughput",
                          traces=profile_artifacts(output, profile_ranks(frozen["experiment"]),
                                                   require_calls=frozen["experiment"] == FC2_PRIMUS_STAGE_EP,
                                                   require_operators=frozen["procedure"].get("operator_ranges", False)))
        if frozen["experiment"] in CALL_TIMER_PROFILES:
            result["call_timing"] = call_timing_artifacts(output)
        if parity:
            result["p2p_parity"] = dict(stream_only=policy, ranks=WORLD)
            if image_parity:
                result["p2p_parity"]["image"] = image
        result.update(status="passed", ranks=WORLD, updates=rows)
    except Exception as exc:
        result["error"] = str(exc)
        raise
    finally:
        write_json(output / "checks.json", result)


def run_training(output, source, entrypoint, argv):
    """Persist progress incrementally, including the last entered schedule call."""
    rejected = {"--load", "--pretrained-checkpoint", "--finetune", "--async-save", "--profile",
                "--log-device-memory-used"}
    if int(os.environ["WORLD_SIZE"]) != WORLD or any(a.split("=", 1)[0] in rejected for a in argv):
        raise ValueError("diagnostic requires 64 ranks without checkpoint I/O or profiling")
    post_combine = any(a.split("=", 1)[0] == POST_COMBINE_FLAG for a in argv)
    checkpoint = None
    metadata_gloo = False
    local_results = False
    if post_combine:
        frozen = json.loads((output.parent / "resolved.json").read_text())
        local_results = frozen["source"]["commit"] == SAVE_LOCAL_SOURCE
        metadata_gloo = local_results or frozen["source"]["commit"] == SAVE_GLOO_SOURCE
        manifest_hash = (SAVE_LOCAL_MANIFEST if local_results else
                         SAVE_GLOO_MANIFEST if metadata_gloo else POST_COMBINE_MANIFEST)
        if frozen["procedure"].get("checkpoint") is True:
            checkpoint = output / "checkpoints"
            if checkpoint.exists() or checkpoint.is_symlink():
                raise ValueError("checkpoint destination is not fresh")
        expected_argv = frozen["args"] + (["--save", str(checkpoint)] if checkpoint else [])
        if (expected_argv != argv or frozen["entrypoint"] != entrypoint
                or not post_combine_profile(frozen)
                or any(os.environ.get(k) != v for k, v in frozen["environment"].items())
                or sha256(Path("/apertus/source/manifest.json")) != manifest_hash):
            raise ValueError("live and frozen full-layout replay inputs disagree")
        if metadata_gloo:
            verify_checkpoint_socket_path(os.environ["TMPDIR"])
    elif any(a.split("=", 1)[0] == "--save" for a in argv):
        raise ValueError("unexpected save in a no-checkpoint diagnostic")
    head_chunk = head_chunk_size(argv)
    replay = replay_requested(argv)
    reduced_drain = reduced_drain_requested(os.environ)
    layers = diagnostic_depth(argv, head_chunk, replay, reduced_drain)
    notify_trace = notify_trace_requested(os.environ, layers, head_chunk, replay, reduced_drain)
    dependency_trace = dependency_trace_requested(os.environ, notify_trace)
    prefix_trace = prefix_trace_requested(os.environ, dependency_trace)
    pair_trace = pair_trace_requested(os.environ, prefix_trace)
    ck_prewarm = post_combine or ck_prewarm_requested(os.environ, pair_trace)
    later_trace = later_trace_requested(os.environ, ck_prewarm)
    later_phase = later_phase_requested(os.environ, later_trace)
    reverse_ready = reverse_ready_requested(os.environ, later_phase)
    stall_trace = stall_trace_requested(os.environ, reverse_ready)
    handoff_trace = handoff_trace_requested(os.environ, stall_trace)
    extended_timeout = False if post_combine else extended_timeout_requested(os.environ, handoff_trace)
    ownership_trace = ownership_trace_requested(os.environ, layers, head_chunk, replay, extended_timeout)
    kda_release = post_combine
    pp1_allocator_trace = False
    pp1_lifetime_trace = False
    pp1_completion_trace = False
    if stall_trace:
        frozen = json.loads((output.parent / "resolved.json").read_text())
        if frozen["source"]["commit"] != STALL_SOURCE:
            raise ValueError("stall trace requires the pinned signed readiness source")
        if compile_threads(frozen["environment"]) != compile_threads(os.environ):
            raise ValueError("live and frozen compiler profiles disagree")
        if ownership_trace != ownership_trace_requested(frozen["environment"], layers, head_chunk, replay,
                                                        extended_timeout):
            raise ValueError("live and frozen ownership profiles disagree")
        kda_release = kda_release_requested(frozen, ownership_trace)
        pp1_allocator_trace = pp1_allocator_requested(frozen.get("environment", {}), ownership_trace, kda_release)
        pp1_lifetime_trace = pp1_lifetime_requested(frozen.get("environment", {}), pp1_allocator_trace)
        pp1_completion_trace = pp1_completion_requested(frozen.get("environment", {}), pp1_lifetime_trace)
    if pp1_allocator_trace != pp1_allocator_requested(os.environ, ownership_trace, kda_release):
        raise ValueError("live and frozen PP1 allocator profiles disagree")
    if pp1_lifetime_trace != pp1_lifetime_requested(os.environ, pp1_allocator_trace):
        raise ValueError("live and frozen PP1 lifetime profiles disagree")
    if pp1_completion_trace != pp1_completion_requested(os.environ, pp1_lifetime_trace):
        raise ValueError("live and frozen PP1 completion profiles disagree")
    rank = int(os.environ["RANK"])
    with (output / f"gpu-progress-rank-{rank}.jsonl").open("x") as stream:
        emit_lock = Lock()

        def emit(event, **fields):
            with emit_lock:
                if not stream.closed:
                    print(json.dumps(dict(unix_ns=time_ns(), rank=rank, event=event, **fields),
                                     separators=(",", ":")), file=stream, flush=True)

        observer = {}
        finder = None
        emit("entry")
        ck_seed = None
        try:
            if ck_prewarm:
                ck_seed = prewarm_ck(output, rank, emit)
            if kda_release:
                finder = install_kda_release()

            def before_run():
                evidence = None
                if kda_release:
                    # The selected function is the same entry used by the qualified isolated A/B.
                    importlib.import_module("fla.ops.kda.chunk")
                    evidence = verify_kda_release_imports()
                scoped_kda = pp1_completion_trace and rank in PP1AllocatorTrace.RANKS
                observer["count"] = install(
                    emit, head_chunk, replay, layers, notify_trace, dependency_trace,
                    prefix_trace, pair_trace, ck_seed, later_trace, later_phase, reverse_ready,
                    stall_trace, handoff_trace, extended_timeout, reduced_drain, ownership_trace,
                    pp1_allocator_trace, pp1_lifetime_trace, pp1_completion_trace,
                    pp1_kda_evidence=evidence if scoped_kda else None,
                    post_combine=post_combine,
                    checkpoint=checkpoint,
                )
                if checkpoint:
                    from megatron.training import checkpointing, training

                    observer["saved"] = observe_sync_save(
                        training, checkpointing, checkpoint, emit, observer["count"],
                        metadata_gloo=metadata_gloo, local_results=local_results)
                if kda_release:
                    emit("kda_release_verified", **evidence)
                    if not scoped_kda:
                        observe_first_kda_release(emit, evidence)

            train(output, source, entrypoint, argv, before_run=before_run)
            import torch

            if observer["count"]() != 1:
                raise ValueError("expected exactly one observed update")
            if checkpoint and not observer["saved"]():
                raise ValueError("expected exactly one completed synchronous save")
            torch.cuda.synchronize()
            if ck_seed is not None and ck_training_mapping_required(rank, reduced_drain):
                verify_ck_training(ck_seed)
            if kda_release:
                emit("kda_release_reverified", **verify_kda_release_imports())
            torch.distributed.destroy_process_group()
        except BaseException as exc:
            emit("error", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            if finder is not None:
                sys.meta_path.remove(finder)
        emit("completed")


def check(run):
    """On success, require all ranks' durable evidence; failure traces remain separate."""
    output = run / "output"
    result = dict(status="failed", scope="one cold full-layout update; no checkpoint, cache or throughput verdict")
    try:
        frozen = json.loads((run / "resolved.json").read_text())
        post_combine = post_combine_profile(frozen)
        sync_save = post_combine and frozen["procedure"].get("checkpoint") is True
        local_results = sync_save and frozen["source"]["commit"] == SAVE_LOCAL_SOURCE
        metadata_gloo = sync_save and frozen["source"]["commit"] in (SAVE_GLOO_SOURCE, SAVE_LOCAL_SOURCE)
        expected_threads = compile_threads(frozen.get("environment", {}))
        mapped = set(frozen["procedure"]["memory_mapping_ranks"])
        chunk = head_chunk_size(frozen["args"])
        replay = replay_requested(frozen["args"])
        reduced_drain = reduced_drain_requested(frozen.get("environment", {}))
        layers = diagnostic_depth(frozen["args"], chunk, replay, reduced_drain)
        reduced = layers == REDUCED_LAYERS
        notify_trace = notify_trace_requested(frozen.get("environment", {}), layers, chunk, replay, reduced_drain)
        dependency_trace = dependency_trace_requested(frozen.get("environment", {}), notify_trace)
        prefix_trace = prefix_trace_requested(frozen.get("environment", {}), dependency_trace)
        pair_trace = pair_trace_requested(frozen.get("environment", {}), prefix_trace)
        ck_prewarm = post_combine or ck_prewarm_requested(frozen.get("environment", {}), pair_trace)
        later_trace = later_trace_requested(frozen.get("environment", {}), ck_prewarm)
        later_phase = later_phase_requested(frozen.get("environment", {}), later_trace)
        reverse_ready = reverse_ready_requested(frozen.get("environment", {}), later_phase)
        stall_trace = stall_trace_requested(frozen.get("environment", {}), reverse_ready)
        handoff_trace = handoff_trace_requested(frozen.get("environment", {}), stall_trace)
        extended_timeout = not post_combine and extended_timeout_requested(frozen.get("environment", {}), handoff_trace)
        ownership_trace = ownership_trace_requested(frozen.get("environment", {}), layers, chunk, replay,
                                                   extended_timeout)
        kda_release = post_combine or kda_release_requested(frozen, ownership_trace)
        pp1_allocator_trace = pp1_allocator_requested(frozen.get("environment", {}), ownership_trace, kda_release)
        pp1_lifetime_trace = pp1_lifetime_requested(frozen.get("environment", {}), pp1_allocator_trace)
        pp1_completion_trace = pp1_completion_requested(frozen.get("environment", {}), pp1_lifetime_trace)
        if kda_release and sha256(run / "auxiliary.py") != KDA_RELEASE["sha256"]:
            raise ValueError("retained KDA module bytes changed")
        if ownership_trace and frozen["procedure"].get("scratch_telemetry") is not True:
            raise ValueError("ownership trace lacks supervisor scratch telemetry")
        if stall_trace and frozen["source"]["commit"] != STALL_SOURCE:
            raise ValueError("stall trace requires the pinned signed readiness source")
        if ck_prewarm:
            result["scope"] = "one full-layout update with node-verified CK prewarm; no checkpoint or throughput verdict"
            handoffs = []
            for node in range(WORLD // 4):
                stem = f"ck-prewarm-node-{node}"
                report = json.loads((output / f"{stem}.json").read_text())
                handoffs.append(ck_handoff(report, node))
                cold, warm = (json.loads((output / f"{stem}-{phase}.json").read_text()) for phase in ("cold", "warm"))
                cold_log, warm_log = ((output / f"{stem}-{phase}.log").read_text(errors="replace")
                                      for phase in ("cold", "warm"))
                if cold["hostname"] != report["hostname"]:
                    raise ValueError(f"node {node} CK report and builder host disagree")
                verify_ck_pair(cold, warm, cold_log, warm_log, report["cold"]["object_path"], report["artifact"])
            verify_ck_handoffs(handoffs)
        if reduced:
            scope = ("one 24-layer drain control with node-verified CK prewarm; not full Chonk"
                     if reduced_drain else "one cold 24-layer reduced-model update; not full Chonk")
            result.update(scope=scope, num_layers=layers, lm_head="chunked" if chunk else "dense", fc1_replay=replay)
        if expected_threads == 1:
            result.update(inductor_compile_threads=1, serial_build_environment=SERIAL_BUILD_ENV)
        observed_mappings = []
        backward_peaks = {}
        save_times = []
        save_items = {}
        for r in range(WORLD):
            gpu = [json.loads(line) for line in (output / f"gpu-progress-rank-{r}.jsonl").read_text().splitlines()]
            if post_combine:
                backward_peaks[r] = verify_post_combine_trace(gpu, r)
            if sync_save:
                save_times.append(verify_sync_save_trace(gpu, r, metadata_gloo=metadata_gloo))
            if local_results:
                save_items[r] = verify_local_results_save_trace(gpu, r)
            if kda_release:
                expected = (KDA_RELEASE["commit"], KDA_RELEASE["sha256"])
                names = ("kda_release_verified", "kda_release_backward_enter",
                         "kda_release_backward_return", "kda_release_reverified")
                evidence = [(d["event"], d.get("commit"), d.get("sha256")) for d in gpu
                            if d["event"] in names]
                if evidence != [(name, *expected) for name in names]:
                    raise ValueError(f"rank {r} missing signed KDA module evidence")
            host = [json.loads(line) for line in (output / f"host-memory-rank-{r}.jsonl").read_text().splitlines()]
            imports = json.loads((output / f"imports-{r}.json").read_text())
            compiler_rows = [row for row in gpu if row["event"] in ("compiler_config", "update_enter")]
            if (not gpu or gpu[0]["event"] != "entry" or gpu[-1]["event"] != "completed"
                    or any(row["rank"] != r for row in gpu)
                    or sum(row["event"] == "update_exit" for row in gpu) != 1
                    or [row["inductor_compile_threads"] for row in compiler_rows] != [expected_threads] * 2
                    or not host or host[-1]["event"] != "exit:0" or not imports["verified_modules"]):
                raise ValueError(f"rank {r} missing completed diagnostic evidence")
            if expected_threads == 1 and [row.get("serial_build_environment") for row in compiler_rows] != [
                    SERIAL_BUILD_ENV] * 2:
                raise ValueError(f"rank {r} missing serial build environment evidence")
            if chunk and [row.get("lm_head_token_chunk_size") for row in gpu
                          if row["event"] == "update_enter"] != [chunk]:
                raise ValueError(f"rank {r} missing effective LM-head chunk size {chunk}")
            if reduced:
                recipe = [(row.get("num_layers"), row.get("lm_head_token_chunk_size"), row.get(REPLAY_FIELD))
                          for row in gpu if row["event"] == "update_enter"]
                if recipe != [(layers, chunk, replay)] or recipe[0][2] is not replay:
                    description = "drain-control" if reduced_drain else "dense-head"
                    raise ValueError(f"rank {r} missing effective reduced {description} recipe")
            if replay:
                effective = [row.get(REPLAY_FIELD) for row in gpu if row["event"] == "update_enter"]
                if len(effective) != 1 or effective[0] is not True:
                    raise ValueError(f"rank {r} missing effective FC1 replay flag")
                verify_replay_trace(gpu, r)
            if r % 4 == 0 and not any(row.get("node_memory") for row in host):
                raise ValueError(f"rank {r} missing node memory samples")
            if r in mapped:
                mappings = [row["vm_mapping"] for row in host if "vm_mapping" in row]
                if not mappings:
                    raise ValueError(f"rank {r} missing mapping sample attempts")
                if any(row["status"] == "sampled" and row["mappings"] for row in mappings):
                    observed_mappings.append(r)
            if pair_trace and (r in PAIR_SENDERS or r in TRACE_RANKS):
                verify_pair_trace(gpu, r)
            if later_trace and r >= 16:
                verify_later_trace(gpu, r)
            if later_phase and r in PRESSURE_RANKS:
                verify_sender_phases(gpu, r)
            if reverse_ready and (r in PRESSURE_RANKS or r in TRACE_RANKS):
                verify_reverse_ready(gpu, r)
            if stall_trace and (r in PRESSURE_RANKS or r in TRACE_RANKS):
                verify_stall_trace(gpu, r)
            if handoff_trace and r in PRESSURE_RANKS:
                verify_handoff_trace(gpu, r)
            if handoff_trace and r in PAIR_SENDERS:
                verify_sender_phases(gpu, r, CALL8_SENDER, live_nodes=True)
            if extended_timeout and r >= 32:
                verify_extended_timeout_trace(gpu, r)
            if reduced_drain or ownership_trace:
                verify_backward_drain(gpu, r)
            if ownership_trace:
                verify_ownership(gpu, r)
                if not any(row.get("scratch_inventory") for row in host):
                    raise ValueError(f"rank {r} missing scratch metadata evidence")
            if pp1_allocator_trace:
                verify_pp1_allocator(gpu, r, pp1_lifetime_trace)
            if pp1_completion_trace:
                verify_pp1_completion(gpu, r)
            if r in TRACE_RANKS:
                if notify_trace:
                    verify_notify_trace(gpu, r)
                if dependency_trace:
                    verify_dependency_trace(gpu, r, prefix_trace, pair_trace)
                if later_phase:
                    verify_dependency_trace(gpu, r, True, False, target=LATER_TARGETS[3])
                if chunk or reduced:
                    try:
                        verify_head_trace(gpu, chunk)
                    except ValueError as exc:
                        raise ValueError(f"rank {r}: {exc}") from exc
                elif not any(row["event"] == "ce_fp32_logits_exit" for row in gpu):
                    raise ValueError(f"rank {r} missing native loss boundary")
            log = (output / f"rank-{r}.log").read_text(errors="replace")
            if "UCCL_EP_TRANSPORT=cxi initialized" not in log:
                raise ValueError(f"rank {r} missing native CXI initialization")
            if ck_prewarm:
                verify_ck_rank(gpu, log, r, handoffs[r // 4], ck_training_mapping_required(r, reduced_drain))
        if sync_save:
            result.update(
                scope="one full-layout update and synchronous torch_dist save; no restart or throughput verdict",
                checkpoint=checkpoint_inventory(output / "checkpoints"),
                checkpoint_seconds={"min": min(save_times), "max": max(save_times)},
                checkpoint_verified_ranks=list(range(WORLD)),
            )
            if metadata_gloo:
                result.update(checkpoint_save_metadata_backend="gloo",
                              checkpoint_save_metadata_stages=list(SAVE_GLOO_STAGES),
                              checkpoint_default_backend="nccl")
            if local_results:
                result.update(checkpoint_writer_results_queue="in_process", checkpoint_node_writer_cap=1,
                              checkpoint_writer_items=save_items)
        elif (output / "checkpoints").exists():
            raise ValueError("unexpected checkpoint directory")
        result.update(status="passed", ranks=WORLD, updates=1, observed_mapping_ranks=observed_mappings)
        if chunk:
            result.update(lm_head_token_chunk_size=chunk, lm_head_first_call=FIRST_HEAD_CALL,
                          lm_head_chunks_per_rank=SEQ * MBS // chunk, lm_head_verified_ranks=list(TRACE_RANKS))
        if replay:
            result.update(fc1_replay_verified_ranks=list(range(WORLD)),
                          pp_rank_1_warmup_call=PRESSURE_CALL, pp_rank_1_verified_ranks=list(PRESSURE_RANKS))
        if notify_trace:
            result.update(notify_trace_ranks=list(TRACE_RANKS), notify_trace_call=NOTIFY_CALL)
        if dependency_trace:
            result.update(dependency_trace_ranks=list(TRACE_RANKS), dependency_trace_call=NOTIFY_CALL)
        if prefix_trace:
            result.update(prefix_trace_ranks=list(TRACE_RANKS), prefix_trace_call=NOTIFY_CALL)
        if pair_trace:
            result.update(p2p_pair_senders=list(PAIR_SENDERS), p2p_pair_receivers=list(TRACE_RANKS))
        if ck_prewarm:
            result.update(ck_prewarm_nodes=handoffs, ck_prewarm_verified_ranks=list(range(WORLD)))
            if reduced_drain:
                result["ck_training_mapped_ranks"] = [r for r in range(WORLD) if ck_training_mapping_required(r, True)]
        if later_trace:
            result.update(later_p2p_edges=list(LATER_EDGES), later_p2p_verified_ranks=list(range(16, WORLD)),
                          later_dispatch_targets=LATER_TARGETS)
        if later_phase:
            result.update(later_sender_phase_ranks=list(PRESSURE_RANKS), later_final_phase_ranks=list(TRACE_RANKS))
        if reverse_ready:
            result.update(reverse_ready_sender_ranks=list(PRESSURE_RANKS), reverse_ready_final_ranks=list(TRACE_RANKS))
        if stall_trace:
            result.update(stall_sender_ranks=list(PRESSURE_RANKS), stall_final_ranks=list(TRACE_RANKS))
        if handoff_trace:
            result.update(autograd_handoff_ranks=list(PRESSURE_RANKS), call8_sender_phase_ranks=list(PAIR_SENDERS))
        if extended_timeout:
            result.update(uccl_cpu_timeout_seconds=600, dispatch_sample_ranks=list(range(32, WORLD)))
        if reduced_drain or ownership_trace:
            result.update(backward_drain_verified_ranks=list(range(WORLD)))
        if ownership_trace:
            result.update(ownership_boundary_verified_ranks=list(range(WORLD)),
                          ownership_detail_ranks=list(DrainOwnership.DETAIL_RANKS), driver_scratch="not instrumented")
        if kda_release:
            result.update(kda_release_commit=KDA_RELEASE["commit"], kda_release_verified_ranks=list(range(WORLD)))
        if pp1_allocator_trace:
            result.update(pp1_allocator_ranks=list(PP1AllocatorTrace.RANKS))
        if pp1_lifetime_trace:
            result.update(pp1_lifetime_ranks=list(PP1AllocatorTrace.RANKS))
        if pp1_completion_trace:
            result.update(pp1_completion_ranks=list(PP1AllocatorTrace.RANKS))
        if post_combine:
            result.update(post_combine_verified_ranks=list(range(WORLD)),
                          schedule_backward_phase_peaks=backward_peaks)
    except Exception as exc:
        result["error"] = str(exc)
        raise
    finally:
        write_json(output / "checks.json", result)


if __name__ == "__main__":
    if sys.argv[1:2] == ["train"] and len(sys.argv) >= 6:
        output, source = Path(sys.argv[2]), Path(sys.argv[3])
        frozen = json.loads((output.parent / "resolved.json").read_text())
        if timing_screen_profile(frozen):
            rank = int(os.environ["RANK"])
            if (frozen["experiment"] in ROCPROF_PROFILES and rank in profile_ranks(frozen["experiment"])
                    and PROFILE_CHILD not in os.environ):
                exec_rocprof(output, rank)
            run_timing_screen(output, source, sys.argv[4], sys.argv[5:], frozen)
        else:
            run_training(output, source, sys.argv[4], sys.argv[5:])
    elif sys.argv[1:2] == ["check"] and len(sys.argv) == 3:
        run = Path(sys.argv[2])
        if timing_screen_profile(json.loads((run / "resolved.json").read_text())):
            check_timing_screen(run)
        else:
            check(run)
    elif sys.argv[1:2] == ["compare-post-combine"] and len(sys.argv) == 5:
        report = compare_post_combine_memory(Path(sys.argv[2]), Path(sys.argv[3]))
        with Path(sys.argv[4]).open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    elif sys.argv[1:2] in (["compare-p2p"], ["compare-images"]) and len(sys.argv) == 5:
        report = compare_p2p_pair(Path(sys.argv[2]), Path(sys.argv[3]))
        if (sys.argv[1] == "compare-images") != ("images" in report):
            raise SystemExit("comparison kind differs from the resolved plans")
        with Path(sys.argv[4]).open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        sys.exit(0 if report["status"] == "passed" else 1)
    elif (sys.argv[1:2] == ["ck-prewarm-worker"] and len(sys.argv) == 3
          and os.environ.get(CK_PREWARM) == CK_NODE_VERIFIED):
        ck_prewarm_worker(Path(sys.argv[2]))
    else:
        raise SystemExit("expected train, check, compare-post-combine, compare-p2p, compare-images, or a CK prewarm worker")
