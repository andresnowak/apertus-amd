# Experiment guide

Each linked `experiment.toml` is the authoritative input: source commit, image, node count, native arguments, environment and procedure.
This guide explains purpose and interpretation; the root [README](../README.md) covers setup, execution and cache management.
Run commands below from the repository root, with `SITE` and the appropriate checkout configured as described there.
Directory names combine a readable workload/variant label with `-m<12-character Megatron commit>-i<12-character image SHA-256>`; image-native workloads omit the Megatron suffix.
Existing run artifacts retain the experiment names recorded when they were created, including the earlier numbered names.

## Dense restart checks

| Experiment | Purpose |
|---|---|
| [dense-baseline-mc56351143a8e-ie84d7ba62309](dense-baseline-mc56351143a8e-ie84d7ba62309/experiment.toml) | Small one-node training and exact checkpoint/restart check |
| [dense-multinode-mc56351143a8e-ie84d7ba62309](dense-multinode-mc56351143a8e-ie84d7ba62309/experiment.toml) | Two-node version of the dense restart check |

Both use BF16, mock data, ordinary dense attention and AdamW, with continuous/prefix/resumed trials.
Both explicitly select [validation/dense_restart.py](validation/dense_restart.py), which owns their instrumentation and numerical checks.
They are correctness smoke tests, not convergence or performance benchmarks.

## Distributed collectives

[distributed-collectives-i0662f3a37ef3](distributed-collectives-i0662f3a37ef3/experiment.toml) runs the image CI's RCCL all-reduce and GPU-aware MPI all-to-all commands on two nodes.
It uses image-provided executables without a Megatron checkout, with a separate 180-second timeout per command.
RCCL output is under `output/0/` and MPI output under `output/1/`.
Inspect RCCL's numerical error count and complete size sweep separately from command exits and MPI timings.

## Mid-4B MoE baseline

[moe-mid4b-mc56351143a8e-ie84d7ba62309](moe-mid4b-mc56351143a8e-ie84d7ba62309/experiment.toml) selects prepared SwissAI Megatron source and the published Primus 26.8 Apertus application image.
It uses full Mid-4B geometry: 32 layers, hidden size 2560, 256 experts with top-8 routing, sequence length 8192, and a repeating three-KDA/one-global-attention pattern.
The first layer is dense; the remaining 31 are MoE.
The initial run uses mock data, the SwissAI magnitude/direction-decoupled optimizer, and 26 updates with a final checkpoint.
It retains the 718-update learning-rate warmup, so this run stays within warmup.

The experiment defaults to 16 nodes / 64 GPUs, using TP1/PP2/CP1/EP8/ETP1 and global batch 1152: DP32 with 36 microbatches per update.
Four nodes is the minimum rank count for this layout, not an established memory-capacity result.
Reuse a checkout containing the pinned commit:

```bash
uv run --locked apertus plan experiments/moe-mid4b-mc56351143a8e-ie84d7ba62309 \
  --site "$SITE" --submit
uv run --locked apertus run experiments/moe-mid4b-mc56351143a8e-ie84d7ba62309 \
  --site "$SITE" --submit --checkout "$MEGATRON"
```

This uses ordinary `[procedure] kind = "train"`; it has no numerical or restart validator.
Configuration checks do not establish full-shape GPU correctness, convergence, or throughput.

## Early communicator warmup comparison

[moe-mid4b-comm-warmup-m1072583a9632-ie84d7ba62309](moe-mid4b-comm-warmup-m1072583a9632-ie84d7ba62309/experiment.toml) selects the fork's backport of Imanol's communicator warmup onto the baseline SwissAI revision.
It retains the baseline model, batch, 26-update protocol and image, and enables early collective/pipeline/expert connections with `BEVERIN_COMM_WARMUP=1`, `BEVERIN_COMM_WARMUP_PARTS=ar,p2p,a2a` and `NCCL_RUNTIME_CONNECT=0`.
The module's synthetic memory-pressure test is explicitly disabled with `SS_BALLAST_GB=0`.
This is a communication-initialization diagnostic; successful warmup alone does not establish training or checkpoint correctness.
Use the prepared worktree containing the pinned commit:

```bash
uv run --locked apertus run experiments/moe-mid4b-comm-warmup-m1072583a9632-ie84d7ba62309 \
  --site "$SITE" --submit --reservation cscs --checkout ../megatron/comm-warmup
```

## Rebuilt Primus 26.8 Apertus image

These experiments select the rebuilt `megatron-primus268-rocm` application image `cb5a384016a99328a970d823ecf264a45e43b23b41e8e0c73e2baf14c33e77c0` from the shared `apertus-amd-images` store.
They retain the corresponding workload and source settings above, with the dense checks on baseline Megatron and Mid-4B on the communicator-warmup backport.
The image makes reference optimizations opt-in, so these experiments omit the old image's `B2_AUTOTUNE_SKIP=0` startup-hook workaround.
The collective checks deliberately use the same Apertus application image as training.

| Experiment | Nodes | Procedure |
|---|---|---|
| [dense-baseline-mc56351143a8e-icb5a384016a9](dense-baseline-mc56351143a8e-icb5a384016a9/experiment.toml) | 1 | Dense checkpoint/restart check |
| [dense-multinode-mc56351143a8e-icb5a384016a9](dense-multinode-mc56351143a8e-icb5a384016a9/experiment.toml) | 2 | Distributed dense checkpoint/restart check |
| [distributed-collectives-icb5a384016a9](distributed-collectives-icb5a384016a9/experiment.toml) | 2 | RCCL all-reduce and GPU-aware MPI all-to-all |
| [moe-mid4b-comm-warmup-m1072583a9632-icb5a384016a9](moe-mid4b-comm-warmup-m1072583a9632-icb5a384016a9/experiment.toml) | 16 | Full-shape Mid-4B training with communicator warmup |

```bash
uv run --locked apertus run experiments/moe-mid4b-comm-warmup-m1072583a9632-icb5a384016a9 \
  --site "$SITE" --submit --reservation cscs --checkout ../megatron/comm-warmup
```

Image build/publication checks establish artifact integrity; use these experiments to assess GPU execution, communication and workload-specific correctness.

## Mid-4B allocator and compilation comparison

These three 16-node variants retain the communicator-warmup source, rebuilt image, and 26-update workload.
They make the two historical memory-related defaults explicit to separate allocator behavior from compilation.

| Experiment | Expandable segments | Disable `torch.compile` | Disable P2P |
|---|---|---|---|
| [moe-mid4b-mem-both-m1072583a9632-icb5a384016a9](moe-mid4b-mem-both-m1072583a9632-icb5a384016a9/experiment.toml) | True | 1 | 0 (site default) |
| [moe-mid4b-mem-alloc-m1072583a9632-icb5a384016a9](moe-mid4b-mem-alloc-m1072583a9632-icb5a384016a9/experiment.toml) | True | 0 | 1 |
| [moe-mid4b-mem-eager-m1072583a9632-icb5a384016a9](moe-mid4b-mem-eager-m1072583a9632-icb5a384016a9/experiment.toml) | False | 1 | 1 |

Use `--cache-mode cold` for each comparison arm.
The supplied site configuration enables RCCL P2P with `NCCL_P2P_DISABLE=0` and excludes Open MPI's memory patcher with `OMPI_MCA_memory=^patcher` to avoid its HSA/libfabric lock inversion during IPC setup.
The allocator-only and compile-disable-only arms explicitly disable P2P and should be compared with the combined-settings P2P-disabled control below.
All retain the Open MPI patcher exclusion.
All select [validation/memory_trace.py](validation/memory_trace.py), which samples process memory, available cgroup counters, GPU allocator counters, and node/shared-memory usage every ten seconds, with private-cache sizes every minute.
Newly frozen runs also retain node-level buddyinfo and the base page size every ten seconds, without allocating memory or treating fragmentation as a run-admission check.
It preserves ordinary verified source execution and does not synchronize GPU work or reset memory peaks.
The `memory-start-<rank>.json`, `memory-<rank>.jsonl`, and `memory-end-<rank>.json` artifacts retain effective settings and memory evidence, including partial traces after a killed process.
Its final check verifies telemetry completeness and configured settings; it does not validate numerical equivalence or checkpoint contents.
The prior uninstrumented new-image run is a historical comparison, not a simultaneously measured fourth arm.

[moe-mid4b-mem-nop2p-m1072583a9632-icb5a384016a9](moe-mid4b-mem-nop2p-m1072583a9632-icb5a384016a9/experiment.toml) is the P2P-disabled control for the combined-settings arm.
It overrides the site's P2P setting with `NCCL_P2P_DISABLE=1`, retaining expandable segments, disabled `torch.compile`, the Open MPI patcher exclusion, and identical memory instrumentation.
Run it with `--cache-mode cold` to match the combined-settings comparison.

## Compilation and performance work

[moe-mid4b-compile-m1072583a9632-icb5a384016a9](moe-mid4b-compile-m1072583a9632-icb5a384016a9/experiment.toml) retains the allocator-only workload with expandable segments, compilation enabled, and P2P disabled.
It adds `TORCH_LOGS=recompiles,graph_breaks` and opt-in per-rank compiler telemetry through `APERTUS_COMPILE_TRACE=1`.
The memory validator records Dynamo counters and Inductor's generated-kernel count before training, after each native `train_step`, and on exit in `compilation-<rank>.jsonl`.
It neither resets compiler counters nor synchronizes GPU work.
These version-specific counters establish compilation activity and when it changes; they do not establish numerical equivalence.
Run identical inputs with `--cache-mode cold`, then `--cache-mode warm` after successful publication.
Warm mode restores portable Triton objects, AITER modules, and dataset helpers; it does not restore Inductor graph caches or autotuning state.
Compare early-step compilation and late-step throughput separately.

The [performance plan](PERFORMANCE.md) covers the Mid-4B reference comparison and the separate Chonk baseline.

### Advisory node observations

Use `uv run --locked python -B -m apertus_amd.node_screen survey --reservation cscs` from a shell without an inherited allocation context for a bounded, immediate CPU-only survey.
It records raw buddy orders, GPU-local NUMA topology/memory, uptime and skipped busy/unreachable nodes under `artifacts/investigations/performance-next/node-screening/`.
The survey never waits for ideal nodes or controls benchmark admission; refresh it periodically without rerunning historical benchmarks.
Inside an explicitly owned CPU-only scheduler step, `python -B -m apertus_amd.node_screen sample --samples 3 --interval 10` emits bounded periodic snapshots instead.
Do not use intrusive allocation-based capacity probes on nodes concurrently running benchmarks.

### Independent fusion and recomputation trials

[moe-chonk-kda-gaf-m1072583a9632-icb5a384016a9](moe-chonk-kda-gaf-m1072583a9632-icb5a384016a9/experiment.toml) removes only the baseline's `--no-gradient-accumulation-fusion` argument, selecting native enabled accumulation fusion.
[moe-chonk-kda-moeact-m1072583a9632-icb5a384016a9](moe-chonk-kda-moeact-m1072583a9632-icb5a384016a9/experiment.toml) replaces only `moe` with `moe_act` in selective recomputation, retaining `layernorm linear_attn` and disabled fusion.
Both retain the baseline's P2P-disabled environment and 60-update measurement/checkpoint duration, making them independent of PR #73 restoration.
The args-only changes share the existing cache compatibility namespace; this does not guarantee reuse of new specializations or arbitrary Apex Torch-extension builds.
The optional [grouped-linear probe](validation/grouped_linear_probe.py) checks selected image backend forward/input gradients and multi-microbatch accumulated weight gradients against FP32 references.
[chonk-grouped-linear-probe-icb5a384016a9](chonk-grouped-linear-probe-icb5a384016a9/experiment.toml) runs that frozen script as a bounded native command on one node, with a private temporary compiler cache per rank.
Its per-rank numerical reports are under `output/0/grouped-linear-probe-<rank>.json`; inspect these separately from scheduler exits.
It is not a full-model, routing, SSSGLU, recomputation, optimizer or restart-equivalence validator.
Training telemetry alone does not establish numerical equivalence or justify accepting either optimization.

[chonk-apex-wgrad-probe-icb5a384016a9](chonk-apex-wgrad-probe-icb5a384016a9/experiment.toml) independently tests the installed native Apex FP32-accumulating weight-gradient operation used by the TP1 LM head.
It separates private extension JIT/load, CPU call duration, synchronized GPU timing and additive-reference checks for a small control followed by the exact input4096x3584/output-gradient4096x200064 shape.
Each rank makes three native calls per shape, including nonzero initialization and cancellation, with tiled FP32 references and a 600-second command bound.
Incremental `output/0/apex-wgrad-probe-<rank>.jsonl` and live JSON retain the last phase if an operation or reference stalls.
The probe leaves Apex's audited workspace handling unchanged and does not establish distributed optimizer, stream-lifetime or full-model correctness.

[moe-recompute-probe-m1072583a9632-icb5a384016a9](moe-recompute-probe-m1072583a9632-icb5a384016a9/experiment.toml) is a four-node/16-GPU single-MoELayer component proxy, not full Chonk training.
It retains actual Chonk expert/latent/hidden widths, EP16 and native TEGroupedMLP/SSSGLU/histogram routing, but uses PP1 and two microbatches per native recomputation mode.
Its explicit validator initializes and verifies committed Megatron imports, constructs layer 4 only, and compares `moe` with `moe_act` from identical weights, inputs and RNG.
It checks outputs, input/all-parameter gradients, local FP32 accumulation of BF16 leaf gradients, routing/state/RNG and once-per-microbatch accounting.
The pinned `pretrain_gpt.py` is verified but not executed; no GPT model, optimizer, DDP reduction, beta-finalization, checkpoint or restart equivalence is claimed.
Per-rank numerical evidence is `output/moe-recompute-<rank>.json` and JSONL; all ranks must pass the explicit checker before cache publication.
The diagnostic reports also retain native original/replay/candidate logits/routing fingerprints, pre/post-backward output comparisons and bounded raw rows for routing differences.
Detached top8/top9-prefix controls distinguish boundary-tie branch differences; they do not replace native routing or relax its equivalence gates.
Diagnostic snapshots and hashing can synchronize execution and are not performance instrumentation.

[moe-recompute-probe-me242f3c3c113-icb5a384016a9](moe-recompute-probe-me242f3c3c113-icb5a384016a9/experiment.toml) changes only the source pin to the user-committed histogram checkpoint-routing fix.
It retains the original EP16 proxy workload, image, compilation, disabled P2P, numerical tolerances and exact routing/state/once-only accounting gates.
Diagnostic branch metadata follows the selected committed source; the observer does not replace native routing.
This experiment provides component validation, not full-model correctness or an accepted recomputation optimization.
Tied-boundary regression and inference/non-histogram compatibility remain separate acceptance requirements.

[moe-chonk-kda-me242f3c3c113-icb5a384016a9](moe-chonk-kda-me242f3c3c113-icb5a384016a9/experiment.toml) and [moe-chonk-kda-moeact-me242f3c3c113-icb5a384016a9](moe-chonk-kda-moeact-me242f3c3c113-icb5a384016a9/experiment.toml) prepare the full 60-update recomputation comparison with the same committed routing fix on both sides.
They preserve the original default compiler policy, disabled P2P, disabled accumulation fusion and preselected update windows; the pair differs only by `moe` versus `moe_act`.
Do not interpret corrected-versus-historical training differences as a pure recomputation speedup.
Preparation and pure planning do not authorize these runs or establish full-model numerical correctness; compiler-control and repetition-protocol review remain separate gates.

[moe-chonk-kda-me242f3c3c113-i910bfcf936d3](moe-chonk-kda-me242f3c3c113-i910bfcf936d3/experiment.toml) changes only the published image identity for the full16-node/64-GPU ordinary-alltoall baseline workload.
It keeps full-MoE recomputation, default compilation, P2P disabled and accumulation fusion off, with60updates/checkpoint60 and AUTOcache in the new image namespace.
It tests installed-image integration and quiescent seed/cache publication, not matched-warm image speedup, native UCCL equivalence, checkpoint tensor integrity or production readiness.

### PR #73: restore P2P without the disable workaround

[collectives-pr73-icb5a384016a9](collectives-pr73-icb5a384016a9/experiment.toml) tests the complete relevant PR #73 settings on the existing newer Primus 26.8 image, explicitly setting `NCCL_P2P_DISABLE=0`.
It runs checked RCCL all-reduce, all-to-all, variable all-to-all and repeated send/receive size sweeps in separate bounded steps.
Default two-node execution exercises intra-node IPC and inter-node CXI; use `--nodes 1` for the separate intra-node arm.
Inspect numerical error counts, actual P2P connections, final exits and effective environment before proceeding to 16-node Chonk.
Collective success alone does not resolve the previous full-workload memory-pressure stall or establish a throughput gain.
The objective is reliable full-model training without needing `NCCL_P2P_DISABLE=1`; individual flag ablations follow only if diagnosis or simplification requires them.

[moe-chonk-kda-pr73-m1072583a9632-icb5a384016a9](moe-chonk-kda-pr73-m1072583a9632-icb5a384016a9/experiment.toml) retains the full 60-update KDA baseline and changes only the relevant network environment.
Run it after collective correctness passes, retaining ordinary full-MoE recomputation and disabled accumulation fusion so the P2P restoration is assessed independently.
Record actual IPC connections, memory/progress, checkpoints and finalization separately; do not accept a stalled run just because the synthetic collectives passed.

[moe-chonk-kda-pr73act-m1072583a9632-icb5a384016a9](moe-chonk-kda-pr73act-m1072583a9632-icb5a384016a9/experiment.toml) is the short 26-update follow-up that replaces only whole-MoE recomputation with `moe_act`, preserving the PR #73 environment and full geometry.
It isolates the interaction with backward recomputation seen in the stalled PR #73 trial; it is not a 60-update performance repetition or an accepted combined optimization.
The independent `moeact` experiment above uses the original baseline environment and is not its exact single-variable P2P control.

[moe-chonk-kda-pr73act-nop2p-m1072583a9632-icb5a384016a9](moe-chonk-kda-pr73act-nop2p-m1072583a9632-icb5a384016a9/experiment.toml) is the exact 26-update matched control, changing only `NCCL_P2P_DISABLE=1` from `pr73act`.
All other PR #73 flags, recomputation, geometry, compilation and duration are identical, isolating a P2P-dependent interaction without attributing it to a particular transport operation.
[moe-chonk-kda-pr73-eager-m1072583a9632-icb5a384016a9](moe-chonk-kda-pr73-eager-m1072583a9632-icb5a384016a9/experiment.toml) separately retains PR #73/full-MoE settings with `TORCH_COMPILE_DISABLE=1` and a documented shorter 26-update train/save duration.
It tests a compilation interaction; it is not a performance comparison or proof that every kernel path is eager.

[sssglu-compile-probe-m1072583a9632-icb5a384016a9](sssglu-compile-probe-m1072583a9632-icb5a384016a9/experiment.toml) independently checks an explicit experimental Inductor single-candidate policy against tiled FP64 references for native SSSGLU forward/input/probability gradients.
It uses one node/four independent GPUs, cold empty caches, nine dense/shared/expert contiguous/strided cases and repeated direct/custom-autograd calls without executing GPT, process groups or an optimizer.
The checker requires compiled-launch observations, singleton candidates and no benchmark calls as well as fixed numerical gates; its900-second watchdog is separate from the scheduler bound.
[moe-chonk-kda-pr73-sc-m1072583a9632-icb5a384016a9](moe-chonk-kda-pr73-sc-m1072583a9632-icb5a384016a9/experiment.toml) is the full 26-update counterpart, retaining native compilation and selecting `APERTUS_INDUCTOR_POLICY=single_candidate_backend` relative to the compiled PR #73 full-MoE geometry/settings at the shorter duration.
The selected validator applies and records this policy before native imports, while an absent policy preserves baseline compiler behavior.
Component checks must pass before the full diagnostic is launched; neither establishes recomputation/router equivalence or justifies accepting changed reduction rounding/performance without further checks.

[moe-chonk-kda-pr73-sc-gaf-profile-m1072583a9632-icb5a384016a9](moe-chonk-kda-pr73-sc-gaf-profile-m1072583a9632-icb5a384016a9/experiment.toml) enables native gradient-accumulation fusion on that same full-model registered-backend configuration and adds first-update CPU/GPU profiling on ranks 0/16/32/48.
Its purpose is startup/backward attribution, not throughput measurement or numerical-equivalence acceptance.
The native profiler exports after the first update returns and therefore does not guarantee a durable partial GPU trace during a hung backward; its later NVTX instrumentation also remains native and is not claimed bounded.
Use a predeclared first-update decision deadline, inspect actual trace coverage/correlations and retain compiler/checkpoint/finalization outcomes independently.

[chonk-kda-projection-tune-icb5a384016a9](chonk-kda-projection-tune-icb5a384016a9/experiment.toml) isolates the unchanged source-derived 4096×3584→11036 KDA projection through native TE forward, dgrad and FP32 accumulated wgrad, with a separately labeled unfused control.
It uses disposable TE tuning outputs, fresh-process default/replay phases, independent numerical references and exact native cache/selected-algorithm consumption gates; it neither changes vendor libraries nor validates a captured full-training layout.
The default `installed-sources` mode rejects missing or drifted native sources; the explicit experiment instead selects `pinned-image-build-provenance`, checking immutable image/build-info/ELF identities and actual mapped TE libraries without claiming source-to-binary attestation.
Both modes retain the same numerical and table-consumption gates, and numerical failure stops before tuning or timing acceptance.
Component timing, cache consumption and numerical success remain separate from full-model equivalence or training-speedup acceptance.

[chonk-kda-projection-forward-i910bfcf936d3](chonk-kda-projection-forward-i910bfcf936d3/experiment.toml) separately qualifies only the default native TE forward for that source-derived projection on the combined image.
Each independent local GPU rank uses fresh descriptor-proof and quiet-measurement workers under one shared deadline, checks numerical/provenance/algorithm agreement, and retains every selected timing sample.
Default algorithm identity is observed rather than forced; this does not qualify tuning, gradients, accumulated wgrad or production layouts, and does not waive the full-projection control's failure.

[chonk-kda-projection-failure-capture-icb5a384016a9](chonk-kda-projection-failure-capture-icb5a384016a9/experiment.toml) stops at the projection probe's default-prefix unfused accumulation gate, preserving its original numerical failure rather than tuning or timing.
It retains bounded raw BF16 input vectors, native and reference contribution bits, and independent copy/add diagnostics for exact offline analysis without additional native GEMMs.
Select the explicit five-minute `cscs` launch envelope; capture completion or nonreproduction is not numerical acceptance and never authorizes tuning or a retry.

[chonk-te-source-inventory-icb5a384016a9](chonk-te-source-inventory-icb5a384016a9/experiment.toml) inventories fixed TE source paths, distribution records, build metadata and scoped ELF-file identities on the existing immutable image without importing vendor code or using GPUs.
It requires explicit five-minute/2-GiB site overrides; file absence or mismatched provenance is retained as an observation rather than an inventory-execution failure.
Inventory success does not waive the projection probe's source gate, select runtime-loaded libraries or attest binary/source correspondence.

[chonk-grouped-kernel-source-inventory-i910bfcf936d3](chonk-grouped-kernel-source-inventory-i910bfcf936d3/experiment.toml) retrieves bounded installed TE grouped-linear/Triton Python source and distribution metadata without vendor imports or GPU calls.
Known caller hashes, stable regular-file reads, selected wheel-RECORD correspondence and four-rank agreement gate later source export and API review.
It addresses grouped-backend source readiness, not kernel execution, numerical/performance acceptance or actual production EP16 routing/layout capture.

[chonk-grouped-forward-selector-i910bfcf936d3](chonk-grouped-forward-selector-i910bfcf936d3/experiment.toml) independently qualifies the installed public TE GroupedLinear baseline and existing Triton selector on synthetic16-group FC1/FC2 balanced and ragged counts.
Fresh selector workers use identical canonical BF16 operands, natural config=None and complete per-expert FP32-reference element/RMS checks, including empty experts; selected Python-consumer counts are not native-kernel attestation.
This forward-only component does not waive accumulated-wgrad failures or establish production EP16 layouts, backward or performance.

[chonk-grouped-forward-performance-i910bfcf936d3](chonk-grouped-forward-performance-i910bfcf936d3/experiment.toml) prepares matched public-API timing on the same fixed synthetic cases with fresh ABBA/BAAB workers, complete pre/post accuracy and immutable operand checks.
Timing includes ordinary dispatch, wrapper weight-stack/transpose, allocations and output release; compiler/cache observations and branch wrappers stay outside batches.
Its conservative fixed replica-consistency analysis is conditional on the declared schedule, not statistical significance, a universal speedup threshold or a training-throughput claim.
Execution requires separate source/freeze/placement approval under the reviewed600-second allocation,510-second command and480-second shared-worker caps; no automatic retry or extension is selected.

[combined-uccl-aiter-components-i910bfcf936d3](combined-uccl-aiter-components-i910bfcf936d3/experiment.toml) selects the published combined candidate for two serial, bounded two-node/eight-rank component checks: private-copy AITER core reuse/RMSNorm, then exact UCCL dispatch/combine and post-destroy storage/stream/RCCL lifetime.
The selected wrapper pins embedded scripts/seed metadata, preserves four visible devices and chooses the Slurm local GPU before executing each embedded test in the same process.
It does not source the broad reference-optimization environment, change vendor code or publish compiler caches.
The UCCL test uses a deterministic 32-token/hidden-512 proxy; passing it would not establish autograd, the Megatron dispatcher, Chonk geometry, full-model training or performance acceptance.

[uccl-library-ep-i910bfcf936d3](uccl-library-ep-i910bfcf936d3/experiment.toml) runs the pinned UCCL library's own EP tests with their original numerical assertions.
It uses two independent four-GPU intra-node groups, then eight-GPU inter-node, low-latency and dual-buffer construction tests on the same exclusive two-node allocation.
High-throughput cases use4096tokens/hidden7168/top8/256experts; low-latency uses128tokens/hidden7168/top8/288experts; dual-mode uses8tokens/hidden1024/16experts.
The intra-node entry point retains its original tuning tail; inter-node and low-latency call the original correctness functions once through their supported skip_benchmark argument, without entering unbounded pressure loops.
Frozen test/helper sources are copied into the run before submission, with the buffer ownership patch matching the installed image; no library or test assertion is rewritten.
The explicit [CXI repeat](uccl-library-ep-cxi-i910bfcf936d3/experiment.toml) adds UCCL_EP_TRANSPORT=cxi, UCCL_SOCKET_IFNAME=hsn and UCCL_CXI_THREADING=safe, preserving the original experiment and failed run.
The original experiment omitted UCCL's transport selector; FI_PROVIDER=cxi alone does not select its native backend.

The [EP16 all-to-all control](moe-chonk-kda-ep16-alltoall-i910bfcf936d3/experiment.toml) and [native UCCL candidate](moe-chonk-kda-ep16-uccl-i910bfcf936d3/experiment.toml) compare dispatchers in otherwise matched 64-GPU KDA Chonk mock-data training.
Both use the routing fix, image 910, `moe_act` and the same explicit CXI environment; the all-to-all control does not consume the flex backend selector.
These inputs target 60 updates and retain windows 11–26 and 45–60; they do not by themselves authorize an allocation.
Each command has a360-second limit under an explicit30-minute cscs allocation, with private retained caches and an initial all-rank guard refusing pre-existing EP shared-memory barrier files.
Upstream similarity/error checks are distinct from the Megatron elementwise/RMS comparison; success or failure does not retrospectively change that comparison or establish full-model correctness/performance.

[combined-aiter-attention-i910bfcf936d3](combined-aiter-attention-i910bfcf936d3/experiment.toml) separately checks direct AITER causal BF16 attention forward/backward at `[1,128,2,128]`, without selecting the bundled Turbo/FP8/reference environment.
It preserves the candidate's existing forward tolerance and pinned backward policy against CPU FP64 SDPA plus an independent BF16 math control, retaining original elementwise gradient mismatch counts.
Each rank selects its local GPU and uses private JIT caches; passing this small attention component would not validate the complete reference Turbo stack, native dispatcher or full training geometry.

The [Turbo CK FC1 component](chonk-turbo-ck-forward-i910bfcf936d3/experiment.toml) compares explicit Turbo CK against the default TE grouped path on synthetic Chonk-shaped BF16 forward cases.
The candidate includes copying the separate expert weights on every call; the result does not measure FC2, backward, or training.

[chonk-kda-attention-shape-i910bfcf936d3](chonk-kda-attention-shape-i910bfcf936d3/experiment.toml) qualifies nominal B1/S4096/Q28/KV7/D128 BF16 causal attention through baseline-enabled TE and the public direct AITER API, without timing or selecting a production optimization.
It retains one monolithic full-head BF16 MATH GQA control and original whole-Q/K/V gradient gates; only independent FP32/FP64 CPU references are tiled.
An installed-Torch tiny self-check and read-only effective precision check precede GPU tensor creation; source pins and planning-memory guards do not establish native peak fit, correctness or binary/source correspondence.
Workers use private caches under the unchanged command supervisor, and failed scratch is retained rather than harvested or published.

[chonk-output-gate-qualification-i910bfcf936d3](chonk-output-gate-qualification-i910bfcf936d3/experiment.toml) prepares an isolated forward/dx/dgate check of the repaired output-gate helper against the unchanged default-compiled e242 method and independent FP64 formulas with final BF16 casts.
It embeds the hash-verified applied helper and minimally adapted original method, not a live Megatron checkout or a patched training arm.
Actual global-attention shapes, strided offset views, short/tail cases and saturated/near-zero gates use full-tensor element/RMS checks plus informational numeric and raw-bit BF16 mismatch/ULP diagnostics.
The pointwise thresholds remain proposed pending explicit component-policy approval; CPU/source checks do not establish native accuracy, production flag dispatch, checkpoint/recompute interaction or performance.
Private compiler caches remain job-owned and retained until a separate quiescent cleanup decision; no cache publication or full-model source-provenance shortcut is selected.

[chonk-output-gate-performance-i910bfcf936d3](chonk-output-gate-performance-i910bfcf936d3/experiment.toml) times the same isolated helper against the unchanged default-compiled reference with fixed operands, full pre/post numerics and matched ABBA/BAAB autograd batches.
Its primary synchronized host-completion clock includes Python/autograd/copy/allocation costs; the event span is not summed kernel time.
All raw samples, memory peaks and readonly compiler/cache proof remain authoritative even when the component-specific performance rule does not qualify a gain; neither a valid measurement nor numerical success authorizes image promotion.

[chonk-sssglu-qualification-i910bfcf936d3](chonk-sssglu-qualification-i910bfcf936d3/experiment.toml) checks the isolated default-off same-equation SSSGLU patch using embedded exact base/applied/helper sources and declared default-compile/disabled-NVTX import adapters.
Fresh plain and weighted workers cover D1920 nominal4096/32768rows plus129/1/0tails, a nominal3D shared input and an offset/strided weighted upstream gradient.
Output, both input-gradient halves and FP32 probability gradients use complete tiled FP64 references and unchanged element rtol0.015625/atol0.00390625 plus RMS rtol0.015625/atol1e-5 gates against both arms and their compiled baseline.
Default-off/on/fallback dispatch, compiler/cache evidence, immutable operands and strict closed worker/rank records are required; no timing, production imports, selective checkpoint/recompute, optimizer or full-model equivalence is established.
Private caches/source exports are retained under600-second allocation/510-second command/480-second shared-worker caps, with separate one-shot frozen-input and fresh-placement approval required before execution.

[combined-aiter-attention-parallel-i910bfcf936d3](combined-aiter-attention-parallel-i910bfcf936d3/experiment.toml) retains that attention workload and numerical policy while changing only private-build concurrency from two to eight workers per rank and enabling verbose AITER build logs.
It rejects unexpected prebuild-thread division and Ninja-consumer source drift, retains the original 720-second command/15-minute allocation bounds, and does not promise compilation completion or authorize automatic retries.

[combined-aiter-attention-workers16-i910bfcf936d3](combined-aiter-attention-workers16-i910bfcf936d3/experiment.toml) is a separately reviewed sixteen-worker compiler-concurrency candidate after the eight-worker forward build exhausted most of the unchanged command budget.
It preserves the numerical workload, source/image/seed pins, private-cache ownership and 720-second/15-minute limits; CPU checks do not establish its memory peak or GPU numerical acceptance.

[native-dispatcher-me242f3c3c113-i910bfcf936d3](native-dispatcher-me242f3c3c113-i910bfcf936d3/experiment.toml) compares native ordinary-alltoall and flex/deepep MoELayers through two full-MoE-recomputed forward/backward microbatches on two nodes/eight GPUs.
It retains Chonk hidden3584/latent1792/expert1920 geometry, real routing and experts, all parameter/input/probability gradients, explicit local FP32 gradient sums, metadata coverage and post-buffer-destruction storage/RCCL checks.
The source-staged train/check lifecycle uses cold private caches and ordinary checked publication; a direct-exec GNU foreground timeout bounds the worker to660seconds in the outer supervisor's process group under a separately selected30-minute `cscs` allocation.
EP8 success would not establish production PP4/VPP2/EP16 geometry, Megatron DDP/main_grad equivalence, full-model correctness or throughput acceptance.

[native-dispatcher-combine8-me242f3c3c113-i910bfcf936d3](native-dispatcher-combine8-me242f3c3c113-i910bfcf936d3/experiment.toml) preserves that native component and numerical policy while explicitly selecting the supported EP8 combine configuration `20,4,256,8,128`.
It records and checks effective configuration getters before hints and after work, rejects dispatch overrides, and tests the source-derived send6→8 correction without patching the library or silently applying it to production EP16 defaults.

[native-dispatcher-boundary-me242f3c3c113-i910bfcf936d3](native-dispatcher-boundary-me242f3c3c113-i910bfcf936d3/experiment.toml) preserves every combine8 numerical gate while observing canonical source-oriented latent-projection inputs, outputs and replay gradients.
It retains raw bits for64 deterministic source tokens per boundary in owned snapshots capped at64MiB/rank, serializing only after all native backwards at the existing quiescent boundary.
Capture completion is diagnostic evidence, not numerical acceptance; contributor reconstruction remains blocked by unproved permutation/source-token maps, and no failed result or tolerance is changed.

[chonk-profiler-inventory-icb5a384016a9](chonk-profiler-inventory-icb5a384016a9/experiment.toml) reads bounded selected ROCm profiler file metadata and parser text on the baseline image without invoking a collector, importing vendor libraries or using GPUs.
Its explicit three-minute `cscs` envelope and scoped absence observations establish neither global tool availability nor safe partial trace export, GPU correctness or fusion attribution.

[chonk-profiler-sdk-inventory-icb5a384016a9](chonk-profiler-sdk-inventory-icb5a384016a9/experiment.toml) selects three literal packaged-SDK roots and eight explicit filenames per root instead of assuming installation under `/opt/rocm*`.
It retains bounded parser/header/version metadata without invoking help/version commands, native tools, vendor imports or GPUs; source identity and parser options do not prove native attach/flush safety or trace correlation.

[moe-mid4b-profile-m1072583a9632-icb5a384016a9](moe-mid4b-profile-m1072583a9632-icb5a384016a9/experiment.toml) adds only native PyTorch-profiler arguments to the compilation diagnostic.
It profiles one update after step 10 on ranks 0/1 and 32/33, covering both pipeline stages and local-rank-0 versus local-rank-1 behavior.
Traces are retained under `output/torch_profile/`; use unprofiled runs for throughput comparisons.

### Early BF16 Chonk results

The [baseline records](../artifacts/investigations/compilation-performance/FINAL-SUMMARY.md) distinguish the SWA compatibility trial, Mid-4B, and full KDA Chonk.
KDA Chonk jobs `737488` and `737489` each completed 60 BF16 updates at microbatch 1 and global batch 512; `737489` failed cache-publication coordination after training and checkpoint checks finished.
The checkpoint files were inventoried but not verified by a full-model restart.

The [early optimization records](../artifacts/investigations/performance-next/STATUS.md) track these separate outcomes:

- The early PR #73 RCCL tests `737723`/`737724` passed with GPU IPC enabled.
  Initial full Chonk job `737799` stalled.
  Eager job `738171` and compiled job `740130` later completed 26 BF16 updates with GPU IPC enabled, without qualifying the later FP8 workload or restart.
- A component test found that histogram routing could select different experts at a tie when backward recomputed the routing.
  The fix passed the EP16 test `739305` and the separate captured-tie regression `739452`, while `739471` reproduced the old behavior.
  The four-run `moe`/`moe_act` comparison measured **10.53% lower mean-of-run-median update time** over **11–26** with `moe_act`, but peak PyTorch allocation rose from about **55.89 to 75.15 GiB**.
  These scopes do not establish full-model numerical equivalence.
- With ordinary all-to-all, BF16 job `741701` completed 60 updates on image `910bfcf9`.
  An early native UCCL comparison still exceeded tolerance in **92** elementwise checks.
  The separate upstream library suite `754226` passed once the run explicitly selected CXI, after earlier job `754192` omitted that selector.
  The suite supported continuing UCCL investigation; it did not change the original numerical result.
- Full KDA projection probes `740659` and `741650` failed the unfused accumulated-gradient check.
  Job `745279` later passed the forward-only check.
  AITER attention and the grouped forward selector passed their respective isolated numerical scopes, but the grouped backend and output-gate candidates did not pass their timing gates.
  The SSSGLU trial `746139` passed the recorded numerical metrics but failed its compiler gate.
  Full-model accumulation fusion `740276` stalled before the first update and produced no trace for attribution.

## Swiss-AI Chonk alignment and native FNUZ qualification

The [resident preparation](chonk-swissai-resident-preparation-i910bfcf936d3/experiment.toml) pins image 910 and e242 with the corrected GH200 Chonk benchmark workload.
The runner refuses to launch it.
That preparation does not implement resident FP8 arithmetic, and its proposed BF16 path is not a reference-equivalent substitute.
See the [source and capability assessment](chonk-swissai-resident-preparation-i910bfcf936d3/ALIGNMENT.md) and [separate qualification plan](chonk-swissai-resident-preparation-i910bfcf936d3/QUALIFICATION.md).

The [native FNUZ expert probe](chonk-native-fnuz-experts-i910bfcf936d3/experiment.toml) uses image 910 with a signed Megatron source gate and exercises all six expert GEMMs independently of communication.
The [native FNUZ codec](chonk-native-fnuz-codec-i910bfcf936d3/experiment.toml) and [EP16/CXI transport](chonk-native-fnuz-ep16-i910bfcf936d3/experiment.toml) probes qualify the wire and BF16 reverse path without expert GEMMs.
The expert and transport GPU component gates passed independently.
The [combined schedule rehearsal](chonk-native-fnuz-schedule-i910bfcf936d3/experiment.toml) is a launch-blocked, eight-node PP2/VPP2 gate that keeps EP16 and actual Chonk GEMM and transport widths.
The [full-layout fit probe](chonk-native-fnuz-fit-i910bfcf936d3/experiment.toml) is a separately launch-blocked 16-node cold run with two full-size updates and a terminal synchronous checkpoint, without shared-cache publication.
The [OOM diagnostic](chonk-native-fnuz-oom-i910bfcf936d3/experiment.toml) preserves the full workload for one update and streams pre-failure memory and schedule observations without checkpoint I/O.
The [chunked LM-head component](chonk-chunked-lm-head-i910bfcf936d3/experiment.toml) passed loss, gradient, and Torch allocation gates at the actual Chonk head shape on one gfx942 rank.
The [chunked full-layout fit probe](chonk-native-fnuz-chunked-fit-i910bfcf936d3/experiment.toml) cleared the dense-head OOM boundary in `759718`, but did not complete an update after the second pipeline stage ran out of sampled node memory and peers reported dispatch timeouts.
It is guarded against relaunch.
The [resident FNUZ FC1 replay component](chonk-native-fnuz-fc1-recompute-i910bfcf936d3/experiment.toml) tests recomputing one expert's saved preactivation at a time rather than retaining all preactivations through warmup.
Job `759931` verified the standalone native replay fixture, then failed on a test-counter isolation bug before the lifecycle and allocation gates.
The declaration is guarded against relaunch.
The [corrected FC1 replay component](chonk-native-fnuz-fc1-recompute-check-i910bfcf936d3/experiment.toml) pins the signed test-only fix and keeps the same acceptance gates.
It passed as job `759951`, saving 527 MiB of retained Torch allocation across two actual-shape forwards, and is guarded against relaunch.
The [full-layout FC1 replay fit probe](chonk-native-fnuz-replay-fit-i910bfcf936d3/experiment.toml) adds qualified replay to the chunked-head workload and checks the previously failing forward warmup boundary.
Job `759990` cleared the previous warmup memory boundary, then failed to complete an update after all final-stage ranks hit a native dispatch timeout during backward/forward overlap.
It is guarded against relaunch.
The [full-layout notification diagnostic](chonk-native-fnuz-notify-trace-i910bfcf936d3/experiment.toml) adds scoped, nonblocking GPU markers at that dispatch boundary, without changing the workload or transport timeout.
Job `760048` missed the GPU identity rendezvous on 44 of 64 ranks and was cancelled before training; no dispatch markers were collected.
It is guarded against relaunch.
The [600-second startup retry](chonk-native-fnuz-notify-trace-startup600-i910bfcf936d3/experiment.toml) was cancelled before training as `760061`, with 12 of 64 GPU identities still missing at the extended deadline.
It is guarded against relaunch.
The [full-size startup and dispatch trace](chonk-native-fnuz-notify-startup-trace-i910bfcf936d3/experiment.toml) keeps the same deadlines and adds startup phase markers without skipping training.
Job `760303` was cancelled before training; 24 ranks had started Torch import but had not reached GPU enumeration at the identity deadline.
The trace also measured a 493-second spread in the first in-container Bash marker.
It is guarded against relaunch.
The [cached-image comparison](chonk-native-fnuz-notify-image-cache-i910bfcf936d3/experiment.toml) uses `--cache-image` to mount the same verified SquashFS bytes from the shared checkout, with the same startup and dispatch traces.
Job `761653` on the `cscs` reservation cleared startup but reproduced the call-8 timeout on all 16 final-stage ranks.
The caller and prior-UCCL markers before layout were still incomplete on every rank, as was the layout marker.
No full-size update completed, and the declaration is guarded against relaunch.
The [call-8 dependency trace](chonk-native-fnuz-dependency-trace-i910bfcf936d3/experiment.toml) marks the existing stream waits and reverse BF16 exchange before the same FNUZ dispatch.
Job `761667` reproduced the timeout on all 16 final-stage ranks: compute passed call entry but did not reach the marker before forward preprocessing, and Megatron communication did not pass the backward post-combine wait.
No full-size update completed, and the declaration is guarded against relaunch.
The [call-8 compute prefix trace](chonk-native-fnuz-prefix-trace-i910bfcf936d3/experiment.toml) adds markers for batch/plan preparation, initial loss backward, and the existing forward receive callback.
Job `761767` reproduced the timeout on all 16 final-stage ranks: the compute marker before the forward receive callback completed, the one after it did not, and the callback consumed one handle per rank.
No full-size update completed, and the declaration is guarded against relaunch.
The [matched pipeline P2P trace](chonk-native-fnuz-p2p-pair-trace-i910bfcf936d3/experiment.toml) observes both sides of the stage-2-to-stage-3 transfer for virtual forward 7.
Job `762041` matched all 16 stage-3 receives to their local wait handles, but no stage-2 sender reached the matching `isend` hook before the timeout.
The sender GPU markers cleared the backward receive callback; no full-size update completed.
The declaration is guarded against relaunch.
The retained sender logs show all 16 stage-2 ranks building the same native CK attention-backward kernel, with compiler descendants still sampled just before the receiver timeout in `762041`.
Cold attention-backward compilation is the leading explanation for the missing send; exact-shape prewarming has not yet been qualified.
The [one-node CK backward reuse check](chonk-ck-attention-bwd-reuse-i910bfcf936d3/experiment.toml) requires a cold native B2/S4096 build, finite gradients, and reuse of the verified object in a fresh private cache.
Job `762106` passed: native CK backward took 28.530 s cold and 26.651 ms with the verified object in a fresh private cache, with identical finite output and gradient norms.
No shared cache was published; the result does not establish full-layout fit or cache reuse.
The declaration is guarded against relaunch.
The [full-layout CK prewarm diagnostic](chonk-native-fnuz-ck-prewarm-i910bfcf936d3/experiment.toml) verifies the exact qualified object before seeding each rank privately and retesting the matched P2P boundary.
Job `762207` was submitted once on the `cscs` reservation with a one-time approved overlap with the one-node export `761959`.
All 16 builders reported compilation success but failed the pinned artifact check before training; the effect of prewarming on the call-8 stall remains untested.
The declaration is guarded against relaunch.
The [independent CK build comparison](chonk-ck-attention-bwd-compare-i910bfcf936d3/experiment.toml) records two cold object identities on one node with four GPUs visible, then verifies private-copy reuse of each qualified build in a fresh process.
Job `762221` passed: both same-node builds had the same key and size but different SHA-256 digests, and both verified copies were reused without a rebuild.
The declaration is guarded against relaunch, and the full-layout prewarm gate remains unchanged.
The separate [node-verified full-layout retest](chonk-native-fnuz-ck-node-verified-i910bfcf936d3/experiment.toml) qualifies each node's cold build in a fresh warm process and verifies that node's exact bytes in its four private rank caches before testing the same matched P2P boundary.
Job `762323` qualified all 16 node builds and cleared the matched call-8 boundary, but later native forward dispatch timeouts on stage-2 call 10 and stage-3 call 9 prevented any update from completing.
The declaration is guarded against relaunch, and full-layout fit remains unverified.
The [later P2P diagnostic](chonk-native-fnuz-later-p2p-trace-i910bfcf936d3/experiment.toml) adds matched native forward-9, forward-8 and backward-2 observations and GPU markers at both later dispatches, without changing the workload, CK prewarm or deadlines.
Job `762353` recorded the stage-1 forward-9 send after the stage-2 timeout, while stage 3's later forward receive had already completed on GPU when its own dispatch timed out.
No update completed, and the declaration is guarded against relaunch.
The [later phase diagnostic](chonk-native-fnuz-later-phase-trace-i910bfcf936d3/experiment.toml) adds bounded stage-1 host and compiler timing and final-stage loss-backward, stream-wait and reverse-BF16 markers without changing the workload or deadlines.
Job `762390` localized the late send to long MLP and attention backward host spans, and the final-stage GPU wait to the reverse BF16 dispatch boundary after loss backward and receive completion.
No update completed, and the declaration is guarded against relaunch.
The [BF16 event-order component](chonk-bf16-event-order-i910bfcf936d3/experiment.toml) compares native current-stream event capture before versus after gated BF16 materialization, with a contiguous no-copy control.
The check was submitted once as job `762498` with an explicitly approved one-node overlap with profiling job `762400`, and is guarded against relaunch.
Job `762498` passed: capture before the copy let the consumer marker complete early, capture after the copy held it, and every payload was exact after release.
The component establishes the local ordering gap, not the cause of the full-layout stall.
The [EP16 follow-up](chonk-bf16-event-order-ep16-i910bfcf936d3/experiment.toml) verifies gated capture-after-copy in native cached BF16 dispatch with two outstanding FNUZ routing handles, an ungated contiguous control, and exact BF16 and FP32 reverse-combine checks.
It was submitted once as job `762588` under the normal node cap and is guarded against relaunch; it does not run Megatron or read a held payload.
Job `762588` passed all 32 rank-handle cases on native CXI: gated completion stayed pending until release, and the BF16 and FP32 results were exact.
The component does not establish that the training gradient required materialization or that the event ordering explains the full-layout timeout.
The [Megatron EP16 regression](chonk-native-fnuz-reverse-ready-ep16-i910bfcf936d3/experiment.toml) pins verified signed `041c1d753028e4190efb342accb98a6f362ee7dd` and exercises actual `FusedCombine.backward` with both gradient layouts.
Job `762600` passed all 48 exact cases across 16 native CXI ranks via actual Megatron autograd; Slurm completed in 1:11 with exit `0:0`, and no shared cache was published.
The component is guarded against relaunch and does not establish full-layout fit.
The separate [guarded full-layout retest](chonk-native-fnuz-reverse-ready-i910bfcf936d3/experiment.toml) now clears the Megatron EP16 prerequisite and adds observations of the final-stage BF16 gradient layout, stage-1 receive, and first FC2 dgrad.
The [exact 16-node launch](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#signed-full-layout-reverse-readiness-retest-exact-launch-review) was reviewed against frozen `762390` and submitted once as job `762603` in `cscs`.
Job `762603` cleared call 8 but reproduced both later native dispatch timeouts with no completed update.
The final-stage BF16 gradient was already contiguous on all ranks, and the stage-1 host trace narrowed a 207–208 s gap to before the first FC2 dgrad launch.
The [failed run and traces](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#762603-result-the-signed-readiness-fix-did-not-clear-the-full-layout-timeout) are retained and guarded against relaunch; full-layout fit remains unverified.
The [guarded full-layout stall trace](chonk-native-fnuz-stall-trace-i910bfcf936d3/experiment.toml) splits stage-1 MLP autograd and expert input preparation, and brackets final-stage producer readiness, cached internode dispatch, and the existing consumer wait.
The [exact launch](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#full-layout-stalled-phase-diagnostic-exact-launch-review) preserves the signed source, workload, and deadlines and was submitted once as job `764472`; the guard is restored.
Job `764472` located a 194.92–198.21 s stage-1 gap after layernorm recompute and before resident-expert backward, but timed out at final-stage call 8 before the new call-9 reverse trace.
The [retained result](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#764472-result-stage-1-gap-precedes-resident-backward-final-stage-call-8-timed-out) records the late matching send despite verified CK prewarm and no completed update.
The [guarded handoff trace](chonk-native-fnuz-handoff-trace-i910bfcf936d3/experiment.toml) observes actual stage-1 unpermute and resident autograd nodes and the stage-2 call-8 sender's schedule and callbacks.
The [exact full-layout launch](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#full-layout-autograd-handoff-and-call-8-sender-exact-launch-review) was approved and submitted once as job `764539`; the one-shot guard is restored.
Job `764539` cleared call 8 and located the stage-1 delay inside TE's permutation helper (192.67–195.50 s host time), not the subsequent autograd handoff.
It reproduced both later dispatch timeouts and completed no update; the [retained result](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#764539-result-stage-1-host-delay-is-inside-te-permutation-later-timeouts-recur) separates these observations from the still-unverified cause.
The [600-second host-timeout diagnostic](chonk-native-fnuz-timeout600-i910bfcf936d3/experiment.toml) retains the `764539` full workload and outer deadlines, and samples the existing stage-2 and stage-3 GPU markers during the longer UCCL host wait.
The [exact launch](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#full-layout-600-second-uccl-host-timeout-exact-launch-review) was approved and submitted once as job `764642`; the one-shot guard is restored.
In the [interim trace](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#764642-interim-observation-both-dispatches-cleared-after-the-old-cutoff), both previously failing dispatches returned after about 120–122 seconds and their GPU dependencies completed on all ranks; there was not yet a full-update verdict.
The [late backward drain failed](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#764642-outcome-late-backward-drain-failed-after-both-dispatches-recovered) with HSA queue faults and a rank-60 child SIGKILL; no update completed and an OOM kill was not confirmed.
The [24-layer backward-drain control](chonk-reduced24-native-fnuz-drain-i910bfcf936d3/experiment.toml) keeps the `764642` timeout, batch, parallel degrees and mitigations, with depth reduced and the final backward and optimizer boundaries traced.
Its [exact launch](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#24-layer-backward-drain-control-exact-launch-review) was approved and submitted once as job `764651`; the guard is restored.
Job `764651` [passed one finite, unskipped 24-layer update](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#764651-result-the-24-layer-control-completed-one-qualified-update), including the final backward drain and optimizer step on all 64 ranks.
It did not reproduce the full-depth HSA faults, and it does not establish either 42-layer fit or an OOM cause for `764642`.
The [offline matched-backward audit](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#offline-matched-backward-memory-and-lifetime-audit) separates the stage-1 Torch allocation gap from a final-stage `/dev/shm` rise that started over three minutes after host schedule progress stopped.
Neither the faulting operation nor the writer of the late shared-memory growth was identified; the proposed ownership trace is not launch authorization.
The [full-depth single-worker compile diagnostic](chonk-native-fnuz-compile1-i910bfcf936d3/experiment.toml) keeps the `764642` recipe and deadlines while reducing Inductor and supported build concurrency to one per rank.
Its [exact launch](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#full-depth-single-worker-compilation-exact-launch-review) was approved and submitted once as job `764827`; the guard is restored.
The [training attempt failed in the late backward window](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#764827-training-outcome-serial-compilation-did-not-clear-the-late-backward-failure) with a rank-10 child SIGSEGV and no completed update; the full-depth fit gate remains open.
The [guarded ownership trace](chonk-native-fnuz-ownership-i910bfcf936d3/experiment.toml) adds bounded buffer and allocator observations at backward-only calls 259–267 plus job-local scratch accounting, with no new device waits.
Its [exact full-depth launch](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#full-depth-ownership-trace-exact-launch-review) was approved and submitted once as job `764998`; the guard is restored.
The [ownership run](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#764998-outcome-late-backward-faults-recurred-dump-writes-explain-the-final-stage-scratch-surge) again hit late-backward HSA faults with no update.
GPU core-dump file blocks account for the late final-stage scratch surge in this run, separately from the earlier stage-1 memory pressure; the primary fault remains unidentified.
The [KDA backward release probe](chonk-kda-backward-release-i910bfcf936d3/experiment.toml) compares the image's FLA 0.5.2 backward with signed `6c70d55` at the Chonk KDA shape, separating gradient parity from peak memory savings.
The [exact one-GPU A/B launch](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#kda-backward-tensor-release-ab-exact-launch-review) was approved and submitted once as job `765106`; the guard is restored.
The [isolated KDA result](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#765106-result-kda-backward-release-passed-parity-and-reduced-peak-allocation) passed bitwise output and gradient parity and reduced backward peak allocation by 504 MiB and peak reserve by 336 MiB in both pairings.
It does not qualify the full 42-layer model.
The [full-depth signed KDA release trial](chonk-native-fnuz-kda-release-i910bfcf936d3/experiment.toml) keeps the `764998` workload and substitutes only the A/B-qualified KDA backward file.
Its [exact launch](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#full-depth-signed-kda-release-exact-launch-review) was approved and submitted once as job `765130`; the guard is restored.
The [full-depth KDA trial](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#765130-outcome-the-kda-release-reached-more-of-the-drain-but-did-not-complete-an-update) reached gradient finalization on more ranks but again hit late HSA exceptions and completed no update.
The matched stage-1 allocation was unchanged, and a late cgroup OOM kill was observed on a node with growing GPU core-dump writes.
The [KDA core recompute probe](chonk-kda-core-recompute-i910bfcf936d3/experiment.toml) keeps `qkv` and signed FLA in both arms and changes only `linear_attn` on the real Megatron KDA sublayer.
It separates memory held across four outstanding forwards from the subsequent backward peak and checks replay counts and gradient parity.
Its [one-MI300A launch](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#single-mi300a-kda-core-recompute-exact-launch-review) was explicitly approved and submitted once as `765141`; the guard is restored.
[`765141` failed at config construction](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#765141-outcome-and-corrected-one-shot-launch) before collecting samples.
The corrected one-shot probe was explicitly approved and submitted as `765143`, without changing resources or deadlines.
[`765143` measured the tradeoff](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#765143-outcome-dropping-linear_attn-raised-memory-and-cut-replay-time): dropping `linear_attn` added 910 MiB retained and 682.5 MiB to the absolute backward peak, while shortening isolated backward by about 8%.
The bitwise gate failed on the convolution weight gradient, which also varied within each arm; keep `linear_attn` for the memory-constrained 42-layer recipe.
The [offline PP1 allocation audit](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#offline-stage-1-allocation-audit-warmup-establishes-the-live-set-drain-raises-residency) finds that the first nine forwards establish the large live set and that reservation continues rising in the drain while live allocation falls.
The [guarded PP1 allocator diagnostic](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#stage-1-allocator-diagnostic-exact-launch-review) samples two stage-1 ranks for fill allocation origins, direct resident-weight storage, and drain block states.
It was explicitly approved and submitted once as `765271`; the job was cancelled after both allocator observers rejected the image's actual pending-free state name.
The [schema correction and partial evidence](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#765271-outcome-image-910-uses-a-different-pending-free-state-name) are recorded.
The corrected one-shot launch was explicitly approved and submitted as `765280`; the guard is restored.
[`765280` measured fill origins and drain block states](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#765280-outcome-fill-allocation-origins-and-pending-free-drain-blocks-measured): routing/dispatch/combine was the largest identifiable fill category, and pending-free blocks accounted for the measured drain gap at call 259 entry.
The run was cancelled after a validator callback error prevented further block snapshots; no update completed.
The [guarded pending-free attribution follow-up](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#stage-1-pending-free-attribution-exact-launch-review) retains raw allocation frames and joins bounded dispatch/combine labels to allocator events without guessing across address reuse.
The follow-up was explicitly approved and submitted once as `765343`; the guard is restored.
The [follow-up outcome](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#765343-outcome-backward-unpermute-buffers-identified-as-deepep-combine-inputs) identified 1.53–1.60 GiB per sampled rank of TE backward-unpermute buffers used by DeepEP combine at call 259 entry.
At least 78% of pending bytes at that boundary now have an identified origin; late HSA exceptions recurred and no update completed.
The [offline event audit](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#stage-1-last-consumer-check-image-910-event-and-stream-audit-offline) found no native event query in image 910 and distinguishes the existing DeepEP wait, downstream gradient consumers, and allocator retirement.
The [guarded completion diagnostic](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#stage-1-completion-diagnostic-exact-launch-review) adds bounded DeepEP markers and a signed KDA backward comparison without new waits or an allocator flush.
The completion diagnostic was approved and submitted once as `766548`; the guard is restored.
The [outcome](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#766548-outcome-one-pending-block-outlived-the-observed-consumer-work) shows one 28 MiB combine output still awaiting free after all tracked consumers completed.
Most matched pending buffers had no completed last-consumer marker, the KDA comparison yielded no markers, and no training update completed.
The [KDA hook correction](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#stage-1-kda-comparison-hook-correction-exact-launch-review) keeps the late observer installed after the first signed backward.
The corrected diagnostic was separately approved and submitted once as `766576`; the guard is restored.
The [corrected comparison](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#766576-diagnostic-evidence-the-sampled-kda-inputs-did-not-accumulate-pending-frees) matched 51 distinct KDA input lifetimes already marked reusable and reproduced the DeepEP pending-free backlog.
Stage-0 HSA exceptions recurred and no update completed; only `766576` was cancelled after the durable rank-4 child failure.
The [offline recompute audit](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#offline-recompute-audit-attention-core-versus-post-combine-projection-and-sum) finds little direct savings from `core_attn` alone and identifies local post-combine projection-plus-add replay as the larger component candidate.
The [guarded post-combine A/B](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#single-mi300a-post-combine-replay-ab-exact-launch-review) checks exact numerics, delayed projection wgrad, fill-exit allocation, and backward peak with four live forwards on one MI300A.
It was approved and submitted once as `766673`; the guard is restored.
The [component A/B passed](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#766673-outcome-post-combine-replay-passed-the-component-ab) with bitwise parity, one delayed projection wgrad per backward, 224 MiB lower fill-exit allocation, and a 152.5 MiB lower backward peak.
The [signed opt-in schedule integration and GPU launch review](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#signed-post-combine-schedule-ab-exact-launch-review) pins `2988ed82702cb97eef6e23c1cfa263c69f594d9a` for a guarded, single-MI300A schedule A/B.
Job [`766681`](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#766681-outcome-signed-local-schedule-ab-passed) passed local schedule parity, sum restoration before RMSNorm backward, and the exact delayed projection wgrad lifecycle.
The [guarded full-layout replay diagnostic](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#full-layout-post-combine-replay-exact-launch-review) checks the matched PP1 fill boundary, absolute backward-window peak, and one finite, unskipped update.
Job [`766684`](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#766684-outcome-distributed-fill-savings-confirmed-update-not-qualified) confirmed about 2.95 GiB/GPU lower stage-1 fill-exit allocation, but reported late HSA faults and no completed update.
Job [`766731`](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#766731-outcome-first-finite-unskipped-42-layer-update) reproduced the savings and passed the first finite, unskipped 42-layer update on all 64 ranks with the reviewed node exclusions.
The next [guarded synchronous save](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#full-layout-synchronous-torch_dist-save-exact-launch-review) is the first half of the restart gate.
Job [`766741`](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#766741-outcome-update-completed-checkpoint-plan-gather-failed) repeated the finite update but failed in the checkpoint plan gather before writing shards.
Job [`766749`](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#766749-outcome-gloo-plan-gather-returned-local-writer-setup-failed) passed the two-node Gloo plan gather, but the local writer's Unix socket path was too long and no shards were written.
With [shorter private scratch](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#gloo-checkpoint-writer-with-shorter-private-scratch-exact-launch-review), job [`766889`](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#766889-outcome-eight-rank-writer-round-trip-verified-offline) completed exact reload on all eight ranks.
Slurm recorded failure in the post-run log parser; offline verification recovered the intact rank-0 receipt and confirmed the component without changing the original result.
The first [full-layout Gloo save attempt](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#766893-outcome-ck-prewarm-path-guard-rejected-the-reviewed-scratch-root) stopped before training because its CK guard rejected the shortened scratch root.
With the corrected validator, job [`766896`](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#766896-outcome-64-rank-gloo-plan-gather-passed-save-did-not-finalize) completed the update and Gloo save-plan gather on all 64 ranks.
The save stalled before write-receipt gathering, and a rank exited with SIGKILL amid severe node memory pressure; the partial output is not restartable.
The [signed node-local writer admission candidate](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#signed-checkpoint-writer-ab-exact-launch-review) passed CPU lock checks.
Job [`769352`](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#769352-outcome-optional-kernel-telemetry-stopped-the-fixture-before-writing) stopped before writing because the fixture required an unavailable kernel telemetry file.
With optional telemetry, job [`769395`](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#769395-outcome-fixture-observers-hid-native-writer-signatures) reached the control writer but failed because the fixture hid the signatures inspected by the native writer.
Job [`769428`](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#769428-outcome-one-writer-cap-and-exact-reload-passed) verified four-versus-one writer overlap and exact reload in both eight-rank arms.
The one-writer arm reduced incremental memory pressure in this fixture, but full-layout PP1 save headroom remains unqualified.
Job [`769454`](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#769454-outcome-local-queue-passed-and-removed-manager-setup-overhead) verified exact reload and all-rank failure propagation with in-process writer results.
The local queue removed the helper processes and reduced observed setup-window pressure by about 2.7 GiB per node in the fixture.
The full-layout validator adds save-boundary measurements without introducing memory gates.
The [approved 64-rank serialized save](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#769488-observations-finite-update-pre-plan-save-failure), job `769488`, reproduced a finite, unskipped full-layout update but hit pre-Gloo RCCL metadata timeouts and wrote no shards.
It did not exercise the writer cap or in-process queue at full layout.
Distributed checkpoint/restart, portable cache reuse, and steady-state throughput remain unqualified.
Checkpoint work is deferred while the [guarded checkpoint-free timing screen](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#checkpoint-free-full-layout-timing-screen-exact-launch-review) is prepared for four full-layout updates without profiling or a portable cache.
The checkpoint-free cache seed `769788` passed one cold full-layout update and published a verified portable generation.
The [warm-start screen `769842`](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#769842-outcome-hydration-passed-no-completed-warm-start-update) verified all-rank hydration but failed before logging update 1, with optimizer-agreement timeouts and a Slurm OOM report.
The [warm repeat `769865`](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#769865-outcome-update-2-hsa-exceptions-recur-after-warm-start) excluded that node and passed update 1, but update-2 HSA exceptions recurred and the job was cancelled.
The [two-update trace `770021`](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#770021-outcome-trace-wrapper-failed-before-the-first-training-step) passed warm hydration and CK prewarm but hit a wrapper error before update 1.
The [guarded matched trace pair](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#matched-update-2-trace-corrected-control-launch-review) fixes argument binding and compares original and rebalanced pipeline placement on the same 16 hosts without checkpoint I/O or cache publication.
The rebalanced layout shrinks both PP1 chunks but adds work to PP0 and PP3, so the comparison measures the worst observed pressure across all four stages.
Rebalanced job `770931` reduced the worst observed update-1 memory pressure but still stalled and produced HSA warnings in update 2.
The [guarded PP0-relief follow-up](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#pp0-relief-one-layer-follow-up-prepared-for-cpu-verification) moves just layer 25 from PP0 to PP1 to test whether it improves the new PP0 bottleneck without moving the worst pressure back to PP1.
The [eager NCCL initialization probe](chonk-eager-nccl-init-i910bfcf936d3/experiment.toml) checks rank-device binding and exact world, pipeline, and expert all-reduces on two MI300A nodes using the signed `chunk-opt` source.
Job `771431` passed on all eight ranks, retained real node-lead `buddyinfo` snapshots from both hosts, and was `COMPLETED` in 1:37.
The process-group initialization call took 21.88–22.26 seconds across the eight ranks; no matched disabled-arm comparison was run.
The separate [allocator cap probe](chonk-allocator-cap-i910bfcf936d3/experiment.toml) checks that the signed cap helper permits a small allocation and rejects one bounded 512 MiB request with a Python allocator OOM under a 256 MiB cap.
Job `771435` passed on all four ranks and was `COMPLETED` in 1:10.
Each rank completed the 1 MiB allocation and reported `256.00 MiB allowed` when rejecting the 512 MiB request, despite 127.83 GiB reported free on its device.
Both run through the telemetry backport branch and require node-lead `buddyinfo` receipts, but do not train, checkpoint, or share compiler caches.
These probes qualify component behavior only, not full-layout memory headroom, startup speedup, or HSA fault resolution.
The [guarded eager NCCL cache seed](chonk-native-fnuz-update2-eager-seed-i910bfcf936d3/experiment.toml) runs one cold, checkpoint-free update at the full 42-layer, 64-rank, S4096/MBS2/GBS4096 geometry with the PP0-relief layout and mock data.
The previous warm generation is keyed to a different Megatron archive, so the seed uses the signed eager-init archive and can publish a new immutable generation only after the training checks pass.
It keeps the allocator cap off, signed FLA backward, per-node verified CK with private rank copies, native FNUZ, and the existing overlap and recompute settings.
The approved seed was submitted once as job `771588` on the 16 pinned `cscs` hosts.
The [frozen run](../artifacts/experiment-data/runs/chonk-native-fnuz-update2-eager-seed-i910bfcf936d3/20261201T161225Z-ae883c30/) was verified and the launch guard restored.
Slurm reported `COMPLETED` in 19:44; all 64 ranks passed, with one finite unskipped update in 878.146 s (loss 12.6859, grad norm 2.682).
The verified new generation `c8c6a9da570a0897de638e795da0a4f8bf82fd5a48939b4134a6c30c27562362` contains 419 portable Triton objects in 3,355 files and 95,575,898 logical bytes.
The previous generation's payload and manifest are unchanged.
The separately guarded [two-update warm diagnostic](chonk-native-fnuz-update2-eager-i910bfcf936d3/experiment.toml) pins the new generation, requires verified private copies from a read-only mount on all ranks, and starts training from scratch with no checkpoint, fallback, or republishing.
This removes a fully cold start from the comparison with `771029`, but different cache payloads and runtime tooling still prevent a strictly matched eager on/off comparison.
The warm diagnostic was submitted once as job `771614` on the same 16 pinned `cscs` hosts.
The [frozen run](../artifacts/experiment-data/runs/chonk-native-fnuz-update2-eager-i910bfcf936d3/20261201T164529Z-3a4fed69/) was verified and the launch guard restored.
Slurm reported `COMPLETED` in 24:03 and the rank-zero result and validator passed all 64 ranks.
Updates 1 and 2 were finite and unskipped, at 456.4969 s and 570.8224 s, with losses 12.68589 and 12.68363 and gradient norms 2.682 and 2.680.
All ranks verified the pinned cache payload, publication was disabled, and the payload and manifest checksums remained unchanged.
No HSA or OOM errors were found in the checked rank and Slurm logs; the update-2 failure did not reproduce in this run.
The result SHA-256 is `8efaf54aa442f62399308634a872aaa1b99255ecc2752bdd7c962d20298ea36c`.
This is one successful two-update diagnostic, not proof of the failure mechanism, checkpoint/restart, or steady-state throughput.
The [guarded cold two-update follow-up](chonk-native-fnuz-update2-eager-cold-i910bfcf936d3/experiment.toml) keeps the same training arguments and workload telemetry as `771614`, with eager NCCL enabled and the allocator cap unset.
It starts with private compiler caches and no shared cache mount, hydration, or publication; the pinned image and per-node verified CK build remain unchanged.
This tests whether the two-update result also holds without the portable warm cache.
The cold follow-up was submitted once as job `771621` on the same 16 pinned `cscs` hosts.
The [frozen run](../artifacts/experiment-data/runs/chonk-native-fnuz-update2-eager-cold-i910bfcf936d3/20261201T173823Z-b64ab4a2/) was verified and the launch guard restored.
Slurm reported `COMPLETED` in 29:40 and the rank-zero result and validator passed all 64 ranks.
Updates 1 and 2 were finite and unskipped, at 877.9022 s and 743.9159 s, with losses 12.68586 and 12.68366 and gradient norms 2.682 and 2.680.
The result confirmed a cold run with no selected generation or publication, and the warm payload and manifest checksums remained unchanged.
No HSA or OOM errors were found in the checked rank and Slurm logs.
The result SHA-256 is `6f9492de2f910b1d3b9194bea9e076a519975cdab1859c94038f41dcee834c84`.
The two-update pass therefore did not require portable cache hydration, but the cold and warm passes do not isolate eager NCCL as the cause or qualify steady-state throughput.
The [guarded warm 60-update performance run](chonk-native-fnuz-eager-performance-i910bfcf936d3/experiment.toml) keeps the eager PP0-relief geometry, image, workload environment, and pinned read-only cache of `771614`.
It removes the per-schedule trace and host-memory and scratch samplers, retains startup and native iteration logging, and runs without checkpointing, profiling, cold fallback, or cache publication.
It is a first performance measurement while checkpoint/restart is deferred, not throughput qualification.
The validator retains all 60 samples, reports both complete windows 11–26 and 45–60 with no trimming, and separates startup and cache evidence.
The approved performance run was submitted once as job `771648` on the same 16 pinned `cscs` hosts.
The [frozen run](../artifacts/experiment-data/runs/chonk-native-fnuz-eager-performance-i910bfcf936d3/20261201T181812Z-8710e213/) was verified and the launch guard restored.
The user stopped `771648` after update 26; Slurm recorded `CANCELLED` at 23:22:33 UTC after 5:04:14.
The retained iteration log contains 26 finite, unskipped updates, and the complete 11–26 window gives 363.62 aggregate tokens/s/GPU (median 727.68 s/update, range 549.24–813.00 s).
All 16 samples are included; this is an early-window baseline, not a completed 60-update run or a qualified throughput result.
The [guarded FC1-replay-off performance arm](chonk-native-fnuz-eager-performance-fc1-off-i910bfcf936d3/experiment.toml) requests the same warm, unprofiled 60-update workload with only `--moe-resident-fp8-fnuz-recompute-fc1` removed from the training arguments.
Per user direction it goes straight to performance without a fit run or added telemetry and keeps the same pinned read-only cache input, but effective cache hits can differ with the branch of execution.
Use the same 11–26 and 45–60 windows, report any incomplete windows separately, and compare only 11–26 against `771648` because that control was cancelled after update 26.

### Balanced random-router ROCm profile

The [balanced ROCm profile](chonk-pp-balance-rocprof-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) moves layers 4, 14, and 19 relative to random-router profile `775011`.
With layer numbering starting at one, stage 0 holds 1–4 and 19–24, stage 1 holds 5–8 and 25–30, stage 2 holds 9–13 and 31–36, and stage 3 holds 14–18 and 37–42.
Stage totals are 10/10/11/11, with the embedding on stage 0 and the LM head on stage 3.
The source, image, batch, random top-8 routing, eager RCCL and overlap policy are unchanged from the profiled reference.

Use the same pinned warm cache and FLA archive in the data root.
The launcher uses general `mi300` placement without a host list, 16 nodes with four ranks per node, and a 1:45 wall-time bound.
Use `--dependency` when necessary to avoid concurrent investigation allocations over the site budget.

```bash
uv run --locked apertus run experiments/chonk-pp-balance-rocprof-m0aa4b4f0546b-i910bfcf936d3 \
  --site "$SITE" --checkout "$MEGATRON" --data-root "$DATA_ROOT" \
  --submit --time 01:45:00 --cache-mode warm \
  --cache-generation c8c6a9da570a0897de638e795da0a4f8bf82fd5a48939b4134a6c30c27562362
```

Updates 1–2 warm up without recording, and updates 3–4 capture steady combined calls 33–40 and the optimizer update body on ranks 0, 16, 32, and 48.
The validator requires finite unskipped updates, exact cache hydration, verified CK reuse, and all four labeled ROCpd databases under `output/rocprof/`.
There is no checkpointing or cache publication.
Report allocations and per-stage PyTorch memory samples as well as seconds per update and tokens per second per GPU.
Different hosts, short warm-up, and tracing overhead limit interpretation; the captured updates do not qualify a throughput change.

Job `775360` completed its first warm-up update in 498.138 s (526.25 tokens/s/GPU).
It logged HSA exceptions on 11 PP3 ranks during update 2, before profiling started, and was cancelled.
The [batched P2P follow-up](chonk-pp-balance-batched-p2p-rocprof-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) uses the same layout, cache, and capture windows.
Use the launch command above with the new experiment directory. Keep eager RCCL and MoE expert communication overlap enabled.
The only training argument added is `--no-overlap-p2p-communication`, which selects batched pipeline transfers.

The [VPP4 memory-fit probe](chonk-vpp4-batched-p2p-fit-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) uses the same eager, batched P2P settings and physical stage totals as `775429`.
It splits PP0 into chunks of 2/3/2/3 layers and moves dense layer 3 to PP1.
Use the same warm-cache launch command with this experiment directory and `--time 02:00:00`.
The training process has a separate limit of 1 hour 50 minutes, leaving time for startup and cleanup in the allocation.
The run stops after four updates without ROCprof or checkpointing and records current allocations and cumulative PyTorch allocator peaks after each update on all 64 ranks.
This test checks fit; it is not a steady-state throughput comparison.

The [VPP4 ROCprof run](chonk-vpp4-batched-p2p-rocprof-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) uses the same VPP4 training arguments, time limits, and memory snapshots.
Use `--time 02:00:00` and the same pinned warm cache.
It captures the same update 3–4 windows and four sampled ranks as the VPP2 profile, and requires all four trace databases before reporting success.

The [VPP4 overlapped-P2P run](chonk-vpp4-overlap-p2p-lazy-nccl-fit-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) removes `--eager-nccl-init` and `--no-overlap-p2p-communication` from the VPP4 fit arguments and changes nothing else.
Pipeline sends and receives then overlap with compute instead of running as one batch with a device synchronization after each call, and NCCL communicators initialize lazily.
Use the same warm-cache launch command, `--reservation cscs`, and `--time 02:00:00`; the run has four updates, allocator snapshots, and no ROCprof.
The validator requires that rank 0 does not log eager NCCL initialization.
Two settings change together, so a failure does not identify which one caused it; the overlapped VPP2 job `775360` hit update-2 HSA exceptions with eager initialization enabled.
Job `776022` passed update 1 in 528.6 s and then hung in update 2.
PP0 ranks outside node 1 and all PP1 ranks raised `DeepEP error: timeout (dispatch CPU)` after 600 s, and node-1 ranks 5–7 later trapped in the UCCL intranode barrier, which reports as an HSA hardware exception.

The [per-stream workspace fault test](chonk-vpp4-overlap-p2p-ws-per-stream-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) repeats the `776022` workload.
Its validator gives TransformerEngine's `general_gemm` one hipBLASLt workspace per CUDA stream instead of one per device, because Megatron runs the latent FC2 GEMMs on the MoE communication stream.
It also dumps all Python stacks to the rank log when an update makes no progress for 900 s, and it requires at least two per-stream workspaces on every rank.
A passing run would support, but not prove, a workspace race; the overlapped-P2P failure has been intermittent.
Job `777066` passed update 1 in 501.4 s and failed 5.5 minutes into update 2 with HSA hardware exceptions on PP3 ranks 48, 49, and 61; ranks 48 and 49 aborted, and Slurm reported `FAILED` after 29:28.
Per-stream TE workspaces therefore did not prevent the update-2 failure; the workspace race is not established as its cause.
That run split only the `general_gemm` workspace; the resident FP8 experts use TE's separate grouped-GEMM workspace list, which stayed shared.

The [stall capture run](chonk-vpp4-overlap-p2p-stall-capture-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) repeats the `776022` workload with per-stream general and grouped TE workspaces, recorded after every update.
From update 2, each combined pipeline call refreshes a rank-private heartbeat.
After 90 s without a call, the diagnostic requests Python stacks and the NCCL flight recorder under `output/stall/`, without gdb or ptrace.
The recipe pins the flight-recorder and NCCL watchdog variables under `[execution_environment]`; the runner sets them before loading PyTorch or starting training.
These settings and any tuning table hashes are frozen in `resolved.json` and recorded per rank before training.
The PR #6 recipes pin their historical execution inputs to keep the published adapter-3 cache keys; new recipes with execution overrides or tuning inputs use a cache key that includes those inputs.
Job `777125` failed warm-cache staging before training when those variables were in `experiment.toml`.
Job `777126` stalled in update 2: 58 of 64 ranks waited in forward FP8 internode dispatch, while the four node-1 ranks were wedged in the kernel and wrote their dumps minutes late.
Slurm reported about 1 GB free on that node, and it stayed in `COMPLETING` after cancellation.
Per-stream TE workspaces were active on every rank, so shared TE workspaces do not cause the stall.
The validator now also samples memory every 2 s from start to exit into `output/stall/mem-rank-N.jsonl`, from a helper process that keeps running while the trainer is wedged.
Every rank records its `/proc` status (RSS split, pinned, locked) and KFD VRAM and queue count; local rank 0 adds node `meminfo`, job cgroup `memory.stat`, amdgpu VRAM and GTT use, `/dev/shm` and `/tmp` use, and reclaim counters.
This locates the memory that runs out in update 2, which PyTorch's allocator does not report.
Job `777304` (memory samples, `nid002922` excluded) failed the same way after 26 min 45 s.
On MI300A, GPU allocations are GTT pages in node RAM; PP0 and PP3 nodes reached 0-3 GiB available within about 20 s of update 2 starting, while host-side memory stayed flat.
After update 1, each rank held 93-103 GiB of GPU memory, of which 25-29 GiB was outside PyTorch's allocator.
The exhausted node followed the pipeline stage, not the host, so the stall is a node memory exhaustion rather than a faulty node.

The [memory relief run](chonk-vpp4-overlap-p2p-mem-relief-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) repeats `777304` with two memory reductions.
The recipe overrides `NCCL_RUNTIME_CONNECT=0` with `1` in `[execution_environment]` before RCCL initializes, without changing the historical warm cache key.
After each update it calls `torch.cuda.empty_cache()` and resets peak statistics, so the allocator returns free cached segments to node RAM and each allocator sample holds that update's peaks.
Each rank also appends PyTorch allocator, KFD VRAM and UCCL buffer sizes at every update boundary to `output/stall/mem-marks-rank-N.jsonl`.
Job `777345` stalled the same way: `NCCL_RUNTIME_CONNECT=1` had no effect because RCCL needs cuMem for lazy connection, and these nodes run kernel 6.4 (cuMem requires 6.8 or later).
Its marks showed optimizer state created in the first step (8-17 GiB per rank) and 22-25 GiB per rank of GPU memory outside PyTorch.

The [memory owner run](chonk-vpp4-overlap-p2p-mem-owners-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) repeats `777304` with PyTorch allocation history and snapshots on ranks 0, 4, 16 and 60, the RCCL ALLOC log, per-process mapping breakdowns and per-NUMA samples.
Job `777433` recorded 17.6 GiB of RCCL memory on rank 0, including 7.8 GiB of 2 MiB-aligned intra-node IPC buffers for 1,056 connections and about 7.5 GiB of inter-node P2P pools.
About 13 GiB per rank also sat idle in the UCCL dispatch/combine and post-combine stream pools, which the default stream cannot reuse.
Rank 4's NUMA node (local rank 0) filled first, because it also holds most of the node's page cache and `/dev/shm`.

The [16-channel RCCL run](chonk-vpp4-overlap-p2p-nccl16ch-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) repeats `777304` with `NCCL_MAX_NCHANNELS=16` and `NCCL_MAX_P2P_NCHANNELS=16` before the first communicator and keeps the RCCL allocation log.
Job `777489` passed all four updates and the validator checks: 471, 432, 385 and 384 s, with losses 12.6741, 12.6723, 11.8915 and 10.27562.
The batched-P2P fit `775746` took 572, 619, 670 and 635 s with matching losses, but the jobs differ in RCCL settings and P2P policy.
RCCL device memory fell from 17.6 to 8.4 GiB on rank 0; seven 512 MiB inter-node pools kept their 64-channel size.
Node memory stayed at 19 GiB available or more, but local rank 0's NUMA node still dropped to 0.1-0.5 GiB free on PP0 nodes and on nodes 13 and 15.
This is one warm 4-update run; it does not establish long-run memory stability or throughput qualification.
The [VPP2 overlapped-P2P run](chonk-vpp2-overlap-p2p-nccl16ch-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) uses the VPP2 layout of job `775429` with overlapped P2P, lazy NCCL and the 16-channel RCCL cap.
It removes `--eager-nccl-init` and `--no-overlap-p2p-communication` and records memory and stall data without ROCprof.
Job `777546` passed all four updates and the validator checks: 508, 377, 237 and 238 s, with losses 12.70497, 12.70310, 11.92197 and 10.30426.
The batched VPP2 run `775429`, which was profiled, took 560, 402, 240 and 244 s with matching losses, so overlapped P2P now fits on VPP2 but changes the settled update time only slightly.
VPP2 remains faster than VPP4 overlapped (about 238 s versus 385 s per settled update).
The [profiled VPP2 overlapped run](chonk-vpp2-ovl-nccl16-rocprof-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) uses the same ROCprof windows and ranks as `775429` but switches to overlapped P2P, lazy NCCL and the 16-channel RCCL cap.
Job `777583` passed with valid traces: 481, 366, 243 and 239 s against 560, 402, 240 and 244 s for `775429`, with matching losses.
In the profiled windows, GEMM kernel time is unchanged, while UCCL and most RCCL kernels run longer, so in steady state the overlap does not shorten a VPP2 update.
The [GEMM tuning run](chonk-vpp2-ovl-gemm-tune-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) repeats `777546` with ROCm TE's hipBLASLt tuning.
The recipe uses `[gemm_tuning]` in `record` mode with three runs and 64 candidates; each rank saves its choices to `output/te-algos/rank-N.csv`.
The image has no `hipblaslt-bench`, so TE's tuning stands in for hipBLASLt offline tuning; TE's timed calls write real output buffers, so only the CSVs are kept.
Job `777618` passed: 569, 415, 245 and 241 s against 508, 377, 237 and 238 s untuned, with losses equal to the last digit, so tuning gave no speedup.
Each rank tuned about 30 bf16 GEMM shapes (35 in all), and none kept hipBLASLt's default first candidate; ranks agreed on the winner for only 44% of shapes (median), so the candidates are nearly equal.
TE tuning does not cover the FP8 expert GEMMs, which use a separate TE kernel.
The [kernel-argument pool run](chonk-vpp2-ovl-kernarg12m-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) repeats `777546` with `HSA_KERNARG_POOL_SIZE=12582912` set before the runtime loads PyTorch and initializes HIP.
Job `777639` showed no speedup: 472, 363, 244 and 236 s.

The [GEMM-tuned run](chonk-vpp2-ovl-tuned-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) repeats `777546` with PyTorch TunableOp for torch GEMMs, including the chunked LM head, and TE hipBLASLt tuning over 1000 candidates for TE dense GEMMs.
The recipe selects both tuners in `record` mode; each rank saves its choices under `output/tunableop/` and `output/te-algos/`.
Isolated benchmarks showed 549 to 207 ms per LM-head microbatch and 1.44x on TE's dense GEMMs; the FP8 expert kernel has no tuning and is unchanged.
Job `777796` (unprofiled) was cancelled after 39 s in favour of the [profiled variant](chonk-vpp2-ovl-tuned-rocprof-m0aa4b4f0546b-i910bfcf936d3/experiment.toml), which matches profiled job `777583` and adds the same tuning.
Job `777797` passed: 1411, 825, 221 and 233 s; the first two updates include tuning.
In the rank-48 profile window the GEMM tuning cut the dense GEMM union from 2.71 to 1.24 s and the window from 8.79 to 6.43 s; the FP8 expert GEMMs (0.86 s) and EP-only waits (1.53 s) did not change.

The [batched tuned-GEMM profile](chonk-vpp2-bat-tuned-rocprof-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) repeats profiled batched job `775429` and loads the GEMM choices of job `777797` without tuning.
The [TunableOp and TE tables](inputs/gemm-tuning/777797/) contain the exact CSVs from PR #6, merged over the 64 ranks per GEMM problem.
The recipe pins both table hashes in `load-only` mode; the runner verifies and freezes the files and gives each rank its own copy under `output/tuned-gemm/`.
In the untuned profiles, batched P2P had EP-only waits of 0.61 s on the last stage against 1.53 s with overlapped P2P (GH200: 0.67 s), and a 7.0 s window against 8.8 s, but the same update times.
This run tests whether tuned GEMMs with batched P2P give a shorter window, and whether a shorter window gives shorter updates.
Job `777813` passed: 510, 384, 232 and 225 s, with losses matching `775429`.
Updates 3 and 4 average 228 s, against 227 s for tuned overlapped job `777797` and 242 s for untuned batched job `775429`.
`777813` used the default RCCL channel counts and `777797` used a 16-channel cap, so this comparison does not isolate the P2P policy.
On rank 48 the tuned dense GEMMs dropped from 2.81 to 1.28 s, but EP-only waits rose from 0.61 to 1.39 s and RCCL-only time from 1.23 to 2.73 s; the 8-call window grew from 7.24 to 8.00 s.
The last stage's waits follow the slowest peer: when its own compute gets faster, it waits longer.
Rank 0 had about 1.7 s of kernels stretched beyond 5x their own median in this window (0.2 s in `775429`), so 8-call window times vary by about 1 s without matching update times.

An interleaved-1F1B model, T = (m*v + p - 1) * t_call + T_opt with p = 4, v = 2 and m = 128, reproduces the GH200 update time (118.7 against 119.9 s); the pipeline bubble is 3/259 = 1.2% on both systems.
For these profiles, the model estimates AMD's time per combined-1F1B call at 1.94x GH200's: 1.57x from the slowest stage's compute (PP3, 11 layers and the LM head) and 1.24x from waiting for EP peers and pipeline neighbors.
The [call-variation profile](chonk-vpp2-pp3-calls-rocprof-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) repeats `777813` to find the source of that waiting.
ROCprof traces every PP3 rank (the EP group of the slowest stage) and one rank of each other stage over 16 calls, with one ROCTx range per call.
Every rank records host times and per-call intervals on the current device stream; the timer waits for the last event before reading the intervals and does not measure all-stream GPU completion.
Local rank 0 of each node samples GPU power, clocks and temperatures.
The recipe caps RCCL at 16 channels because four profiled processes share each PP3 node's RAM.
Job `777817` passed: 513, 345, 166 and 166 s, 28% faster than `777813` on the same nodes.
The jobs differ in RCCL caps, profiler ranks, and capture windows.
PP3 is now the clear bottleneck: its calls take 631 ms (median, all 16 ranks) against 425-444 ms on PP0-PP2, and 261 calls x 0.63 s fill the update.
PP3 own compute per call is unchanged (447 ms against 460 ms), its exposed P2P wait fell from 342 ms to 0, and rank 0 own compute fell from 602 to 272 ms per call.
This fits less memory pressure on PP0 (fewer RCCL buffers), which in `777813` slowed rank 0's kernels and made PP3 wait; memory was not sampled, so this is not confirmed.
Within PP3 the slowest peer per call varies (ranks 63, 59, 57, 54, 53, 58) and exceeds the median by 45 ms; peers wait 141 ms per call in EP kernels.
Per-call token counts were not recorded: this configuration dispatches through `fused_fp8_dispatch_fwd`, which the validator did not hook.
GPU clocks were 1.66-1.70 GHz on PP3 nodes at 455-478 W, against 1.70-1.79 GHz at 395-445 W elsewhere.

The [mem-bind run](chonk-vpp2-bat16-membind-m0aa4b4f0546b-i910bfcf936d3/experiment.toml) uses `--mem-bind=local` and does not run ROCprof.
It still records memory samples, allocator records, per-call events, expert token counts, per-rank NUMA maps and GPU telemetry.
Beverin's `local` policy prefers the local NUMA node but allows allocation on other nodes.
Job `777822` passed: 498, 331, 152 and 152 s, with no out-of-memory failure; `777817` (profiled on 19 ranks, unbound) took 166 s, so the 14 s gain mixes binding and removed profiling.

In TE's blockwise FP8 grouped GEMM (`te_kittens`), an output width that is not a multiple of 256 selects a 3-4x slower kernel variant: FC2 dgrad (width 1920) ran at about 135 TFLOPS against about 500 for the other expert GEMMs.
On one MI300A, zero-padding that width to 2048 gave FC2 dgrad 3.30 -> 1.05 ms and FC2 wgrad 3.74 -> 1.54 ms at 4096 tokens per expert, with bit-identical results.
Fork commit `804dfd1` (branch `experiment/amd-chonk-fc2-pad`, on `0aa4b4f`) does this in `resident_fp8.py`; its GPU unit test finds bit-identical outputs, input gradients and main gradients, and the resident qualification passes.
The fork is an unsigned reference and does not contain the GH200 workspace or stack-limit changes.
Its qualification observer infers padding from output alignment; an already-aligned FC2 width can be misclassified.
The [padded run](chonk-vpp2-fc2pad-m804dfd1abd3c-i910bfcf936d3/experiment.toml) repeats `777822` on that commit; the new archive keys a new compiler cache, so the run starts cold.
Job `777846` passed: 922, 542, 150 and 150 s (updates 1-2 compile with the cold cache), with losses matching `777822`, and published compiler-cache generation `8e09f47d5d9d0063d43223f9059fbb288d732f76259e3614b813f6707fae05e1`.
Andrés’s retained rank-63 log gives **150.0612 s** and **150.4106 s** on updates 3 and 4, or **1,744.88 tokens/s/GPU** from the total tokens divided by the total time.
Calls got 12-14 ms shorter on every stage (PP3 623 -> 611 ms), so the settled update gained 2 s instead of the 9 s estimated from isolated kernels; the expert GEMMs overlap other work in training.
Every PP3 peer received the same number of expert tokens per call (max/mean 1.00), so expert load does not cause the peer waits.
`--mem-bind local` gave the memory policy `prefer:0` in `numa_maps`, not a strict bind, so memory can still spill; NUMA node 0 of the PP0 nodes dropped to 0.8-2.8 GiB free, while PP1 and PP2 kept 11-28 GiB.
The [profiled padded run](chonk-vpp2-fc2pad-calls-rocprof-m804dfd1abd3c-i910bfcf936d3/experiment.toml) repeats `777846` from its warm cache with the ROCprof setup of `777817` (every PP3 rank plus one rank per other stage, per-call ranges over 16 calls).
Job `777860` passed: 515, 342, 161 and 161 s, against 166 s for the unpadded profiled run `777817`; losses match.
No FP8 expert GEMM uses the slow kernel variant now, and the FP8 kernel time on rank 48 fell from 4.63 to 3.62 s per 16 calls.
PP3 own compute per call fell from 447 to 426 ms, but PP3 peers now wait 171 ms per call in EP kernels instead of 141 ms, so most of the saving became EP waiting.
The slowest PP3 peer exceeds the median by 39 ms per call and changes from call to call; own compute does not correlate with received tokens (0.03).
On rank 48 the UCCL dispatch and combine kernels are active 257 ms per call, which makes the expert all-to-all the next largest item on PP3 after compute.
These four-update runs use forced random routing with no balancing loss; they do not replace the normal-routing AMD throughput baseline.

The [cold reproduction of `777846`](chonk-vpp2-fc2pad-repro-777846-m804dfd1abd3c-i910bfcf936d3/experiment.toml) uses the original Megatron commit, image, training arguments and GEMM tables on the same 16 recorded hosts.
It uses a single `[environment]` table and starts without restoring a shared compiler cache.
As a cold `cache_probe`, it publishes a generation after validation under a separate adapter-4 key that includes the environment and GEMM table hashes.
It does not reuse or overwrite the historical cache generation.
Report cold updates 1–2 separately and compare updates 3 and 4 individually against 150 s (about 1,748 tokens/s/GPU).
Job `789668` passed on the original 16-host set at 150.39 and 149.69 s for updates 3 and 4, reproducing the target for this forced-random-router workload.
The cold log reported 907.12 s for update 1 and a 534.18 s mean through update 2, implying 161.23 s for update 2 alone because Megatron does not reset its first interval.
The run published generation `46facc48be5c668ecc7c124a580e2e9810776c100b97304ab28d8e919b4a189e` under its adapter-4 key.
This is not normal-routing throughput qualification, and warm reuse was not tested.

The [quiet normal-routing measurement](chonk-vpp2-fc2pad-quiet-perf-m804dfd1abd3c-i910bfcf936d3/experiment.toml) uses the same padded source with the established AMD layout and 60 updates.
It pins a verified import of `789668`'s cache payload in the quiet recipe's own namespace and uses the standard read-only warm-cache path.
Job `789757` verified private hydration on all 64 ranks but failed before training when PyTorch in the CK prewarm worker encountered `TORCH_LOGS=""`.
The corrected first repetition, job `789768`, left `TORCH_LOGS` unset and verified the pinned warm cache on all 64 ranks.
The user cancelled it after update 26, having recorded the full 11–26 window: **1,670.85 tokens/s/GPU**, mean 156.89 s/update, median 156.86 s, and range 155.53–158.31 s.
All 16 window samples were retained; updates 45–60 and a second repetition were not measured, and the 60-update validator did not run.

#### Stock unbatched pipeline P2P

The [stock unbatched P2P screen](chonk-vpp2-fc2pad-unbatched-m804dfd1abd3c-i910bfcf936d3/experiment.toml) targeted update 26 on the same workload, warm generation, and ordered host placement without `--no-overlap-p2p-communication`.
That selects individual sends and receives and enables pipeline overlap; it does not isolate batching.
Job `790184` completed seven finite, unskipped updates before Slurm reported two OOM kills and marked tasks 44–47 on `nid002964` out of memory.
The [failure record and partial samples](../artifacts/investigations/chonk-async-p2p/UNBATCHED-789768.md#outcome) show 3.20% longer update time across updates 3–7 than `789768`, but no samples in the planned 11–26 window.
The batched policy remains in place; the candidate did not qualify and was not retried.

The [stream-wait-only smoke](chonk-vpp2-fc2pad-stream-wait-mac1d1ec701d2-i910bfcf936d3/experiment.toml) uses signed `ac1d1ec`, image 910, and the same full-geometry normal-routing workload for four updates.
It keeps batched posting and `Work.wait()` and skips only the device-wide fence for nonempty batches.
It uses private cold compiler caches without publication and is a single-arm training smoke, not a parity or throughput comparison.
Job `798461` completed `0:0` in 27m27s, with four finite unskipped updates and all 64 rank receipts.
Updates 3 and 4 took 163.90 s and 161.74 s respectively (1,599.44 and 1,620.73 tokens/s/GPU); these cold smoke samples do not establish a speedup or regression against `789768`.

The [full-geometry parity control](chonk-vpp2-fc2pad-p2p-parity-mac1d1ec701d2-i910bfcf936d3/experiment.toml) and its candidate use the same signed source and frozen inputs, differing only by the appended stream-wait flag.
The paired validator checks sampled initialization, finalized pre-clip FP32 main gradients, updated weights, and per-rank delayed-wgrad completion on all 64 ranks.
Both four-update arms are for numerical evidence only; an uninstrumented warm comparison is a separate qualification.
The stock control `798950` passed all 64 receipts, but candidate `799141` logged three finite updates before Slurm reported an OOM kill on `nid002964`.
The candidate left no final numerical receipts, so parity is unresolved and throughput qualification for the flag remains blocked.

The [Primus 26.8 timing recipe](chonk-vpp2-fc2pad-quiet-perf-m07e5bd2a4001-ic6430be1510f/experiment.toml) preserves the `789768` stock-batched workload and selects the published Apertus-2 image from job `798635`.
An image-only comparison uses the same signed FC2 source on both images; the historical unsigned job is not a launch input.
The signed-source validator and verified Primus warm generation are ready for the first standalone timing run; the exact launch still requires approval.
Begin qualification with the [RCCL P2P ablation](apertus2-primus268-rccl-p2p-ic6430be1510f/experiment.toml), which compares the image default `NCCL_P2P_DISABLE=1` with explicit `0` in matched one- and two-node microbenchmarks.
Jobs `800985` and `800986` passed all 18 steps apiece; enabling GPU IPC improved 64 MiB all-reduce bus bandwidth by 111.7% and 56.6%, respectively, but did not improve every collective.
Follow with the [GPU component gates](apertus2-primus268-components-ic6430be1510f/experiment.toml) and matched Chonk checks before using the refreshed image for performance qualification.
The [isolated attention diagnostic](apertus2-primus268-attention-ic6430be1510f/experiment.toml) follows the bundled stack timeout and retains its numerical case and deadline while exposing cold JIT progress and forward/backward completion.
Job `801000` passed isolated AITER forward and all three gradient checks in 7m48s with private cold builds; it is not a Chonk throughput result.
The [matched full Chonk numerics pair](chonk-vpp2-fc2pad-image-parity-m07e5bd2a4001/experiment.toml) then compares image 910 and the published Primus 26.8 app on the same signed FC2 source and stock batching.
Jobs `801030` (image 910) and `801047` (Primus 26.8) each finished four finite, unskipped updates and validated all 64 rank receipts, but the [frozen image comparison](../artifacts/primus268-qualification/runs/chonk-vpp2-fc2pad-image-parity-m07e5bd2a4001/image-parity-801030-vs-801047.json) failed.
All 31,088 sampled initialization tensors matched exactly, scalar and delayed-wgrad checks passed, and the first tolerance failures appeared at update 2.
There were 197 pre-clip FP32 main-gradient failures and 1,760 post-update weight failures; all failed weight samples were from KDA `A_log` and `gate_out_proj.bias`.
Update-1 gradients already differed within tolerance before the first optimizer update, so this does not isolate the optimizer epsilon or any transport change.
The user deferred root-cause analysis to measure performance first; the failed parity verdict, image 910, and the EDF remain unchanged.
The [warm benchmark plan](../artifacts/investigations/chonk-primus268-image-ab/README.md#performance-investigation-before-the-parity-follow-up) starts with standalone Primus 26.8 and keeps P2P enabled; a matched image comparison requires separate warm controls and repeats.
The [Chonk optimization backlog](CHONK-OPTIMIZATIONS.md) takes the completed warm job `801165` as its standalone reference.
Its first investigation [re-analyzes RMSNorm dispatches](CHONK-OPTIMIZATIONS.md#1-width-3584-rmsnorm) from the older Primus-based image 910 and folds the follow-up into the stage/EP profile.
The [layer-37 warm screen](chonk-vpp2-layer37-warm26-primus268/experiment.toml) moves layer 37 into PP2's second chunk on the historical forced-balanced VPP2 placement, keeping the head on PP3.
Per user direction this is a direct, unprofiled 26-update screen against the verified Primus warm cache with fixed-seed forced-balanced routing, not a layout-only comparison against normal-routing `801165`.
The user approved the [frozen launch](../artifacts/primus268-qualification/runs/chonk-vpp2-layer37-warm26-primus268/20261214T132154Z-195044c9/review.json), submitted once as job `805957` on the clear pinned hosts at 13:23 UTC on 2026-12-14.
Job `805957` completed at 14:34 UTC with all 26 finite, unskipped updates, 64 rank and exact warm-cache receipts, 16 passed CK prewarms, and 16 completed node cleanups.
The [verified samples](../artifacts/primus268-qualification/runs/chonk-vpp2-layer37-warm26-primus268/20261214T132154Z-195044c9/output/checks.json) retain all updates; the declared **11–26** window averaged **1,873.87 tokens/s/GPU** (**139.894 s/update**, range **139.487–140.160 s**).
The `805957` measurement alone did not establish a layout speedup, a 60-update qualification, or parity.
The [forced-balanced `801165` layout control](chonk-vpp2-801165-layout-forced-warm26-primus268/experiment.toml) changes only the layout argument from job `805957`, restoring the exact `8/11/12/11` placement from `801165`.
The approved [control](../artifacts/primus268-qualification/runs/chonk-vpp2-801165-layout-forced-warm26-primus268/20261214T135239Z-ac5e45cf/review.json) started as Slurm `806022` at 14:42 UTC on 2026-12-14 for a sequential warm comparison over updates **11–26**.
Job `806022` completed at 16:00 UTC with 26 finite, unskipped updates, 64 rank and exact warm-cache receipts, 16 passed CK prewarms, and 16 completed node cleanups.
The [verified control samples](../artifacts/primus268-qualification/runs/chonk-vpp2-801165-layout-forced-warm26-primus268/20261214T135239Z-ac5e45cf/output/checks.json) averaged **1,678.19 tokens/s/GPU** (**156.206 s/update**) over **11–26**.
The `10/10/12/10` layout delivered **11.66% higher throughput** and **10.44% less mean update time** than `8/11/12/11` in this matched forced-balanced screen.
The pair isolates the overall placement, not layer 37 alone, and is not a repeated result or a change to defaults.

#### UCCL EP16 runtime tuning

The [SM-count component screen](chonk-uccl-ep16-sms-primus268/experiment.toml) runs `20 → 16 → 24 → 20`, in fresh 16-rank CXI steps, on the same four exclusive MI300A nodes.
It checks all four normal-throughput communication legs with a fixed balanced latent-1792 fixture before collecting 32 mixed-sequence completion samples and eight separate per-leg diagnostic samples.
The offline verifier requires all 16 native receipts and CXI initialization logs for every trial, preserves per-sample worst-rank completion times, and uses the repeated stock medians to screen for drift.
This is a communication-only component benchmark, not native training throughput or proof of overlap with GEMMs.
Slurm `806002` completed on 2026-12-14 at 14:15 UTC on published Primus 26.8 image `c6430be1510f…`, using four nodes disjoint from the pinned Chonk hosts.
The [verified results](../artifacts/primus268-qualification/runs/chonk-uccl-ep16-sms-primus268/20261214T140631Z-51874030/ep-tuning-verification.json) include all 64 native and CXI receipts and retain all mixed and per-leg diagnostic samples.

| Trial | Worst-rank mixed median (ms) | p90 (ms) |
|---|---:|---:|
| 20 SMs before | 25.647 | 25.786 |
| 16 SMs | 31.496 | 31.663 |
| 24 SMs | 22.105 | 22.233 |
| 20 SMs after | 25.481 | 25.621 |

The 24-SM median was **13.53% lower** than the mean of the stock medians, against **0.165 ms** of stock drift, and all four leg diagnostics improved.
The [chunk screen](chonk-uccl-ep16-chunks-primus268/experiment.toml) holds all six trials at 24 SMs, with the default tuples as the two brackets.
Slurm `806007` completed on 2026-12-14 at 14:22 UTC, and the [verifier](../artifacts/primus268-qualification/runs/chonk-uccl-ep16-chunks-primus268/20261214T141736Z-ddf63c5b/ep-tuning-verification.json) accepted all 96 native correctness/teardown receipts and 96 CXI logs.

| Trial at 24 SMs | Worst-rank mixed median (ms) | p90 (ms) |
|---|---:|---:|
| Default tuples before | 22.198 | 22.314 |
| Dispatch chunk 14 | 22.184 | 22.288 |
| Combine chunk 22 | 22.394 | 22.675 |
| Dispatch chunk 28 | 22.207 | 22.355 |
| Combine chunk 6 | 22.480 | 22.645 |
| Default tuples after | 22.155 | 22.281 |

No chunk override beat the faster default bracket, even before applying the **0.043 ms** drift margin.
The two default-tuple medians averaged **22.176 ms**, within **0.32%** of the Stage 1 24-SM result.
Keep the stock tuples; 24 SMs is the only component-screen candidate for a matched Chonk comparison against stock 20 SMs under training overlap.
The [24-SM training recipe](chonk-vpp2-uccl-ep24-warm26-primus268/experiment.toml) uses the faster `10/10/12/10` placement and appends only `--moe-deepep-num-sms 24` to the workload from stock job `805957`.
The separately approved [follow-up](../artifacts/primus268-qualification/runs/chonk-vpp2-uccl-ep24-warm26-primus268/20261214T160300Z-1102ee34/review.json) started as Slurm `806167` at 16:10 UTC on 2026-12-14 on the same 16 hosts.
Slurm `806167` completed at 17:20:52 UTC with all 26 finite, unskipped updates, 64 rank, warm-cache and CXI receipts, 16 passed CK prewarms, and 16 completed node cleanups.
The [verified samples](../artifacts/primus268-qualification/runs/chonk-vpp2-uccl-ep24-warm26-primus268/20261214T160300Z-1102ee34/output/checks.json) retain every update; the declared **11–26** window measured **1,913.94 tokens/s/GPU** (**136.966 s/update**, range **136.253–138.900 s**).
With both UCCL chunk tuples unchanged, 24 SMs gave **2.14% higher training throughput** and saved **2.929 s/update** versus the 20-SM reference `805957` (**1,873.87 tokens/s/GPU**, **139.894 s/update**).
Every 24-SM update in the comparison window was faster than the fastest 20-SM update.
This is the highest verified MI300A Chonk throughput in this ledger and selects 24 SMs for the diagnostic; one matched pair does not establish repeatability, numerical parity, or a production default.
The 11–26 rate is **9.69% higher** than Andrés’s `777846` rate over updates 3–4 and **87.54%** of his logged GH200 `5530059` rate on update 3.
These are comparisons of recorded rates, not matched speedups; the timing windows, settings, and (on GH200) profiling differ.

#### Allocation energy

Read-only `sacct` on Beverin and Daint returned the following `ConsumedEnergyRaw` data for 16-node, 64-accelerator allocations.
Both clusters report `AcctGatherEnergyType=acct_gather_energy/pm_counters`, which reads the node energy counter.
Use the allocation total once; the matching `.extern` value and other overlapping steps are not additional energy.
Divide the measured joules by the completed updates times 16,777,216 tokens per update.

| Platform | Job | Allocation UTC | Updates | `ConsumedEnergyRaw` (J) | J/token |
|---|---|---|---:|---:|---:|
| GH200 | `5530059` | 2026-12-04 09:53:05–10:16:38 | 4 | 27,988,626 | 0.4171 |
| MI300A | `777846` | 2026-12-04 23:12:31–23:41:26 | 4 | 42,088,210 | 0.6272 |
| MI300A | `805957` | 2026-12-14 13:23:23–14:34:38 | 26 | 150,492,450 | 0.3450 |
| MI300A | `806167` | 2026-12-14 16:10:55–17:20:52 | 26 | 149,046,159 | 0.3417 |
| MI300A | `801165` | 2026-12-11 13:00:14–15:47:34 | 60 | 352,346,858 | 0.3500 |

Job `806167` used **0.96% less recorded allocation energy** than `805957` for equal completed tokens in this single matched pair.
The four-update GH200 and MI300A allocations are historical records, not an efficiency ranking.
Daint’s retained allocation record for `5530059` shows `OverSubscribe=NO` and all node CPUs and GPUs allocated.
The GH200 run was profiled and the MI300A run was not; startup also differed.
Daint reported **26,050,590 J (0.3882 J/token)** for the 16-node training step `5530059.1` (09:53:33–10:16:38 UTC).
That step excludes the separate dataset build but includes training startup and profiling.
Beverin reported **41,997,861 J (0.6258 J/token)** for `777846.0` (23:12:35–23:41:26 UTC), whose boundaries differ from the Daint step.
Keep the step and allocation rows separate; neither gives a matched steady-state measurement.
Daint returned blank energy for both the allocation and 16-node step of failed job `5532088` and completed reproduction `5532525`.
Their `.batch` readings cover only one node and cannot fill those gaps.
These numbers include startup and teardown; they are not estimates for update 3 or the 11–26 window.
For a startup-excluded result, use repeated, matched, unprofiled runs on 16 exclusive nodes per platform.
Record one timestamped cumulative node-energy series per node for the same meter boundary on both systems.
Subtract the cumulative reading at the end of update 10 from the reading at the end of update 26 on each node, then sum those differences and divide by **268,435,456 tokens**.
Verify clock alignment, coverage at both boundaries, and monotonic counters before computing the result.
Report startup and full-allocation energy separately instead of subtracting estimated startup watts.

#### Bounded stage and expert-parallel profile

This diagnostic used the `10/10/12/10` layout and 24 SMs selected by the unprofiled comparison.
It retains the exact signed source and FLA archive, Primus 26.8 image, fixed-seed forced-balanced routing, default UCCL chunk tuples, and read-only warm generation from `806167`.
The plan uses the same 16 pinned nodes and a **1 h 45 min** allocation with a **90 min** child budget.
Updates 1–2 have no active trace capture.
On updates 3 and 4, ROCprof captures calls **33–48** and a separate optimizer region on ranks **0, 16, 32, and 48–63**.
The PP3 sample covers its full EP16 group; the other stages have one sampled rank each.
The validator requires all nested call ranges, nonempty kernel traces, the logged SM count, and the ordinary finite-update, CK, warm-cache, component, and rank receipts.
It does not calculate a throughput window, enable extra call timers, write checkpoints, or publish caches.
The approved [exact launch](../artifacts/primus268-qualification/runs/chonk-vpp2-stage-ep-rocprof-primus268/20261215T082944Z-dfaa0ad5/review.json) started as Slurm `807235` on 2026-12-15 at 08:39 UTC.
It completed at 09:01:20 UTC with exit code `0:0`, all four finite and unskipped updates, 64 warm-cache and rank receipts, 16 CK prewarms, and 16 completed node cleanups.
The [validator](../artifacts/primus268-qualification/runs/chonk-vpp2-stage-ep-rocprof-primus268/20261215T082944Z-dfaa0ad5/output/checks.json) passed all 19 nonempty ROCpd databases, 76 outer window receipts, and 608 nested call ranges.

The [first-pass reduction](../artifacts/primus268-qualification/runs/chonk-vpp2-stage-ep-rocprof-primus268/20261215T082944Z-dfaa0ad5/stage-ep-first-pass.json) clips GPU dispatches to each rank's ROCTx steady window and counts overlapping intervals once per kernel family.
The table reports medians across rank-update samples, not GPU-complete call times or a measured critical path.

| Stage | Rank-update samples | Median host call (ms) | UCCL kernel union per 16 calls (s) | UCCL with no other recorded kernel per 16 calls (s) |
|---|---:|---:|---:|---:|
| PP0 | 2 | 355 | 1.81 | 0.69 |
| PP1 | 2 | 424 | 2.17 | 1.36 |
| PP2 | 2 | 534 | 2.85 | 1.95 |
| PP3 | 32 | 589 | 3.90 | 2.30 |

Across PP3 rank-update samples, UCCL occupied **3.19–4.62 s** per 16-call window; overlap with named GEMMs was a median **23%** of UCCL-active time.
The PP3 `notify_dispatch` union ranged **0.42–1.26 s**, and `cached_notify` ranged **0.72–1.52 s**.
Time in these kernels is neither wire time nor proof of late peers, and the reduction does not align absolute clocks across nodes.
General TE RMSNorm took **1.14–1.69%** of the sampled rank-local windows across all stages.
The capture did not isolate LM-head or replay sites from other work that used the same kernels.
#### Bounded EP, LM-head, and replay attribution

The [follow-up recipe](chonk-vpp2-stage-ep-rocprof-primus268/experiment.toml) keeps the same image, source, warm cache, hosts, workload, and capture windows as `807235`.
Only the selected 19 ranks add operator markers, and only inside calls 33–48 of updates 3 and 4.
The separate optimizer windows stay unchanged.
No new GPU events, waits, or fences are added.
The approved [exact launch](../artifacts/primus268-qualification/runs/chonk-vpp2-stage-ep-rocprof-primus268/20261215T094136Z-d0109a40/review.json) started as Slurm `807312` on 2026-12-15 at 09:58:10 UTC.
It completed at 10:22:09 UTC with exit code `0:0`, four finite unskipped updates, 64 warm-cache and rank receipts, and 16 node cleanups.
The [validator](../artifacts/primus268-qualification/runs/chonk-vpp2-stage-ep-rocprof-primus268/20261215T094136Z-d0109a40/output/checks.json) passed all 19 ROCpd databases, 76 outer windows, and **201,808 operator marks**.
The receipts contain **3,024 marks each** for FC2 forward, input gradient, and delayed weight gradient, plus **256 each** for language-model-head forward and backward.
These are operator invocation counts, not kernel launch counts or throughput.

Use the four EP legs, the layout and Buffer scopes, and the existing HIP event records and waits to separate local producer readiness, submission, queue delay, and progress after launch.
Match PP3 peers by update and the forward/backward virtual microbatch identities.
Use rank-local elapsed times and event dependencies; do not infer inter-node arrival order without a validated common clock.
If the traces cannot separate late peers from in-kernel progress, report that limit instead of treating kernel duration as wire time.

Separate the head projection and backward GEMMs from the native cross-entropy forward, loss replay, and loss gradient.
Report expert FC1 replay, post-combine replay, shared expert, layernorm, attention/KDA replay, and delayed expert wgrad separately.
Keep the expert GEMMs, dense MLP, attention, KDA backward, and optimizer visible when ranking opportunities.
Associate HIP launch and GPU dispatch via ROCpd stack links; do not use zero correlation IDs or the innermost kernel label as a substitute.
Keep unmatched work visible, count overlapping GPU intervals once within each category, and do not report profile rates as throughput.

The [operator reduction](../artifacts/primus268-qualification/runs/chonk-vpp2-stage-ep-rocprof-primus268/20261215T094136Z-d0109a40/operator-reduction.json) gives these median GPU interval unions over the **32 PP3 rank-update samples**:

| Activity | Median per 16-call window |
|---|---:|
| UCCL EP kernels | 3.712 s |
| Language-model head, forward and backward together | 1.924 s |
| Language-model head, backward including loss replay | 1.506 s |
| Non-head named dense GEMMs | 1.304 s |
| Native expert GEMMs, including FC1 replay | 1.203 s |
| All marked replay, excluding language-model-head replay | 0.710 s |
| FC1 replay GEMM | 0.221 s |
| Post-combine replay | 0.072 s |
| FC2 forward GEMM | 0.104 s |
| FC2 input-gradient GEMM | 0.112 s |
| FC2 weight-gradient GEMM | 0.132 s |

The [detailed reduction](../artifacts/primus268-qualification/runs/chonk-vpp2-stage-ep-rocprof-primus268/20261215T094136Z-d0109a40/operator-reduction-detail.json) links GPU dispatches to the head scopes through the HIP launch stack, then checks each GEMM's symbol, launch grid, and ordering against the frozen head loops.
All **256 forward** and **256 backward** head invocations matched the expected GEMM sequence: 16 projection GEMMs for forward and 16 groups of projection replay, dgrad, and 25 wgrad tiles for backward.
The forward projection accounts for **0.233 s** of the **0.419 s** forward head union.
The backward union includes **0.231 s** for logits projection replay, **0.346 s** for the hidden-state input gradient, **0.276 s** for vocabulary-tiled weight-gradient GEMMs, **0.238 s** for cross-entropy replay, and **0.109 s** for the loss gradient.
The weight-gradient value covers GEMMs only, not the FP32 tile adds.

PP3 had **0.231 s** of marked KDA backward and **0.044 s** of named global-attention backward kernels.
Outside the head, KDA QKV and KDA core replay contributed **0.174 s** and **0.090 s**, and shared-expert replay contributed **0.094 s**.
The separate optimizer window had **0.602 s** median GPU activity on PP3.
**1.981 s** of the steady-window GPU activity lacked a direct operator scope, including some recognizable families; this is not idle time.
These unions overlap; they do not measure exposed update time.

Of the PP3 EP kernel union, a median **2.245 s** had no other recorded GPU kernel active, and **0.887 s** overlapped named GEMMs.
No scoped head kernel overlapped EP in the 32 sampled windows.
The signed schedule runs head backward before the paired decoder layers, and head forward after them.
Forward `notify_dispatch` typically starts near host launch return (median **0.001 ms** across rank-update medians), while the kernel itself takes **10.873 ms** on that basis.
The forward notification queue gap is not always negligible: the median rank-window p90 is **9.680 ms**.
Cached backward payload dispatch has a **11.196 ms** median launch-return-to-start gap and an **8.611 ms** median kernel duration.
These measurements separate local queue delay from in-kernel activity but do not identify remote peer readiness, device protocol work, or wire time.
Of the 2,560 forward-dispatch consumer waits, 2,482 could be paired to an earlier record on the specified source queue; other EP legs had lower pairing coverage.

The next isolated compute comparison should use the chunked head's exact 512-token BF16 backward, beginning with its long-reduction input-gradient GEMM.
Compare with the already pinned TunableOp choice; the shape is not untuned.
Hold chunk size, loss semantics, memory peak, FC2 padding, replay policy, and EP configuration fixed.
This profile does not authorize a new GPU job or a training speedup claim.

The [hipBLASLt support probe](chonk-lm-head-streamk-support-primus268/experiment.toml) queries baseline `76348` and Stream-K candidate `84216` for BF16 NN `M=3584, N=512, K=200064` in the pinned Primus 26.8 image.
It checks the returned algorithm and kernel identities and compares required workspace with the actual Torch cap, which the TunableOp wrapper requires the workspace to be strictly below.
The probe does not launch a GEMM or allocate input or output matrices.
The [approved frozen command](../artifacts/primus268-qualification/runs/chonk-lm-head-streamk-support-primus268/20261215T110806Z-5cd4df56/review.json) ran as step `807222.1` on one MI300A (`nid002772`), completing in 14 seconds with exit `0:0` and a passing rank receipt.
The [support receipt](../artifacts/primus268-qualification/runs/chonk-lm-head-streamk-support-primus268/20261215T110806Z-5cd4df56/output/0/hipblaslt-support.json) confirms hipBLASLt 1.4.1 (`39d8d603`) returned one exact result and support status `0` for each ID.
The baseline resolves to `_SK0_` and the candidate resolves to `_SK3_`; each reports **29,360,128 bytes (28 MiB)** of required workspace, below the **83,886,080-byte (80 MiB)** Torch cap.
This establishes descriptor support, not GEMM correctness, speed, or measured peak allocation.

The [one-MI300A benchmark](chonk-lm-head-streamk-benchmark-primus268/experiment.toml) runs both exact algorithm IDs on the same seeded BF16 buffers, stream, and 80 MiB workspace allocation.
It checks both outputs against a full FP32 reference and records Torch allocator peaks separately from 12 counterbalanced timing pairs of eight GEMMs per arm.
HIP free-memory readings are endpoints, not a measure of transient native allocation peaks.
The [approved frozen command](../artifacts/primus268-qualification/runs/chonk-lm-head-streamk-benchmark-primus268/20261215T111529Z-1042cc9f/review.json) ran as `807222.2` on `nid002772` and completed in 17 seconds with exit `0:0` and a passing rank receipt.
The [benchmark receipt](../artifacts/primus268-qualification/runs/chonk-lm-head-streamk-benchmark-primus268/20261215T111529Z-1042cc9f/output/0/hipblaslt-benchmark.json) retains all 24 timing samples.
Median time per GEMM was **1.9448 ms** for `76348` (range 1.9337–1.9690 ms) and **1.9613 ms** for `84216` (range 1.9488–1.9789 ms).
Stream-K was slower in **12 of 12 pairs** (median paired baseline/candidate ratio **0.9930×**).
Both arms passed the FP32 reference check before and after timing, with relative L2 error **0.001659** and zero elements outside tolerance.
Neither arm increased the Torch allocator peak above its pre-launch level, and both used the same 28 MiB required workspace.
Keep `76348`; do not spend a Chonk training allocation on `84216` based on this result.

##### Offline LM-head weight-gradient breakdown

The [offline reducer](validation/chonk_head_wgrad_reduce.py) used the retained `807312` ROCpd databases read-only.
It matched 256 backward calls across 32 PP3 rank/update windows (16 ranks, updates 3 and 4), with eight head backward calls per 16-call window.
Every backward call had 16 token chunks, each with 24 full vocabulary tiles of 8,192 rows and one tail of 3,456 rows.
The launch stack, kernel symbol, and grid matched every BF16 tile GEMM to its following FP32 in-place add on the same GPU queue.
The GEMM union agrees with the previous reduction in all 32 windows.

| Activity | Launches per PP3 window | Median GPU union per window |
|---|---:|---:|
| Tile GEMMs | 3,200 | 276.379 ms |
| FP32 tile adds, including BF16 input conversion | 3,200 | 288.119 ms |
| GEMMs + adds | 6,400 | 563.341 ms |
| FP32 accumulator zero-fill | 16 | 6.476 ms |
| Final FP32-to-BF16 gradient cast | 16 | 10.586 ms |
| All of the above | 6,432 | 580.352 ms |

The median within-window add share of the GEMM-plus-add union was **51.17%**.
Full-tile medians were **84.96 µs** for the GEMM and **92.54 µs** for the add (medians of rank-window medians).
The median sum of positive gaps was **1.22 µs** from GEMM to add and **2.64 µs** from add to the next GEMM within a chunk; the largest add-to-GEMM gap sum in one window was **4.19 ms**.
Small reported timestamp overlaps on the same queue are not concurrency evidence; use interval unions, not the sum of independently reduced medians.
These are pre-saved-CE profile measurements, not time exposed on the update critical path.

The [reduction receipt](../artifacts/primus268-qualification/runs/chonk-vpp2-stage-ep-rocprof-primus268/20261215T094136Z-d0109a40/head-wgrad-reduction.json) retains every rank window and backward-call subtotal.
To reproduce it, use a Python 3.11 or newer interpreter with SQLite support:

```bash
run=artifacts/primus268-qualification/runs/chonk-vpp2-stage-ep-rocprof-primus268/20261215T094136Z-d0109a40
python3.11 experiments/validation/chonk_head_wgrad_reduce.py "$run" "$run/head-wgrad-reduction-repeat.json"
```

A custom epilogue could preserve BF16 partial rounding while removing the staged tile.
The [selected first experiment](CHONK-OPTIMIZATIONS.md#fused-lm-head-weight-gradient-plan) instead tests direct FP32 GEMM accumulation: it deliberately removes that rounding point and checks the result against independent references.
The next measurement would be a separate whole-head component comparison, with gradient checks and peak memory, not a training launch.

The [descriptor-only FP32 wgrad probe](chonk-lm-head-fp32-wgrad-support-primus268/experiment.toml) ran as approved step `807222.6` on one MI300A.
It completed in 21 s with `0:0` and a passing rank record.
The [support receipt](../artifacts/primus268-qualification/runs/chonk-lm-head-fp32-wgrad-support-primus268/20261215T152721Z-1fda146f/output/0/hipblaslt-wgrad-support.json) records hipBLASLt `1.4.1` (`39d8d603`) and eight eligible BF16-input/FP32-output algorithms for each of `N=8192` and `N=3456` at the exact stride and `beta=1`.
All 16 report **zero workspace** under the 80 MiB Torch budget.
The first-ranked IDs are `95986` and `96164`, not measured winners.
The query did not launch GEMMs or establish in-place C/D aliasing, numerical accuracy, peak allocation, or timing.
The approved [in-place correctness probe](chonk-lm-head-fp32-wgrad-alias-primus268/experiment.toml), step `807222.7`, completed in 21 s with `0:0` and a passing rank record.
All 16 candidates passed both accumulator cases on a non-default Torch stream: **32 checks and 512 GEMMs**, with no out-of-tolerance FP32 or FP64 spot values and no guard-row changes.
The largest absolute errors across these fixtures were **7.63e-6** against the tiled FP32 reference and **2.81e-6** against the FP64 spot reference; the BF16-partial expression reached **3.61e-2** and **1.89e-2**, respectively.
The [alias receipt](../artifacts/primus268-qualification/runs/chonk-lm-head-fp32-wgrad-alias-primus268/20261215T153336Z-a415d4ef/output/0/wgrad-alias-checks.json) records the final BF16 casts and all per-candidate checks.
This was a correctness probe, not a performance or peak-memory result.

The approved [tile and full-head benchmark](chonk-lm-head-fp32-wgrad-benchmark-primus268/experiment.toml) started as step `807222.8`.
It screens the 16 qualified tile IDs before comparing both full heads with saved CE statistics enabled and the pinned TunableOp inputs.
The [frozen review](../artifacts/primus268-qualification/runs/chonk-lm-head-fp32-wgrad-benchmark-primus268/20261215T154857Z-00432895/review.json) records the benchmark-only change, inputs, and receipt paths.

Step `807222.8` completed in **84 s** with `0:0`, a passing rank-zero result, and completed cleanup.
The [benchmark receipt](../artifacts/primus268-qualification/runs/chonk-lm-head-fp32-wgrad-benchmark-primus268/20261215T154857Z-00432895/output/wgrad-head-benchmark.json) and its journal retain all **128 tile** and **24 full-head** timing samples.
The tile screen selected hipBLASLt `95991` at 8,192 vocabulary rows (**4.72%** lower paired median GPU time, **3/4** wins) and `96167` for the 3,456-row tail (**8.73%**, **4/4** wins).
These tile results measured batches of eight calls and do not predict full-head savings.

| Whole-head metric | GEMM + add | In-place FP32 GEMM | Paired median time reduction | Faster pairs |
|---|---:|---:|---:|---:|
| GPU event median | 196.000 ms | 193.885 ms | 0.80% | 11/12 |
| Synchronized wall median | 196.037 ms | 193.918 ms | 0.80% | 11/12 |

The loss and input gradient were bitwise equal; weight-gradient relative L2 error was **0.001187** against the existing BF16-partial path and passed the frozen limit.
Both arms had the same **4,362,207,232-byte (4.063 GiB)** incremental Torch peak, the same reservation and HIP free-memory endpoints, and no new compiled graphs during measurement.
The selected algorithms reported zero workspace; the HIP endpoints do not measure a native transient peak.
The benchmark passed, but the candidate did not meet the predeclared **3%** whole-head advance gate.
Keep the existing wgrad path as the default; the component result alone did not justify Megatron integration or a 16-node timing screen.

The user requested a separate full-layout screen of the fused path despite the component timing gate.
The [direct hipBLASLt CSV](inputs/gemm-tuning/807222.8/lm-head-wgrad-hipblaslt.csv) pins **`95991`** and **`96167`** from `807222.8` without editing the two `777797` CSVs.
Only the fused recipes stage the third CSV and enable the direct path.
The clean, pushed Megatron worktree `experiment/amd-chonk-head-fused-wgrad` pins `febe20685c79` over helper commit `9669f4f75c7d`, both signed on the saved-CE base `da176f7e69db`.
The signer, sole parents, tree, reviewed blobs and source archive were verified before freezing the seed.
The [16-node seed](chonk-vpp2-ep24-fused-wgrad-seed-primus268/experiment.toml) requests four finite updates and publishes the native helper alongside compatible Triton objects.
The [16-node timing recipe](chonk-vpp2-ep24-fused-wgrad-warm26-primus268/experiment.toml) requests 26 updates and reports 11–26 only.
It requires the exact generation, payload and helper hashes; the job must restore the helper, not rebuild it.
Both recipes preserve the saved-CE workload, including both decoder replays.
The approved [frozen seed launch](../artifacts/primus268-qualification/runs/chonk-vpp2-ep24-fused-wgrad-seed-primus268/20261215T170749Z-8f6fce32/review.json) started as `808000` at 17:11:13 UTC on all 16 pinned nodes.
Job `808000` completed at 17:38:14 UTC in **27 min 01 s**, with four finite, unskipped updates, 64 passing ranks and cleanup on all 16 nodes.
All 16 head ranks logged the two pinned algorithms and zero workspace.
Updates 3–4 gave **1,991.88 tokens/s/GPU** across the two samples, versus **1,989.19** for the earlier saved-CE cold seed `807603`; neither seed measures steady-state throughput.
The published generation `2a808ac41cb43630666e84e959c8a84c095d7e5a9887b6ef6223f4a32e65e49f` passed archive and object checks with **3,308 files**, including the native helper and the saved-CE gradient object.
The approved [frozen warm launch](../artifacts/primus268-qualification/runs/chonk-vpp2-ep24-fused-wgrad-warm26-primus268/20261215T174116Z-11551e76/review.json) pins that generation and started as `808116` at 17:43:27 UTC on all 16 pinned nodes.
Earlier run and cache identities are unchanged.

##### Fused weight gradient: standalone warm result

Job `808116` completed at 18:49:36 UTC in **1 h 6 min 09 s**, with all **26 finite, unskipped updates**, 64 passing ranks, and cleanup on all 16 nodes.
The [timing checks](../artifacts/primus268-qualification/runs/chonk-vpp2-ep24-fused-wgrad-warm26-primus268/20261215T174116Z-11551e76/output/checks.json) verify warm hydration of all 3,308 files on every rank, identical restored helper bytes on all 16 nodes, and native hipBLASLt `95991` and `96167` with zero workspace on the 16 head ranks.
The [final result](../artifacts/primus268-qualification/runs/chonk-vpp2-ep24-fused-wgrad-warm26-primus268/20261215T174116Z-11551e76/result.json) records read-only warm reuse, no publication, and full cleanup.
The run kept the `807665` argv, image, environment, and placement; it used the new source, direct tuning table and compatible generation.

| Window | Aggregate tokens/s/GPU | Mean s/update | Median s/update | Min–max s/update |
|---|---:|---:|---:|---:|
| 11–26 | **2,037.39** | 128.667 | 128.425 | 128.195–131.715 |

All 16 samples count, including update 11 at **1,990.24 tokens/s/GPU**.
This is the highest verified standalone MI300A result in the ledger, **0.31%** above `807665` (**2,031.07**) over the same window.
No fresh matched control or repeat was run; this does not establish a repeatable gain, lower full-model peak memory, image parity, or a default change.
The [best observed Megatron tip](https://github.com/boeschf/Megatron-LM-MoE/commit/febe20685c799f38a82fe4487962366f51282f02) was `febe20685c79`; its tree diff from the SwissAI base `c56351143a8e` is **30 files, 3,786 insertions, and 8 deletions**, including tests.

##### Decoder replay rollback tests

The direct decoder replay screens use the same 16-node PP4/VPP2, 24-SM warm timing setup as `806167` and differ from it by one flag removal each.
The [FC1-off recipe](chonk-vpp2-ep24-fc1-off-warm26-primus268/experiment.toml) retains local post-combine replay.
The [post-combine-off recipe](chonk-vpp2-ep24-post-combine-off-warm26-primus268/experiment.toml) retains FC1 replay.
No separate fit or component GPU run precedes these 26-update timing screens; a result requires the full 11–26 window and the normal rank, cache, and finite-update checks.
The approved [FC1-off command](../artifacts/primus268-qualification/runs/chonk-vpp2-ep24-fc1-off-warm26-primus268/20261215T124256Z-bd1979b1/review.json) submitted `807506` on the 16 pinned `cscs` hosts.
The [rank log](../artifacts/primus268-qualification/runs/chonk-vpp2-ep24-fc1-off-warm26-primus268/20261215T124256Z-bd1979b1/output/rank-63.log) records one finite, unskipped update at **556.83 tokens/s/GPU**, during warm-up.
The [launcher log](../artifacts/primus268-qualification/runs/chonk-vpp2-ep24-fc1-off-warm26-primus268/20261215T124256Z-bd1979b1/output/launcher.log) records two OOM kills in step `807506.0` and identifies `nid002964` (PP2, ranks 44–47) with an out-of-memory exit before update 2 completed.
The arm did not reach the timing window; keep FC1 replay enabled at this layout and memory budget.
The approved [post-combine-off command](../artifacts/primus268-qualification/runs/chonk-vpp2-ep24-post-combine-off-warm26-primus268/20261215T124303Z-6a5f4f8c/review.json) started as `807511` after `807506` ended and all pinned hosts were free.
The [rank log](../artifacts/primus268-qualification/runs/chonk-vpp2-ep24-post-combine-off-warm26-primus268/20261215T124303Z-6a5f4f8c/output/rank-63.log) records one finite, unskipped warm-up update at **567.02 tokens/s/GPU** (**462.323 s**).
The [launcher log](../artifacts/primus268-qualification/runs/chonk-vpp2-ep24-post-combine-off-warm26-primus268/20261215T124303Z-6a5f4f8c/output/launcher.log) records two OOM kills in step `807511.0` and an out-of-memory exit on `nid002924` (PP0, ranks 8–11) before update 2 completed.
The job failed after 13 minutes 25 seconds and did not reach the 11–26 timing window.
Keep both replays enabled at this layout and memory budget; neither rollback produced a steady-state throughput result.

##### Combined PR #138 compact sharder and wave-balanced VPP2 (`[5,5,5,5,6,6,6,4]`): standalone warm result

The [seed recipe](chonk-vpp2-combined-pr138-55556664-mlprecomp-primus268/experiment.toml) and [26-update warm recipe](chonk-vpp2-combined-pr138-55556664-mlprecomp-warm26-primus268/experiment.toml) combine five changes on Primus 26.8 (`c6430be1`, EP16, 24 EP SMs, fixed-seed forced-balanced routing, eager RCCL, blocking batched PP, both MoE replays):

1. Megatron commit [`22db10c85a5e`](https://github.com/andres-org/AMD-Megatron-LM-MoE/commit/22db10c85a5e61e251753598680704020be52ac4) ([`andres-org/AMD-Megatron-LM-MoE`](https://github.com/andres-org/AMD-Megatron-LM-MoE/tree/experiment/amd-chonk-pr149-pr137-pr138-nopad)): ports [swiss-ai/Megatron-LM-MoE#138](https://github.com/swiss-ai/Megatron-LM-MoE/pull/138) (`--layer-wise-param-layout compact`), [swiss-ai/Megatron-LM-MoE#137](https://github.com/swiss-ai/Megatron-LM-MoE/pull/137) (`--fused-linear-cross-entropy --fused-linear-cross-entropy-chunk-size 4096 --fused-linear-cross-entropy-mode forward`), [swiss-ai/Megatron-LM-MoE#149](https://github.com/swiss-ai/Megatron-LM-MoE/pull/149) (deterministic atomic-free weighted SSSGLU backward), and unpadded FC2 (`N=1920`).
2. `LD_PRELOAD=/apertus/cache/kittens-override/libkittens_cdna3_dc376f1.so` (SHA-256 `9f7977f6ccb1215f182cd624f8f0d7dcf07f05db9e5d25dbcfbed807203378a4`, local patch `dc376f1` on [ROCm/TransformerEngine](https://github.com/ROCm/TransformerEngine) CDNA3 `te_kittens`): fixes `num_xcds=6` for MI300A (instead of 8 for MI300X) and adds a zero-spill `128×128` CDNA3 FP8 tile for unpadded `N=1920`.
3. Wave-balanced `11/11/11/9` VPP=2 pipeline layout `[5,5,5,5,6,6,6,4]` (`Ettttt|ttttt|ttttt|ttttt|tttttt|tttttt|tttttt|ttttL`), minimizing the steady-state VPP=2 wave bottleneck `max_stage(c0_wave) + max_stage(c1_wave)`.
4. Built-in dense-only `mlp` selective recomputation (`--recompute-modules layernorm linear_attn qkv shared_experts mlp`), which touches only the three leading dense layers on PP0 and cuts PP0 activation peaks by `-10.39 GiB/rank` at zero critical-path cost.
5. Even DP row-sharding of `word_embeddings` and `output_layer` optimizer states via `--layer-wise-param-layout compact` (`0.50 GiB/rank` across all 16 DP ranks instead of `8.01 GiB` unsharded on `dp_rank=12`, which previously OOM-killed `rank 12` in update 2 under `[5,5,5,5,6,6,6,4]`).

Cold seed job `827761` completed in `00:26:04` (`111.52 / 111.44 s` on updates 3–4, loss `10.29913`, grad norm `2.167`, zero retries/OOMs) and published verified warm cache generation `6b5e738a6638aa338444a9f554f3b3a27ff91334dd2a63ee971eaa29eeb08109` (payload SHA-256 `09b34e19747ee18a79e1e4c5f574e1a3ec53cca5459034697ed3df9312fe92c1`, 3,099 files, 387 Triton objects).
Four-update warm diagnostic job `827802` (`00:18:20`, 26.89 kW, `CallTimer` active) verified `111.12 / 110.89 s` (`2,359.01 / 2,364.06 tokens/s/GPU`) with PP1/PP2/PP3 CallTimer busy times balanced within `1.7%` (`95.49 / 96.78 / 97.27 s`, while PP0 sits at `82.98 s`).

Standalone 26-update warm timing job `827872` completed in `00:58:51` (`COMPLETED 0:0`, 16 single-group nodes `nid[002666..002738]`, `129.10 MJ` / `36.56 kW`, exact warm cache hydration on all 64 ranks, zero skipped/NaN updates, zero allocator retries or OOMs):

| Window | Aggregate tokens/s/GPU | Mean s/update | Median s/update | Min–max s/update | Peak update |
|---|---:|---:|---:|---:|---:|
| 11–26 (16 updates) | **2,365.08** | 110.839 | 110.824 | 110.632–111.107 | `u20`: 110.632 s (2,369.50 tok/s/GPU, 112.3 TFLOP/s/GPU, 11.34% MFU) |

This improves on prior standalone MI300A best `808116` (`128.667 s` / `2,037.39 tokens/s/GPU`) by **-17.83 s (+16.08%)** and beats 64× GH200 Daint `5530059` (`119.90 s` / `2,186.34 tokens/s/GPU`) by **-9.06 s (+8.18%)**.
Per-update allocator and NUMA telemetry across all 64 ranks × 26 updates quantify the available memory headroom for real-world **expert load-balancing skewness** (`S = T_recv / T_avg` on the hottest EP rank, where `resident_fp8.py` saves `0.115 GiB × S` per in-flight MoE layer-microbatch plus `~2.05 GiB × S` active-layer transient with `~1.05×` allocator overhead):

| Stage | In-flight MoE layer-mbs | Max `pk_alloc` (GiB) | Max `pk_res` (GiB) | Min `MemAvail` (GiB) | Skew slope (`GiB / +1.0×`) | Worst `node0` headroom (`S_max`) | Worst `node1–3` headroom (`S_max`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PP0 | `2×8 + 6×4 = 40` | 63.15 | **66.92** | 67.4 | +6.98 | `10.3 GiB` (**2.48×**) | `14.1 GiB` (**3.03×**) |
| PP1 | `5×7 + 6×3 = 53` | 65.78 | **68.73** | 63.6 | +8.55 | `8.5 GiB` (**2.00×**) | `14.2 GiB` (**2.66×**) |
| PP2 | `5×6 + 6×2 = 42` | 59.13 | **61.91** | 90.7 | +7.22 | `14.8 GiB` (**3.04×**) | `21.3 GiB` (**3.94×**) |
| PP3 | `5×5 + 4×1 = 29` | 56.78 | **62.27** | 91.0 | +5.65 | `16.2 GiB` (**3.87×**) | `20.7 GiB` (**4.65×**) |

Under `--mem-bind=local`, `local_rank=0` (`NUMA node0`) is the tightest socket because Linux places `/dev/shm` and file page cache on `node0`, yet even the worst-case `PP1 node0` socket sustains up to **2.00×** single-rank expert routing skew (`2.66×+` on `node1–3`) with zero OOMs.
An ablation (`827860`) disabling `--moe-resident-fp8-fnuz-recompute-fc1` globally on the exact `827802` stack confirmed that retaining FP8 rowwise `aq` (`+0.242 GiB / MoE-layer-mb`) adds `+10.4 / +13.6 GiB` on PP0/PP1 at `1.0×` uniform load, triples the skew slope (`+22.0 GiB / +1.0×` on PP1), and triggers a Linux OOM kill 29 s into update 2 (`nid002670`, PP0 `rank 11`), so `--moe-resident-fp8-fnuz-recompute-fc1` must stay enabled globally.

##### Tuned chunk=4096 LCE and `AMD_COMGR_CACHE=0` (`831178` / `831208`): standalone warm result

The [seed recipe](chonk-vpp2-pr138-55556664-lce4096-nocomgr-primus268/experiment.toml) and [26-update warm recipe](chonk-vpp2-pr138-55556664-lce4096-nocomgr-warm26-primus268/experiment.toml) add two targeted fixes on top of the `827872` stack without changing model code or numericals:

1. **Tuned `chunk=4096` 3-GEMM Forward LCE (`inputs/gemm-tuning/829397-lce4096/tunableop.csv`, SHA-256 `d021b34a...`):** Adds the three tuned PyTorch `TunableOp` entries for the `[4096, 3584] × [3584, 200064]` forward/dgrad/wgrad GEMMs (1-GPU Primus 26.8 tuning job `829397`; `hipblaslt.csv` from `777797` was already optimal).
   Bounded 16-node Kineto profiling (`829488`, rank 48) verified that these three entries cut PP3 LCE time by **-9.36 s/update** (`LCE_fwd 527.5 → 218.2 ms`, `LCE_dgrad 421.4 → 170.2 ms`, `LCE_wgrad 210.9 → 186.2 ms` across 16 steady calls), dropping PP3 active time from `97.28 s` to `88.18 s`.
2. **`AMD_COMGR_CACHE=0` (NUMA `node0` xGMI-spill fix):** Earlier LCE-tuned runs without this flag (`829448`, `829481`, `829488`) exposed a hidden MI300A NUMA trap: `4 × 1.27 GiB = 5.09 GiB` of write-only ROCm `xdg/comgr` JIT cache landed in `/dev/shm` (`93%` on `NUMA node0`, verified by 1-node mini-Chonk probe `831164`), pushing `PP1 node0 MemFree` down to `1.0–3.3 GiB`.
   Because `amdgpu` TTM GTT ignores CPU `MPOL_BIND` (`--mem-bind=local`) and silently falls back to remote NUMA nodes over xGMI, isolated memory-bandwidth kernels on `local_rank=0` (`chunk_kda_bwd_kernel_intra`) slowed up to `5.7×` and stalled all 16 PP1 ranks at `UCCL cached_notify`.
   Setting `AMD_COMGR_CACHE=0` (verified on 1 GPU in job `831176`: `91 MiB → 0 B`, `3.06 → 1.63 s`) cuts `/dev/shm` from `7.34–7.50 GiB` to **`1.99–2.16 GiB`** (`-5.35 GiB/node`), removes `xdg/comgr` disk write overhead during cold compilation (`-20 s` on `u1+u2`), and completely eliminates the `node0` xGMI spill.

Cold seed job `831178` completed in `00:25:27` (`u3 = 105.631 s`, `u4 = 105.645 s` / `2,481.36 tokens/s/GPU`, loss `10.29914`, grad norm `2.167`, zero retries/OOMs, PP1/PP2/PP3 active `96.26 / 96.86 / 88.18 s`) and published verified warm cache generation `5ea8fc7c69c12111f093c62616ac286bcaac59b7796360109e258e2f111c1718` (payload SHA-256 `006806b291a319217301be76684e060769499ddf5e87e1c9d594633938085f41`).

Standalone 26-update warm timing job `831208` completed in `00:56:02` (`COMPLETED 0:0`, 16 single-group nodes `nid[002936..002990]`, `124.38 MJ` / `37.00 kW`, exact warm cache hydration on all 64 ranks, exact loss/grad-norm parity `u1=12.69875/2.184`, `u2=12.69722/2.191`, `u3=11.91753/2.188`, `u4=10.29979/2.166`, zero skipped/NaN updates, zero allocator retries or OOMs):

| Window | Aggregate tokens/s/GPU | Mean s/update | Median s/update | Min–max s/update | Peak update |
|---|---:|---:|---:|---:|---:|
| 11–26 (16 updates) | **2,507.35** | **104.550** | **104.561** | **104.356–104.820** | `u14`: 104.356 s (2,512.03 tok/s/GPU, 119.1 TFLOP/s/GPU, 12.03% MFU) |

This improves on `827872` (`110.839 s` / `2,365.08 tokens/s/GPU`) by **-6.29 s (+6.02%)**, on prior standalone MI300A best `808116` (`128.667 s` / `2,037.39 tokens/s/GPU`) by **-24.12 s (+23.07%)**, and on 64× GH200 Daint `5530059` (`119.90 s` / `2,186.34 tokens/s/GPU`) by **-15.35 s (+14.68%)**, while reducing total 26-update energy from `129.10 MJ` to `124.38 MJ` (**-3.7%**).
Every single update in window `11–26` exceeded `2,500 tokens/s/GPU` (`2,500.89–2,512.03`, mean `118.84 TFLOP/s/GPU`, `12.00% MFU`).

Reclaiming `5.35 GiB/node` of `/dev/shm` also widens the measured **expert load-balancing skewness** margin across all 64 ranks × 26 updates (`-4.0 GiB` OS watermark reserve):

| Stage | In-flight MoE layer-mbs | Max `pk_alloc` (GiB) | Max `pk_res` (GiB) | Min `MemAvail` (GiB) | Skew slope (`GiB / +1.0×`) | Worst `node0` headroom (`S_max`) | Worst `node1–3` headroom (`S_max`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PP0 | `2×8 + 6×4 = 40` | 63.15 | **66.87** | **72.2** (+4.8) | +6.98 | **`12.2 GiB` (2.74×)** | **`16.7 GiB` (3.39×)** |
| PP1 | `5×7 + 6×3 = 53` | 65.78 | **68.65** | **68.8** (+5.3) | +8.55 | **`10.7 GiB` (2.25×)** | **`14.6 GiB` (2.71×)** |
| PP2 | `5×6 + 6×2 = 42` | 59.13 | **61.83** | **96.3** (+5.6) | +7.22 | **`17.6 GiB` (3.44×)** | **`21.2 GiB` (3.94×)** |
| PP3 | `5×5 + 4×1 = 29` | 56.78 | **62.05** | **96.2** (+5.2) | +5.65 | **`16.3 GiB` (3.88×)** | **`22.7 GiB` (5.01×)** |

Even the tightest socket (`PP1 node0`) now sustains **2.25×** single-rank expert routing skew (up from `2.00×` in `827872`) and `2.71×+` on `node1–3` with zero xGMI spills and zero OOMs.

![Per-node unified HBM memory usage and per-socket headroom in job 831208](../site/figures/chonk-831208-node-memory.png)

##### Saved cross-entropy statistics: component test and seed

The [saved-CE-statistics benchmark](chonk-lm-head-ce-stats-benchmark-primus268/experiment.toml) compares stock loss replay with the saved-row-statistics path from signed Megatron `da176f7e69db` on one MI300A.
Both arms use the full Chonk head shape, the 512-token chunk, and the same load-only TunableOp entries.
The [frozen command](../artifacts/primus268-qualification/runs/chonk-lm-head-ce-stats-benchmark-primus268/20261215T133619Z-bdefd969/review.json) measures 12 counterbalanced pairs of whole-head forward and backward after private compiler warm-up.
The probe checks logits replay, dominant-target gradients, full-head loss and gradients, and incremental peak allocated bytes separately from timing.
It does not train the decoder or publish a cache.
Step `807222.3` failed before the benchmark process started: Enroot could not create the missing `/apertus/source` mount point under the read-only outer bind.
The [replacement review](../artifacts/primus268-qualification/runs/chonk-lm-head-ce-stats-benchmark-primus268/20261215T133901Z-79d0026b/review.json) pre-creates the mount point and retains the same benchmark inputs and resource limits.
Step `807222.4` mounted the image and staged the source, but the benchmark never started because the recipe lacked an explicit `args` list.
The read-only outer bind also prevented the runner from writing its final result.
The [corrected launch review](../artifacts/primus268-qualification/runs/chonk-lm-head-ce-stats-benchmark-primus268/20261215T134240Z-7243a004/review.json) uses standard EDF mounts, explicit empty arguments, and a CPU-tested receipt checker, without changing the signed workload.
Step `807222.5` completed on `nid002772` in 93 seconds with exit `0:0`, a passing rank-zero result, and completed cleanup.
The [benchmark receipt](../artifacts/primus268-qualification/runs/chonk-lm-head-ce-stats-benchmark-primus268/20261215T134240Z-7243a004/output/ce-stats-benchmark.json) retains all 24 samples.
The median full-head forward-plus-backward event time fell from **232.287 to 201.078 ms** (**13.44% lower**, median paired speedup **1.1576×**).
Saved statistics won **12 of 12 pairs**; synchronized wall medians were **232.314 and 201.104 ms**, respectively.
BF16 logits replay was bitwise equal, the max loss difference was **2.8610e-6**, and both measured head-gradient differences were zero.
The incremental PyTorch peak increased by exactly **98,304 bytes (96 KiB)**, the saved-statistics tensor size for one microbatch, and endpoint reservation was unchanged.
The compiled graph count remained 16 from the end of priming through measurement.
This is an isolated head result, not a training speedup or proof of 16-node headroom.

The [full-layout saved-CE seed](chonk-vpp2-ep24-ce-stats-seed-primus268/experiment.toml) uses `da176f7e69db` with saved statistics enabled and both decoder replays on.
The signed archive changes the compiler-cache identity, so the `806167` generation cannot hydrate the new source.
The approved [frozen seed command](../artifacts/primus268-qualification/runs/chonk-vpp2-ep24-ce-stats-seed-primus268/20261215T135346Z-008ad17c/review.json) started as `807603` on the 16 pinned nodes and requests four finite updates before publishing its cache separately from timing.
Job `807603` completed all four finite, unskipped updates, passed 64 rank checks, and completed cleanup on all 16 nodes in **26 min 47 s**.
Updates 3 and 4 logged **1,983.82** and **1,994.59 tokens/s/GPU**, respectively; these are seed observations, not a benchmark window.
The published generation `b5ef701fc41398f6e48e9720f873effe572970ca4272cb3b84e9b61169bef5ca` passed archive, manifest, and compiler-object checks with **3,307 files**, including the fused saved-CE gradient object.
The [standalone warm recipe](chonk-vpp2-ep24-ce-stats-warm26-primus268/experiment.toml) requests 26 saved-statistics updates, reporting updates 11–26, with no replay-on comparison arm.
The approved [frozen timing launch](../artifacts/primus268-qualification/runs/chonk-vpp2-ep24-ce-stats-warm26-primus268/20261215T142402Z-5dae0ecb/review.json) pins this generation and started as `807665` at 14:28:27 UTC on all 16 pinned nodes.

##### Saved cross-entropy statistics: standalone warm result

Job `807665` completed at 15:34:51 UTC in **1 h 6 min 24 s**; Slurm recorded `COMPLETED 0:0` for the allocation and training step.
The [timing checks](../artifacts/primus268-qualification/runs/chonk-vpp2-ep24-ce-stats-warm26-primus268/20261215T142402Z-5dae0ecb/output/checks.json) retain all **26 finite, unskipped updates** and all **64** rank and cache checks.
The [final result](../artifacts/primus268-qualification/runs/chonk-vpp2-ep24-ce-stats-warm26-primus268/20261215T142402Z-5dae0ecb/result.json) confirms cleanup on **16 nodes**, exact warm hydration, and no cache publication.
The frozen inputs and live records verify the source, native FNUZ options, CXI, CK, 24 EP SMs, fixed-seed forced-balanced routing, eager RCCL, blocking batched PP, and both decoder replays.
The run used 64 MI300As, S4096/MBS2/GBS4096, PP4/VPP2 `10/10/12/10`, EP16, and default UCCL chunk tuples.
It did not perform checkpoint I/O or use a cold fallback.

| Window | Aggregate tokens/s/GPU | Mean s/update | Median s/update | Min–max s/update |
|---|---:|---:|---:|---:|
| 11–26 | **2,031.07** | 129.067 | 129.094 | 128.817–129.315 |

This was the highest verified standalone MI300A Chonk result before `808116`.
The earlier matched SM-count arm `806167` recorded **1,913.94** over the same window.
No replay-on control was run for `807665`; the two rates do not isolate the saved-statistics change or establish repeatability.
The result does not resolve image parity, qualify restart, or justify a production default change.

The best-performing [Megatron branch](https://github.com/boeschf/Megatron-LM-MoE/tree/experiment/amd-chonk-head-ce-replay) ran [`da176f7e69db`](https://github.com/boeschf/Megatron-LM-MoE/commit/da176f7e69dbe85f3c8da92a352aa7e619521e71).
The tree-to-tree diff from its SwissAI base `c56351143a8e15899ef3d7d7f97867772f8e0e5c` contains **27 changed files, 3,505 insertions, and 8 deletions**, including validation code.
The saved-statistics commit alone changes **5 files, with 195 insertions and 15 deletions**, relative to Andres’s FC2-padding parent `07e5bd2a4001`.

The [reduced 24-layer dense-head fit probe](chonk-reduced24-native-fnuz-dense-fit-i910bfcf936d3/experiment.toml) keeps the original full batch and parallel degrees but uses the signed source before output chunking and FC1 replay.
Job `760023` failed the startup GPU identity rendezvous before training; reduced-model fit was not tested.
It is guarded against relaunch and cannot establish full Chonk fit.
The [GPU identity startup-only diagnostic](chonk-reduced24-startup-trace-i910bfcf936d3/experiment.toml) times the same startup phases and stops before training, without increasing the 300-second rendezvous deadline.
Job `760046` passed startup on all 64 ranks; the prior multi-minute skew did not recur and reduced-model fit remains untested.
It is guarded against relaunch.
The [cached-image reduced fit probe](chonk-reduced24-native-fnuz-cached-fit-i910bfcf936d3/experiment.toml) preserves `760023`'s signed 24-layer workload and deadlines, stages the verified image locally, and retains startup tracing through training.
The [exact `cscs` launch](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#cached-image-24-layer-dense-head-fit-exact-launch-review) was approved and submitted once as job `762626`; the one-shot guard is restored.
Job `762626` cleared startup and the first unchunked dense head on every final-stage rank, then timed out in final-stage call 8 before any update completed.
No OOM was logged; the [retained evidence](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md#762626-result-first-dense-head-passed-final-stage-call-8-timed-out) does not establish reduced- or full-model fit.
The [execution record](chonk-swissai-resident-fnuz-i910bfcf936d3/EXECUTION.md) tracks accepted component evidence and the rehearsal review separately from the still-unqualified full-layout fit, restart, cache reuse, and throughput.
The earlier inputs and measurements below are historical and unchanged.

## KDA Chonk baseline: primary target

[moe-chonk-kda-m1072583a9632-icb5a384016a9](moe-chonk-kda-m1072583a9632-icb5a384016a9/experiment.toml) uses the full trained model geometry: 42 layers with three leading dense layers, hidden size 3584, dense FFN 17280, and 256 routed experts/top-8 with expert/shared FFN 1920 and latent size 1792.
It uses 31 KDA / 11 global layers, 28/7 global-attention heads, head dimension 128, sequence length 4096, NoPE, and the production PP4/VPP2 layout.
The benchmark selects 16 nodes / 64 GPUs, EP16, microbatch 1, and global batch 512: DP16 with 32 microbatches per update.
The current production size and `md_decoupling` recipe supply learning rates, polar-express Muon, row hyperspheres, fan-in radii, and softplus gains.
The 409,600-sample warmup and 244,137,984-sample decay horizons become 800 and 476,832 updates at this benchmark batch.
It uses mock data from random initialization, native BF16 expert GEMMs/all-to-all, no CPU offload, no gradient-reduction overlap or gradient-accumulation fusion, and selective `layernorm linear_attn moe` recomputation.
Goldfish loss is disabled for this mock-data baseline because it requires special-token metadata from a real HuggingFace tokenizer.
Compilation, expandable segments, communicator warmup, and memory/compiler telemetry follow the measured Mid-4B baseline; P2P and pipeline-communication overlap are disabled explicitly.
Histogram quantile balancing and per-channel KDA `A_log` are explicit current-stack choices.
The latter matches the current production KDA launcher but differs from the older checkpoint inspection, which reports per-head `A_log`.
This is a full-model throughput/memory baseline with explicit benchmark deviations, not a production-checkpoint or numerical-reproduction test.
The unprofiled baseline runs 60 updates with a final checkpoint, retaining updates 11–26 and preselecting updates 45–60 to assess late timing drift.
Use two warm-cache repetitions for this extended comparison; the initial 26-update invocation retains its frozen inputs in its run directory.

[moe-chonk-kda-profile-m1072583a9632-icb5a384016a9](moe-chonk-kda-profile-m1072583a9632-icb5a384016a9/experiment.toml) retains the initial 26-update duration and adds native PyTorch-profiler arguments.
It profiles one update after step 10 on ranks 0/1, 16/17, 32/33, and 48/49, covering all four pipeline stages and neighboring local ranks.
Use its traces to identify actual Chonk kernel paths and shapes; use the unprofiled baseline for throughput.

## Historical SWA Chonk baseline

[moe-chonk-swa-m1072583a9632-icb5a384016a9](moe-chonk-swa-m1072583a9632-icb5a384016a9/experiment.toml) brings the historical SWA workload logged by reference job 677561 onto our pinned communicator-warmup source and Primus 26.8 image.
This is distinct from the primary KDA Chonk target.
It has 42 layers, hidden size 3584, 256 experts/top-8, sequence length 8192, and sliding/global fused attention.
The explicit layout selects PP4/VPP2 with EP16 on 16 nodes / 64 GPUs, using global batch 256 and microbatch 1.
Its optimizer uses quintic Muon with five Newton–Schulz steps, direct gains, flat hyperspheres, and constant learning rates.
The old `--hypersphere-radius-from-init` spelling maps to `--hypersphere-radius-mode init`, whose radius multiplier remains `sqrt(min(d_out,d_in)/hidden_size)`.
Quantile balancing explicitly selects `legacy_average` to retain the older raw-logit estimator rather than today's histogram default.
The historical expert-bias flag and update rate are omitted: the old quantile-routing path did not consume that separate bias, and the new source rejects combining them.
It retains reference gradient-reduction overlap, default gradient-accumulation fusion, disabled pipeline communication overlap, and compilation disabled.
The baseline uses our explicit P2P-disabled transport setting, expandable segments, communicator warmup, private caches, and memory telemetry.
It adds a final checkpoint and zero data-loader workers to the reference's 26-update mock-data workload.
This establishes a baseline on our stack; historical source/image identity and numerical equivalence to the reference remain unresolved.

## GH200 Chonk batched-P2P reproduction

[chonk-gh200-batched-p2p-nsys-mc9a43e7d5250-id04ec8ab6bd1](chonk-gh200-batched-p2p-nsys-mc9a43e7d5250-id04ec8ab6bd1/experiment.toml) runs AMD batched-P2P profile job `775429` on 16 Daint GH200 nodes / 64 GPUs for a speed comparison.
It keeps the 10/10/11/11 PP4/VPP2 layout, EP16, microbatch 2, global batch 4096, eager NCCL, MoE expert-parallel overlap and batched pipeline transfers.
The only training-argument change removes `--moe-fp8-dispatch-fnuz`: Hopper uses E4M3FN, not E4M3FNUZ.
ROCm-only environment settings are dropped, and `NCCL_CUMEM_ENABLE=0` and `APERTUS_CUDA_STACK_LIMIT_RESET=1024` are added.
The pinned Daint image uses UCCL for DeepEP.
The recipe selects CXI on `hsn`, sets `UCCL_EP_CPU_TIMEOUT_SECS=600`, and sets `UCCL_CXI_THREADING=safe`.
The pinned Megatron code uses `BEVERIN_COMM_WARMUP=1` and `BEVERIN_COMM_WARMUP_PARTS=ar,p2p,a2a` to warm up all-reduce, P2P, and all-to-all on CUDA before training.
Use the GH200 site file and a GH200 data root:

```bash
uv run --locked apertus run experiments/chonk-gh200-batched-p2p-nsys-mc9a43e7d5250-id04ec8ab6bd1 \
  --site daint-gh200.toml --checkout "$MEGATRON" --data-root "$DATA_ROOT" \
  --submit --time 01:45:00 --cache-mode cold
```

Place the retained FLA `source.tar` and `manifest.json` in `$DATA_ROOT/sources/6c70d55a71e7fb4fca7de990015f6a3046193762/`.
The runner checks the SHA-256 hashes of the manifest, the archive, and `fla/ops/kda/chunk_bwd.py` before copying that file into the run and mounting it as `/apertus/auxiliary.py`.
The validator loads that file in place of the image's KDA backward module, not the rest of FLA.
The Daint recipe pins a manifest hash starting with `a9571fcc87cb`; the local AMD archive has a different manifest hash for the same FLA commit and will fail this check.
The Megatron source is `experiment/gh200-chonk-chunk-opt` in `andres-org/AMD-Megatron-LM-MoE`: commit `0aa4b4f0546b` plus three commits.
The first enables resident FP8 experts on Hopper (SM90, E4M3FN) besides gfx942.
The second gives Transformer Engine's non-grouped GEMMs one workspace per device and stream.
TE shares one workspace per device, but the MoE overlap runs latent `fc2_latent_proj` GEMMs on the communication stream while the compute stream runs other TE GEMMs.
On GH200 that sharing hung a compute-stream weight-gradient GEMM on one rank in update 1, and its peers then timed out in DeepEP dispatch.
Image 910's ROCm TE also uses a per-device workspace for non-grouped `general_gemm`, and Megatron's latent projection uses that path on the communication stream.
The workspace patch runs on both CUDA and ROCm and leaves grouped GEMMs and userbuffers unchanged.
The third lowers the CUDA stack limit after each step: spilling FLA Triton autotune candidates otherwise leave about 3.5 GiB per GPU reserved.
The reset calls a device-wide synchronize and `cuCtxSetLimit` only on CUDA; it returns before either call on ROCm.
`NCCL_CUMEM_ENABLE=0` removes about 5 GiB per GPU of 2 MiB cuMem granules held by small NCCL buffers; without both memory changes the last stage runs out of memory in update 2.
Image `d04ec8ab6bd1` is the CSCS CI build of `eth-cscs/alps-extended-images` PR 70 (`ded86ff5`, `Containerfile.megatron`), imported from JFrog by manifest digest.
[validation/chonk_gh200_profile.py](validation/chonk_gh200_profile.py) captures one continuous Nsight Systems interval from update 3 call 33 through the update 4 optimizer step on ranks 0, 16, 32 and 48.
NVTX labels mark calls 33–40 and the optimizer step in each update for comparison with the AMD ROCprof windows.
The checker requires four completed updates, the per-stream workspace marker, stack-limit boundary samples consistent with reset, and all four reports; it does not validate the traces or numerical equivalence.
Nsight is active from the start of update 4 through its optimizer step, so use update 3 for the baseline timing.
GH200 batched-P2P benchmark baseline `5532525` passed all checks: updates took 849.9, 477.6, 120.5 and 183.9 s (2175 tokens/s/GPU in update 3), and rank 3 peaked at 77.2 GiB reserved.
On GH200 the last pipeline stage is the critical path: the LM head and loss cost about five decoder layers, so earlier stages wait in pipeline send/receive for 18–42% of an update.
The retained rank logs for Andrés’s historical `5530059` and reproduction `5532525` give **2,186.34** and **2,175.08** tokens/s/GPU on update 3, respectively.
The four exported Nsight databases for `5530059` have no power, energy, or GPU metrics tables.
The logs recover update timestamps but not energy over those intervals.

## Outcomes and evidence

Each invocation freezes its inputs and records its outcome under `<data-root>/runs/<experiment>/<run>/`.

| Artifact | Meaning |
|---|---|
| `resolved.json` | Exact executed inputs, source/image identity and resource settings |
| `submission.json` | Batch submission receipt and job ID |
| `launch.json` | Actual Slurm launch and controller outcome |
| `result.json` | Execution/check outcomes and cache publication status |
| `output/checks.json` | Numerical/checkpoint validation when an explicit validator provides it |
| `output/rank-*.log`, `output/launcher.log`, `output/slurm.log` | Training, launcher and batch evidence |

Use these records for results rather than maintaining a second pass/fail history in documentation.
Scheduler completion, completed updates, validated checkpoints and numerical equivalence are distinct claims.
