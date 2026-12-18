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

The [stock unbatched P2P screen](chonk-vpp2-fc2pad-unbatched-m804dfd1abd3c-i910bfcf936d3/experiment.toml) targeted update 26 on the same workload, warm generation, and ordered host placement without `--no-overlap-p2p-communication`.
That selects individual sends and receives and enables pipeline overlap; it does not isolate batching.
Job `790184` completed seven finite, unskipped updates before Slurm reported two OOM kills and marked tasks 44–47 on `nid002964` out of memory.
The [failure record and partial samples](../artifacts/investigations/chonk-async-p2p/UNBATCHED-789768.md#outcome) show 3.20% longer update time across updates 3–7 than `789768`, but no samples in the planned 11–26 window.
The batched policy remains in place; the candidate did not qualify and was not retried.

The [relaxed SSSGLU profile](chonk-vpp2-sssglu-relaxed-rocprof-m3016a2ed7ef5-i910bfcf936d3/experiment.toml) repeats the profiled padded run `777860` on Megatron commit `3016a2e`.
That commit is `804dfd1` plus `sem="relaxed"` on the `grad_probs` atomic in `_sssglu_bwd_kernel`.
With the default acquire-release order, the AMDGCN code has `buffer_wbl2 sc1` and `buffer_inv sc1` around each atomic, because each MI300A XCD has its own L2.
On one MI300A (job `799228`, D = 1920), the kernel took 184 µs at 3,072 rows with the default order and 22 µs with relaxed order; a version without the atomic took 22 µs.
In `777860`, rank 48 spent 25.2 ms per call in this kernel, against 2.5 ms on GH200 (`5530059`).
The recipe uses the inputs of the cold `777846` reproduction: one `[environment]` table, the RCCL 16-channel cap and the `777797` GEMM tables in load-only mode.
The ROCprof ranks, per-call ranges and per-call timers are the same as in `777860`.
The new archive has no compiler cache, so the run compiles cold and publishes a generation after validation.
Compare updates 3 and 4 and the per-call times with `777860` (161 s per update with ROCprof).

```bash
uv run --locked apertus run experiments/chonk-vpp2-sssglu-relaxed-rocprof-m3016a2ed7ef5-i910bfcf936d3 \
  --site "$SITE" --checkout "$MEGATRON" --data-root "$DATA_ROOT" \
  --submit --time 01:45:00 --reservation cscs --cache-mode cold
```

Job `799263` passed on the hosts of `789668`: 937, 552, 156.5 and 156.7 s, against 515, 342, 161 and 161 s for `777860`.
Losses agree with `777860` to within 3e-5 (update 4: 10.30430 against 10.30429).
On rank 48 in calls 33–40 of update 4, `_sssglu_bwd_kernel` took 3.0 ms per call, against 25.2 ms in `777860` and 2.5 ms on GH200.
The pipeline span of update 4 went from 159.0 to 154.8 s, and the PP3 time inside calls from 156.3 to 152.5 s.
In the same window, UCCL `notify_dispatch` and `cached_notify` on rank 48 grew by 49 ms per call, so part of the saving became EP wait.
The run published generation `cfbe72a83b54ee0f695f6a296718e2101cf4728671fc41ee4968b0c1a6031eac`.
Unlike `777860`, the recipe sets the flight-recorder and NCCL timing variables of the reproduction recipe.

The [fused linear CE profile](chonk-vpp2-fused-lce-rocprof-mf83a9c204d28-i910bfcf936d3/experiment.toml) repeats `799263` on Megatron commit `f83a9c204d28`.
That commit adds `swiss-ai/Megatron-LM-MoE` PR #137 (`MEGATRON_FUSED_LINEAR_CE=1`) on top of `3016a2e`, with 16k vocab-tiled FP32 `dW` accumulation on ROCm and an explicit `gradient_accumulation_fusion` guard so apex's lazy shim never JIT-builds.
Compared with `799263`, the recipe drops `--lm-head-token-chunk-size 512` and sets `MEGATRON_FUSED_LINEAR_CE=1` and `FUSED_LINEAR_CE_CHUNK=4096`.
On one MI300A at Chonk's head shape (`N=8192`, `H=3584`, `V=200064`), the tiled PR #137 path cut head time from 542.45 ms to 160.06 ms at 4.36 GiB incremental peak (against 4.06 GiB for `chunk512` and 8.26 GiB for stock PR #137 ROCm fallback).

```bash
uv run --locked apertus run experiments/chonk-vpp2-fused-lce-rocprof-mf83a9c204d28-i910bfcf936d3 \
  --site "$SITE" --checkout "$MEGATRON" --data-root "$DATA_ROOT" \
  --submit --time 01:45:00 --reservation cscs --cache-mode cold
```

Job `810552` passed on the same 16 hosts as `799263`: 910.4, 532.6, 144.9 and 145.2 s, against 937.3, 551.6, 156.5 and 156.7 s for `799263` (−11.5 s per update, +8.0% throughput from 1,674 to 1,807 tok/s/GPU).
Losses match `799263` to within 3e-5 (update 4: 10.30428 against 10.30430, grad norm 2.171 against 2.171).
Peak memory on PP3 rank 48 was 58,808 MB allocated / 62,692 MB reserved, against 58,256 / 62,514 MB in `799263` (+552 / +178 MB).
The run published generation `480f55adbad0d8aeff3b0995c6b4ae783540c532c527b1620d1f147b4a84e030`.

The [patched TE CDNA3 XCD-6 profile](chonk-vpp2-lce-xcd6-rocprof-mf83a9c204d28-i910bfcf936d3/experiment.toml) repeats `810552` on the same Megatron commit (`f83a9c204d28`) while preloading `libkittens_cdna3_dc376f1.so` (SHA-256 `9f7977f6ccb1215f182cd624f8f0d7dcf07f05db9e5d25dbcfbed807203378a4`).
That `LD_PRELOAD` library overrides TE's `cdna3_blockwise_fp8_gemm.cpp` HipKittens kernels with two fixes (commit `dc376f1`): auto-detecting `num_xcds = cu_count / 38` (6 on MI300A against the hardcoded 8 for MI300X) so workgroup swizzling aligns with physical XCDs, and templating `micro_tk<BLOCK_M, BLOCK_N>` with an aligned `128x128` fast path when `N` is a multiple of 128 but not 256 (eliminating partial-`N` VGPR spills on `N=1920`).
On one MI300A, single-GPU PyTorch+TE `GroupedLinear` verification matched stock TE bit-for-bit (`0.000e+00` max diff on all forward and backward outputs) and cut MoE grouped GEMM time by `1.39x`.
On standalone 4-stream 16-expert MI300A benchmarks at Chonk shapes (`LAT=1792`, `FFN=1920`, job `810873`), `dc376f1` raised aggregate FP8 throughput from 322 to 503 TFLOPS (+181 TFLOPS, `1.56x`) at 4,096 tokens/expert and from 292 to 423 TFLOPS (+131 TFLOPS, `1.45x`) at 2,048 tokens/expert.

| Kernel (`T=4096` / `T=2048`) | Stock TE (`xcd=8`, `128x256`) | `+ num_xcds=6` (`128x256`) | Patched `dc376f1` (`xcd=6` + auto `128x128`) | Gain vs stock (`T=4096`) |
| --- | ---: | ---: | ---: | ---: |
| `fc1_fwd` (`N=3840`, `K=1792`) | 558 / 514 TF | 581 / 543 TF | 579 / 548 TF | +21 TF (+3.8%) |
| `fc2_fwd` (`N=1792`, `K=1920`) | 537 / 508 TF | 567 / 521 TF | 572 / 516 TF | +35 TF (+6.5%) |
| `fc2_dgrad` (`N=1920`, `K=1792`) | 143 / 140 TF (57 spills) | 148 / 147 TF | 437 / 396 TF (0 spills) | +294 TF (3.06x) |
| `fc1_dgrad` (`N=1792`, `K=3840`) | 609 / 555 TF | 645 / 568 TF | 650 / 578 TF | +41 TF (+6.7%) |
| `fc1_wgrad` (`N=1792`, `M=3840`) | 404 / 312 TF | 441 / 322 TF | 444 / 324 TF | +40 TF (+9.9%) |
| `fc2_wgrad` (`N=1920`, `M=1792`) | 137 / 128 TF (48 spills) | 142 / 132 TF | 356 / 285 TF (0 spills) | +219 TF (2.60x) |
| **Aggregate (6 MoE GEMMs)** | **322 / 292 TF** | **338 / 303 TF** | **503 / 423 TF** | **+181 TF (1.56x)** |

Because Megatron commit `f83a9c204d28` still pads FC2 from 1920 to 2048 in Python, this profiled run isolates the `num_xcds=6` fix on `micro_tk<128, 256>`.

```bash
uv run --locked apertus run experiments/chonk-vpp2-lce-xcd6-rocprof-mf83a9c204d28-i910bfcf936d3 \
  --site "$SITE" --checkout "$MEGATRON" --data-root "$DATA_ROOT" \
  --submit --time 01:45:00 --reservation cscs --cache-mode cold
```

Job `810882` passed on the same 16 hosts as `810552`: 909.1, 530.3, 142.2 and 142.4 s, against 910.4, 532.6, 144.9 and 145.2 s for `810552` (−2.8 s per update, +2.0% throughput).
Update 4 loss and grad norm matched `810552` bit-for-bit (`10.30428` and `2.171`).
On PP3 rank 48 across the profiled windows, `micro_tk` time dropped from 7,174.9 to 6,756.9 ms (−418.0 ms, +6.2%).
The run published generation `b31c4857be71830b31061ed8f415d876ac474bf99ea35e31158453a956a4d5f7`.

The [unprofiled unpadded-FC2 XCD-6 run](chonk-vpp2-lce-nopad-xcd6-m1a0d217a083a-i910bfcf936d3/experiment.toml) reverts Megatron's Python FC2 `1920 -> 2048` padding hack (`804dfd1ab`) on top of `f83a9c204d28` (Megatron commit `1a0d217a083a`, branch `experiment/amd-chonk-fused-lce-nopad`), keeps the same `libkittens_cdna3_dc376f1.so` preload so `fc2_dgrad` and `fc2_wgrad` execute on the zero-spill `128x128` tile without +6.7% wasted FLOPs or temporary padding copies, and removes ROCprof overhead.

```bash
uv run --locked apertus run experiments/chonk-vpp2-lce-nopad-xcd6-m1a0d217a083a-i910bfcf936d3 \
  --site "$SITE" --checkout "$MEGATRON" --data-root "$DATA_ROOT" \
  --submit --time 01:45:00 --reservation cscs --cache-mode cold
```

Job `810922` passed on the same 16 hosts as `810882`: 893.2, 517.9, 130.69 and 130.50 s (`2,008.7 tok/s/GPU`, `95.2 TFLOP/s/GPU`).
That cuts 19.5 s per update (−13.0%) from the unprofiled padded baseline `777846` (`~150 s`) and brings Beverin MI300A within 8.8% (10.6 s) of the 64-GPU GH200 Daint reference `5530059` (`119.9 s`).
Update 4 loss and grad norm matched `810552` and `810882` bit-for-bit (`10.30428` and `2.171`), with zero skipped or NaN updates.
Peak memory was 67,404 MB allocated / 70,870 MB reserved on PP0 rank 0 and 58,769 MB allocated / 62,616 MB reserved on PP3 rank 48.
The run published generation `6572730959d2ebbbfbe9e815eb01bb3693ca0a96b2ea39c1907660f19bba0271`.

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
