# Native FNUZ Chonk execution record

The [brief](../../AMD-CHONK-BRIEF.md) specifies the workload.
The earlier BF16 [settings preparation](../chonk-swissai-resident-preparation-i910bfcf936d3/experiment.toml) is unchanged and is not a baseline.
The historical [backend audit](../chonk-swissai-resident-preparation-i910bfcf936d3/RESIDENT-FP8.md) describes the selected TE list-GEMM route, but its FN transport and saved-activation proposals are superseded.

## Ownership and source admission

All three worktrees are under `/ritom/scratch/cscs/boeschf/megatron/`, based on `e242f3c3c1136aeae498529bfde5e06bda9a7cca`.

| Worktree | Branch, under `experiment/` | Ownership |
| --- | --- | --- |
| `amd-chonk-fnuz-transport` | `amd-chonk-fnuz-transport` | Codec, asymmetric dispatch, transport fixtures |
| `amd-chonk-fnuz-experts` | `amd-chonk-fnuz-experts` | Six routed GEMMs, SSSGLU, saved operands, expert-delayed drain, expert fixtures |
| `amd-chonk-fnuz-integration` | `amd-chonk-fnuz-integration` | Selectors, FP32 delayed-ready DDP, optimizer, schedule |

No GPU run may use these working trees as executable source.
For each slice, record the expected change list and reviewed blob digests before requesting a user-signed commit.
After handoff verify the full commit ID, signature against the user's established signing identity, ancestry, complete reviewed diff, and committed blob digests; check that no intended edits were left out.
Record both component SHAs as ancestors of the signed integration pin.
The runner snapshots the pinned commit, checks its tree and archive, freezes the manifest and tooling hashes, materializes source in job-owned scratch, and verifies the executed entry point and imported Megatron modules.
Image `910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490` and UCCL `52d4184c89deb5631be6dac6a9b1c40896c9e26e` are unchanged.

## Integrated schedule contract

Select `--moe-use-fp8-dispatch --moe-fp8-dispatch-fnuz --moe-resident-fp8-fnuz`.
Keep `--overlap-grad-reduce --overlap-moe-expert-parallel-comm --delay-wgrad-compute`, the default aligned gradient reduction and native P2P overlap.
Keep global fusion and graphs off (`--no-gradient-accumulation-fusion --cuda-graph-impl none`).
The adapter's delayed callback reports completion after its **FP32** destination has been written on the ordered compute stream, including logical completion for empty experts.
DDP validates all expected contributions and orders the reduction/finalization stream after those writes without consuming a BF16 `param.grad` sentinel.
The BF16 optimizer copy explicitly advances weight versions because its `.data` copy is not visible to PyTorch version counters.
The separately selected transport codec decodes to BF16 before the expert adapter, so a transport pass cannot count as a GEMM pass.
The [full-layout declaration](experiment.toml) keeps the fixed architecture, batch, and topology, and is launch-blocked pending the signed combined source and the staged gates.

## Gates and resource boundaries

| Gate | Minimum intended placement | Required evidence before moving on |
| --- | --- | --- |
| Codec | 1 node, 1 GPU, `cscs` reservation | Exact typed FNUZ payload, FP32 scale and BF16 decode, generated gfx942 path |
| Expert component | 1 disjoint node, 1 GPU, `cscs` | Both FCs' `TN`, `NN`, `NT` in native kernels, matching-format arithmetic and probability gradients, zero padding, ragged/empty behavior, refresh/lifetime and FP32 accumulation; FN deltas reported separately |
| Transport | 4 nodes × 4 ranks, `cscs` | EP16/CXI, width 1792 / 56 scale bytes, 8192 source rows and top-8, exact association, async/reverse BF16 and FP32 probability gradients |
| Combined schedule rehearsal | After component passes; 8 nodes for PP2/VPP2 with full EP16, or a narrower isolated schedule probe if sufficient | Actual per-layer expert/latent/sequence/MBS shapes, distinct compute and transport streams, delayed writes/ready counts, optimizer consumption and two successive weight generations; a reduced-depth rehearsal is not Chonk fit or throughput evidence |
| Full-layout fit | 16 nodes × 4 ranks on general `mi300`, only after combined gate | Untouched 42-layer workload at MBS2/GBS4096 and PP4/VPP2; peak per-rank HBM, initialization, compilation, collectives, optimizer, timing and checkpoint costs |
| Checkpoint / cache | Same qualified workload for restore and comparable repetitions | `torch_dist` structure and readable tensor/momentum/gain payloads; actual resume compared with a continuous control; verified cache hydration and quiescent, checked, immutable publication |
| Throughput | 16 × 4 on general `mi300`, two disjoint-in-time warm 60-update repetitions | Both contiguous windows 11–26 and 45–60, no omitted slow samples; placement plus full run evidence |

Exact component argv and seeds belong to the signed component entry points, with a child deadline smaller than each freshly specified allocation deadline.
Probes use `procedure.kind = "probe"` to execute the manifest-verified entry point without checkpoint arguments or shared cache mounting/publication.
Before submission record occupancy and eligible nodes, excluding unrelated allocations and counting all active or submitted investigation allocations toward the 16-node combined cap.
Distributed component failures stop peers via the owned runner; do not reuse failed layouts or adjust acceptance thresholds after seeing a GPU result.
Choose longer full-layout deadlines only from fresh fit and timing data.

## Existing evidence

- Source and ELF evidence identified the six TE/HipKittens operations; GPU job `756732` independently verified the actual dispatch and numerical gate.
- CPU probes compared two rank-3 expert matrices against per-expert rank-2 matrices on identical prescribed FP32 gradients for FC1 and FC2 at the actual Chonk widths.
  Over three updates they check gate/up blocks, gain axes and moments, momentum, bare row normalization, and FP32/BF16 weights without changing optimizer math.
  This used image 910's Emerging Optimizers and CPU Torch 2.11, not the GPU training stack.
- CPU tests cover the aligned DDP callback contract and explicit BF16 model-parameter version increment.
- No schedule, fit, restore, cache-reuse, or performance verdict has been accepted for this recipe.

## Expert component review boundary

Worktree: `/ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-experts`.
Branch: `experiment/amd-chonk-fnuz-experts`.
Parent: `e242f3c3c1136aeae498529bfde5e06bda9a7cca`; no component dependencies.
Suggested signed commit subject: `Add resident gfx942 FNUZ routed expert GEMMs`.

| Reviewed path | Expected Git blob |
| --- | --- |
| `megatron/core/transformer/moe/experts.py` | `63be6b5fcd11d36e9bf6f06ccacd06fe0a2e43e5` |
| `megatron/core/transformer/moe/resident_fp8.py` | `14f6592af2fd3181b4031898ef6beb70d3d1df4c` |
| `tests/test_utils/python_scripts/qualify_resident_fnuz_experts.py` | `2ec1d640099c9ad3b6bc6fc8542f066e6c192700` |

The independent probe's CPU mode passed with software GEMMs and mocked streams.
The GPU probe pins actual-width ragged, skewed and all-empty fixtures, matching-format 1.8% relative L2 and 4% scaled-max limits, direct FP32 beta checks, and six HIP traces with native kernel names.
It reports FN deltas separately.
It exercises in-memory model state loading; `torch_dist` restoration remains a distinct gate.

The first three expert attempts pinned verified user-signed commit `86c89189fe41e4145a02f4f5d705f509f2c5d339`.
The signature matches the e242 signer (`FB605768E5C3B6BE52CA4B09B5C8CB8659FA42E6`), its sole parent is e242, all three blobs match the table, and the worktree was clean at verification.
The initial plan requested one reserved node, one task and one GPU, 48 CPUs, 20 minutes of allocation time, and a 600-second probe child deadline.
The approved corrective plan uses core binding because Slurm rejected `map_ldom:0` for the one-task, 48-CPU step:

```bash
uv run --locked apertus plan experiments/chonk-native-fnuz-experts-i910bfcf936d3 \
  --submit --reservation cscs --gpus-per-node 1 --cpus-per-task 48 \
  --cpu-bind cores --time 00:20:00 --cache-mode cold
```

The runtime retains per-rank logs and the six trace files beneath the unique `artifacts/experiment-data/runs/chonk-native-fnuz-experts-i910bfcf936d3/<run-id>/output/`.
The source snapshot and frozen tooling are verified before execution; this probe cannot write or read the shared compiler-cache mount.

| Job | Run suffix | Outcome |
| --- | --- | --- |
| `756602`, `nid002774` | `20261120T135519Z-fc2c1f31` | The `srun` client exited with SIGSEGV in Pyxis before the step. The preserved core shows the EDF path code dereferenced missing `HOME` in the allowlisted environment. |
| `756603`, `nid002774` | `20261120T135741Z-5db52c7d` | A private project-owned `HOME` resolved the first failure. Slurm then rejected `map_ldom:0` with `Entire node must be allocated for map_ldom` for the partial-CPU step. Pyxis also logged that both `EDF_IMAGESTORE` and `SCRATCH` were absent and it would continue without its image cache. |
| `756604`, `nid002774` | `20261120T135953Z-54ee3ebe` | Corrective binding worked and the expert quantizer's GPU fixture passed on gfx942. The job failed at the first GEMM call: `te_general_grouped_gemm` rejected `m_splits=None` at the Python/C++ boundary, before any GEMM launch. |

Neither of the first two attempts entered the container or started a GPU probe rank.
Keep both failed runs; do not reuse their directories or change the component source, image, or numerical limits.
The one-rank recovery retains the private launcher `HOME`, passes the documented site `SCRATCH` path for the image lookup, and selects `--cpu-bind cores` with 48 CPUs.
Core binding is only a single-rank diagnostic change; it does not change the four-rank EP16 or full-model binding policy.
The corrective submission executes outside the agent sandbox with normal host filesystem access, using the launcher allowlist below plus Slurm-managed and frozen image variables.
From `/ritom/scratch/cscs/boeschf/apertus-amd`, the approved expert command was:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-experts-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-experts \
  --submit --reservation cscs --gpus-per-node 1 --cpus-per-task 48 \
  --cpu-bind cores --time 00:20:00 --cache-mode cold
```

### Expert binding repair: signed follow-up

The image's Python wrapper forwards its `m_splits` argument unchanged, but the C++ entry point takes a non-optional `std::vector<int64_t>` even with separate destinations.
Supply the integer list of padded token counts from the leading axis of logical B for `TN`, `NN` and `NT`.
This changes no native kernel, scale layout, precision, tensor, or numerical criterion.
The CPU lifecycle and new six-operation list-call contract check passed, as did `git diff --check`.

Use the same expert worktree and branch, with parent `86c89189fe41e4145a02f4f5d705f509f2c5d339`.
Suggested signed subject: `Pass explicit token splits to TE list GEMM`.

| Follow-up path | Expected Git blob |
| --- | --- |
| `megatron/core/transformer/moe/resident_fp8.py` | `555eaf6cae57b7fbaf6a07b1c7e3d2354c6106c4` |
| `tests/test_utils/python_scripts/qualify_resident_fnuz_experts.py` | `7d1a4fc22055042e605acce7609314314aa1cfd0` |

The [expert declaration](../chonk-native-fnuz-experts-i910bfcf936d3/experiment.toml) now pins user-signed `8acb7858ce4aeece86694ea4cdf01c35fc18a58f`, verified against the same signing identity, sole parent, and both blobs above.
Expert job `756614` on `nid002774` tested this pin in run `20261120T140944Z-cdff4bf6`, with the prior corrected resources and unchanged numerical limits.
All six exact component fixtures passed, and the six HIP traces each contain two gfx942 `micro_tk` GEMMs with native `__hip_fp8_e4m3_fnuz` operands.
Forward and dgrad traces show BF16 output, and the two wgrad traces show FP32 output with the fixture verifying nonzero prior FP32 destination accumulation.
The composed skewed fixture failed at expert 15's FC2 output: relative L2 `0.0180838443338871` exceeded `0.018`, while scaled maximum `0.02393617108464241` was below `0.04`.
This stops the composed expert gate.
No relaxation, source change to the training adapter, or inference about the cause follows from that one observation.

### Expert oracle diagnostic: signed follow-up

Worktree: `/ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-experts`.
Branch: `experiment/amd-chonk-fnuz-experts`.
Parent: `8acb7858ce4aeece86694ea4cdf01c35fc18a58f`.
Suggested signed subject: `Diagnose skewed native FNUZ FC2 oracle mismatch`.
The only changed file is `tests/test_utils/python_scripts/qualify_resident_fnuz_experts.py`, reviewed Git blob `40902001b206fcb74bb2221c4f43a180c564b257`.
The normal component run retains the original inputs and tolerances; the CPU lifecycle, list-call contract and syntax checks passed.
The diagnostic uses the exact failing 1025-token fixture and compares activation and weight cast bytes and FP32 decoded operands, native and independent FC1/FC2 results with both shared and independent operands, and SSSGLU on identical BF16 FC1 output.
It writes one `FNUZ_EXPERT_ORACLE_DIAGNOSTIC` record and cannot qualify the expert component on its own.

The [diagnostic declaration](../chonk-native-fnuz-expert-oracle-i910bfcf936d3/experiment.toml) pins `50b26ce93c9d6d7356bd5b0d32240631c247083f`, verified against the e242 signer, the sole parent, and the one reviewed blob.
The approved run uses the same one-node `cscs` placement, one GPU, 48 CPUs, `cores` binding, private launcher environment, 600-second child deadline and 20-minute outer deadline as the signed expert probe.
The diagnostic is a different command from qualification: it needs gfx942 and will execute outside the agent sandbox with normal host filesystem access in the pinned image, using only the selected launcher environment below plus Slurm-managed and frozen image variables.
It runs from the Apertus workspace, freezes the committed source, and writes only to a fresh run directory under `artifacts/experiment-data/runs/chonk-native-fnuz-expert-oracle-i910bfcf936d3/` and job-owned scratch.
It cannot hydrate or publish shared compiler caches.

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-expert-oracle-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-experts \
  --submit --reservation cscs --gpus-per-node 1 --cpus-per-task 48 \
  --cpu-bind cores --time 00:20:00 --cache-mode cold
```

Do not retry the failing acceptance case until the source or oracle cause is identified.
Diagnostic job `756723` completed in 1:04 on `nid002778`, with clean teardown and no cache publication.
The [diagnostic log](../../artifacts/experiment-data/runs/chonk-native-fnuz-expert-oracle-i910bfcf936d3/20261120T145058Z-bcd6752f/output/rank-0.log) reproduces the `0.0180838443338871` FC2 relative-L2 failure exactly, and the adapter and explicit native chain are bit-identical.
SSSGLU is bit-identical given the same BF16 FC1 output.
Given the same native quantized operands, FC1 and FC2 relative-L2 errors against FP32 dequantization and matmul are `5.0565e-5` and `4.6704e-5`, respectively.

### Matching-format oracle repair: signed follow-up

The original Torch expression `240.0 / amax` implements an FP32 reciprocal and then an FP32 multiply; the installed TE quantizer uses the directly rounded FP32 division `__fdiv_rn(240, amax)`.
For example, on the preserved fixture with a block maximum of `2.578125`, the two multipliers are `93.09090423583984` and `93.09091186523438`.
With input `-0.494140625`, they produce scaled values of `-45.999996185302734` and `-46.0`, on different sides of the FNUZ round-to-even decision, giving byte codes `235` and `236`.
With the exact seeded 1025-row input on CPU, the old-versus-corrected oracle comparison reproduces **1,381 differing payload bytes** and **447,192 differing FP32 decoded values**, matching the retained GPU TE-versus-old-oracle comparison.
Both relative-L2 input errors are approximately `0.00241653`; do not infer a whole-component GPU pass from this match.

Only the independent matching-format oracle changes: use directly rounded FP32 division, with the TE finite-scale cap for the source dtype.
The native adapter, FN comparison, fixtures and `0.018` relative-L2 / `0.04` scaled-max limits are unchanged.
The CPU lifecycle, list-GEMM and new exact midpoint regression passed; the focused Apertus suite passed 104 tests.

Worktree: `/ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-experts`.
Branch: `experiment/amd-chonk-fnuz-experts`.
Parent: `50b26ce93c9d6d7356bd5b0d32240631c247083f`.
Suggested signed subject: `Match TE FNUZ oracle scale division rounding`.
The only changed file is `tests/test_utils/python_scripts/qualify_resident_fnuz_experts.py`, reviewed Git blob `bffcb5c30e6c99d58723f9a29a04c30556a97b54`.

The [expert qualification declaration](../chonk-native-fnuz-experts-i910bfcf936d3/experiment.toml) now pins signed commit `cfbf192c765b4add2de5f24f47e3462e3303b430`, verified against the sole parent, the reviewed blob, and the e242 signer.
Job `756730`, run `20261120T150729Z-60396e23`, reruns the complete expert gate under explicit approval, not just the skewed case.
The [expert command above](#expert-component-review-boundary) uses the same private launcher environment, one `cscs` reservation node, one gfx942 GPU, 48 CPUs, `cores` binding, 600-second child deadline and 20-minute outer deadline as job `756614`.
It executes outside the agent sandbox with normal host filesystem access in the same pinned image, without shared cache hydration or publication, and writes to a fresh directory under `artifacts/experiment-data/runs/chonk-native-fnuz-experts-i910bfcf936d3/`.
If the repaired oracle misses a fixed limit anywhere, retain the failure, diagnose it and keep the combined training gate blocked.

Job `756730` on `nid002774` ended after 1:10 with clean teardown and all six native traces preserved.
It passed the exact native fixtures, the revised oracle checks for the active ragged and skewed experts, and the first two delayed-wgrad comparisons, then stopped in the all-empty snapshot loop.
The test used `tuple.index(param)`, which attempted to convert elementwise comparison between different Torch parameters to a Boolean.
This is a harness failure, not a numerical verdict on the all-empty drain or the subsequent refresh/restore checks.
See the [rank log](../../artifacts/experiment-data/runs/chonk-native-fnuz-experts-i910bfcf936d3/20261120T150729Z-60396e23/output/rank-0.log).

### All-empty snapshot check: signed follow-up

Use the same expert worktree and branch, with parent `cfbf192c765b4add2de5f24f47e3462e3303b430`.
Suggested signed subject: `Compare empty FNUZ drain snapshots in callback order`.
The only changed file is `tests/test_utils/python_scripts/qualify_resident_fnuz_experts.py`, reviewed Git blob `498fbf404c0b4843969f84040c2101a040a958e3`.
The test now compares consecutive drains in verified callback order without comparing parameter tensors for lookup.
The CPU lifecycle probe exercised the same helper with multiple parameters, and `git diff --check` passed.
No training adapter, fixture, numerical limit, or resource setting changed.

The [expert qualification declaration](../chonk-native-fnuz-experts-i910bfcf936d3/experiment.toml) pins signed commit `37a8e6fdca240ca4e582d1d7191e8fdc30577384`, verified against its sole parent, the reviewed blob, and the e242 signer.
Job `756732` on `nid002774`, run `20261120T151442Z-8de91f26`, executes the complete gate after explicit approval with the [same outside-sandbox command and artifact layout](#expert-component-review-boundary), private launcher environment, one gfx942 GPU and 48 CPUs on one exclusive `cscs` reservation node, 600-second child deadline, and 20-minute allocation.
It completed in 1:10 with clean teardown and no cache publication.
The [rank log](../../artifacts/experiment-data/runs/chonk-native-fnuz-experts-i910bfcf936d3/20261120T151442Z-8de91f26/output/rank-0.log) and all six HIP traces passed verification against the signed source snapshot (`29379668b3afa7c6804c64eed6383a771eaea5f17bd527a0691e4db27836d01d`).
The gate covers the native codec, all six native GEMM fixtures, ragged and skewed numerics, two-stream delayed FP32 accumulation, the all-empty drain, BF16 mutation/refresh, and in-memory state restore.
In-memory state restore is not a distributed checkpoint or training restart.

| Output | Worst relative L2 vs matching FNUZ oracle | Worst scaled maximum vs matching oracle | Worst relative L2 between FNUZ and FN oracles, descriptive only |
| --- | ---: | ---: | ---: |
| Forward | 0.06395% | 0.28736% | 9.38% |
| Input gradient | 0.05450% | 0.42017% | 12.65% |
| Probability gradient | 0.02103% | 0.11323% | 10.98% |
| FP32 accumulated weight gradient | 0.06374% | 1.09770% | 12.26% |

The matching-format limits remain 1.8% and 4%, respectively.
These FN-versus-FNUZ fixture differences do not establish training equivalence or training degradation.
Combined training remains blocked pending the signed integration and schedule qualification.

## Integration code: signed handoff

Worktree: `/ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-integration`.
Branch: `experiment/amd-chonk-fnuz-integration`.
Parent: `e242f3c3c1136aeae498529bfde5e06bda9a7cca`.
Suggested signed subject: `Integrate resident FNUZ selectors and delayed FP32 gradient readiness`.

| Path | Expected Git blob |
| --- | --- |
| `megatron/core/distributed/distributed_data_parallel.py` | `765972a443e0dcb9d7e26894c5a4bb2ebcaf8de1` |
| `megatron/core/optimizer/optimizer.py` | `14ce4aaabbc5af04df617a1c33eb7d397b465005` |
| `megatron/core/transformer/transformer_config.py` | `d20e2516d9fc01a97bf02746a943b9dde6d1a0ce` |
| `megatron/training/arguments.py` | `29fd04446c3509f5f51fb8d5218d01b4721992bf` |
| `tests/unit_tests/distributed/test_resident_fp8_grad_ready.py` | `67ccfd4a22d5e2f4eee871e0c4a717fb0280244c` |
| `tests/unit_tests/optimizer/test_resident_fp8_optimizer_mapping.py` | `ced220e70b5b4d91d86d1fdbc1577b70ff850eb6` |

This slice adds fail-closed selectors, the delayed FP32 gradient-ready callback and stream waits, and explicit weight version invalidation after the optimizer writes authoritative BF16 parameters.
The four DDP/version contract tests and four optimizer-layout tests passed on CPU; `git diff --check` passed.
The standalone integration commit `1a3e50dd4cf7d51a3ce80b08523889eb16198784` was verified against its sole e242 parent, all six reviewed blobs, and the established signer.
Neither the standalone integration code commit nor an expert/transport component commit is a combined launch pin.
The signed integration code must be combined through a user-signed merge that retains expert `37a8e6fdca240ca4e582d1d7191e8fdc30577384` and transport `696ff8b7c711754f50b748b6ecaccd72fd00d3ba` as ancestors.
No training job is authorized by this handoff.

## Combined schedule rehearsal: launch review

The clean integration worktree now pins signed merge `4b21bb5781ee6db66952a9b6ab128b688c7dc1d1`, tree `9f0c1d1a76c9aec1c299c45dc24c14bff8b46060`.
The established signer, ordered integration/expert/transport parents, and all 15 changed parent blobs were verified.
The [rehearsal declaration](../chonk-native-fnuz-schedule-i910bfcf936d3/experiment.toml) and the still-blocked full-layout declaration pin this source and image 910.

The rehearsal runs two seed-42 mock-data updates with four MoE layers (three KDA and one attention), PP2/VPP2 `Et|t|t|tL`, EP16, TP/ETP/CP/EDP1, DP16, S4096/MBS2/GBS256 and eight microbatches per update.
The full declaration differs in layers, attention/MoE frequency, PP/layout, GBS, run length, and checkpointing; the rehearsal uses the same environment and remaining optimizer and kernel arguments.
The signed parser, tokenizer and core config were exercised on CPU with device capability, installed TE version and TE fused API availability stubbed, not with a model forward or GPU execution.

The [validator](../validation/chonk_fnuz_schedule.py) rejects any rank that does not finish exactly two updates with the expected interleaved schedule, two drained chunks per rank and 256 delayed-ready events for 32 parameters in each chunk per update.
It requires no outstanding gradient-reduce handles, verifies that all 64 expert master weights receive the exact finalized FP32 gradient views in `md_decoupling`, and checks advanced versions on unchanged BF16 storage, finite resident weights, finite positive gradient norms, and finite LM loss on ranks 16–31 only.
The native EP16 buffer sizes and configuration must match the component gate, and each rank must report CXI initialization, verified imports and clean distributed teardown.
Any nonfinite result, skip, rerun, stale or missing generation, lifecycle error, timeout or missing rank is a stop condition; retain evidence and diagnose before proposing a retry.
This gate does not use checkpoint I/O or shared cache hydration/publication, and will not serve as full-layout fit, restart or throughput evidence.

One new exclusive reservation allocation is requested: Beverin `csstaff` / `mi300` / `cscs`, eight MI300A nodes, four ranks/GPUs and 192 CPUs per node (48 per rank), all allocatable memory and a 40-minute outer limit.
The probe child is limited to 1,500 seconds after source/dataset-helper preparation, with the remainder reserved for setup, checking and teardown.
Slurm chooses the exclusive nodes; the reservation had 32 available nodes at review, the unrelated interactive job `755661` occupied `nid002772`, and held CI `738614` used none.
No investigation job is currently allocated; even counting the unrelated interactive node conservatively the request totals nine of 16.
Recheck occupancy and reservation capacity before submitting, and do not reuse or modify either unrelated job.

The batch and compute steps execute **outside the agent sandbox with normal host filesystem access**.
The launcher inherits only the five variables below, plus Slurm-managed fields and the runner's explicit settings; the container adds image defaults, the declaration and `config.toml` environment, EDF defaults, and runtime-owned rank, rendezvous and private cache paths.
No agent credentials, uenv, home or library path are forwarded.
From `/ritom/scratch/cscs/boeschf/apertus-amd`, the proposed exact command after approval is:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-schedule-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-integration \
  --submit --reservation cscs --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 00:40:00 --cache-mode cold
```

The runner generates `job.sh` (`--exclusive`, `--uenv-passthrough=ignore`, `block:block`) and launches one `srun` step with `pmix`, `disable_rdzv_get`, one GPU per task and `--gpu-bind=none` from the approved run.
Run files go under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-schedule-i910bfcf936d3/<run-id>/`; committed source snapshots go under the adjacent `experiment-data/sources/`.
Node-local work and private rank caches use the runner-owned `/dev/shm/apertus-amd/<uid>-<job-id>-<run-id>-<node>` directories.
The user approved this exact launch; only the rehearsal guard was removed.
The runner submitted job `756745` once on `nid[002920,002922,002924,002926,002928,002930,002932,002934]`, disjoint from job `755661`.
The [immutable run](../../artifacts/experiment-data/runs/chonk-native-fnuz-schedule-i910bfcf936d3/20261120T153816Z-e28c5123/) froze source archive SHA-256 `f2970059a14ab437667335974024b1d8546e0214aa9a724f1da2461435523596` and validator SHA-256 `fce93af7c89a301413d93876bf1fc9b26dfe0b48a6338722e8937d3300a6abdb`.
The rehearsal guard is back in place after submission; this approval does not authorize a retry or the full-layout run.
Startup records show 32 gfx942 ranks, 48 bound CPUs per rank, cold private caches, and eight dataset-helper preparations.
Independent CPU parsing of the full declaration with the same hardware/TE capability stubs resolved decoder chunks `(3,5)`, `(6,6)`, `(6,6)`, `(5,5)` by physical PP rank, 31 KDA and 39 MoE layers, padded vocabulary 200064, and 128 microbatches at MBS2/GBS4096.
This confirms the full input contract only, not its GPU memory or timing.

Job `756745` exited `1:0` after 9:08 and did not pass the two-update gate.
All 32 rank logs show CXI initialization, and an offline check with the frozen validator accepted every rank's update-1 record: 256 delayed-ready events per chunk, all 64 FP32 optimizer gradient views per rank, advanced BF16 versions, and finite resident weights.
The gradient norm was 2.635089 on every rank, and the LM loss was 12.715135 on all 16 loss-stage ranks.
After the optimizer step, Megatron's `report_memory()` called `torch.cuda.device_memory_used()` because of `--log-device-memory-used`; the pinned image's Torch attempted to import `amdsmi` and raised `ModuleNotFoundError` on all 32 ranks.
There is no update-2, post-training transport snapshot, or successful teardown verdict.
The 417.9-second first update includes cold startup work and is not a steady-state timing sample.
The narrow retry candidate is to omit `--log-device-memory-used` while keeping Torch allocator statistics and all training settings unchanged; do not modify the pinned image or retry without approval.
The full-layout declaration also contains this flag; total device memory telemetry for fit needs a separately verified source.

The user approved one retry with that sole argument removal and the same outside-sandbox command and limits.
The reservation review found a 16-node image-910 Chonk EP16/UCCL profiling job `756820` under another project user; treat it as potentially part of the investigation until it finishes or its scope is clarified.
The retry was held until `756820` was terminal and a fresh scheduler check confirmed headroom under the 16-node cap.
Job `756991` was then submitted once on the same eight nodes as `756745`, disjoint from the other active allocations.
The [retry artifacts](../../artifacts/experiment-data/runs/chonk-native-fnuz-schedule-i910bfcf936d3/20261120T160622Z-18e279da/) retain the same source archive, validator, runner tooling, image, resources, and environment; only `--log-device-memory-used` was removed.
The rehearsal guard is back in place.

**The reduced schedule gate passed in job `756991`.**
Slurm completed in 9:20 with exit code `0:0`, and the runner and [all-rank checker](../../artifacts/experiment-data/runs/chonk-native-fnuz-schedule-i910bfcf936d3/20261120T160622Z-18e279da/output/checks.json) both passed.
All 32 ranks reported two accepted updates, expected EP16/CXI configuration and buffer sizes, valid imports, and clean distributed teardown; all eight node leads recorded runner cleanup.
Each rank delivered 256 delayed-ready notifications per chunk per update and passed 64 completed FP32 gradient views to the optimizer before advancing the resident BF16 weight versions.
Resident weights stayed finite, and there were no skipped updates or reruns.

| Update | LM loss on loss-stage ranks | Gradient norm on all ranks |
| --- | ---: | ---: |
| 1 | 12.715216 | 2.635098 |
| 2 | 12.707118 | 2.608146 |

There was no shared-cache publication.
Startup and cold compilation dominate the first update, and the reduced rehearsal's displayed timing is not a throughput measurement or a basis for the full-layout walltime.
The next gate is a separately reviewed short 16-node, 42-layer PP4/VPP2 fit at S4096/MBS2/GBS4096 with allocator and total-device memory telemetry kept distinct.
Full-layout fit, distributed checkpoint/restart, cache reuse, and throughput are still unqualified.

## Full-layout fit: launch review

The [fit declaration](../chonk-native-fnuz-fit-i910bfcf936d3/experiment.toml) retains 42 layers, 39 MoE and 31 KDA layers, 64 ranks, PP4/VPP2/EP16, DP16, S4096/MBS2/GBS4096 and 128 microbatches per update on the same signed source and image.
Its only differences from the full measurement argv are the two-update length, the final save at update 2, the runner-supplied destination, and omission of `--log-device-memory-used` because image 910's Torch cannot import `amdsmi`.
There is no load, asynchronous save, shared cache access, or profiling.
The probe is for memory and timing, not integrity, restoration, training parity, or steady-state throughput.

The [fit observer](../validation/chonk_fnuz_fit.py) requires all 64 ranks to report the fixed layout, native EP16/CXI, two finite unskipped updates without reruns, one final save and clean teardown.
It records startup through first training-step entry, scheduler and update boundary durations, compiler counters, EP16 buffer sizes, allocator peaks through save and teardown, and HIP `mem_get_info()` snapshots separately.
An unavailable HIP snapshot is recorded explicitly and does not turn allocator peaks into a device-usage estimate.
It measures the save and inventories the checkpoint without reading tensor payloads.
Expert weights, FP32 masters, and optimizer state put the checkpoint on the order of 1 TB; that is a storage estimate, not a measurement or quota confirmation.
Stop and retain the artifacts on nonfinite values, missing ranks, an incomplete save, OOM, or deadline; no blind retry or extension.

The selected source's parser, tokenizer, and config passed on CPU with device and TE availability stubbed.
The focused runner, probe and validator suite passed 173 tests.
The cold fit budget is 2,700 seconds from training child start through checkpoint and teardown, within a 60-minute outer allocation.
Neither bound was taken from historical smaller-batch throughput; the full fit will provide the timing for a later bounded run.

Placement is one new `csstaff` allocation on general `mi300`, with no reservation, 16 exclusive x86_64 MI300A nodes, four GPUs/ranks and 192 CPUs per node, all allocatable memory, `block:block`, `map_ldom:0,1,2,3`, `pmix`, `disable_rdzv_get` and `--uenv-passthrough=ignore`.
The live review initially held this launch while checking whether another user's profiling job `757060` counted toward the investigation cap.
The user clarified that the cap counts only jobs submitted for this investigation across both Slurm pools.
Do not touch the unrelated interactive and CI jobs, reuse other allocations, or submit while doing so would exceed the combined investigation cap.

The batch and compute steps execute **outside the agent sandbox with normal host filesystem access**.
The host allowlist is exactly `HOME`, `USER`, `LOGNAME`, `PATH` and `SCRATCH` as below, in addition to Slurm-managed fields; the container uses the identical image and site/declaration environment as the rehearsal plus the runner-owned launch values.
From `/ritom/scratch/cscs/boeschf/apertus-amd`, the proposed command is:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-fit-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-integration \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold
```

Frozen inputs, logs and the checkpoint live under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-fit-i910bfcf936d3/<run-id>/`; checkpoint shards are in `output/checkpoints/iter_0000002/`.
Source snapshots live under the adjacent `experiment-data/sources/`; private preparation and caches are under the runner-owned `/dev/shm/apertus-amd/<uid>-<job-id>-<run-id>-<node>` on each node.
The user approved this exact one-shot operation.
At submission, no other job submitted for this investigation was active or pending, and 58 general-partition four-GPU nodes were idle.
Job `757063` was submitted once on `nid[002408,002412,002414,002416,002418,002420,002422,002424,002426,002440,002442,002444,002446,002448,002450,002452]`.
The [fit run](../../artifacts/experiment-data/runs/chonk-native-fnuz-fit-i910bfcf936d3/20261120T164117Z-91ee450f/) froze the reviewed source archive and fit validator; the fit guard has been restored, and the 60-update measurement declaration stays blocked independently.
All 64 ranks reached the first training step and logged native CXI initialization.
During update 1, the 16 ranks in the third physical pipeline stage (ranks 32–47) reported `DeepEP error: timeout (dispatch CPU)` inside `fused_fp8_dispatch_fwd`.
No completed update, checkpoint, or full-layout fit was verified.
The checkpoint directory contains only the initial `progress.txt`, not a tracker or shards.

### `757063` postmortem: OOM kill and dispatch timeout

Slurm had already stopped the job when cancellation was requested: `FAILED` after 10:33, exit `1:0`, with no active job left to cancel.
All 16 node leads recorded runner cleanup.
The final `launcher.log` reports an `oom_kill` event and marks `nid002450` (tasks 56–59, physical PP stage 3) `Out Of Memory`.
The runner identifies rank 59's training child as exiting with signal 9.
This is direct evidence of an OOM kill, not a Torch allocator `hipErrorOutOfMemory`; the accounting record does not identify which allocation or memory consumer pushed the node over its limit.
The 16 DeepEP tracebacks come from a different physical stage (PP stage 2), waiting in the CPU-side `internode_prepare` path.
Loss of a downstream rank could explain the upstream dispatch timeout, but the runner's error propagation and log modification times do not prove the ordering of the OOM event and transport stall.

Only ranks 32–47 retained fit-observer records, all with zero completed updates.
At first-step entry on those ranks, the Torch allocator had 24.45–24.65 GiB reserved and HIP reported 80.91–82.75 GiB free out of 128 GiB per device.
No equivalent memory sample survived from the OOM node; neither these snapshots nor Slurm's per-task MaxRSS measure its late node-wide peak.
The failing PP stage also has the largest parameter count per rank: about 3.21 billion including the output head, versus 3.01 billion on each middle stage and 2.42 billion on the first stage.

The reduced rehearsal is not a memory proxy.
At balanced routing, 8,192 input tokens with top-8 give about 65,536 routed rows per rank per MoE layer and microbatch.
The two saved rowwise FNUZ operands plus FP32 scales are roughly 363 MiB per layer-microbatch, and the four queued wgrad operands plus their scales are roughly 602 MiB per delayed contribution, before padding and physical allocator layout.
Using the pinned 1F1B warmup table, the nominal saved-operand volume alone across physical stages is 7.09, 19.14, 14.89 and 8.86 GiB per rank, respectively, before ordinary activations, workspaces, communication, queued wgrad, or host-side and compiler memory.
These are source-derived size estimates, not an observed pre-OOM breakdown or a diagnosis of which tensor caused the kill.

The next diagnostic should obtain the timestamped Slurm/kernel OOM record for `nid002450` if available and persist lightweight node/cgroup usage, limit, `memory.events`, per-rank allocator peaks, and schedule progress before failures rather than only on Python exit.
Correlate the OOM event with rank progress before deciding whether to fix resident allocation/lifetimes or transport.
Do not lengthen the dispatch timeout, change the fixed batch/layout, or submit a blind rerun.

### Placement retry excluding `nid002450`

The user requested one rerun of the same fit with `nid002450` excluded.
The original fit command was used with the sole launch option `--exclude nid002450`, which the runner records in the resolved resources and passes to Slurm as `#SBATCH --exclude=nid002450`.
The focused suite passed 47 CPU tests, and the resolved plan matched `757063` apart from placement exclusion and the runner code needed to forward it.
Job `759575` was submitted once on general `mi300` with no other active investigation allocation, and Slurm confirmed that none of its 16 allocated nodes is `nid002450`.
The [retry artifacts](../../artifacts/experiment-data/runs/chonk-native-fnuz-fit-i910bfcf936d3/20261123T083349Z-52941268/) retain the same source archive, validator, image, workload, environment, and deadlines as `757063`.
This tests whether failure recurs elsewhere; it does not isolate a node effect or fix the OOM.
The fit launch guard is back in place.

Job `759575` failed after 9:47 (`1:0`) with `nid002450` excluded.
The initial wait for ranks 32–35 on `nid002456` cleared; all 64 ranks entered the first step and reported native CXI initialization.
Slurm recorded an `oom_kill` and marked `nid002484` (tasks 56–59, fourth physical PP stage) `Out Of Memory`.
The runner recorded child `SIGKILL` for ranks 55 and 59, but the launcher names only `nid002484` as OOM, so the rank-55 signal alone does not establish a second OOM.
Slurm sampled a maximum task RSS of 50,748,420 KiB on rank 59; this is not a node or GPU memory peak.
No rank reported a DeepEP dispatch timeout, no update completed, and `output/checkpoints/` contained only `progress.txt`.
All 16 node leads recorded runner cleanup.
The same PP stage failed with OOM on two different nodes; excluding `nid002450` is not a remedy, and the OOM can recur without a logged dispatch timeout.
The allocation source is still unknown; a further diagnostic should record the hard-to-retain pre-failure memory evidence described above.

### Full-layout OOM telemetry: launch review

The [OOM probe](../chonk-native-fnuz-oom-i910bfcf936d3/experiment.toml) keeps the signed source, image, environment, full 42-layer PP4/VPP2/EP16 model, S4096/MBS2/GBS4096, and optimizer unchanged.
It runs one update, with no checkpoint I/O, cache hydration/publication, new precision policy, compiler cap, or transport timeout changes.
Every supervisor appends five-second process-tree samples and a final sample when it observes exit or peer failure.
The 16 node leads add node memory, `/dev/shm`, and visible cgroup usage, limit, peak, event, and category counters.
The [validator](../validation/chonk_fnuz_oom.py) flushes per-rank allocator and virtual-microbatch entry/exit records before teardown, and samples HIP free device memory at step entry and about every five seconds when schedule calls return.
The timelines use host wall-clock timestamps and retain the last available observation; they cannot guarantee the instantaneous peak, a final sample on `SIGKILL`, or cgroup visibility.
The probe passes only if all ranks complete one finite update, report native CXI, and tear down cleanly.
If it fails, use the retained JSONL, Slurm and rank logs to distinguish host/cgroup pressure from rising device allocations, without treating a missing final sample as a zero.

183 focused CPU and scheduler-stub tests passed, including a supervisor test that retains samples after the training child is killed.
No investigation job was active or pending at review, and 35 eligible general-partition nodes were idle.
Recheck the 16-node cap before launch and leave unrelated jobs untouched.
The request retains the prior fit limits: 16 exclusive general `mi300` nodes on `csstaff`, 64 GPUs, 48 CPUs per rank, all allocatable memory, `pmix`, `disable_rdzv_get`, uenv passthrough `ignore`, a 60-minute allocation, and a 2,700-second child deadline.
Keep `nid002450` excluded as in `759575`; do not select nodes based on the observed failure.
The Slurm task runs **outside the agent sandbox with normal host filesystem access**.
Use the same host allowlist as the fit plus Slurm-managed and frozen runtime environment.
From `/ritom/scratch/cscs/boeschf/apertus-amd`, the proposed exact one-shot command is:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-oom-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-integration \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450
```

The immutable run goes under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-oom-i910bfcf936d3/<run-id>/`.
Live samples are `output/host-memory-rank-*.jsonl` and `output/gpu-progress-rank-*.jsonl`.
The user approved the exact command, and job `759592` was submitted once after confirming no other active investigation job and 33 eligible idle general-partition nodes.
Slurm confirmed `nid002450` is excluded; it placed the diagnostic on the same 16 nodes as `759575`.
The [run](../../artifacts/experiment-data/runs/chonk-native-fnuz-oom-i910bfcf936d3/20261123T085423Z-4fc52399/) froze the verified source archive and reviewed telemetry wrapper.
The one-shot guard is back in place; neither a retry nor a full fit is authorized by this review.

#### `759592` live evidence

All 64 ranks entered update 1 and initialized native CXI.
The supervisor observed rank 59 exit with signal 9 at 10:04:08.898 site time, on `nid002484`, during the last physical stage's fifth warmup call.
No update completion or DeepEP dispatch timeout appeared in the rank logs.
The final-stage node leads sampled `MemAvailable` minima of 0.027, 0.089, 0.948, and 6.720 GiB across those four nodes.
On the rank-59 node, `MemAvailable` fell from 141.8 GiB to 0.95 GiB in about 20 seconds while node `Shmem` rose from 9.6 to 69.9 GiB; `/dev/shm` mount usage only moved from 3.52 to 3.53 GiB.
The node's task/job cgroup files were not visible in that container.
Rank 59's last HIP snapshot, about 37 seconds before exit, still showed 63.35 GiB free of 128 GiB; the last logged Torch reserved peak was 46.62 GiB.
Those device samples did not measure the kill instant or rule out device-backed allocations contributing to shared physical memory pressure.
Inductor reported 32 compile threads despite `MAX_JOBS=8`; rank 59's sampled process tree included 33 descendants with a summed `RssAnon` of roughly 12.3 GiB, which is not unique physical memory.
The abrupt rise in `Shmem`, nearly flat `AnonPages`, and unchanged `/dev/shm` usage distinguish the observed spike from compiler RSS and ordinary `/dev/shm` files alone; these counters do not establish the mapping owner.
Correlate a timestamped node OOM record and the large shared mappings with warmup before attributing the surge to a particular library.

#### Compiler-cap diagnostic: launch review

The user requested cancellation and a compiler-capped resubmission, and Slurm acknowledged the cancellation of `759592` at 15:14.
At the review, the old job was still `COMPLETING` on two nodes; wait for all of its nodes to be released before requesting 16 more.
The replacement adds `TORCHINDUCTOR_COMPILE_THREADS=4` to the diagnostic declaration, leaves `MAX_JOBS=8` unchanged, and checks the effective Inductor value on every rank before Megatron starts and again at update entry.
The one-update/no-save workload, telemetry, source, image, launcher allowlist, output root, deadlines, placement constraints, and runner tooling otherwise match `759592`.
The focused CPU suite passed 56 tests.
This is a controlled attempt to recover headroom, not an explanation of the `Shmem` surge.
The exact command and resources are the same as in [the OOM telemetry review](#full-layout-oom-telemetry-launch-review), with the updated diagnostic declaration and validator; the run still executes outside the sandbox with normal host filesystem access.
The user approved the command and, after `759592` fully released its nodes, the runner submitted job `759605` once.
The [new run](../../artifacts/experiment-data/runs/chonk-native-fnuz-oom-i910bfcf936d3/20261123T091852Z-4616adc9/) is independent of the cancelled run; the launch guard is back in place.

All 64 ranks in `759605` verified the four-thread limit at startup and at update entry, and all reported native CXI initialization.
The supervisor observed rank 55 on `nid002484` exit with `SIGKILL` at 10:28:19.832 site time, at the same final-stage warmup boundary as `759592`: call 5, forward virtual microbatch 4, no backward call.
The last live sample retaining the victim's RSS shows five descendants, versus 33 on rank 59 in the uncapped diagnostic.
On `nid002484`, the lowest sampled `MemAvailable` was 1.44 GiB with 69.69 GiB `Shmem` and 3.53 GiB used on the `/dev/shm` mount; another final-stage node fell to 0.52 GiB available.
The final-stage shared-memory surge therefore persisted despite the effective compiler cap.
No completed update or DeepEP dispatch timeout appeared in the logs.
Slurm ultimately recorded another OOM kill on `nid002484` and terminated `759605` after 16:39 with exit `1:0`.
The next discriminator is the allocation or mapping owner in this forward-only boundary, not another compiler or placement retry.

#### Mapping and output-head attribution: launch review

The pinned PP4/VPP2 overlap schedule gives physical stage 3 five warmup calls: microbatches 0–3 on chunk 0, then microbatch 0 on chunk 1.
Both telemetry runs failed during that fifth call, the first warmup call whose forward includes the last virtual chunk and LM head.
From the signed source, dense logits at `[4096, 2, 200064]` occupy 3.05 GiB in BF16 and the native cross-entropy FP32 conversion occupies 6.10 GiB, per rank, when materialized.
The schedule call also runs MoE before the head; neither those tensor sizes nor a call-5 entry distinguishes the culprit.

The revised observer timestamps and flushes FNUZ dispatch, output postprocess, native loss and FP32-logits boundaries for the first eight schedule calls on all 16 final-stage ranks.
It records tensor shape, dtype and logical bytes where available, plus allocator counters, without retaining tensors or adding GPU synchronization.
The existing host telemetry continues on every rank.
Every ten seconds, the supervisors of the first and last local rank on each final-stage node record up to 32 of the largest resident mappings of 128 MiB or larger from the training leader's `/proc/<pid>/smaps`.
The samples retain backing path, device, inode, offset and RSS/PSS counters, not mapping contents; unavailable reads are recorded explicitly.
Correlate the growth and owner with the last successful boundary.
Do not sum shared mappings across ranks as distinct physical bytes or treat unlabelled, unobserved, or driver-only mappings as zero.
The eight sampled ranks are 48, 51, 52, 55, 56, 59, 60, and 63.

This attribution run keeps the four-thread cap, full architecture and batch, image, source, deadlines, environment, and placement request from `759605`.
It still attempts one update without checkpoint I/O, shared-cache publication or a new numerical path.
The scope is diagnostic; timing is not a benchmark.
If attribution yields no actionable memory change, review a separately labelled shallower model before changing architecture.
Prefer preserving hidden, expert and vocabulary widths, sequence and batch, optimizer, and parallel layout; measure it as a reduced-model result, not full Chonk throughput.
If evidence instead points to the output head, review a bounded-memory loss implementation separately before assuming fewer layers are the best remedy.

194 focused CPU and scheduler-stub tests passed, including mapping parsing and persistence of trace entry on failure.
At review `759605` was terminal, no other investigation job was active or pending, and 34 eligible general-partition nodes were idle.
Use the same exact command, explicit launcher environment and output root in [the OOM telemetry launch review](#full-layout-oom-telemetry-launch-review), with the revised declaration, validator and runner instrumentation.
This is one outside-sandbox run with normal host filesystem access on 16 exclusive `csstaff` / general `mi300` nodes, `nid002450` excluded, a 60-minute allocation and a 45-minute child deadline.
Keep the launch guard until approval and recheck the investigation cap immediately before submitting.
The user approved the command, and the runner submitted job `759635` once after verifying the frozen inputs and confirming no other active investigation job.
The [attribution run](../../artifacts/experiment-data/runs/chonk-native-fnuz-oom-i910bfcf936d3/20261123T094707Z-a5749313/) has its own frozen tooling and retained telemetry; the one-shot launch guard is back in place.

#### `759635` attribution evidence

All 64 ranks entered update 1 and initialized native CXI.
On warmup call 5, all 16 final-stage ranks returned from the traced FNUZ dispatch calls, entered the LM head, and returned from the native loss's FP32 logits conversion.
The trace confirms `[4096, 2, 200064]` BF16 logits (3.05 GiB) and FP32 logits (6.10 GiB) with approximately 6.1 GiB more Torch-reserved memory across the conversion.
Rank 55 on `nid002484` never recorded a loss return and its supervisor observed `SIGKILL` at 10:54:32.131 site time.
Four final-stage ranks returned from the loss and entered call 6; no update completed or DeepEP dispatch timeout was logged.

The eight watched training processes each showed up to two new 8 GiB shared `/dev/zero (deleted)` mappings after the FP32 conversion, with growing resident pages and separate backing inodes on the sampled processes.
On `nid002484`, `MemAvailable` fell from 135.28 GiB just before the head to a sampled 1.31 GiB, and `Shmem` rose from 9.61 GiB to 69.69 GiB while the `/dev/shm` mount remained near 3.53 GiB.
The call trace narrows the failure to the first native loss window after FP32 conversion, rather than a logged dispatch failure.
The mapping metadata identifies anonymous shared mappings, not the library or allocation call that created them.
The first targeted mitigation to review is a bounded-memory output/loss path on the unchanged model, with loss and gradient qualification before training.
Keep a shallower model as a separate fallback if the loss-path change cannot be qualified or does not recover enough headroom.

### Bounded LM output: signed handoff

Worktree: `/ritom/scratch/cscs/boeschf/megatron/amd-chonk-chunked-lm-head`.
Branch: `experiment/amd-chonk-chunked-lm-head`.
Parent: signed integrated Chonk `4b21bb5781ee6db66952a9b6ab128b688c7dc1d1`.
Suggested signed subject: `Bound full-vocabulary Chonk loss with a recomputed token-chunked head`.

| Reviewed file | Expected Git blob |
| --- | --- |
| `megatron/core/models/gpt/gpt_model.py` | `2313863356ff06fa2a9ad956bc341903dd23a044` |
| `megatron/core/models/gpt/chunked_lm_head.py` | `a1dc177bca6a8f209d9c531c87580192cd090c7a` |
| `megatron/core/transformer/transformer_config.py` | `7ff48cab82c85a1d9efef7266ba231d93dbfe2db` |
| `tests/test_utils/python_scripts/qualify_chunked_lm_head.py` | `fd342a338272af90060ee2421134dbb6d377b3e2` |

`--lm-head-token-chunk-size 512` splits the output projection and existing native fused cross-entropy across token positions, not vocabulary.
It is off by default and restricted to the compatible TP1 BF16 training path.
The existing output parameter, state-dict keys and optimizer grouping are unchanged.
Forward saves hidden states, labels and the weight reference rather than any vocabulary-sized logits or softmax; backward recomputes each chunk and emits one output-weight gradient through the original autograd path.
The BF16 and FP32 logits for a 512-position tile total approximately 0.57 GiB, excluding workspaces and backward buffers.
The backward path accumulates BF16 partial weight-gradient products in one FP32 buffer; the reduction order and partial rounding differ from the original unsplit BF16 gradient.

Four CPU/Gloo fixtures passed with Torch `2.9.1+cpu`, compilation disabled, and the signed parent's native fused CE as the reference.
The worst absolute loss difference was `9.54e-7`; input gradients matched in these fixtures, and worst wgrad relative L2 and scaled maximum were 0.282% and 0.500%.
The CPU checks also exercised the real GPT postprocess branch, dense behavior when disabled and for eval/no-label output, flag registration, supported config checks, finite gradients, one weight gradient hook, ragged chunks, and absence of saved dense logits.
This does not establish numerics or memory behavior for image 910 on gfx942, actual GPU DDP behavior, or full-layout fit.

The [GPU component declaration](../chonk-chunked-lm-head-i910bfcf936d3/experiment.toml) now pins signed `aee1e9abab07e644653f71da98e35835059de10d`, tree `736a978d9e0e4b0ab0f846b1001e6fa49f460aae`.
The signature matches the established signer of the Beverin base and integrated Chonk merge; the sole parent and four reviewed blobs match, and the worktree is clean.
The next GPU gate is one gfx942 rank on image 910 with actual shape `[4096, 2, 3584]`, vocabulary 200064, the same native fused CE, and cold private caches.
Predeclared limits are maximum absolute loss error `5e-4`; dgrad relative L2/scaled maximum `1%/3%`; wgrad `1.5%/3%`; all finite; no saved vocabulary-sized logits; at least 3 GiB reduction in the incremental Torch allocation peak.
The allocation peak does not include node-wide shared mappings or non-Torch allocations.
Passing the component permits a separate review of full-layout memory and finite updates with the existing telemetry, not a claim that the shared mapping surge is resolved.

#### Chunked output GPU component: launch review

Use one exclusive node in Beverin `csstaff` / `mi300` / `cscs`, one gfx942 GPU, 48 CPUs bound to cores, all allocatable node memory, a 25-minute allocation and a 900-second child deadline.
There is no dataset build, training run, checkpoint I/O, shared cache hydration or publication.
The key outcomes are full-shape native loss and gradients, persistence of the original weight gradient hook, bounded logits/saves, and incremental Torch allocated peak; any error or missed limit is a failed gate, not authorization to retry.
The Slurm execution is **outside the agent sandbox with normal host filesystem access**.
The command below uses the same explicit host allowlist as prior component checks, with Slurm metadata and the pinned container's image and declaration environment.
From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact proposal is:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-chunked-lm-head-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-chunked-lm-head \
  --submit --reservation cscs --gpus-per-node 1 --cpus-per-task 48 \
  --cpu-bind cores --time 00:25:00 --cache-mode cold
```

Outputs will be under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-chunked-lm-head-i910bfcf936d3/<run-id>/`, committed snapshots under the adjacent `experiment-data/sources/`, and private caches and temporary files under runner-owned `/dev/shm/apertus-amd/` directories.
Recheck the investigation cap and placement before launching and leave unrelated jobs alone.
The user approved this exact component launch.
Job `759658` was submitted once on `nid002774`, with no other active investigation allocation and no overlap with the unrelated interactive job.
The [frozen run](../../artifacts/experiment-data/runs/chonk-chunked-lm-head-i910bfcf936d3/20261123T101757Z-f6e84b63/) records source archive SHA-256 `270309b01f6b34877f7f5ee5b9b510f1e19fcdc165b5b0879fecdc1b942705a6`; the launch guard is back in place.
Job `759658` passed on gfx942 in 2:07 with clean runner teardown and no shared cache publication.
The [rank report](../../artifacts/experiment-data/runs/chonk-chunked-lm-head-i910bfcf936d3/20261123T101757Z-f6e84b63/output/rank-0.log) recorded maximum absolute loss error `2.86e-6`, input-gradient relative L2/scaled maximum `0.00270%/0.180%`, and weight-gradient relative L2/scaled maximum `0.122%/0.379%`.
The incremental Torch allocated peak fell from 9.24 GiB to 4.06 GiB, a reduction of 5.18 GiB (56%), exceeding the predeclared 3 GiB gate.
The component also passed the bounds on chunk size and forward-saved tensors and observed one ordinary output-weight gradient notification.
This is single-GPU component evidence, not evidence of lower node-wide shared memory or a completed full-layout update.

#### Chunked full-layout fit: launch review

The [new declaration](../chonk-native-fnuz-chunked-fit-i910bfcf936d3/experiment.toml) pins signed `aee1e9abab07e644653f71da98e35835059de10d` and opts in with `--lm-head-token-chunk-size 512`.
Its resolved inputs match the frozen `759635` attribution run except for the separate experiment ID, source pin, new flag, validator digest and review guard.
It uses unchanged image `910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490` and the same 42-layer workload, S4096/MBS2/GBS4096, PP4/VPP2/EP16, native FNUZ experts and dispatch, CXI, optimizer and four effective Inductor compile threads per rank.
The source signature, sole parent, tree and four reviewed blobs were reverified against the clean worktree.
The planned validator SHA-256 is `169b05624941ce5e84e7101a2b420ced57644dd0134316e6fb23867f62281307`; 218 focused CPU and scheduler-stub tests passed.

The pass gate is one completed finite, unskipped update with no rerun or discarded batch, CXI initialization and clean completion on all 64 ranks, all required telemetry, and no checkpoint or shared cache hydration/publication.
The effective native CLI and transformer config must both use 512 tokens and native fused CE.
At warmup call 5 (forward virtual microbatch 4, no backward), all 16 final-stage ranks must show one head entry and exit enclosing 16 ordered CE calls with BF16 and FP32 `[256, 2, 200064]` logits, respectively 204,865,536 and 409,731,072 bytes per chunk.
Compare host memory and shared-mapping samples, Torch allocated/reserved peaks and HIP free memory with the comparable window in `759635`, recording missing samples explicitly.
There is no minimum memory-reduction claim for this run beyond fitting the update.
An OOM, failed rank, timeout, nonfinite/skip/rerun, or missing gate evidence means stop, retain artifacts and localize the last successful boundary without a retry or walltime extension.
Checkpoint integrity, actual restart, cache reuse and throughput remain separate gates even if this run passes.

One exclusive allocation in Beverin `csstaff` / general `mi300` (no reservation) requests 16 nodes, 4 MI300A GPUs and ranks per node, 48 CPUs per rank, `map_ldom:0,1,2,3`, `block:block`, all allocatable memory, `pmix`, and `disable_rdzv_get`, excluding `nid002450`.
The allocation walltime is 60 minutes and the training child deadline is 2,700 seconds.
At review no investigation job was active or pending, and 25 eligible general nodes were idle after the exclusion.
Recheck both general and reserved occupancy against the combined 16-node investigation cap immediately before submission and leave unrelated jobs untouched.
This topology is not available in the agent's current allocation; Slurm will execute **outside the agent sandbox with normal host filesystem access**.
The launcher environment uses the explicit allowlist below; the pinned container uses the declaration's environment plus scheduler/runner metadata and `--uenv-passthrough=ignore`.
From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact proposal is:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-chunked-fit-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-chunked-lm-head \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450
```

Artifacts go to `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-chunked-fit-i910bfcf936d3/<run-id>/`, source snapshots to the adjacent `experiment-data/sources/`, and private scratch and rank caches to job-owned `/dev/shm/apertus-amd/` directories.
The user approved this exact one-shot launch.
Job `759718` was submitted once after rechecking that no investigation job was active or pending and 26 eligible general nodes were idle.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-chunked-fit-i910bfcf936d3/20261123T104601Z-ecb47e77/) is separate from the dense attribution run; the launch guard is back in place.

#### `759718` first-loss evidence

All 64 ranks entered update 1 with the effective 512-token cap and four Inductor threads.
All 16 final-stage ranks completed warmup call 5, and the frozen validator's trace check confirmed exactly 16 ordered BF16/FP32 logits chunks per rank.
In the first 30 seconds after call-5 head entry, the four final-stage nodes in `759718` had at least 67.97 GiB sampled `MemAvailable` and at most 15.14 GiB sampled `Shmem`; the dense comparator `759635` sampled near zero available and up to 73.68 GiB `Shmem` in the same relative window.
The largest sampled shared `/dev/zero (deleted)` mapping on each of the eight watched ranks was 0.5 GiB versus 8 GiB in the dense comparator, while `/dev/shm` mount use in that window peaked at 4.32 GiB versus 3.54 GiB.
These are sampled, phase-aligned observations across different placements, not whole-update peaks, proof of mapping ownership, or a full-layout fit verdict.

#### `759718` full-layout fit verdict: failed

All 64 ranks reported CXI initialization, but none completed update 1.
The second physical pipeline stage (PP rank 1) completed eight warmup calls on all ranks and stalled in call 9 (forward virtual microbatch 8, no backward).
At call entry, the four node leads showed 70.40–72.07 GiB allocated and 72.33–74.82 GiB reserved by Torch per rank.
On `nid002448` and `nid002452` (ranks 20–27), sampled node `MemAvailable` reached zero about 18 seconds into that call and all eight rank supervisors stopped writing live samples at about 18–23 seconds, with no recorded child exit before cancellation.
On those nodes `Shmem` remained around 9.6 GiB and `/dev/shm` around 3.52 GiB, unlike the prior final-stage loss spike.
The other eight ranks in the same EP group (16–19 and 28–31 on `nid002446` and `nid002454`) reported `DeepEP error: timeout (dispatch CPU)` in `internode_prepare` roughly 113–119 seconds into call 9.
The sample loss and memory exhaustion preceded those tracebacks by around 90 seconds; this points to node memory pressure upstream of the observed transport timeout, but no kernel OOM event or process exit was recorded to establish the cause.
The final stage progressed beyond its first loss and reached the first backward overlap calls.
The owned probe was cancelled under its stop rule after 11:22 when the timeouts had been recorded but the runner had not exited.
There was no checkpoint directory or authoritative runner pass result, and no rerun or walltime extension was submitted.

Keep the validated chunked head as the mitigation for the first-loss spike, not as proof of full-layout fit.
Before considering a new GPU run, review the PP-rank-1 warmup memory budget and whether a resident allocation-lifetime change can recover headroom without changing the declared model or numerical path.
One candidate is to retain the original FNUZ FC1 input and regenerate the saved FC1 preactivation with the same native GEMM, versioned weights and row quantizer when backward needs it.
At balanced routing and ignoring padding, omitting that saved preactivation for six MoE layers across nine warmup forwards would remove about 13.05 GiB of retained tensors per rank before recompute transients.
That estimate is source arithmetic, not a prediction of observed node-memory savings; an extra GEMM in backward and unchanged numerical and weight-lifetime behavior would need separate qualification.
Review a separately labelled shallower fallback if that cannot be justified; do not raise the DeepEP timeout or repeat this probe unchanged.

#### Resident expert FC1 replay: signed handoff

Worktree: `/ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-recompute`.
Branch: `experiment/amd-chonk-fnuz-recompute`.
Sole parent: signed chunked-head commit `aee1e9abab07e644653f71da98e35835059de10d`.
Suggested signed subject: `Replay native resident FNUZ FC1 during backward`.

| Reviewed file | Expected Git blob |
| --- | --- |
| `megatron/core/transformer/moe/experts.py` | `84dbe2386958d4f7ce955c8daba98f12bf23c21a` |
| `megatron/core/transformer/moe/resident_fp8.py` | `23cfdee9825092984d01bd06cc733e6072e4bc5f` |
| `megatron/core/transformer/transformer_config.py` | `be4d74b7aecf67a6cafe30540a4ca950c4782d98` |
| `tests/test_utils/python_scripts/qualify_resident_fnuz_experts.py` | `a631254f6a4b993358041860c42cc021a08b0f1c` |

`--moe-resident-fp8-fnuz-recompute-fc1` is off by default and requires resident FNUZ.
Forward retains the same FNUZ FC1 input and FP32 router probabilities, but does not retain the row-quantized FC1 preactivation when replay is enabled.
Backward checks the weight version before replaying FC1 one active expert at a time, using the original native `TN` projection flags, operand bytes and cached weight generation.
It then applies the same padded-tail zeroing and BF16 → rowwise FNUZ → BF16 boundary as the stored path before the existing SSSGLU derivative and delayed FP32 wgrad.
No new forward GEMM, transport, model/optimizer layout, or offload path is introduced.

CPU lifecycle and arithmetic fixtures passed with replay enabled and disabled using software GEMMs and simulated streams.
Those tests check the saved operand slot, operation counts, empty/ragged cases, `main_grad` accumulation, callback ordering and rejection before replay on a stale generation.
The CLI default and fail-closed config were checked, four CPU DDP/version tests passed, and 83 focused Apertus tests passed.
The optional CPU optimizer mapping rerun hit the same `newton_schulz_tp(..., tp_mode=...)` API mismatch on the signed parent and candidate with the local Megatron lockfile's `emerging-optimizers` dependency; there is no new optimizer-equivalence result.

The [GPU component declaration](../chonk-native-fnuz-fc1-recompute-i910bfcf936d3/experiment.toml) now pins `4c34a4238fd22f2ea033b95b044a4087b4bf56a1`, tree `a52966621ada3cf86cbbba9765ed54e52bb2273d`.
The established signature, sole parent, exact four changed blobs and clean worktree were verified.
The declaration remains blocked until the exact outside-sandbox launch is approved.
On one MI300A with image 910, it will require all six original native traces plus the replay helper's native FNUZ `TN` trace, exact regenerated decoded operand on a padded 129-row fixture, and the existing matching FNUZ arithmetic limits (relative L2 1.8%, scaled maximum 4%) with ragged, skewed and empty routes.
It also checks delayed FP32 accumulation, notification and weight-generation refresh, in-memory restore, and no retained FC1 preactivation in the replay mode.
For a separate allocator gate, it compares two in-flight forwards at 65,536 routed rows per rank (balanced across 16 local experts at widths 1792/1920), after priming identical resident weight caches.
The expected unpadded retained reduction is 495 MiB; the predeclared gate is at least 450 MiB lower retained Torch allocation after the two forwards, with finite backward/drain on both paths.
Forward and total Torch peaks are descriptive and separate from retained allocation.
No single-GPU component result can establish a full-node memory reduction or a completed full-layout update.

#### Resident expert FC1 replay: GPU launch review

Use one exclusive Beverin `csstaff` / `mi300` / `cscs` reservation node, one MI300A GPU, 48 CPUs bound to cores and all allocatable node memory, with a 25-minute allocation and 900-second child deadline.
The agent's interactive allocation is not part of the investigation and will not be used.
At review there were no active or pending investigation jobs and 16 idle reserved four-GPU nodes.
Recheck occupancy across general and reserved jobs against the combined 16-node cap immediately before submission.
Slurm runs **outside the agent sandbox, with normal host filesystem access** and `--uenv-passthrough=ignore`.
The approved image digest is unchanged; the isolated launcher environment uses the allowlist below and the container uses the declaration environment plus scheduler/runner metadata.
There is no training update, checkpoint I/O, shared cache hydration or publication.
Any missed gate, timeout or failure stops this one-shot qualification; retain artifacts without retrying or extending the deadline.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact proposal is:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-fc1-recompute-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-recompute \
  --submit --reservation cscs --gpus-per-node 1 --cpus-per-task 48 \
  --cpu-bind cores --time 00:25:00 --cache-mode cold
```

Artifacts go to `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-fc1-recompute-i910bfcf936d3/<run-id>/` with native GPU traces under `output/expert-traces`.
Committed source snapshots go to the adjacent `experiment-data/sources/`, and private rank scratch and caches to job-owned `/dev/shm/apertus-amd/`.
The user approved this exact launch.
Preflight stopped before submission because `uv` could not refresh the launcher environment; the partial `.venv` was preserved under `artifacts/experiment-data/venv-recovery.JleEOt/` and rebuilt at the original path with `uv sync --locked`, with no change to the reviewed command or GPU inputs.
The runner submitted job `759931` once after rechecking that no investigation job was active or pending and 32 reserved four-GPU nodes were idle.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-fc1-recompute-i910bfcf936d3/20261123T122220Z-e828ee17/) retains its exact inputs; the launch guard is back in place.

#### `759931` failed gate and test-only signed handoff

Job `759931` failed in 4:17 on `nid002774`, with completed runner cleanup.
The six original native trace fixtures passed, and the replay trace shows one native HipKittens FNUZ GEMM with BF16 output.
The exact decoded comparison on the padded 129-row replay fixture returned successfully before the failure.
`prove_native_replay` intentionally uses the real adapter helper, but the signed script had already installed `ObservedBackend`, adding a replay GEMM and row cast to the counters reserved for the subsequent lifecycle cases.
The first lifecycle assertion therefore failed on an unexpected pre-existing replay count, before lifecycle backward or the retained-allocation gate ran.
No lifecycle, memory, or full-layout pass is claimed.

The test-only correction runs the standalone trace with the unwrapped native backend, then attaches the observer before the lifecycle workload.
It also prints an explicit success line for the exact padded-operand comparison.
No production blob, fixture input, numerical limit, or allocation bound changed.
A CPU mock reproduced the extra replay count with the signed parent and verified empty lifecycle counters with the correction.
Both CPU lifecycle modes also passed after the change.

Worktree: `/ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-recompute-check`.
Branch: `experiment/amd-chonk-fnuz-recompute-check`.
Sole parent: `4c34a4238fd22f2ea033b95b044a4087b4bf56a1`.
Only changed file: `tests/test_utils/python_scripts/qualify_resident_fnuz_experts.py`, expected Git blob `928565c5cc7be43ec3f48cd5e9b4153c5e1a24d6`.
Suggested signed subject: `Isolate FC1 replay trace from lifecycle counters`.
The failed declaration and run are retained.
Signed commit `ceb8035c182c40711db4d256d99fc44e4b8db27e` (tree `f3b8a0d4e7aa07fe157c81b95e12cc8d478aa86d`) matches the established signer, sole parent, and single reviewed blob in the clean worktree.

#### Corrected FC1 replay component: launch review

The [new declaration](../chonk-native-fnuz-fc1-recompute-check-i910bfcf936d3/experiment.toml) preserves `759931`'s image, component arguments, environment, and resource bounds.
The signed source changes only the test harness; the numerical and retained-allocation gates are unchanged.
Use one exclusive Beverin `csstaff` / `mi300` / `cscs` reservation node, one MI300A GPU, 48 CPUs bound to cores, all allocatable memory, a 25-minute allocation and a 900-second child deadline.
At review there were no active or pending investigation jobs and 32 idle reserved four-GPU nodes.
Recheck general and reserved occupancy against the combined 16-node investigation cap before submission; do not touch unrelated jobs.
Slurm will run **outside the agent sandbox with normal host filesystem access**, without inheriting the agent uenv.
The launcher uses the explicit environment below, and the pinned container uses the declaration environment plus scheduler/runner metadata.
No full training, checkpoint, or shared-cache access is requested; any failure ends this one-shot run without retry or walltime extension.

From `/ritom/scratch/cscs/boeschf/apertus-amd`:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-fc1-recompute-check-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-recompute-check \
  --submit --reservation cscs --gpus-per-node 1 --cpus-per-task 48 \
  --cpu-bind cores --time 00:25:00 --cache-mode cold
```

Artifacts go to `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-fc1-recompute-check-i910bfcf936d3/<run-id>/`, with native kernel traces under `output/expert-traces`.
Source snapshots go to the adjacent `experiment-data/sources/`, and private rank scratch and caches go to job-owned `/dev/shm/apertus-amd/`.
The user approved this exact command.
Job `759951` was submitted once after rechecking that there were no active or pending investigation jobs and 32 reserved nodes were idle.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-fc1-recompute-check-i910bfcf936d3/20261123T123447Z-3f645803/) is separate from `759931`, and the launch guard is back in place.

#### `759951` FC1 replay component verdict: passed

Job `759951` completed in 3:04 on `nid002774`, with clean runner teardown and no shared cache publication.
The frozen source archive digest is `d8224113d37f3750f7291bb6764ea38b236f02242ddd52101cabd1381fbdaac4`.
All six original native FNUZ traces passed, and the additional `TN` FC1 replay trace passed with an exact regenerated decoded operand for the padded fixture.
The ragged, skewed and empty lifecycle passed, including delayed FP32 accumulation, router probability gradients, ready notifications, generation refresh, and in-memory weight restoration.
Across matching FNUZ oracle checks, the worst relative L2 was 0.064% and worst scaled maximum was 1.098%, within the respective 1.8% and 4% limits.
FN-format differences remain separate descriptive evidence.
Across the two actual-shape in-flight forwards, retained Torch allocation fell from 1,206 to 679 MiB: **527 MiB saved**, above the 450 MiB gate.
The incremental forward and total Torch peaks fell by 519.0 and 424.25 MiB, respectively; both backward/drain cases were finite.
This qualifies the component, not full-node headroom, a full-layout update, or throughput.

#### Full-layout fit with FC1 replay: launch review

The [new declaration](../chonk-native-fnuz-replay-fit-i910bfcf936d3/experiment.toml) retains the chunked head and adds only `--moe-resident-fp8-fnuz-recompute-fc1` to the training argv.
The resolved inputs match frozen `759718` except for the source pin, replay flag, validator digest, experiment ID and review guard.
The source pin is signed `ceb8035c182c40711db4d256d99fc44e4b8db27e`, which qualified replay in `759951`.
The 42-layer model, S4096/MBS2/GBS4096, PP4/VPP2/EP16 layout, optimizer, native precision and transports, image, and four effective Inductor threads per rank are unchanged.
The validator SHA-256 is `298ec71dfd0460f7b9fec26d2d4632b4987d8cf6f723bf8796eff3b69dd39e1f`; 225 focused CPU and scheduler-stub tests passed.

Require one finite, unskipped update with no rerun, discard, or checkpoint, all 64 ranks using CXI and completing cleanly, and all existing telemetry and first-loss chunk checks.
Require the effective replay flag plus one completed replay in a backward-bearing call on every rank; sampling the first replay avoids per-expert logging throughout the update.
Require all 16 PP-rank-1 ranks to exit forward-only warmup call 9 and record dispatch boundaries there for diagnosis.
Keep the existing final-stage mapping probes and all-rank host/GPU telemetry; compare the recorded memory at the previous pressure boundary against `759718`.
No claimed minimum node-wide memory reduction; the fit gate is the completed update with the qualified recipe.
Stop at an OOM, rank error, timeout, nonfinite/skip/rerun, or missing gate evidence; retain the artifacts without an automatic retry or extension.
Checkpoint integrity, actual restart, cache reuse, and throughput remain separate gates.

Request one exclusive Beverin `csstaff` / general `mi300` allocation with no reservation, 16 nodes, four MI300A GPUs and ranks per node, 48 CPUs per rank, `map_ldom:0,1,2,3`, all allocatable memory, and `nid002450` excluded.
The allocation walltime is 60 minutes and the training child deadline is 2,700 seconds.
At review no investigation job was active or pending, but only 12 eligible general nodes were idle.
Recheck occupancy immediately before any submission and launch only when at least 16 eligible nodes are idle and the combined investigation cap permits it; do not change placement or touch unrelated jobs.
Slurm executes **outside the agent sandbox with normal host filesystem access**; the runner uses `--uenv-passthrough=ignore`, the same pinned image and declared environment, and the explicit host allowlist below.

From `/ritom/scratch/cscs/boeschf/apertus-amd`:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-replay-fit-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-recompute-check \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450
```

Artifacts go to `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-replay-fit-i910bfcf936d3/<run-id>/`, source snapshots to the adjacent `experiment-data/sources/`, and private scratch and rank caches to job-owned `/dev/shm/apertus-amd/` directories.
The user approved this exact command.
Job `759990` was submitted once after rechecking that no investigation job was active or pending and 24 eligible general nodes were idle.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-replay-fit-i910bfcf936d3/20261123T124709Z-7c772b9b/) is separate from `759718`, and the launch guard is back in place.

#### `759990` warmup evidence

All 64 ranks initialized native CXI and entered update 1 after a prolonged startup.
All 16 final-stage ranks completed the first loss call, and the frozen validator confirmed the expected 16 BF16/FP32 chunks on every one of those ranks.
All 16 ranks of the second physical pipeline stage cleared forward-only call 9, where `759718` stalled.
At call-9 entry, Torch allocated 59.06–59.78 GiB per rank on its four node leads, versus 70.40–72.07 GiB in `759718`.
In the first 30 seconds after call-9 entry, the lowest sampled node `MemAvailable` across that stage was 38.26 GiB, versus 0 GiB in the prior placement.
These are phase-aligned samples from different placements, not whole-update peaks or a full-layout fit verdict.
The final-stage ranks also recorded the first FC1 replay return in backward.

#### `759990` full-layout fit verdict: failed

No rank completed update 1.
All ranks on physical stages 2 and 3 recorded an FC1 replay return, but physical stages 0 and 1 did not reach that observed backward boundary.
All 16 final-stage ranks entered call 8 (forward virtual microbatch 7, backward virtual microbatch 2), reached a native FNUZ forward dispatch, and did not record a dispatch return.
About 101 seconds later, all 16 reported `DeepEP error: timeout (dispatch CPU)` in `internode_prepare`.
The neighbouring stage's first FC1 replay returned near the time the final stage entered call 8, but its call 8 had not exited by cancellation.
These are host-side timestamps and do not establish completion of queued GPU work or identify the first blocked stream or transport operation.

The lowest sampled `MemAvailable` during the training step was 38.26 GiB across the second-stage nodes and 81.59 GiB across the final-stage nodes.
Host telemetry remained live until cancellation, and no pre-cancellation OOM or child `SIGKILL` was recorded.
This differs from the two previous memory-pressure failures, but the samples cannot rule out a device-side stall or an unsampled transient.
The owned probe was cancelled at 35:38 under its stop rule after the dispatch errors were recorded.
No checkpoint or authoritative runner pass result was written, and no retry or deadline extension was submitted.

Keep the qualified output-head and FC1 memory changes, but do not treat the cleared warmup boundaries as full-layout fit.
Before another launch, review operation ordering at the first backward/forward overlap across physical stages 2 and 3.
Any proposed diagnostic should distinguish a queued producer or pipeline dependency from stalled CXI progress at the final-stage dispatch, without extending the transport timeout or replaying the same run unchanged.

##### `759990` dispatch-timeout attribution

The retained traces show one forward dispatch entry and no return on each final-stage rank in call 8, with all 16 host entries within 93 ms and all errors 101.06–101.08 seconds after the corresponding entry.
Each rank had returned from the native CE calls for all 16 backward recompute chunks before entering that dispatch.
These are Python boundaries, not GPU completion timestamps.
They rule out a missing or very late host caller at this dispatch boundary, but not a late GPU producer or peer notification.

Reading the installed wrapper and retained C++ source directly from image 910 shows that `internode_prepare` queues `notify_dispatch` behind the dispatch-layout event, then polls mapped receive-count words on the CPU.
The payload receive buffers are allocated only after `internode_prepare` returns.
The failure is therefore in the count-notification phase, before payload exchange, and does not implicate the width-1792 FNUZ payload or scale-copy kernel at this boundary.
The notification kernel drains prior requests with `quiet`, then performs cross-node and node-local synchronization before exchanging counts.
The timeout alone does not distinguish an earlier stream dependency, a notification-kernel stall, or transport progress.

In the pinned PP4/VPP2 schedule, final-stage call 8 pairs virtual chunk 1 forward microbatch 3 with chunk 1 backward microbatch 2.
The combined layer schedule issues backward combine and expert dgrad before forward dispatch, and only enters delayed expert wgrad and reverse dispatch after that forward dispatch returns.
Pipeline sends and MoE communication also share a Megatron communication stream, while UCCL has its own stream waiting on the layout event.
The later operations in the same layer pair cannot be assumed to have run, and the earlier host returns do not show when their device work completed.
If the reduced run does not settle the next decision, a diagnostic should record only the implicated calls and tag the paired layers, prior combine, producer/layout event, UCCL notification-stream predecessor, and pipeline send/receive completion.
Query GPU event completion without a device-wide synchronization in the measured path; do not silently change the scheduler, native format, or timeout.
The installed UCCL `EventHandle` binding exposes a stream wait but no query, so a Python observer would need separate Torch event markers at the producer and layout boundaries.
The installed DeepEP Python wrapper records its no-argument `EventHandle()` on the current PyTorch stream explicitly, not on the legacy default stream used by the C++ no-argument constructor.
There is no source evidence that the caller accidentally selected the legacy stream through that wrapper.
An owned marker queued on the UCCL stream immediately after layout can distinguish stalled predecessor work from an unreturned notification after layout completion.
Neither marker identifies the notification's internal `quiet`, barrier, or count-exchange phase; that would require separate native evidence.

##### Full-layout notification diagnostic: launch review

The [new declaration](../chonk-native-fnuz-notify-trace-i910bfcf936d3/experiment.toml) matches the frozen `759990` source, training arguments, image, resources, cache policy and deadlines.
It adds opt-in runner instrumentation only (`APERTUS_CHONK_NOTIFY_TRACE=1`, validator SHA-256 `6c1c0de5b848c46629f69467ef803711d58fbf9487c6c831f1614ca7256fa4f6`), with no Megatron or image changes.
The clean signed `ceb8035c182c40711db4d256d99fc44e4b8db27e` worktree was reverified and 236 focused CPU and scheduler-stub tests passed.

On ranks 48–63 only, trace the first FNUZ dispatch in call 8 (forward virtual microbatch 7, backward 2).
Record three timing-disabled Torch events: on the Megatron caller stream before layout, on the UCCL stream before layout, and on the UCCL stream after layout.
Query those events at dispatch return or exception, from latest to earliest, without a device-wide synchronization or an added cross-stream wait.
If the same timeout recurs and layout is complete on all 16 ranks, the block is after layout on the notification path; this does not identify CXI as the cause.
If layout is incomplete, separate evidence of unfinished caller work, unfinished prior UCCL work, and an incomplete layout or stream dependency.
Missing markers, unavailable queries, or a failure before the boundary are inconclusive for that rank; preserve them as such.
If the timeout does not recur, retain the trace but do not infer the original cause.
A fit pass still requires usable markers on every final-stage rank and all of the previous one-update acceptance checks.
No checkpoints, shared cache, retry, or deadline extension.

The agent allocation cannot provide the full topology; the launch runs **outside the agent sandbox with normal host filesystem access**.
It uses an exclusive allocation on 16 general Beverin `mi300` nodes under `csstaff`, four MI300A ranks per node, 48 CPUs per rank, all allocatable memory, a 60-minute allocation, and a 2,700-second training deadline.
`nid002450` remains excluded, and the runner uses `--uenv-passthrough=ignore`.
At review there were 27 eligible idle general nodes and no investigation allocation; recheck immediately before submission and keep the combined cap at 16 nodes.

From `/ritom/scratch/cscs/boeschf/apertus-amd`:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-notify-trace-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-recompute-check \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450
```

Artifacts go to `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-notify-trace-i910bfcf936d3/<run-id>/`, source snapshots to the adjacent `experiment-data/sources/`, and private scratch and rank caches to job-owned `/dev/shm/apertus-amd/`.
After reviewing the startup pass and confirming job `760046` had left the queue, the approved notification diagnostic was submitted once as job `760048`.
There were 28 eligible idle general nodes and no active or pending investigation jobs at submission.
The [frozen full-layout run](../../artifacts/experiment-data/runs/chonk-native-fnuz-notify-trace-i910bfcf936d3/20261123T141723Z-63d86c6c/) is separate from `759990` and its launch guard is back in place.

##### `760048` notification diagnostic: startup failed before dispatch

At 14:23:22 UTC, four ranks on `nid002458` reached the unchanged 300-second GPU identity deadline and recorded 44 missing identities; the 16 other ranks already waiting recorded peer failure.
Only 20 ranks on five nodes published identities, although 60 ranks on 15 nodes published environment records.
`nid002458` published environment records at 14:17:55 UTC and identity records about 27 seconds later.
The other 14 nodes with environment records published them about 171 seconds later; four of those nodes then published identities about 44 seconds after their environment records.
At cancellation, ten nodes had environment records but no identities, and `nid002512` had neither.
These file timestamps distinguish delays before and after environment publication, but do not identify the blocking call or exclude delayed filesystem visibility.
The same 16 physical nodes had just passed the startup-only probe `760046`, so placement alone does not explain the failure.

The owned job was cancelled under the stop rule; Slurm recorded `CANCELLED` at 6:49, separately from the retained startup failure records.
There was no cache selection, training child, validator verdict, or dispatch observation.
This run neither reproduces nor localizes the `759990` timeout, and it adds no fit evidence for either model depth.
Before another training submission, correlate the retained UTC timestamps with site-side Slurm/EDF and filesystem telemetry, or review a bounded startup trace that also covers the normal launch path and keeps the 300-second wait.
No retry or deadline extension was submitted.

##### `760048` one-shot retry: launch review

The [retry declaration](../chonk-native-fnuz-notify-trace-startup600-i910bfcf936d3/experiment.toml) extends only the per-rank GPU identity rendezvous from 300 to 600 seconds.
`760023` missed the original wait by 7–9 seconds, `759990` passed it by roughly 1.5 seconds, and `760048` was cancelled before the 44 missing ranks could establish their actual arrival times.
The new bound tests whether late arrivals can complete startup; it does not resolve the cause of the skew.
The signed Megatron source, image, training arguments, dispatch markers, 60-minute allocation, 2,700-second child deadline, and DeepEP timeout remain unchanged.
The signed source and reviewed test blob were reverified, and 249 focused CPU and scheduler-stub tests passed.
The original fit and diagnostic gates remain in force; stop on any terminal rank failure, with no further retry or extension.

The full topology requires execution **outside the agent sandbox with normal host filesystem access**, on 16 exclusive general Beverin `mi300` nodes under `csstaff`, four MI300A ranks per node and 48 CPUs per rank, with `nid002450` excluded.
Recheck that the prior allocation has cleared and the combined 16-node investigation cap permits the launch.
Use cold private caches only, with no checkpoint, hydration, or publication.

From `/ritom/scratch/cscs/boeschf/apertus-amd`:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-notify-trace-startup600-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-recompute-check \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450
```

Artifacts go to `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-notify-trace-startup600-i910bfcf936d3/<run-id>/`.
The user approved the exact command.
Job `760061` was submitted once after job `760048` cleared, with no other investigation allocations and 34 eligible idle nodes.
The [frozen retry](../../artifacts/experiment-data/runs/chonk-native-fnuz-notify-trace-startup600-i910bfcf936d3/20261123T143237Z-1738a131/) is retained separately and the launch guard is back in place.

##### `760061` retry outcome: startup failed at 600 seconds

All 64 ranks published environment records, but only 52 published GPU identities before the first deadline at 14:43:02.784 UTC.
Ranks 60–63 on `nid002512` published identities about 507.5 seconds after the first identity, beyond the original 300-second wait.
Ranks 20–23, 28–31, and 36–39 on `nid002476`, `nid002484`, and `nid002488` published environment records about 510.5 seconds after the first identity, but published no identities.
The retained records include two rendezvous deadlines and 50 peer failures.
The same 16 nodes passed `760046`; the file timestamps do not identify the calls responsible for the intermittent startup delays.

The owned job was cancelled under the stop rule; Slurm recorded `CANCELLED` at 10:30.
There was no cache selection, training child, dispatch marker, or authoritative runner or validator verdict.
The extension admitted four late identities but did not clear startup, so it provides no evidence about the `759990` dispatch stall or fit at either depth.
Do not extend the deadline again on this evidence.

##### Full-size retry after reported Capstor improvement: launch review

The user reported that `/capstor` appears healthier and requested another attempt.
The prior jobs mounted the pinned image from `/capstor/store`, but wrote environment and GPU identity records to `/ritom/scratch`.
Image reads could have delayed both container launch and in-container Torch or ROCm library loading; the retained timestamps do not establish that cause.
The [new declaration](../chonk-native-fnuz-notify-startup-trace-i910bfcf936d3/experiment.toml) adds the startup-only probe's Bash and Python phase markers to the normal training path, rather than stopping after GPU identity validation.
If startup fails, use the per-rank launcher timestamps and failure records to localize the delay; a missing initial Bash marker does not establish which earlier component blocked.
If startup passes, continue to the unchanged call-8 dispatch diagnostic and one-update fit checks.
A pass after reported recovery would be consistent with a storage contribution, not proof of it.
The signed Megatron source, reviewed blob, image path and digest, training arguments, native dispatch instrumentation, 600-second GPU identity wait, 2,700-second training child deadline, and 60-minute allocation are unchanged from `760061`.
The new runner path passed 253 focused CPU and scheduler-stub tests.
No checkpoint, shared cache, automatic retry, or deadline extension; stop on a terminal rank error.

The full topology is unavailable inside the agent allocation.
Use 16 exclusive general Beverin `mi300` nodes under `csstaff`, four MI300A ranks per node, 48 CPUs per rank and all allocatable memory, excluding `nid002450`.
This launch runs **outside the agent sandbox with normal host filesystem access**, without inheriting the agent uenv.
At review 28 eligible nodes were idle and no investigation jobs were active or pending; recheck the 16-node cap and placement before submission.

From `/ritom/scratch/cscs/boeschf/apertus-amd`:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-notify-startup-trace-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-recompute-check \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450
```

Artifacts go to `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-notify-startup-trace-i910bfcf936d3/<run-id>/`, with startup markers in `output/launcher.log`.
After exact user approval, job `760303` was submitted once with no other investigation allocation active or pending and 36 eligible idle nodes.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-notify-startup-trace-i910bfcf936d3/20261123T160607Z-96808324/) is retained separately, and the launch guard is back in place.

##### `760303` startup trace: delay before Bash and during Torch import

All 64 in-container Bash markers arrived, with a 493.27-second spread from 16:06:21.326 to 16:14:34.596 UTC.
All 64 ranks then entered Torch import, but 24 ranks on six nodes had not reached the device-enumeration marker at the first identity deadline, 16:16:33.141 UTC.
Those ranks had emitted their import-start markers 118–377 seconds earlier.
The other 40 ranks reached GPU enumeration 9.57–40.72 seconds after import start, enumerated in 0.21–0.28 seconds, and published their identities.
Tooling and source-manifest verification took at most 0.068 seconds on all ranks, environment writes at most 0.067 seconds, and the 40 measured identity writes at most 0.028 seconds.
The trace localizes the observed delays to before the first in-container Bash marker and to the Torch import interval, not to the subsequent GPU enumeration or measured rendezvous-file writes.
The results are consistent with intermittent reads of the image on `/capstor/store`, but the trace does not identify a syscall, file, or storage server as the cause.

Slurm recorded the owned job as `CANCELLED` at 10:41 after four rendezvous deadlines and 36 peer failures were retained.
There was no training child, dispatch observation, or authoritative runner or validator verdict.
No new training launch is authorized.
If the site supports it, a bounded run using the exact same image bytes from an independently verified copy on healthy shared storage would remove the direct `/capstor/store` image dependency without changing the software.
Keep the startup markers and deadlines fixed for that comparison; one successful run would support, but not prove, a storage explanation.

##### Cached-image comparison: launch review

The [new declaration](../chonk-native-fnuz-notify-image-cache-i910bfcf936d3/experiment.toml) keeps the `760303` workload, traces, and all deadlines.
The only workload input that moves is the EDF image path, from the registry to shared `/ritom/scratch` in this checkout.
The digest is unchanged.
`--cache-image` stages the 9.44 GB SquashFS before submission if absent, verifies its complete SHA-256, and publishes it without replacing any existing file.
An existing copy is independently verified without accessing the registry, and no check failure falls back to Capstor.
The image copy is separate from the compiler cache, which remains cold and private.
261 focused CPU and scheduler-stub tests passed.

The full topology is unavailable inside the agent allocation, and the Slurm launch runs **outside the agent sandbox with normal host filesystem access**.
Use one exclusive 60-minute allocation under `csstaff` on 16 general Beverin `mi300` nodes, four MI300A ranks per node, 48 CPUs per rank, all allocatable memory, and `nid002450` excluded.
The user requested immediate queueing rather than waiting for idle nodes, with the general queue as fallback if the `cscs` reservation is full.
At reservation review, 32 of its 33 nodes were unallocated, and no investigation job was active or pending.
Use only one queue, and recheck the combined 16-node cap before submitting.
No checkpoint, shared compiler cache, automatic retry, or deadline extension.

From `/ritom/scratch/cscs/boeschf/apertus-amd`:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-notify-image-cache-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-recompute-check \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

The already reviewed general-queue fallback is the same command without `--reservation cscs`.
Registry input: `/capstor/store/cscs/cscs/public/team-ml/apertus-amd-images/objects/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
EDF image: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
The copy was staged before submission and verified at 9,442,426,880 bytes against that SHA-256.
Retained run: `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-notify-image-cache-i910bfcf936d3/<run-id>/`.
After exact user approval, job `761653` was submitted once to the `cscs` reservation after rechecking that no other investigation jobs were active or pending.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-notify-image-cache-i910bfcf936d3/20261124T091253Z-5afc63fd/) uses the verified checkout image, and the launch guard is back in place.
All 64 ranks passed GPU identity validation and started training children.
Torch import took 5.65–6.15 seconds per rank, and the first-to-last identity publication spread was 0.81 seconds.
This clears startup for this run and is consistent with a storage contribution to earlier delays, but the reservation also changed the physical nodes, so this is not an isolated test of causality.

##### `761653` dispatch trace: GPU work outstanding before layout

All 64 ranks entered the first update and logged native CXI initialization.
Final-stage ranks 48–63 entered the target FNUZ dispatch in call 8 (forward 7, backward 2) within 225 ms and queued layout on a stream distinct from the caller.
All 16 calls failed in `internode_prepare` with `DeepEP error: timeout (dispatch CPU)` about 101 seconds after entry; none returned.
On every rank all three event queries succeeded and returned `false`: the caller marker before layout, the prior-UCCL marker before layout, and the UCCL marker after layout.
The timeout therefore did not occur with GPU layout already complete.
Because both pre-layout markers were incomplete, the trace cannot tell whether caller work, earlier communication, or a dependency between streams stopped progress first.
All ranks had returned from 16 backward CE chunks at the host boundary; this is not evidence that those kernels completed on the GPU.

The minimum sampled final-stage node availability during the stall was 81.09 GiB, and no training log recorded an OOM or SIGKILL before cancellation.
The owned allocation was cancelled at 10:27 under the stop rule; Slurm recorded the training step as `FAILED` (`1:0`) and the rank-zero runner result as `failed`, without a validator pass.
There was no completed update or checkpoint, and the allocation cleared.
The next source review should map the stream dependencies before layout, particularly the preceding backward work and communication waits, before proposing another GPU run.
No further launch was submitted.

##### Call-8 stream dependency trace: launch review

The pinned schedule places the first FNUZ dispatch on Megatron's communication stream, separate from both the computation stream and the native UCCL stream.
`ScheduleNode.stream_acquire_context` queues a wait on the current microbatch's event before running each node and records that event again on exit.
Before the target dispatch, `TransformerModelChunkSchedulePlan.run` schedules forward preprocessing and LM-head backward; the first overlapped layer then runs backward post-combine and the reverse BF16 dispatch, forward attention and quantization, and backward expert MLP and post-dispatch.
`FusedCombine.backward` queues the BF16 exchange via `Buffer.dispatch` and, when asynchronous, queues an existing caller-stream wait on its completion event.
The old caller marker was already downstream of the forward quantization wait, so its non-completion alone cannot identify a computation stall.

The [new declaration](../chonk-native-fnuz-dependency-trace-i910bfcf936d3/experiment.toml) matches `761653` except for instrumentation (`APERTUS_CHONK_DEPENDENCY_TRACE=1`, validator SHA-256 `3cbea32c83d78db5139fb49a0329e43dd27437a954b7d3e826d8c0d13b3e0a88`).
Only ranks 48–63 and only call 8 (forward 7, backward 2) record timing-disabled events at schedule entry, around the existing node waits and bodies, and on both sides of the reverse BF16 dispatch on the UCCL stream.
Each marker records its actual stream identity; all are queried latest-to-earliest when the first target dispatch returns or throws, or if the schedule exits before it.
The observer adds no synchronization, new wait, stream change, image change, or change to native operation order.
If the timeout recurs, compare the last completed events **on each stream**, not a global host order.
A completed pre-wait marker with a pending post-wait marker narrows the blockage to that wait boundary; a completed UCCL pre-exchange marker with a pending post-exchange marker narrows it to the exchange or its native dependencies.
Missing or failed marker queries are inconclusive, and a timeout does not by itself prove a dependency cycle or fabric fault.
A fit pass still requires the original one-update gates and usable dependency observations on all final-stage ranks.
265 focused CPU and scheduler-stub tests passed; the pinned source signature, tree, parent, and reviewed blob were reverified.

Use the verified checkout copy of image `910…` via `--cache-image`, cold private compiler caches, and no checkpoint or shared compiler cache.
The run needs 16 exclusive Beverin `mi300` nodes under `csstaff` in the `cscs` reservation, four MI300A ranks per node, 48 CPUs per rank, all allocatable memory, and `nid002450` excluded.
It runs **outside the agent sandbox with normal host filesystem access**, without the agent uenv.
At review, 32 reservation nodes were unallocated and no investigation jobs were active or pending; recheck the combined cap before submitting once.
Keep the 600-second GPU identity rendezvous, 2,700-second child deadline, 60-minute allocation, and native DeepEP timeout.
Stop on terminal rank failure; no automatic retry or extension.

From `/ritom/scratch/cscs/boeschf/apertus-amd`:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-dependency-trace-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-recompute-check \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

EDF image: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Retained run: `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-dependency-trace-i910bfcf936d3/<run-id>/`.
After exact user approval, job `761667` was submitted once on the `cscs` reservation with no other investigation allocation active or pending.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-dependency-trace-i910bfcf936d3/20261124T095615Z-d49a4910/) uses the verified checkout image, and the launch guard is back in place.

##### `761667` dependency trace: compute stops before forward preprocessing

All 16 final-stage ranks reproduced the call-8 `internode_prepare` timeout about 101 seconds after dispatch entry, with all entries within 90 ms.
All 16 produced identical dependency signatures, with no event recording or query errors.

| Stream | Last completed marker | First pending marker |
| --- | --- | --- |
| Megatron compute | Call entry | Before forward preprocessing's wait |
| Megatron communication | Before backward post-combine's wait | After that wait |
| Native UCCL | None observed in this trace | Before the reverse BF16 exchange |

The compute marker immediately before the forward preprocessing wait was already pending, so that wait cannot explain the first observed compute-stream gap.
The pending post-combine wait is downstream of the backward microbatch event, which the pinned schedule records on the compute stream after LM-head backward.
The compute gap begins earlier than that backward pass: between combined-call entry and the first forward preprocessing wait, the pinned code prepares the forward batch and plan, starts loss backward, and runs the forward pipeline receive callback.
The callback can enqueue a wait on an existing P2P receive handle even when it returns promptly to Python.
The trace does not distinguish those candidates, identify a dependency cycle, or establish that the BF16 exchange or CXI fabric initiated the stall.
The next useful distinction is whether the compute stream reached the forward receive callback and, if it did, whether it got past its existing wait; bracket the earlier batch/plan and loss-backward boundaries to interpret either result.

The minimum sampled final-stage node availability during the stall was 80.97 GiB, with no logged OOM or SIGKILL.
The owned allocation was cancelled at 10:25 under the stop rule; the step was `FAILED` (`1:0`), and rank zero finalized `failed` without running the fit validator.
No update or checkpoint completed, the allocation cleared, and no further job was submitted.

##### Matching send for the `761767` receive: source and retained-log review

The pinned scheduler gives physical PP stages 0–3 respectively 11, 9, 7, and 5 warmup forwards.
Virtual forward 7 is zero-based microbatch 3 in virtual chunk 1.
Physical PP stage 3 (global ranks 48–63) posts its receive for forward 7 in the post-forward callback of call 7 (`f=6, b=1`), then consumes the queued handle in the pre-forward callback of call 8 (`f=7, b=2`).
The matching send is from physical PP stage 2 (global ranks 32–47, receiver rank = sender rank + 16) in the post-forward callback of its call 8 (`f=7, b=0`).
All 16 rank pairs share the expected distinct pipeline communicator names in the retained RCCL logs.

On PP stage 2, call 8 runs the overlapped forward layers and backward-0 work before that send callback.
The callback runs on Megatron's schedule communication stream after its wait on the forward chunk event, and posts the send through the native `torch.distributed.isend` path.
Before reaching the send callback, the same combined call consumes the backward-0 gradient receive posted at the end of warmup.
Its expected matching gradient send is from PP stage 3 call 6 (`f=5, b=0`), not the stalled call 8.
This schedule-level reconstruction does not identify a direct cycle between the forward-7 receive and a backward-0 gradient produced by that same final-stage call.

The retained host records show all 16 senders entered call 8 about 144.25–144.33 seconds before their respective receiver reached the wait callback.
Their first FC1 replay returned on the host 0.30–0.36 seconds before the receiver reached that callback.
No sender logged a call-8 exit, but the send occurs before that exit, so its absence cannot tell whether `isend` was invoked.
The retained RCCL INFO logs identify the pipeline communicators but do not record the individual send or receive for this microbatch.

A targeted GPU follow-up should trace both sides of this P2P pair: the sender's backward-0 wait, forward-chunk readiness and actual `isend` entry/return, and the receiver's matching `irecv` and existing `Work.wait()` separately from output pseudo-deallocation.
That would distinguish a missing host-side send from a posted send whose producer or transfer does not complete.
No additional allocation was used for this review.

##### Call-8 compute prefix trace: launch review

The [prefix diagnostic](../chonk-native-fnuz-prefix-trace-i910bfcf936d3/experiment.toml) keeps the frozen `761667` workload and adds only `APERTUS_CHONK_PREFIX_TRACE=1` and the updated validator (SHA-256 `a5d0250c4c67488ef15453303135d6a39494f61371c544e29f83b953620073f5`).
On ranks 48–63 in call 8 only, add timing-disabled GPU events before and after forward batch/plan preparation, initial loss backward, and the existing forward receive callback.
Log the callback's pending receive-handle count before and after it runs without calling or modifying the handle.
The existing dependency observer queries these markers with the others; no GPU synchronization, new waits, or schedule changes are added.
The loss marker covers the initial autograd loss call, not the subsequent chunked LM-head backward.
If the callback consumes a handle, the pre-callback event completes, and the post-callback event stays pending, the compute gap is consistent with the receive wait; the callback also deallocates the prior output, so this alone does not prove the wait is the cause.
If the pre-callback event is already pending, use the earlier pairs to narrow the gap instead.
Missing or failed queries are inconclusive; a training pass requires the existing fit gates and usable prefix observations.
273 focused CPU and scheduler-stub tests passed; the clean signed Megatron pin, parent, tree, and reviewed blob were reverified.

Use one exclusive 16-node Beverin `mi300` allocation in the `cscs` reservation under `csstaff`, with four MI300A ranks per node, 48 CPUs per rank, all allocatable memory, and `nid002450` excluded.
The full topology is unavailable inside the agent allocation, so this runs **outside the agent sandbox with normal host filesystem access**, without the agent uenv.
The verified checkout image, 600-second identity wait, 2,700-second training child deadline, 60-minute allocation, and native DeepEP timeout are unchanged.
No checkpoint, shared compiler cache, automatic retry, or extension; stop on terminal rank failure.
Recheck the combined 16-node investigation cap before submitting once and let Slurm manage the queue.

From `/ritom/scratch/cscs/boeschf/apertus-amd`:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-prefix-trace-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-recompute-check \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

EDF image: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Retained run: `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-prefix-trace-i910bfcf936d3/<run-id>/`.
After exact user approval, job `761767` was submitted once on the `cscs` reservation with no other investigation allocation active or pending.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-prefix-trace-i910bfcf936d3/20261124T102323Z-55286645/) uses the verified checkout image, and the launch guard is back in place.

##### `761767` prefix trace: compute stops at the forward receive callback

All 16 final-stage ranks entered the target call-8 FNUZ dispatch within 36.4 ms and reproduced the `internode_prepare` timeout about 101 seconds later.
All 16 had the same event signature, with no marker recording or query errors.
The compute stream completed the markers after batch/plan preparation and initial loss backward, and immediately before `pp_pre_forward`.
The first pending compute marker was immediately after `pp_pre_forward`.
On the host, each callback consumed exactly one queued forward receive handle and returned in 0.081–0.109 ms.
The communication stream still stopped at the backward post-combine wait, and neither UCCL marker around the reverse BF16 exchange completed.

The pinned callback calls `recv_prev_wait_handle.wait()` and then pseudo-deallocates the previous output.
The receive wait is the leading suspect, but the trace brackets the whole callback, not the native wait alone.
It does not show whether the matching send was posted or could make progress, whether the receive was paired correctly, or whether a dependency cycle exists.
The next useful source review is to identify the matching upstream send for virtual microbatch 7 and its dependencies, then decide whether more GPU instrumentation is needed.

The minimum sampled final-stage node availability during the stall was 82.88 GiB, with no OOM or SIGKILL reported in rank logs.
The owned allocation was cancelled at 10:28 under the stop rule; Slurm recorded the step as `FAILED` (`1:0`), and rank zero finalized `failed` without a fit-validator verdict.
No update or checkpoint completed, the allocation cleared, and no further job was submitted.

##### Matched pipeline P2P trace: launch review

The [P2P-pair diagnostic](../chonk-native-fnuz-p2p-pair-trace-i910bfcf936d3/experiment.toml) keeps the `761767` workload and adds `APERTUS_CHONK_P2P_PAIR_TRACE=1` and a new validator digest `099f66aa88d43265c8bd473a6a3e1bf261a0f48ee661e7955329916c81b5d3be`.
On stage 2, trace call 8 (`f=7, b=0`): mark the existing backward-receive and forward-chunk waits and the sender stream immediately before `isend`.
Log entry and return of the expected native `isend` on ranks 32–47 and `irecv` on ranks 48–63, including peer, shape, and dtype.
On the receiver, verify that call 8 consumes the same local work handle returned by call 7's `irecv`, and mark immediately after the original `Work.wait()` returns, at entry to output pseudo-deallocation.
Neither the native call nor its work handle is replaced.
One daemon per sender queries timing-disabled GPU events once per five seconds, for at most eight minutes, so a sender blocked on the host can still leave evidence.
There is also an immediate sender sample after `isend` returns.
No GPU synchronization, work-handle completion polling, or additional cross-stream wait is added.

A missing host-side `isend` is distinct from a posted send whose producer-stream marker stays pending.
If the post returns and the producer marker completes but the receiver remains blocked after `Work.wait()`, investigate the native P2P transfer or its stream dependencies without inferring a fabric fault.
Require matching peers and receive-handle identity before interpreting a completed trace; absent or unusable samples remain inconclusive.
A fit pass still requires the existing one-update gates and usable paired evidence.
276 focused CPU and scheduler-stub tests passed; the signed Megatron commit, parent, tree, and reviewed blob were reverified.

The full workload needs 16 exclusive general Beverin `mi300` nodes under `csstaff`, four MI300A ranks per node, 48 CPUs per rank, all allocatable memory, and `nid002450` excluded.
Slurm executes it **outside the agent sandbox with normal host filesystem access**, without the agent uenv.
Keep the verified checkout image, cold private compiler caches, 600-second identity rendezvous, 2,700-second training child, 60-minute allocation, and native DeepEP timeout.
No checkpoint, shared compiler cache, retries, or extensions; stop on terminal rank failure.
At review the `cscs` reservation had 14 unallocated nodes, so the reviewed fallback is the general queue, where Slurm may hold the job pending.
Separately, reservation job `761781` is a 16-node Chonk run from another checkout and account; its relationship to this investigation is not established.
Before submitting to either queue, confirm whether it counts toward the combined cap or that it has cleared; leave that job untouched.
Use at most one queue per approved launch.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, the general-queue command is:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-p2p-pair-trace-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-recompute-check \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image
```

If 16 `cscs` reservation nodes are available at submission, the reservation variant is the exact same command with `--reservation cscs` appended.
EDF image: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Retained run: `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-p2p-pair-trace-i910bfcf936d3/<run-id>/`.
After exact launch approval and confirmation that job `761781` had cleared, the user authorized a one-time exception to overlap the 16-node diagnostic with the one-node trace export `761959`, for a combined maximum of 17 nodes.
Job `762041` was submitted once to the `cscs` reservation, which had 31 unallocated nodes at review.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-p2p-pair-trace-i910bfcf936d3/20261124T114548Z-e0c5659b/) is retained separately, the export was left untouched, and the launch guard is back in place.
The 16-node cap remains in effect for future submissions.

##### `762041` matched P2P trace: stage 2 did not reach the forward send

All 16 stage-3 receivers posted the expected `[4096, 2, 3584]` BF16 `irecv` from their stage-2 peer, and call 8 consumed the same local work handle returned by call 7.
The host reached the hook immediately following the original `Work.wait()` in 0.050–0.071 ms, but the GPU marker there remained pending on every receiver, while the marker before the callback completed.
Because that pending marker was inserted before pseudo-deallocation, the observed gap is at the receive-wait boundary, not in output cleanup.

None of the 16 senders emitted a matching `isend` entry or reached the forward-chunk readiness wait that precedes the send.
Each sender retained 50 samples with no query errors; the last samples, about four seconds after the corresponding receiver timeout, showed GPU completion through the sender's backward-0 receive callback.
The last non-sampler sender record on every rank was a host return from its first FC1 replay in call 8; it does not establish GPU completion of that replay or identify the next host-side block.
This evidence does not support a posted forward-7 send that failed in transit.
The next source/log check is to narrow the sender-side interval from that replay return to the forward-chunk readiness wait, before proposing another allocation.

All 16 final-stage ranks reproduced the call-8 DeepEP timeout at about 101 seconds, with at least 82.15 GiB sampled node availability and no logged OOM or SIGKILL.
The allocation was cancelled at 10:25 under the stop rule; the step was `FAILED` (`1:0`) and rank zero finalized `failed` without a fit-validator verdict.
No update or checkpoint completed, and the 16-node allocation cleared.
The one-node trace export was left untouched.

##### Sender-side review: cold attention backward compilation

The last FC1 replay marker is not the end of sender host progress.
All 16 stage-2 logs in each of `762041`, `761767`, `761667`, and `761653` show SSSGLU and KDA QKV preparation recompiles after that marker, followed by a build of the same native CK `fmha_bwd_d128_bf16_batch…gfx9` attention-backward blob.
The same blob was requested by all 16 stage-2 ranks in `759990`.
The build output is under each rank's private `xdg/te_ck_jit`, not the shared image cache.

Node telemetry caught `hipcc` or `clang` descendants on all 16 stage-2 ranks during the receiver timeout window in the four reservation runs.
In `762041`, the first observed compiler sample on each sender was 0.1–5.1 seconds before its corresponding receiver logged the error, and the last was 0.1–0.6 seconds before it.
These samples place compilation at the end of the window, but do not show when the build started or account for the full wait.
The pinned schedule runs backward attention within the overlapped layer loop, before it can queue the forward-chunk readiness wait and post the pipeline send.
The compiler observations and missing send records make cold ordinary-attention backward JIT the leading explanation for why the send was late.
The timeout and subsequent cancellation do not establish a compiler failure, the compile duration if left to finish, or whether prewarming would clear the update.

The smallest useful GPU check is to time the exact native TE attention backward on one node with the image and training shape unchanged (`B=2`, `S=4096`, BF16, 28 query heads, 7 KV heads, head dimension 128, causal, no dropout).
Require the retained CK blob key, finite gradients, a complete cold build, and reuse on a fresh process with a verified private copy.
The existing B1 attention shape probe is not evidence for this exact B2 build.
`xdg/te_ck_jit` is not supported by the current portable-cache policy; do not publish the whole XDG tree or reuse an interrupted build.
If the component check passes, review a diagnostic-only verified prewarm before another full-layout attempt, preserving native operations and the existing deadlines.
No GPU job, cache publication, or software change was made for this review.

##### One-node CK attention backward reuse: launch review

The [component diagnostic](../chonk-ck-attention-bwd-reuse-i910bfcf936d3/experiment.toml) runs image `910…`'s public TE attention on one MI300A at `B=2`, `S=4096`, BF16, 28 query heads, 7 KV heads, head dimension 128, causal, and no dropout.
It requires a cold build and mapping of the exact retained `fmha_bwd_d128_bf16_batch…gfx9.so.40ee1ee0` object and finite, nonzero output and gradient norms.
After the cold worker and compiler descendants exit, copy only the verified object into a fresh private cache.
Require a fresh warm process to map that object without recompilation or mutation and match the cold backend and norms within 0.5% relative tolerance.
Record synchronized forward and backward walltimes, rank logs, and the object's SHA-256.
There is no Megatron source execution, collective, checkpoint, or shared cache publication.
102 focused CPU and scheduler-stub tests passed; validator SHA-256 is `d854a6af83b358be9a57aed89908996ab9ef1e50ab200e88e051c129267d4ec5`.

Use one exclusive `mi300` node in the `cscs` reservation under `csstaff`, with one visible MI300A, 48 bound CPUs, `nid002450` excluded, and a 25-minute allocation.
The runner bounds the single component command at 1,200 seconds, with separate 900-second cold and 180-second warm worker limits.
The component needs the pinned container, 48 bound CPUs, and an exclusive allocation; do not borrow the unrelated interactive allocation.
Slurm runs **outside the agent sandbox with normal host filesystem access**, without inheriting the agent uenv.
Recheck investigation occupancy before submitting once; the one-node export, if active, keeps this attempt within the normal 16-node cap.

From `/ritom/scratch/cscs/boeschf/apertus-amd`:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-ck-attention-bwd-reuse-i910bfcf936d3 \
  --submit --gpus-per-node 1 --cpus-per-task 48 \
  --cpu-bind cores --time 00:25:00 --exclude nid002450 --cache-image --reservation cscs
```

EDF image: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Retained run: `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-ck-attention-bwd-reuse-i910bfcf936d3/<run-id>/`, with component reports under `output/0/ck-attention-reuse/`.
Each copy is private to the command under `/dev/shm/apertus-amd/`; no object is installed or published.
After exact user approval, job `762106` was submitted once to the `cscs` reservation.
The one-node trace export was still running at submission, so the combined request was two investigation nodes under the normal cap.
The [frozen run](../../artifacts/experiment-data/runs/chonk-ck-attention-bwd-reuse-i910bfcf936d3/20261124T121720Z-17fe4429/) uses the verified checkout image, and the launch guard is back in place.

##### `762106` result: exact CK backward build and reuse passed

Slurm completed the one-node job on `nid002776` in 1:11 with exit `0:0`; the component summary and runner both passed.
Both processes selected native TE fused attention (`NVTE_CK`) and mapped the expected backward object on gfx942.
Synchronized backward took 28.530 s with the cold build and 26.651 ms with the verified private copy in a fresh process.
The output and all three BF16 gradient norms were finite, nonzero, and identical between the two runs.
The warm log recorded no CK rebuild, and the object remained byte-identical (`114880` bytes, SHA-256 `c87378fb7245bac1ca43b6065fc4f7454d2bf7b840ec1ce45e68a72c6eb517b7`).
The private scratch was removed after both workers exited, and no object or shared cache was published.
This proves component reuse, not full-layout cache reuse or that the 16-node update will clear the pipeline stall.
The next discriminating check is to prewarm and verify this exact object before full-layout training, leaving the workload, schedule, and deadlines unchanged.

##### Full-layout CK prewarm: launch review

The [prewarm diagnostic](../chonk-native-fnuz-ck-prewarm-i910bfcf936d3/experiment.toml) preserves the frozen `762041` workload, startup trace, matched P2P trace, and deadlines.
It adds only the opt-in `APERTUS_CHONK_CK_PREWARM=1` procedure and its validator (SHA-256 `5fff0a3db44d99766c19b1fd97ca0244b25937716c977b27cb3550554b5da36a`).
Before distributed training, one worker per node runs the same native TE attention backward used in `762106`.
Each builder has a 240-second subprocess limit inside the existing 2,700-second rank-child budget.
Require the exact qualified 114880-byte object and SHA-256, finite output and gradient norms matching the component fixture, and no surviving compiler on node handoff.
Copy only this object into each of the 64 private rank caches without replacement, rehash each copy, and require all ranks to rendezvous before entering training.
The handoffs use the existing 300-second coordination bound.
Training must map the unchanged object, with no rebuild of that key in the training logs.
The original finite, unskipped update and matched-P2P acceptance gates remain in force.
If the digest or reuse check fails, do not fall back or claim that the prewarm tested the pipeline stall.
If the diagnostic clears the stall, retain the result as full-layout fit with this specific prewarm, not generic cache reuse or proof that compilation explains the entire cold stall.
290 focused CPU and scheduler-stub tests passed; the signed source, tree, parent and reviewed blob were reverified.

Use 16 exclusive Beverin `mi300` nodes in the `cscs` reservation under `csstaff`, with four MI300A ranks per node, 48 CPUs per rank, all allocatable memory, and `nid002450` excluded.
The full topology is not available in the agent allocation, so Slurm runs **outside the agent sandbox with normal host filesystem access**, without inheriting the agent uenv.
Use the verified checkout image and retain the 60-minute allocation, 600-second GPU identity wait, 2,700-second child deadline, and native DeepEP timeout.
There is no checkpoint, shared cache publication, automatic retry, or deadline extension.
The one-node trace export `761959` was still running at review; the earlier one-time cap exception applied only to `762041`.
Confirm that the export has cleared and recheck the combined 16-node cap before submission.

From `/ritom/scratch/cscs/boeschf/apertus-amd`:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-ck-prewarm-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-recompute-check \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

Image: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Retained reports and logs: `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-ck-prewarm-i910bfcf936d3/<run-id>/`.
Builders and rank caches stay under job-owned `/dev/shm/apertus-amd/`.
The user approved the exact launch once export `761959` clears.
While export `761959` was still running, the user explicitly authorized a one-time overlap of its one node with this 16-node run, for a combined maximum of 17.
Job `762207` was submitted once to the `cscs` reservation after rechecking occupancy and the approved inputs.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-ck-prewarm-i910bfcf936d3/20261124T124901Z-fa2ed994/) is retained separately; the export was left untouched and the launch guard is back in place.
The ordinary 16-node cap still applies to future submissions.

##### `762207` result: CK prewarm rejected before training

All 64 ranks completed startup and all 16 builders logged success compiling the requested CK attention-backward key.
All 16 then failed the pinned artifact check against the object from `762106`.
The failure record did not store the newly built byte counts or digests, so it does not distinguish a size mismatch from a digest mismatch or establish why the outputs differed.
No builder published a ready record, no rank seeded the object, and training did not start.
The owned job was cancelled at 1:28; the step failed with exit `1:0` and rank zero finalized `failed`, with no training validator verdict.
The export was left untouched.
This run did not test whether CK prewarming resolves the call-8 stall.

Before another 16-node attempt, use a bounded component check to compare independently built objects from the pinned stack and test fresh-process reuse of a verified copy.
Record the exact key, size, digest, and finite-gradient results for every build, including rejected objects.
If independent builds differ legitimately, keep byte-for-byte verification from each qualified build to its private consumers rather than assuming a common digest or admitting unverified objects.
No shared cache was published or retry submitted.

##### Independent CK builds: launch review

The [component comparison](../chonk-ck-attention-bwd-compare-i910bfcf936d3/experiment.toml) uses the same cached image `910…` and native `NVTE_CK` BF16 causal attention backward at `B=2`, `S=4096`, with 28 query heads, 7 KV heads, head dimension 128, zero dropout, and RNG seed 123.
Local rank zero runs two independent cold builds on device zero with all four MI300As visible, matching the GPU visibility, rank-zero placement, and CPU binding of the `762207` builders.
The other three ranks do not import Torch, build a kernel, or run a collective.
Each cold build gets a separate empty private cache and must log success for the exact key, map the created executable inode, and produce finite BF16 output/Q/K/V gradients with norms within 0.5% of the `762106` fixture.
The worker reports record node, GPU visibility, target, Torch/HIP, TE import, and CK builder provenance.
The controller records the exact key, byte count and SHA-256 of each regular artifact after worker/descendant quiescence, even when it rejects a completed build.
If a worker leaves live descendants, stop without reading or copying its cache.
For each qualified build, copy only its object without replacement and hash both source and copy.
A fresh warm process must map that exact copy, issue no CK JIT compile, match the cold native backend and norms within 0.5%, and leave the object identity and bytes unchanged.
Record synchronized forward/backward timings and compare both cold object identities to each other and to historical job `762106`; the historical digest is not an admission gate for this diagnostic.
The result cannot isolate GPU visibility from other differences between jobs or retrospectively identify the `762207` binaries.
There is no change to the full-layout prewarm gate, no training or checkpoint, and no object or compiler cache publication.

Use one exclusive x86-64 Beverin `mi300` node in the `cscs` reservation under account `csstaff`, with four GPUs, 48 CPUs per rank, `map_ldom:0,1,2,3`, `block:block`, all allocatable memory, and `nid002450` excluded.
The step uses `pmix`, `disable_rdzv_get`, and `--gpu-bind=none` so the rank-zero worker sees all four GPUs.
The bounds are 25 minutes for the allocation, 1,200 seconds per rank command, and 240 seconds per cold worker and 180 seconds per warm worker.
The four-GPU layout cannot be exercised from the current agent sandbox; Slurm runs **outside the agent sandbox with normal host filesystem access** and discards the agent uenv.
Recheck combined investigation occupancy across general and reservation queues before submitting once and keep the ordinary 16-node cap.
The one-node trace export `761959`, if still running, is left untouched.
The guarded declaration SHA-256 is `c96c038b87983e30225d5fb1ad85a16a77fa8363471647cbc438ddb68f543d02`; validator SHA-256 is `1bca93fcec857689bd7c39147e2ce74233a678f59e51bf934834749dd6f4208d`.
304 focused CPU and scheduler-stub tests passed; the broader suite encountered an unrelated launch fixture missing `manifest.json`.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact reviewed launch:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-ck-attention-bwd-compare-i910bfcf936d3 \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 00:25:00 --exclude nid002450 --cache-image --reservation cscs
```

EDF input: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Run directory: `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-ck-attention-bwd-compare-i910bfcf936d3/<run-id>/`, with reports under `output/0/ck-attention-compare/`.
The run uses no Megatron checkout.
Temporary objects stay in private `/dev/shm/apertus-amd/ck-compare-<job-id>-*/` paths and are not durable artifacts.
After explicit approval and an occupancy recheck, job `762221` was submitted once in `cscs`.
The one-node export `761959` was left untouched, for a combined request of two investigation nodes under the ordinary cap.
The [frozen run](../../artifacts/experiment-data/runs/chonk-ck-attention-bwd-compare-i910bfcf936d3/20261124T132702Z-7e0c585e/) is retained and the launch guard is restored.

##### `762221` result: different CK objects both qualified for private reuse

Job `762221` completed on `nid002776` in 2:02 with exit `0:0`; the component and runner both passed.
All four workers saw four MI300As, selected native `NVTE_CK` on gfx942, and mapped the exact private executable inode.
The cold logs each record one build of the expected key; neither warm log records a CK compilation.

| Build | Bytes | Cold SHA-256, also verified on its warm copy | Cold backward | Warm backward |
|---|---:|---|---:|---:|
| A | 114880 | `79f8f9b15b974ae0f2c602b0ab76e025330edf4dca700fe01456ec4b1c70a26e` | 28.681 s | 23.137 ms |
| B | 114880 | `05cb007bdc0770d297454be8314002d2614374b772f1eeba513420b6e6a60c6e` | 27.293 s | 22.610 ms |

Both same-node cold builds had the same key and size but differed in SHA-256 from each other and from `762106`.
All four output/Q/K/V gradient checks passed, with a maximum relative norm difference of `1.84e-7` from `762106`; the norms were not all bit-identical.
Each warm process reused its own verified copy with unchanged bytes and file identity.
No object or shared cache was published and the trace export was left untouched.
The historical digest is not a valid universal identity for fresh builds, but this result does not identify which bytes changed, explain the rejected `762207` outputs, or establish that prewarming clears the call-8 stall.
The next full-layout review should require each node's quiescent native build to pass the component qualification before handoff, then verify that build's exact bytes in each private consumer and keep the matched P2P and finite-update gates.
No full-layout retry was submitted.

##### Full-layout node-verified CK prewarm: launch review

The [new declaration](../chonk-native-fnuz-ck-node-verified-i910bfcf936d3/experiment.toml) is separate from the consumed `762207` declaration.
Compared with the frozen `762207` plan, it changes only the CK prewarm mode (`node-verified`), its validator, and run/guard metadata.
The pinned image, signed Megatron source, 42-layer workload, memory mitigations, native CXI path, startup diagnostics, matched P2P trace, and no-checkpoint one-update schedule remain unchanged.
The signed source is `ceb8035c182c40711db4d256d99fc44e4b8db27e`, whose signer, parent, tree, and reviewed blob were reverified in the dedicated clean worktree.

Before training, local rank zero on each of the 16 nodes runs one cold and one fresh-process warm qualification of the `762221` fixture.
Require the pinned Torch/HIP, TE consumer and CK builder, exact native `NVTE_CK` route, and finite BF16 output and Q/K/V gradients with norms within 0.5% of the reference and of each other.
Require the exact `fmha_bwd…gfx9.so.40ee1ee0` key, a regular 114880-byte ELF, and exact successful cold-build evidence.
The controller waits for the worker and compiler descendants to exit before it inspects or copies the object.
Verify that the fresh process maps the executable inode of its exact private copy without rebuilding or changing it.
Record the observed key, size and SHA-256 for quiescent rejected artifacts as well as for qualified builds.
Allow different SHA-256 digests across nodes, but bind each qualified digest to its originating host and verify the exact bytes, without replacement, in each of that host's four private rank caches.
Do not enter training unless all 16 node qualifications and all 64 rank-copy handoffs pass.

The cold and warm worker pair shares the existing 240-second node prewarm budget, and rendezvous retain the 300-second coordination bound.
The GPU identity wait remains 600 seconds and the rank-child deadline remains 2,700 seconds inside a 60-minute allocation.
Require all 64 training ranks to map their unchanged private executable inode and never rebuild the target key.
Interpret stage-2 call-8 send readiness, the matching stage-3 receive completion, and the finite unskipped update as separate observations.
Accept a full-size update only if the existing matched P2P, workload, memory, native CXI, and one-update validator gates also pass.
If anything fails, retain reports and logs; do not fall back, retry, extend a deadline, or publish any object or shared cache.
This test does not qualify checkpoint/restart, portable cache reuse, or throughput.

The guarded declaration SHA-256 is `e7d6982bf8912925caa02312416b30f27353f050c8e36cb87d32462794d498b4`; the validator SHA-256 is `58fd2187550d6fd9c3fde7e4c00e4076b80f7ede3d9edecabdb428c6eff4a48f`.
316 focused CPU and scheduler-stub tests passed.

Use 16 exclusive x86-64 Beverin `mi300` nodes under `csstaff` in `cscs`, four MI300As per node, 48 CPUs per rank, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
The full layout cannot run within the current agent allocation, so this Slurm launch runs **outside the agent sandbox with normal host filesystem access**, without inheriting the agent uenv.
Trace export `761959` still occupies one investigation node at review; leave it untouched and submit only after it clears and combined occupancy is rechecked.
Neither earlier one-time 17-node exception applies.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact proposed launch:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-ck-node-verified-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-recompute-check \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

EDF input: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Retained run: `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-ck-node-verified-i910bfcf936d3/<run-id>/`, with node qualification, rank, trace, and validator evidence under `output/`.
Objects stay in job-owned `/dev/shm/apertus-amd/` scratch.
Trace export `761959` completed with exit `0:0`, and the queue recheck found no other investigation job.
After explicit approval, job `762323` was submitted once in `cscs` under the normal 16-node cap.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-ck-node-verified-i910bfcf936d3/20261124T140121Z-97694085/) is retained and the launch guard is restored.

##### `762323` result: call 8 cleared; later dispatch timeouts blocked the update

All 16 nodes qualified distinct 114880-byte CK objects in 55.86–57.85 s per node, and all 64 ranks verified their private copies and entered the first update.
Training reported the verified mapping on 48 ranks (all of stages 1–3), with no target CK rebuild in the rank logs; stage 0 did not report a mapping before the run stopped.
All 16 stage-2 ranks posted the matched call-8 sends and all 16 final-stage ranks demonstrated the expected receive handle, completed GPU wait marker, and successful dispatch return.
Stage-2 call-8 entry to send return took 211.46–211.72 s, with the sends returning 1.04–1.21 s after the CK mappings were recorded.
The final-stage call-8 notify enqueue to return took 96.29–96.48 s.
This proves that the previous boundary cleared with verified prewarm, not that CK compilation accounted for the entire prior delay.

Stage 2 completed call 9, then all 16 ranks timed out in forward FNUZ `internode_prepare` on call 10 `(f=9,b=2)`.
Stage 3 completed call 8, then all 16 ranks hit the same timeout on call 9 `(f=8,b=3)`.
Both groups failed about 101.1 s after entering their respective calls, with first errors about 0.14 s apart by logged wall clock.
The minimum sampled node availability during the failed calls was 46.59 GiB on stage 2 and 82.10 GiB on stage 3, with no logged OOM or pre-cancellation SIGKILL.
SSSGLU and KDA recompile logs were present on both stages, but the last pre-error process samples showed only Python processes and the scoped call-8 markers do not identify which prerequisite was pending at the later timeouts.
The native dispatch timeout is not evidence by itself of a CXI failure, an OOM, or another CK build.

No rank completed an update.
The owned allocation was cancelled after the fatal errors at 13:06; Slurm recorded step `FAILED` (`1:0`), and rank zero finalized `failed` without a fit-validator verdict.
The allocation cleared, no shared cache was published, and no retry was submitted.

The signed schedule identifies stage-1 call 10 as the forward-9 activation producer for stage-2 call 10, and stage-3 call 8 as its backward-2 gradient producer.
Stage-3 call 9 expects the forward-8 activation from stage-2 call 9; backward-3 is local to the last virtual stage and does not require a pipeline receive.
All 16 stage-1 forward-9 producer calls returned on the host 12.14–12.19 s after the stage-2 errors by logged cross-node wall clock.
The stage-2 forward-8 and stage-3 backward-2 producer calls had returned on the host about 101 s before the corresponding errors.
Those host returns do not date individual `isend` posts or establish GPU completion, because the combined schedule posts P2P before returning.
A later-call trace should first distinguish whether stage 1 posted forward-9 in time and whether the stage-2 and stage-3 receive, producer, and prior-UCCL GPU markers cleared.

##### Full-layout later P2P trace: launch review

The [later P2P diagnostic](../chonk-native-fnuz-later-p2p-trace-i910bfcf936d3/experiment.toml) preserves the frozen `762323` workload, node-verified CK prewarm, call-8 trace, and deadlines.
The only plan changes are `APERTUS_CHONK_LATER_P2P_TRACE=1`, the validator digest, and run/guard metadata.
The new observation covers the following edges on all 16 pipeline lanes, with the send and receive post on their native callbacks and the wait in the consuming call.
The contexts `(call, forward, backward)` match the pinned schedule and were checked against the retained `762323` logs for every lane.

| Edge | Send context | Receive post context | Receive wait context |
|---|---|---|---|
| Forward 9 | Stage 1 `(10,9,0)` | Stage 2 `(9,8,1)` | Stage 2 `(10,9,2)` |
| Forward 8 | Stage 2 `(9,8,1)` | Stage 3 `(8,7,2)` | Stage 3 `(9,8,3)` |
| Backward 2 | Stage 3 `(8,7,2)` | Stage 2 `(9,8,1)` | Stage 2 `(10,9,2)` |

Record BF16 `[4096,2,3584]` shape, peer, native post entry/return, receiver-local `Work` identity, and the queue counts around each existing receive wait.
Record GPU events before and after the existing callbacks on their actual streams, and query these along with the first target dispatch's producer, prior-UCCL, and layout markers on return or exception.
If the combined call exits before dispatch, record the available receive markers without assuming dispatch was reached.
The observer does not insert waits, synchronize devices, change queues, replace native handles, retain tensors, or trace beyond the named edges and target dispatches.
Use the observations to distinguish an absent or late native send from a posted send with incomplete receive/producer work or a pending prior-UCCL/layout boundary.
Use cross-node timestamps only for coarse ordering; a host-side return is not proof of GPU completion.
A passing full-layout verdict still requires one finite unskipped update and all prior CK, P2P, and memory checks, plus valid later-trace identities and query results.
No checkpoint, cache publication, deadline extension, or retry is authorized.

329 focused CPU and scheduler-stub tests passed; the dedicated clean Megatron checkout's signed commit `ceb8035c182c40711db4d256d99fc44e4b8db27e`, tree, parent, and reviewed blob were reverified.
The guarded declaration SHA-256 is `8d334fc6aae4e4ae7348345722a7032ee379368b06562ed7f7bdab67497a50e9` and the validator SHA-256 is `cda7cae1c158481f909352a60124ab228ee9938f59543af3a790aafa0d3bedb1`.

Use 16 exclusive x86-64 Beverin `mi300` nodes in `cscs` under `csstaff`, with four MI300As per node, 48 CPUs per rank, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
Retain the 60-minute allocation, 2,700-second rank-child bound, 600-second GPU identity wait, 240-second node prewarm bound, 300-second coordination bound, and native DeepEP timeout.
The full layout cannot run in the current agent allocation, so Slurm runs **outside the agent sandbox with normal host filesystem access**, without inheriting the agent uenv.
No investigation job was active at review; recheck combined occupancy before submitting once and leave unrelated allocations untouched.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact proposed launch:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-later-p2p-trace-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-recompute-check \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

EDF input: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Retained run: `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-later-p2p-trace-i910bfcf936d3/<run-id>/`, with rank and validator evidence under `output/`.
Compiler objects remain in job-owned `/dev/shm/apertus-amd/` caches.
After explicit approval and the occupancy recheck, job `762353` was submitted once in `cscs` within the 16-node cap.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-later-p2p-trace-i910bfcf936d3/20261124T143358Z-62c5d3bc/) is retained, and the launch guard is restored.

##### `762353` result: late forward-9 send; separate final-stage dependency still pending

All 16 node CK qualifications and all 64 private-copy handoffs passed.
Training mapped its seeded CK object on all 48 ranks in stages 1–3 before the stop, with no target rebuild logged on any rank.
The original call-8 match cleared again, including successful dispatch and complete producer, prior-UCCL, and layout markers on all 16 final-stage ranks.
No rank completed the first update.

| Edge | Observation across all 16 lanes |
|---|---|
| Forward 9 into stage-2 call 10 | The expected receive handle matched; the event before its wait completed, but the event after stayed pending at timeout. All stage-1 native send entries were about 10.6–10.8 s after the corresponding receiver errors by cross-node wall clock. |
| Backward 2 into stage-2 call 10 | The expected gradient receive handle matched and its sender returned around 101 s before the receiver timeout. Both wait-bracketing GPU markers stayed pending, so the trace does not show a separate backward receive stall. |
| Forward 8 into stage-3 call 9 | The expected receive handle matched and both wait-bracketing GPU markers completed, ruling out this receive as the unfinished dependency at this boundary. |

All 16 ranks on each of stages 2 and 3 then failed in `internode_prepare`, with their producer, prior-UCCL, and layout markers pending and no marker query errors.
The minimum sampled node availability during the failed calls was 47.03 GiB on stage 2 and 80.69 GiB on stage 3, with no logged OOM or pre-cancellation SIGKILL.
Stage 1 spent 320.92–321.77 s from call-10 entry to native send entry.
The first FC1 replay returned on the host 110.13–110.73 s before the training CK mapping was logged, and send entry followed that mapping by 0.96–1.59 s.
The stage-1 logs show SSSGLU and KDA recompiles, but the timings do not establish how much of the delay came from compilation or where stage 3's subsequent producer stopped.

The owned allocation was cancelled after the fatal errors at 12:54 and cleared.
The step was `FAILED` (`1:0`), and rank zero finalized `failed` without a fit-validator verdict.
No shared cache was published and no retry was submitted.
Before another full-layout launch, separate the stage-1 delay within call 10 from the final-stage call-9 local loss-backward, compute-stream, and reverse-BF16 dependencies.

##### Full-layout later phase trace: launch review

The [later phase diagnostic](../chonk-native-fnuz-later-phase-trace-i910bfcf936d3/experiment.toml) keeps the frozen `762353` workload, node-verified CK prewarm, matched P2P traces, and deadlines.
Only `APERTUS_CHONK_LATER_PHASE_TRACE=1`, the validator digest, and run/guard metadata change.
The new observations cover all 16 lanes at each of the two boundaries below.

- **Stage 1, call 10 `(f=9,b=0)`:** Record host elapsed time around the existing forward and backward P2P callbacks, slow schedule-node spans, and start/end observations from the pinned TorchDynamo compiler callback API.
  Use native send entry, FC1 replay and CK mapping records from the existing traces to place those spans relative to the late forward-9 send.
  The observer caps logging at 128 callback events and 32 schedule-node spans of at least 250 ms per rank, emits a zero-compile count if none are observed, and deregisters its callbacks on exit.
  The timestamps measure host intervals, not GPU runtime or the complete cost of all compiler subprocesses.
- **Stage 3, call 9 `(f=8,b=3)`:** Record GPU markers around batch/plan, local loss backward, the existing forward receive callback, and the schedule-node waits on the compute and communication streams.
  Bracket reverse BF16 UCCL work and query the markers with the existing dispatch producer, prior-UCCL and layout observations on return or exception.
  This distinguishes incomplete local loss/backward or reverse-communication work from a forward receive that already completed.

The observer adds no waits or device synchronizations and does not change compiler settings, queues, native work handles, kernels, or numerical gates.
A fit verdict still requires one finite unskipped update, all prior gates, and usable phase records.
No checkpoint, cache publication, deadline extension, or retry is authorized.
335 focused CPU and scheduler-stub tests passed; the dedicated clean Megatron checkout's signed commit `ceb8035c182c40711db4d256d99fc44e4b8db27e`, tree, parent, and reviewed blob were reverified.
The guarded declaration SHA-256 is `4d45a38e25042773fcc22704aa43cf3654b6c2208a9fea8d57136624ea6f074c` and the validator SHA-256 is `b739d31730e90c3cb89f4078e760ac73f6818114524e8ee465a2a286486ca839`.

Use 16 exclusive x86-64 Beverin `mi300` nodes in `cscs` under `csstaff`, with four MI300As per node, 48 CPUs per rank, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
Retain the 60-minute allocation, 2,700-second rank-child bound, 600-second GPU identity wait, 240-second node prewarm bound, 300-second coordination bound, and native DeepEP timeout.
The full layout cannot run in the current agent allocation, so Slurm runs **outside the agent sandbox with normal host filesystem access**, without inheriting the agent uenv.
No investigation job was active at review; recheck combined occupancy before submitting once and leave unrelated jobs untouched.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact proposed launch:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-later-phase-trace-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-recompute-check \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

EDF input: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Retained run: `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-later-phase-trace-i910bfcf936d3/<run-id>/`, with rank and validator evidence under `output/`.
Compiler objects remain in job-owned `/dev/shm/apertus-amd/` caches.
After explicit approval and the occupancy recheck, job `762390` was submitted once in `cscs` within the 16-node cap.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-later-phase-trace-i910bfcf936d3/20261124T145835Z-8d1dd443/) is retained, and the launch guard is restored.

##### `762390` result: long sender backward spans and a pending reverse BF16 boundary

All 16 node CK qualifications and all 64 private-copy handoffs passed.
All ranks entered the first update, and stages 1–3 recorded 48 verified CK mappings, with no rebuild of the target key in any rank log.
Call 8 cleared again.
All 16 ranks on each of stage 2 (call 10) and stage 3 (call 9) hit the native DeepEP CPU dispatch timeout before any rank completed an update.
At those boundaries the minimum sampled node availability was 46.51 GiB on stage 2 and 82.51 GiB on stage 3, with no OOM or pre-cancellation SIGKILL logged.

On all 16 stage-1 senders, call-10 entry to forward-9 native send entry took 323.04–324.18 s, and the sends began 12.30–12.61 s after the stage-2 errors by cross-node wall clock.
The largest scoped **host** schedule-node spans were `mlp backward` at 210.50–211.35 s and `attn backward` at 88.35–96.81 s.
Recorded Dynamo callback spans totaled 3.46–5.84 s per rank; they do not account for the long intervals and are not a census of all compiler, loader, or runtime work.
The trace narrows the late send to backward execution before the send, but it does not identify a stalled GPU kernel or the particular host operation responsible for either long span.

On all 16 final-stage ranks, local loss backward, the matched forward-8 receive, and the Megatron `moe_combine backward` entry/wait markers completed on GPU.
The event before reverse BF16 dispatch on the UCCL stream completed on 9 of 16 ranks, while the event after it remained pending on all 16.
The dependent `mlp backward` marker before its stream wait completed on all 16; the after-wait marker remained pending on all 16.
The forward dispatch producer, prior-UCCL, and layout markers also remained pending on all 16, with no trace record/query errors.
This localizes the final-stage dependency to work at or ahead of the reverse BF16 dispatch, not the prior forward receive or loss backward.
It does not establish a CXI fault or show whether the reverse operation itself or an upstream stream dependency caused the delay.

The owned job was cancelled after the fatal errors at 12:59, and the allocation cleared.
Slurm recorded the step as `CANCELLED` (`0:9`).
Rank failure records and native traces were retained; `result.json` and `checks.json` were absent after the allocation cleared.
No fit-validator verdict or shared-cache publication exists for this run.
No retry was submitted.
Use the retained traces and pinned source to resolve the backward host spans and reverse-dispatch event chain before proposing another GPU run; do not extend dispatch deadlines on this evidence.

##### Offline audit: reverse BF16 producer event and the late sender

This audit used the retained `762390` records, signed source `ceb8035c182c40711db4d256d99fc44e4b8db27e`, and source files read from the verified `910…` SquashFS.
No GPU process ran and no Megatron source, timeout, or launch declaration changed.

**Final-stage reverse BF16.** The pinned `MoEFlexTokenDispatcher.token_combine` defaults to `async_finish=True` and `allocate_on_comm_stream=True`, and `FusedCombine.backward` carries those flags forward from its autograd context.
The backward obtains the original routing handle from that context and calls cached BF16 `Buffer.dispatch`; it does not call the uncached `internode_prepare` receive-count path.
Before that call it creates `EventOverlap(EventHandle())`, *then* evaluates `grad_output.contiguous()`.
The raw C++ no-argument constructor in `ep_event_hip.hpp` records on HIP's null stream, but Megatron does not call that constructor.
Its `deep_ep.utils.EventHandle()` import is a Python wrapper that explicitly passes `torch.cuda.current_stream().cuda_stream` to the native constructor, as does `Buffer.capture()`.
The image's native `internode_dispatch` uses the supplied previous event in preference to the explicit caller stream, then queues `cached_notify` and the payload dispatch on UCCL's stream and records the completion event there.
Megatron queues a wait for the returned event on the schedule stream; the next MLP backward waits on the schedule event from that node.

The failed trace places Megatron's `moe_combine backward` on a nonzero schedule stream, separate from both compute stream 0 and UCCL's stream; this is not evidence of a wrong-stream event.
The narrower source-level gap is that the argument copy, if needed, is queued after the producer event has been recorded on the correct stream.
A CPU stub executing the exact pinned Python functions confirmed `record current stream → contiguous → dispatch → wait on reverse completion`; it does not establish GPU ordering.
The retained trace does not show whether this gradient needed a copy or whether the later native queues waited for it via any other dependency.
The nine completed pre-dispatch UCCL markers only certify work already queued on that stream *before* the dispatch's input-event wait, not that the input event released, that cached notify ran, or that payload dispatch completed.
The remaining seven pre-markers also leave older queued work in play.
The next uncached forward dispatch is the operation whose CPU polling timed out; that error is not proof that the cached reverse dispatch itself entered a CPU timeout or that CXI failed.
Other call sites use the same Python event wrapper; no blanket conversion is warranted, and this audit does not establish that the copy-order gap caused the full-layout failure.

**Stage-1 call 10.** Using same-rank timestamps and the measured `mlp backward` host span, the first FC1 replay began 206.95–208.94 s into that node; only 1.61–4.40 s remained until the node returned.
The pinned resident path gets weights and pads and quantizes `dy`, then issues FC2 dgrad *before* entering its per-expert FC1 replay loop.
Thus the ~211 s cannot be assigned to the FC1 replay loop, but the current boundary does not distinguish an upstream/device wait, allocator work, quantization, or the FC2 dgrad launch path.
All 16 senders had `ninja`, `c++`, and `cc1plus` descendants in three early process samples each before the first replay; the process records contain names but not command lines or compiler inputs.
The corresponding stage-2 call-8 host returns preceded stage-1 replay entry by 1.18–1.32 s on logged cross-node clocks, consistent with upstream backward-0 work gating this interval but not proving when the gradient was posted or when it became usable on stage 1.
The stage-1 host receive callbacks each took less than 0.06 ms and do not prove GPU completion.
The long attention backward node returned 10.66–17.71 s *before* the first exact CK mapping was logged; only Python processes were sampled during that long span.
Do not attribute that span to a target CK build or equate the observed compiler callbacks with all attention work.

The smallest discriminating GPU test is a one-MI300A event-ordering component: use the same current-stream event wrapper in both arms, capture before versus after a real noncontiguous-to-contiguous BF16 copy, and use a bounded producer gate to distinguish whether the consumer event can complete before the copy when no other dependency is present.
Include a contiguous no-copy control, validate the final BF16 values after the gate is released, and do not read the payload before it is ready or insert a stream-wide synchronization into the measured path.
If it demonstrates the distinction, extend the existing EP16 exact transport fixture with a separate, reviewed nondefault producer/consumer case for `FusedCombine.backward`, including the existing cached reverse route, interleaved handles, and native FNUZ/BF16/FP32 gradient invariants.
The candidate source change, if taken forward, must capture after materializing the BF16 send tensor on its producing stream, keep the native completion event and collective order, and land in a dedicated worktree with a user-signed commit.
The prior `756615` component acceptance remains valid for its own tested schedule; it was not constructed to distinguish these two event-capture semantics under a held producer.
Separately, a future stage-1 trace should bracket the incoming backward-0 GPU wait and the FC2 dgrad enqueue before replay, rather than retiming the same full layout or changing the deadlines.

##### Single-MI300A BF16 event-order check: launch review

The [component declaration](../chonk-bf16-event-order-i910bfcf936d3/experiment.toml) tests the pinned image's `deep_ep.utils.EventHandle()` and `EventOverlap.current_stream_wait()` without Megatron or a collective.
It uses three distinct nondefault streams and an eight-byte HIP signal, with a runtime capability check and no fallback.
The installed HIP header and exported ABI symbols were checked offline; the device's wait-value capability has not yet been exercised.
The BF16 input is a deterministic `[8192,3584]` fixture, not a replay of the retained training gradient layout.

| Arm | Producer ordering | Expected while the signal is held |
|---|---|---|
| Before copy | Capture readiness, hold, materialize the strided input | Consumer completion passes; producer completion remains pending |
| After copy | Hold, materialize the same strided input, capture readiness | Consumer and producer completion both remain pending; independent consumer prefix completes |
| Contiguous control | Reuse contiguous input, capture readiness, hold unrelated successor work | No copy; consumer completion passes despite the held successor |

The consumer queues only markers while the gate is closed; it does not read the payload.
The gate is released in `finally`, and all three streams must pass bounded event queries before the payload is transferred for exact BF16 comparison.
The independent prefix and initial marker checks are each bounded at five seconds, the held observation is one second per arm, and the release/drain is bounded at ten seconds.
If the gate cannot be used or drained, fail closed under the existing runner without an alternative gate, timeout extension, or retry.
A pass establishes only the local event-order distinction; it does not prove that the training gradient required a copy or that cached reverse dispatch or CXI was the cause of the stall.
There is no training, checkpoint, image change, or shared cache mounted or published.

349 focused CPU and scheduler-stub tests passed.
The guarded declaration SHA-256 is `1d6f9e4e6c50782b8668654e39fa705d948760acd4c5faf43432007f09ba480e` and the validator SHA-256 is `60934e87b7dcecdabcda771e90e6a8077b25806ef9c28f68122d7a14f040fbc0`.
Use one exclusive x86-64 Beverin `mi300` node in `cscs` under `csstaff`, with one visible MI300A, 48 CPUs bound to cores, all allocatable memory, and `nid002450` excluded.
The allocation is ten minutes and the command deadline is 300 seconds.
The pinned GPU container is not available for this check within the current agent sandbox, so Slurm runs **outside the agent sandbox with normal host filesystem access**, without inheriting the agent uenv.
Recheck combined investigation occupancy before submitting once and leave unrelated allocations untouched.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact proposed launch:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-bf16-event-order-i910bfcf936d3 \
  --submit --gpus-per-node 1 --cpus-per-task 48 \
  --cpu-bind cores --time 00:10:00 --exclude nid002450 --cache-image --reservation cscs
```

EDF input: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Run artifacts: `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-bf16-event-order-i910bfcf936d3/<run-id>/`, with the component report at `output/0/bf16-event-order.json`.
The user approved the exact launch.
The preflight found `762400`, a separate 16-node Chonk EP16 profiling run in `cscs`, so the combined cap leaves no room for this additional node while it runs.
The user then explicitly authorized one additional node while `762400` was running and reconfirmed the outside-sandbox launch.
Job `762498` was submitted once in `cscs`, with 16 profiling nodes plus one probe node at the occupancy check.
The [frozen run](../../artifacts/experiment-data/runs/chonk-bf16-event-order-i910bfcf936d3/20261124T155339Z-204b1a8d/) is retained and the launch guard is restored.
The profiling job and unrelated allocations were left untouched; the normal 16-node cap applies to future launches.

##### `762498` result: BF16 readiness ordering distinguished

The component and runner passed on `nid002774` (gfx942); Slurm completed the job in 22 seconds with exit `0:0`.
With the gate held, the independent consumer prefix completed in all three arms.
Capturing before the strided-to-contiguous BF16 copy let the consumer's dependent marker complete while the producer remained pending.
Capturing after the copy kept the dependent marker pending until release.
In the contiguous control, no copy occurred and the consumer completed despite unrelated successor work being held.
All streams drained after release, and all three payloads matched the BF16 reference exactly.
The component did not exercise a collective or read a held payload.
It confirms the local ordering gap, not that the training gradient was noncontiguous or that this gap caused the full-layout timeout.
The next discriminating check is the separately reviewed EP16 cached reverse-dispatch case with a noncontiguous BF16 producer.
No shared cache was published and no distributed check was submitted.

##### Native EP16 gated BF16 reverse dispatch: launch review

The [EP16 component](../chonk-bf16-event-order-ep16-i910bfcf936d3/experiment.toml) uses image `910…`'s installed DeepEP/UCCL wrappers and native extension, with no Megatron import, patch, or checkout.
It uses 16 ranks across four nodes, width 1792, 128 input rows per rank, 256 experts, top‑8 routing, and the 56-byte unaligned FP32 scale row.
It verifies the pinned Torch, HIP, DeepEP wrapper, utility and UCCL extension identities, native CXI initialization, GPU-resident scratch, rank placement, and expected buffer sizing.

Create two distinct routing handles before consuming either of them.
For each handle, verify the native FNUZ wire bytes, FP32 scales and routing metadata; then run both a contiguous BF16 control and a gated strided-to-contiguous BF16 copy followed by cached reverse dispatch.
Use the exact original routing handle, native async completion event, and a current-stream readiness capture **after** materialization.
While the gate is held, require the marker before cached dispatch on the UCCL stream to complete and require copy, dispatch and dependent completion markers to remain pending.
Never dispatch behind an event recorded before the copy, and never read the payload before release and bounded drain.
After release, require exact cached BF16 rows, exact BF16 reverse-combine sums, and exact FP32 per-route probability gradients on every rank for both handles.
The component uses a synthetic balanced routing fixture and the native Buffer API, not the full training schedule or a changed `FusedCombine.backward`.
It cannot establish that a copy occurred in the failed training run or that correcting event order resolves the full-layout timeout.

The HIP signal is released in `finally` if the local host call reaches that boundary; a blocked native call remains subject to the outer command deadline.
The run uses a private per-step FileStore with a 180-second rendezvous and process-group bound, the existing bounded local event observations, and a 600-second command deadline.
No training, checkpoint, fallback transport, shared cache, or retry is authorized.
360 focused CPU and scheduler-stub tests passed.
The guarded declaration SHA-256 is `6b7a38bb79a96bb874159f12a7b2f372778b1e3b1abc7995a8cdd7deb7f9cb98` and the validator SHA-256 is `ab22c275c37f5f6e720db8d4ad297d011d786be76a4c19ffb3bc3f9203698782`.

Use four exclusive x86-64 Beverin `mi300` nodes in `cscs` under `csstaff`, with four visible MI300As per node, 48 CPUs per rank, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
The allocation is 20 minutes.
This multi-node component cannot run in the current agent sandbox, so Slurm runs **outside the agent sandbox with normal host filesystem access**, without inheriting the agent uenv.
Chonk profiling job `762400` still occupied 16 investigation nodes at review.
It subsequently left the queue (`FAILED`, exit `1:0`), and the occupancy recheck found no active investigation jobs.
Recheck combined occupancy before submitting once; the one-node exception for `762498` does not apply and the profiling job must be left untouched.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact proposed launch:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-bf16-event-order-ep16-i910bfcf936d3 \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 00:20:00 --exclude nid002450 --cache-image --reservation cscs
```

EDF input: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Run artifacts: `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-bf16-event-order-ep16-i910bfcf936d3/<run-id>/`, with per-rank reports at `output/0/bf16-ep16-rank-<rank>.json`.
After explicit approval and the occupancy recheck, job `762588` was submitted once in `cscs` under the normal cap.
The [frozen run](../../artifacts/experiment-data/runs/chonk-bf16-event-order-ep16-i910bfcf936d3/20261124T162633Z-c90e0984/) is retained and the launch guard is restored.

##### `762588` result: native cached BF16 dispatch waits for materialization

Slurm completed the four-node component in 31 seconds with exit `0:0`, and all 16 ranks passed on gfx942 with native CXI and GPU-resident communication buffers.
Both outstanding routing handles passed on every rank: 32 rank-handle cases in total, each with 1,024 received rows and 56-byte FP32 scale rows.
In all 672 held samples, prior UCCL work was complete while the copy and both dependent completion markers remained pending.
The cached native call returned on the host in 0.100–0.362 ms while the gate was held; these are enqueue timings, not GPU communication timings.
After release, all streams drained and the FNUZ wire payload and scales, routing metadata, contiguous control and gated cached BF16 rows, BF16 combine sums, and FP32 probability gradients matched exactly.
The run qualifies capture after materialization in the native EP16 component; it did not run Megatron or test whether the failed training gradient needed a copy.
This does not establish the cause of the full-layout stall, nor does it qualify a Megatron source change.
The allocation cleared, and no shared cache was published or follow-up submitted.

##### Megatron reverse-readiness fix: signed source handoff

The proposed change is in the dedicated worktree `/ritom/scratch/cscs/boeschf/megatron/amd-chonk-bf16-reverse-ready`, branch `experiment/amd-chonk-bf16-reverse-ready`, based on `ceb8035c182c40711db4d256d99fc44e4b8db27e`.
`FusedCombine.backward` now materializes the contiguous send tensor before recording the current-stream readiness event.
It retains the original routing handle, native dispatch arguments, output event wait, and collective order; no other communication site is changed.
The EP16 fixture adds a separate `ep16-ready-order` mode using actual autograd and checks that strided and contiguous BF16 gradients reach `FusedCombine.backward` on the nondefault schedule stream with their original handles.
It retains the exact FNUZ wire, BF16 dispatch/combine, and FP32 probability-gradient oracles.

| Reviewed Megatron file | Candidate Git blob |
|---|---|
| `megatron/core/transformer/moe/fused_a2a.py` | `d805ecfec99c33d894fef7c0c6d03f6f528bf5ba` |
| `tests/functional_tests/qualify_fnuz_dispatch.py` | `b68111d89b5991e7e3114a7837c2e5f55ec5c1eb` |

CPU stubs over the exact parent and candidate functions checked all eight combinations of source version, input layout, and async mode, including materialization/event order, handle identity, dispatch options, and completion wait.
365 focused Apertus CPU and scheduler-stub tests passed.
No assistant commit, push, GPU job, or publication occurred during source preparation.
Suggested signed commit subject: `Fence contiguous BF16 gradients before cached MoE dispatch`.

User-signed `041c1d753028e4190efb342accb98a6f362ee7dd` has tree `fb163db400a24be7d559837783667c330694cad8` and sole parent `ceb8035c182c40711db4d256d99fc44e4b8db27e`.
The signature from `FB605768E5C3B6BE52CA4B09B5C8CB8659FA42E6`, the two reviewed blobs, the exhaustive changed-file list, and the clean dedicated worktree were verified before pinning both declarations.
First review the exact [four-node Megatron EP16 regression](../chonk-native-fnuz-reverse-ready-ep16-i910bfcf936d3/experiment.toml) launch and obtain separate approval.
Require native CXI, exact numerical reports, and the intended BF16 layout on all ranks for every case before reviewing any full-layout launch.
The guarded [full-layout retest](../chonk-native-fnuz-reverse-ready-i910bfcf936d3/experiment.toml) retains the `762390` workload, CK prewarm, P2P trace and deadlines.
It adds final-stage gradient layout and host entry/return at `FusedCombine.backward`, plus stage-1 backward-0 GPU wait markers and host and GPU markers around the first FC2 dgrad launch.
Those markers are queried without adding stream waits, synchronizations, or tensor retention.
The full-layout acceptance criterion remains one finite, unskipped update with all existing gates intact.
The user approved a 16-node outside-sandbox retest before the prerequisite four-node regression ran.
The completed component result and exact full-layout command review are recorded below.

##### Signed Megatron EP16 readiness regression: launch review

Use four exclusive x86-64 Beverin `mi300` nodes in `cscs` under `csstaff`, with four GPUs and four ranks per node, 48 CPUs per rank, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
The allocation is 25 minutes and the rank-child deadline is 900 seconds.
The signed `ep16-ready-order` fixture uses a three-minute process-group timeout.
All 16 ranks must complete with native CXI and exact results for the three cases, including a strided gradient and a contiguous gradient on the nondefault schedule stream, with the original handles.
Check each rank's `FNUZ_TRANSPORT_RESULT` as well as the scheduler and runner exits; this is a component regression, not a full-size update.
No training, checkpoint, shared compiler cache, or retry is authorized.
This multi-node regression cannot run in the current agent sandbox, so Slurm runs **outside the agent sandbox with normal host filesystem access**, without inheriting the agent uenv.
The guarded declaration SHA-256 is `9923756477787322b41207ad9fb6e56e40bdf8dbff021a60f24c92f5a0045cd8`.
Recheck combined investigation occupancy before submitting once and keep the normal 16-node cap.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact proposed launch:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-reverse-ready-ep16-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-bf16-reverse-ready \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 00:25:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

EDF image: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Frozen inputs and rank reports will be under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-reverse-ready-ep16-i910bfcf936d3/<run-id>/`, with private rank caches in job-owned `/dev/shm/apertus-amd/`.
After explicit approval and the occupancy recheck, job `762600` was submitted once in `cscs` within the normal cap.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-reverse-ready-ep16-i910bfcf936d3/20261124T171639Z-c3ec6a16/) is retained and the launch guard is restored.

##### `762600` result: signed Megatron EP16 regression passed

Slurm completed the four-node `cscs` job in 1:11 with exit `0:0`, and the runner passed.
All 16 gfx942 ranks used native CXI and reported three exact cases each: width 1792 strided, width 1792 contiguous, and width 1536 contiguous.
The signed fixture exercised the actual `FusedCombine.backward` via autograd and verified the intended BF16 input layout, nondefault stream, original routing handles, exact FNUZ wire and routing oracles, BF16 dispatch/combine, and FP32 probability gradients.
All 48 rank cases passed; the allocation cleared and no shared cache was published.
This satisfies the component gate, but neither establishes that the training gradient is strided nor proves that the full-size stall is fixed.

##### Signed full-layout reverse-readiness retest: exact launch review

The guarded [declaration](../chonk-native-fnuz-reverse-ready-i910bfcf936d3/experiment.toml) was compared with the frozen `762390` inputs.
Only the signed source pin, `APERTUS_CHONK_REVERSE_READY_TRACE=1`, validator bytes, and run and guard metadata differ.
The resolved workload, generated Slurm step, pinned image, mount policy, and all 11 runner Python files matched the frozen baseline apart from the expected path and trace changes.
The guarded declaration SHA-256 is `892f6fdea58b5382591b03a60f79ae1bcc605e2b1fdfdbbee653a1fb25ce28f3` and the validator SHA-256 is `2e6b8ea473a333decadfae1b210c1e58c74620b31ff810fe6047ea5cc36f2806`.
The signer, clean checkout, exact parent, and both reviewed blobs were reverified.

Use 16 exclusive x86-64 Beverin `mi300` nodes in `cscs` under `csstaff`, with four MI300As and four ranks per node, 48 CPUs per rank, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
Retain the 60-minute allocation, 2,700-second rank-child deadline, 600-second GPU identity wait, 240-second node CK prewarm bound, and 300-second coordination bound.
The current agent allocation cannot run the 64-rank topology, so Slurm must execute **outside the agent sandbox with normal host filesystem access**, without inheriting the agent uenv.
At review, no investigation job was active or queued and `cscs` had 32 idle reserved nodes.
Recheck combined investigation occupancy and reservation room immediately before any submission, leave unrelated jobs untouched, and restore the launch guard after the one-shot attempt.

Require all existing fit gates, including node-local CK proof and one finite, unskipped full-size update, plus usable reverse-readiness records.
Inspect final-stage call 9 `(f=8,b=3)` for the actual BF16 shape, stride, contiguity, and reverse dispatch GPU completion, and stage-1 call 10 `(f=9,b=0)` for backward-0 wait and first FC2 dgrad host/GPU progress.
Retain call-8 and later matched P2P observations; a host return is not GPU completion.
No checkpoint, shared cache, publish, retry, or deadline extension is part of this run.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact proposed launch:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-reverse-ready-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-bf16-reverse-ready \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

EDF image: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Frozen inputs and rank reports will be under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-reverse-ready-i910bfcf936d3/<run-id>/`, with private rank caches in job-owned `/dev/shm/apertus-amd/`.
The user confirmed that the earlier outside-sandbox approval covers this exact launch.
The pre-submit recheck found no investigation jobs and 32 idle eligible `cscs` nodes, so the job was submitted once as `762603` under the 16-node cap.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-reverse-ready-i910bfcf936d3/20261124T172348Z-889cb94d/) is retained, and the launch guard is restored.

##### `762603` result: the signed readiness fix did not clear the full-layout timeout

All 16 nodes qualified their independent CK objects and all 64 ranks verified their private copies.
All ranks initialized native CXI and entered update 1; stages 1–3 recorded 48 verified training-process mappings of their prewarmed CK objects.
The frozen validator's partial CK checks found no rebuild of the exact seeded key in any training-rank log.
Call 8 cleared on all 16 final-stage ranks, including the forward receive and reverse BF16 GPU markers.
The later native forward dispatch timed out on all 16 stage-2 ranks at call 10 `(f=9,b=2)` and all 16 stage-3 ranks at call 9 `(f=8,b=3)`.
Minimum sampled node availability in those windows was 47.02 GiB and 83.60 GiB, respectively; no rank logged an OOM.

**Stage 3:** The actual reverse BF16 gradient was `[8192,1792]` with stride `[1792,1]`, already contiguous on all 16 ranks.
The signed `FusedCombine.backward` returned on the host on all 16, but the UCCL marker after cached reverse dispatch completed on 0/16 at the later timeout; the before-marker completed on 8/16.
Loss backward and the forward-8 receive completed on GPU on all 16; the dependent MLP-backward after-wait marker remained pending on all 16.
The readiness-order fix addresses the strided component case, but a late contiguous copy cannot explain this retest's failure.
These markers do not distinguish work ahead of the reverse dispatch from the cached communication itself.

**Stage 1:** The backward-0 host wait returned and the first FC2 dgrad entered **206.93–208.35 s** later on all 16 lanes.
Both GPU wait markers were complete when first queried at FC2 dgrad entry; that does not timestamp their completion within the interval.
The FC2 dgrad host call returned in **0.530–0.685 ms**, its after-marker was complete by call exit on every lane, and FC1 replay entry followed FC2 dgrad entry by about 1–2 ms.
The scoped MLP- and attention-backward host spans were 208.60–209.19 s and 88.64–98.67 s, respectively.
The observed Dynamo callbacks totaled 3.46–4.33 s per rank over call 10, only about 1–3 ms entirely between the wait return and FC2 dgrad entry.
Sampled `ninja`/C++ compiler descendants within the gap do not account for its full duration.
The stage-1 forward-9 sends reached native entry 10.24–10.57 s after their paired stage-2 errors by cross-node wall clock; stage 2's forward-9 GPU after-marker was pending on all 16 at the timeout.
This narrows the dominant first host interval to before the first FC2 dgrad launch, not its host enqueue or FC1 replay, without proving which preparation or runtime operation consumed the interval.

No rank completed an update.
After all 32 fatal rank records were retained, only job `762603` was cancelled at 13:00; the step ultimately recorded `FAILED` (`1:0`) and the runner wrote a failed result.
The allocation cleared, no `checks.json` fit verdict was written, and no cache was published or follow-up submitted.
The pinned stage-1 path calls schedule-node autograd before the resident adapter can check the saved generation, wait on the weight event, pad `dy`, allocate destinations, and quantize the FC2 input rows.
The current trace does not show when the adapter was entered; these are separate boundaries to discriminate before attributing the interval to expert quantization or the allocator.
Before any further full-layout launch, narrow that interval and the stage-3 cached-reverse dependency separately; do not extend deadlines or rerun this declaration.

##### Offline follow-up: separate MLP autograd entry from FC2 input preparation

Reconstructing the beginning of the longest scoped `mlp backward` context from its recorded end and elapsed time puts it 0.99–2.35 s after the stage-1 backward-0 host wait returned.
The first FC2 dgrad launch then entered 204.59–207.29 s into that context, across all 16 lanes.
Each lane had three telemetry samples with `ninja` and C++ compiler descendants during the pre-GEMM gap.
The last such sample came 13.07–17.02 s after the host wait returned, leaving 189.92–195.24 s before GEMM entry with no compiler descendant in subsequent samples.
Process sampling does not rule out in-process compilation, a blocked runtime call, or shorter activity between samples.
The pinned source has a lazy C++ `share_storage_ext` build in `CheckpointWithoutOutput`, and the routed MLP forward attaches a pre-MLP layernorm recomputation hook to the expert output when enabled.
This is a candidate for early compiler activity, not an attribution: the telemetry retained names, not the compiler command line or the extension call boundary.
The useful next sender split is the schedule wait enqueue, autograd engine entry, layernorm recompute hook and storage-extension entry/return, resident backward entry, weight retrieval, padding/allocation, and TE input row quantization.
Observe those boundaries without replacing autograd, adding a device wait, or changing a cache or stream policy.
The stage-3 cached-reverse before-marker split was not node-wide: each of its four nodes had both completed and pending lanes.
The existing marker before the wrapper does not distinguish its earlier queued UCCL work from readiness, native cached notification, and payload dispatch.
Keep that dependency separate from the sender's late forward-9 send; the stage-3 forward-8 receive was already complete.
No full-layout rerun, source change, or timeout change follows from this offline analysis.

##### Full-layout stalled-phase diagnostic: exact launch review

The guarded [stall-trace declaration](../chonk-native-fnuz-stall-trace-i910bfcf936d3/experiment.toml) keeps the signed source and frozen `762603` workload, image, runner, and deadlines.
Beyond run and guard metadata, the only differences are `APERTUS_CHONK_STALL_TRACE=1` and the validator bytes.
The clean Megatron worktree, signer `FB605768E5C3B6BE52CA4B09B5C8CB8659FA42E6`, commit `041c1d753028e4190efb342accb98a6f362ee7dd`, sole parent and both reviewed blobs were reverified.
No Megatron or vendor source changed, and no new signature is required.

- **Stage 1, call 10 `(f=9,b=0)`:** Trace the first MLP backward's stream-wait enqueue and autograd entry, any layernorm recompute and storage-extension work reached there, and the first resident backward.
  Within the resident adapter, bracket saved-weight retrieval, padding, destination allocation and the TE input-row quantization until FC2 dgrad entry.
  Sample the MLP wait markers at body entry, resident entry and FC2 entry; preserve the prior backward-0 and FC2 markers.
- **Stage 3, call 9 `(f=8,b=3)`:** Mark the producer immediately before readiness capture and the UCCL queue at entry to the cached internode wrapper, at the last Python argument before native dispatch, and after the wrapper returns.
  Bracket the existing output-event wait on its consumer stream and sample the markers when the following forward dispatch returns or fails.
  This distinguishes earlier queued work, producer readiness, and the native cached-call boundary; it does not separately observe `cached_notify` and payload execution inside the native call.

The observer records and queries events without adding waits, synchronizations, tensor retention, or changing any native arguments.
GPU markers show whether a stream reached a point when queried, not elapsed kernel times.
Preserve all existing fit gates and require usable scoped trace evidence plus one finite, unskipped update for a fit pass.
On failure, retain completed and open host spans and sampled GPU state; do not retry or change deadlines.
370 focused CPU and scheduler-stub tests passed.
The guarded declaration SHA-256 is `70fc3f7509bc73415ea7b1fe846eb0249769d1ce67d2c07fe37d9cdf35a7f3c8`, and the validator SHA-256 is `694afdc450976b74c5d049826c7e7a6de60bfa1a2f08d79799c7dc0e2aa425ff`.
The dry plan verified the frozen source manifest, unchanged runner file hashes, Slurm step shape, and EDF delta against `762603`.

Use 16 exclusive x86-64 Beverin `mi300` nodes in `cscs` under `csstaff`, with four MI300A ranks per node, 48 CPUs per rank, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
Retain the 60-minute allocation, 2,700-second rank-child deadline, 600-second GPU identity wait, 240-second node CK prewarm bound, and 300-second coordination bound.
The current agent allocation cannot run the 64-rank topology, so Slurm must execute **outside the agent sandbox with normal host filesystem access**, without inheriting the agent uenv.
At review no investigation job was queued and 32 eligible reserved nodes were idle; recheck both the combined 16-node cap and reservation capacity immediately before submission.
No checkpoint, shared compiler cache, publication, or automatic follow-up is included.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact proposed launch:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-stall-trace-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-bf16-reverse-ready \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

EDF image: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Frozen inputs and rank reports will be under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-stall-trace-i910bfcf936d3/<run-id>/`, with private rank caches in job-owned `/dev/shm/apertus-amd/`.
The user approved this exact outside-sandbox launch.
The recheck found no investigation jobs and 32 idle eligible `cscs` nodes; the run was submitted once as `764472` under the 16-node cap.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-stall-trace-i910bfcf936d3/20261126T074745Z-20677aef/) is retained, and the one-shot guard is restored.

##### `764472` result: stage-1 gap precedes resident backward; final-stage call 8 timed out

All 16 nodes passed CK prewarm and all 64 ranks verified their private copies, started the first update, and initialized native CXI.
Stages 2–3 recorded 32 training-process mappings of the seeded object, and no rank logged a rebuild of the exact target key.
All 16 final-stage ranks timed out in `internode_prepare` at call 8 `(f=7,b=2)`, 101.17–101.39 s after call entry.
No rank logged an OOM, and the minimum sampled node availability during that window was 79.49 GiB.
Loss backward and the host receive wait returned, but the receive completion marker and both reverse BF16 UCCL markers were still pending on all 16 ranks at timeout.
The stage-2 matching native forward send was posted **0.67–1.01 s after** the paired final-stage errors by cross-node wall clock.
Thus call 8 can recur despite CK reuse when the forward send misses the native timeout; the trace does not identify why the sender was late.
Call 9 was not reached, so the new stage-3 cached reverse observer produced no evidence about that separate boundary.

All 16 stage-1 ranks completed the scoped sender trace.
Inside MLP autograd, layernorm recompute took 15.00–16.65 s, nearly all inside `_get_share_storage`.
The interval from the recompute hook returning to resident backward entry was **194.92–198.21 s**.
The MLP GPU wait markers were both pending at body entry and both complete by resident entry; the trace does not timestamp completion within that interval.
Within resident backward, the summed host spans for weight lookup, input padding, output allocation, and TE row quantization were individually at most 0.36 ms, 0.94 ms, 1.51 ms, and 10.25 ms per rank, respectively.
This locates the dominant sender delay before resident input preparation and FC2 dgrad, not inside those operations.
The pinned forward graph places DeepEP's fused output unpermute between resident expert output and the tensor carrying the recompute hook, making that backward and the autograd stream handoff the next boundaries to separate, not proven causes.

After the 16 fatal final-stage records were durable, only job `764472` was cancelled at 11:36.
The step recorded `FAILED` (`1:0`), rank zero wrote a failed result, and the allocation cleared.
No update completed, no `checks.json` fit verdict was written, and no cache or checkpoint was published.
No retry or deadline extension was made.

##### Full-layout autograd handoff and call-8 sender: exact launch review

The guarded [handoff-trace declaration](../chonk-native-fnuz-handoff-trace-i910bfcf936d3/experiment.toml) retains all of `764472`'s inputs except the validator, `APERTUS_CHONK_HANDOFF_TRACE=1`, and run and guard metadata.
The clean signed Megatron checkout, signer, parent, and reviewed blobs were reverified.
The frozen source manifest, runner hashes, Slurm step, and EDF were compared against `764472`.
The guarded declaration SHA-256 is `9244182bb2352f72002b5ac51fda5b2b2662930c5fe2a1ce6e4b027e89f3d65c` and the validator SHA-256 is `431c477ff4cdcd3e04b82f1c3e439b3dc0e5da5eb9a3d8d8b72ca1ef462e87cf`.
374 focused CPU and scheduler-stub tests passed; this does not qualify the GPU trace.

- **Stage 1, call 10 `(f=9,b=0)`:** Bind temporary hooks to the actual generated autograd nodes for TE mask-map unpermute and the resident expert.
  Record host and GPU boundaries around native unpermute backward, its TE Triton permutation helper, and the resident node's prehook.
  Compare these against the retained recompute-return and resident-backward markers.
  If the node binding cannot be verified, record that explicitly and leave the original backward alone.
- **Stage 2, call 8 `(f=7,b=0)`:** Record the existing forward/backward callbacks, forward chunk wait, bounded schedule-node entry/exit records, and Dynamo callback spans up to the matching native forward send.
  Keep the existing matched P2P trace and distinguish host post time from GPU readiness.
- **Stage 3:** Retain the existing receive and cached reverse measurements if their boundaries are reached.

No backward, collective, wait, or stream is replaced; the observer adds no device wait.
The stage-1 GPU events only show completion when queried, not elapsed kernel times.
A fit verdict still requires one finite, unskipped full-layout update and all existing and new validation gates.
Preserve failure evidence, and do not automatically retry or extend deadlines.

Use 16 exclusive x86-64 Beverin `mi300` nodes in `cscs` under `csstaff`, with four MI300A ranks per node, 48 CPUs per rank, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
Retain the 60-minute allocation, 2,700-second rank-child deadline, 600-second GPU identity wait, 240-second node CK prewarm bound, and 300-second coordination bound.
The 64-rank topology is unavailable in the current agent allocation, so Slurm must execute **outside the agent sandbox with normal host filesystem access**, without inheriting the agent uenv.
At review, running job `764536` occupied 16 nodes counted against the combined investigation cap.
Do not submit or queue this job while the requested nodes would exceed that cap, and leave `764536` untouched.
Recheck both combined occupancy and eligible reservation capacity immediately before any approved submission.
No checkpoint, shared compiler cache, publication, or follow-up submission is included.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact proposed launch:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-handoff-trace-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-bf16-reverse-ready \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

EDF image: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Frozen inputs and rank reports will be under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-handoff-trace-i910bfcf936d3/<run-id>/`, with private rank caches in job-owned `/dev/shm/apertus-amd/`.
The user approved this exact outside-sandbox launch once capacity is available.
The post-approval recheck still found `764536` using the full 16-node investigation budget.
The user then clarified that the cap applies only to investigation jobs submitted by this session's team, not jobs submitted by others.
The final recheck found no other team investigation requests and 16 eligible idle `cscs` nodes.
The approved run was submitted once as `764539`; job `764536` was left untouched.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-handoff-trace-i910bfcf936d3/20261126T081520Z-77287b5a/) is retained and the one-shot guard is restored.

##### `764539` result: stage-1 host delay is inside TE permutation; later timeouts recur

All 16 node CK handoffs and 64 private copies passed, and all 64 ranks entered the update with native CXI.
Stages 2–3 recorded 32 unchanged CK mappings; no rank logged a rebuild of the exact target key.
The frozen verifier accepted the scoped stage-1 handoff and stage-2 call-8 sender evidence on all 16 lanes of each stage.

**Stage 1:** TE's `permute_with_mask_map` took **192.67–195.50 s on the host** inside fused unpermute backward.
From the unpermute posthook to the resident-expert prehook took only **0.125–0.214 ms**, and all five handoff GPU markers were complete at that prehook.
This rules out a long delay in the post-unpermute handoff in this run, but does not identify when GPU work completed or show that a permutation kernel ran for 193 seconds.
The pinned TE helper allocates outputs and invokes a Triton autotuner keyed by `hidden_size`.
All 608 process-tree samples within the helper showed only `python3`; that does not rule out in-process compiler or autotuner work.
The next discriminating check is a one-GPU cold versus same-process warm exercise of the native no-probability BF16 unpermute backward, capturing allocation, Triton compilation, autotuner benchmarking, and ordinary launch separately.
Use the training specialization and routing geometry rather than prewarming a generic shape.
Do not change tuning policy, publish a cache, or infer fresh-process reuse from a same-process warm call.

**Stage 2:** Call 8 entered the matching native forward send **213.34–213.40 s** after call entry, and the stage-3 receive completed on GPU on all 16 lanes.
The longest MLP- and attention-backward host spans were **116.91–117.14 s** and **88.03–89.41 s**, respectively.
The forward chunk wait and post-forward callback returned within 0.14 ms and 1.25 ms, respectively.
Despite clearing call 8, stage 2 timed out at call 10 `(f=9,b=2)` on all 16 lanes with no corresponding stage-1 forward-9 send recorded.

**Stage 3:** All 16 ranks timed out at call 9 `(f=8,b=3)` after the forward-8 receive completed on GPU.
For the contiguous `[8192,1792]` BF16 reverse gradient, 15/16 producer markers and 10/16 UCCL prefix and native-entry markers had completed.
The cached-dispatch after-marker and the consumer's after-wait marker were pending on all 16.
The ten ranks whose producer and UCCL prefix markers both completed narrow the wait to the cached native path on those ranks; the markers do not separate its readiness wait, cached notification, and payload work.
The minimum sampled node availability in the failing stage-2 and stage-3 windows was 46.36 GiB and 81.41 GiB, respectively; no rank logged an OOM.

No update completed.
After confirming all 32 fatal rank records, only `764539` was cancelled at 12:44; its step recorded `FAILED` (`1:0`).
The allocation cleared, rank zero wrote a failed result, and no fit-validator verdict or cache publication exists.
No repeat or deadline extension was submitted.

##### Full-layout 600-second UCCL host timeout: exact launch review

At the user's request, the guarded [600-second timeout diagnostic](../chonk-native-fnuz-timeout600-i910bfcf936d3/experiment.toml) sets `UCCL_EP_CPU_TIMEOUT_SECS=600` for all ranks.
The pinned HIP implementation uses this variable in the host polling loop that raised `DeepEP error: timeout (dispatch CPU)`, and the string is present in the installed `uccl/ep.abi3.so`.
The override applies to UCCL's host receive timeout, not to GPU-side timeout constants, RCCL, or the training process-group timeout.
The same signed Megatron commit `041c1d753028e4190efb342accb98a6f362ee7dd`, image, full workload, runner, and CK prewarm are retained from `764539`.
The clean checkout, signature, parent, and both reviewed blobs were reverified.
Only the timeout override, validator, and run and guard metadata differ.

Retain the `764539` traces and sample the existing stage-2 forward-9/backward-2 receive markers and stage-3 forward-8 receive and cached reverse-dispatch markers at 101, 150, 300, and 580 seconds after entry to the respective traced Python dispatch, only while it is still in progress.
The 101-second sample approximates the previous cutoff; it is not a timestamp inside the native host polling loop.
The sampler queries existing GPU events without adding a device wait or replacing dispatch.
Distinguish a matching send being posted, GPU receipt completing, and dispatch returning.
If stage 2 clears while stage 3 remains pending, keep the two failure paths separate.
If an earlier watchdog or failure ends the run, record that boundary; the override does not guarantee a full 600-second observation window.
A fit pass still requires one finite, unskipped full-layout update and all validation gates.
No checkpoint, shared compiler cache, publication, automatic retry, or further deadline change is authorized.

377 focused CPU and scheduler-stub tests passed.
The guarded declaration SHA-256 is `d3453e6d51269df8cce4493b3c28d0ccd11ca49bfe3c6159e37ae80e0c0754a6` and the validator SHA-256 is `c587c5b27c6ceb1b12c38a5f45edb2b9ca944fcf49e854305a9d093ac0c20438`.
The frozen source manifest, runner hashes, Slurm step, unchanged outer deadlines, and EDF delta were checked against `764539`.
Use 16 exclusive x86-64 Beverin `mi300` nodes in `cscs` under `csstaff`, with four MI300A ranks per node, 48 CPUs per rank, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
Retain the 60-minute allocation, 2,700-second child deadline, 600-second GPU identity wait, 240-second node CK prewarm bound, and 300-second coordination bound.
The current agent allocation cannot run this topology, so Slurm must execute **outside the agent sandbox with normal host filesystem access**, without inheriting the agent uenv.
Recheck the 16-node cap for investigation jobs we submitted and actual idle reservation capacity; leave other jobs untouched.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact proposed launch:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-timeout600-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-bf16-reverse-ready \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

EDF image: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Frozen inputs and rank reports will be under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-timeout600-i910bfcf936d3/<run-id>/`, with private rank caches in job-owned `/dev/shm/apertus-amd/`.
The user approved this exact outside-sandbox launch.
The pre-submit recheck found no other investigation requests we submitted and 16 eligible idle `cscs` nodes.
The probe was submitted once as `764642`, and the one-shot guard is restored.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-timeout600-i910bfcf936d3/20261126T084820Z-193edd18/) is retained.

##### `764642` interim observation: both dispatches cleared after the old cutoff

All 64 ranks verified their private CK seeds, entered the first update, and eventually recorded the unchanged training-process CK mapping.
At 101 seconds into the scoped stage-2 call-10 dispatch, the forward-9 after-marker and both backward-2 markers were pending on all 16 ranks.
Stage 1 posted all 16 matching forward-9 sends at 120.13–120.44 s relative to the stage-2 dispatch entries by cross-node wall clock.
The stage-2 dispatches returned after 120.45–120.54 s, with the forward-9 and backward-2 GPU receive markers complete on all 16 ranks.
At 101 seconds into the scoped stage-3 call-9 dispatch, the forward-8 receive and reverse producer markers were complete on all 16 ranks, but the cached reverse completion and consumer after-wait markers were pending on all 16.
The stage-3 forward dispatches returned after 121.87–122.02 s, with all cached reverse and consumer GPU markers complete.
This establishes recovery at both previously failing boundaries under the larger host deadline in this run; it does not establish a shared root cause.
At the 15:15 Slurm snapshot all ranks had advanced past both boundaries, but no update had completed and no fit verdict was available.

##### `764642` outcome: late backward drain failed after both dispatches recovered

Stage 0 reached its last observed schedule exit at call 267; stages 1–3 stopped making progress during backward-only calls 259–262 without any rank recording `update_exit`.
Rank 60 last entered call 261 `(forward=None, backward=255)`, logged `HSA_STATUS_ERROR_EXCEPTION`, and the runner recorded its child exit as `-9`.
All 16 stage-1 rank logs contained `HSA_STATUS_ERROR_MEMORY_FAULT`, and nine final-stage rank logs contained the HSA exception.
These are asynchronous queue reports and do not identify the first failing kernel or the cause of the SIGKILL.
Two stage-1 nodes and one final-stage node each sampled zero `MemAvailable`; available cgroup telemetry showed no positive OOM counters, but coverage was incomplete.
Memory pressure was observed; an OOM kill was not established.
The first persisted runner failure was rank 60's child exit, which triggered peer-failure interruption on other ranks.
After preserving the fatal rank record and confirming no update had completed, only `764642` was cancelled at 25:40.
The allocation cleared and the Slurm step ended `CANCELLED` (`0:9`).
The durable rank records were retained, but neither `result.json` nor `checks.json` was written.
No retry or publication was made.
The next attribution target is the late backward drain: associate the HSA queue or fault reports with last enqueued operations and allocation or lifetime evidence before changing the training recipe.

##### 24-layer backward-drain control: exact launch review

The guarded [24-layer drain control](../chonk-reduced24-native-fnuz-drain-i910bfcf936d3/experiment.toml) changes only the four depth-dependent arguments, a diagnostic flag, the validator, and run and guard metadata relative to `764642`.
Use 24 layers, three per virtual chunk (`Ettt|(ttt|)*6,tttL`), with 18 KDA and 21 MoE layers.
Keep the signed `041c1d753028e4190efb342accb98a6f362ee7dd` source, image `910…`, model widths, S4096/MBS2/GBS4096, optimizer, parallel degrees, head chunking at 512 tokens, FC1 replay, CK prewarm, and 600-second UCCL host receive timeout.
The original reduced probe `762626` is not this control: it used a dense head, stored expert preactivations and the old UCCL host deadline.
Verify all 64 CK private copies.
Require the seeded object to be mapped in training on stages 1–3; stage 0 owns only KDA layers in this particular layout, so it has no CK attention training consumer.

Keep the early dispatch and handoff observers from `764642`.
Add bounded host entry/exit records around backward-only calls 259–267, including schedule nodes and delayed wgrad, gradient finalization, norm preparation and the actual optimizer step.
These records add no device wait and do not identify a GPU kernel merely from its last host enqueue.
Compare the HSA faults, sampled memory headroom, and late progress against `764642`.
A pass requires one finite, unskipped update and a successful validator on all 64 ranks; it establishes reduced-model fit only.
A pass would not prove that `764642` OOMed because depth reduction also changes timing.
A recurring fault with substantial headroom would prioritize lifetime and ordering checks.
Do not retry automatically or extend any existing deadline.

380 focused CPU and scheduler-stub tests passed.
The guarded declaration SHA-256 is `8911ba6f18fb99924a372ff3560482e8fe0e2f0b8bf860b9efe7e9bf0e195c6d` and the validator SHA-256 is `69042c3f2ca9cc7111f5868c56a0070dcb77b7d77479a079a12398f5af978c28`.
The clean checkout, signer, parent and reviewed blobs were reverified, and the frozen source manifest, runner hashes, launcher and EDF delta were checked against `764642`.

Use 16 exclusive x86-64 Beverin `mi300` nodes in `cscs` under `csstaff`, four MI300A ranks per node, 48 CPUs per rank, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
Retain the 60-minute allocation, 2,700-second rank-child deadline, 600-second GPU identity wait, 240-second node CK prewarm bound and 300-second coordination bound.
The agent allocation cannot run this topology, so Slurm must execute **outside the agent sandbox with normal host filesystem access**, without inheriting the agent uenv.
At review, 31 eligible nodes were idle in `cscs` and no investigation jobs we submitted were in the queue.
Recheck capacity and the scope of the 16-node cap before submitting once, and leave other jobs untouched.
No checkpoint, shared compiler cache or publication is included.
Report progress approximately every three minutes and promptly on a terminal result.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact proposed launch:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-reduced24-native-fnuz-drain-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-bf16-reverse-ready \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

EDF image: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
The artifact directory is `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-reduced24-native-fnuz-drain-i910bfcf936d3/<run-id>/`; private rank caches are in job-owned `/dev/shm/apertus-amd/`.
The user approved the exact outside-sandbox launch.
The pre-submit recheck found no other investigation requests we submitted and 16 eligible idle `cscs` nodes.
The control was submitted once as job `764651`, and the launch guard is restored.
The [frozen run](../../artifacts/experiment-data/runs/chonk-reduced24-native-fnuz-drain-i910bfcf936d3/20261126T092801Z-b35edd56/) is retained.

##### `764651` result: the 24-layer control completed one qualified update

Slurm completed the 16-node control in 17:28 with exit `0:0`; the runner and `output/checks.json` both passed on all 64 ranks.
All 16 nodes qualified their CK objects, all 64 private copies were verified, and all 48 expected training ranks mapped the unchanged object.
Stage-2 and stage-3 dispatches returned in 96.60–98.25 s and 94.07–94.29 s, respectively, with all traced receive and cached reverse completion markers complete.
All ranks cleared the final backward drain, gradient finalization, gradient norm preparation, and optimizer step, then recorded one finite, unskipped update.
All 64 ranks reported gradient norm `2.717410326`; all 16 final-stage ranks reported language-model loss `12.733400345`.
The observed first-update host span was 859.21–859.36 s per rank, including cold work; this is not a throughput benchmark.
The minimum sampled node `MemAvailable` during the update was 85.10 GiB on stage 0, 118.77 GiB on stage 1, 140.41 GiB on stage 2, and 128.82 GiB on stage 3.
No HSA queue fault, OOM, or peer failure was observed, and no checkpoint or shared cache was published.
This qualifies the 24-layer control only.
Relative to failed full-depth `764642`, it shows that reducing depth changes the outcome and increases observed headroom, but it does not distinguish memory pressure from other depth-related changes such as timing and layer placement or establish that `764642` OOMed.

##### Offline matched-backward memory and lifetime audit

Read the retained `764642` and `764651` `gpu-progress-rank-*.jsonl` and `host-memory-rank-*.jsonl`; no GPU execution was needed.
Match `schedule_enter` records by pipeline stage and virtual backward ID (`forward=None`), and check the four ranks per node against the retained rank metadata.
The ranges below are the minimum and maximum of four node sums per stage in GiB, not simultaneous node measurements or matched physical nodes across runs.
The two depths also differ in the layers executed at those positions.

| PP stage / backward ID (call) | 42-layer Torch allocated / reserved | 24-layer Torch allocated / reserved |
| --- | ---: | ---: |
| 0 / 255 (267) | 84.90–88.53 / 252.89–259.34 | 66.17–69.83 / 199.54–205.48 |
| 1 / 249 (259) | 222.49–223.79 / 285.87–288.05 | 112.60–113.09 / 154.56–156.33 |
| 2 / 253 (261) | 161.76–162.97 / 269.58–273.35 | 83.15–83.81 / 143.91–145.31 |
| 3 / 255 (261) | 125.69–128.82 / 225.18–229.03 | 82.86–86.35 / 154.38–158.12 |

Stage 1 had 97.50–98.20 GiB allocated at full-depth `update_enter` vs 48.66–49.34 GiB in the control; growth from that baseline to backward ID 249 was 124.29–125.70 vs 63.75–64.32 GiB.
The starting allocation accounts for only about 49 GiB of the roughly 110 GiB tail gap; the rest accumulated during the update and cannot be assigned to a particular owner from these traces.
At that boundary, the closest stage-1 node samples (within 2.70 s of the node lead's marker) were 0–7.57 GiB available at full depth vs 124.22–138.07 GiB in the control.
The full-depth stage-1 samples reached zero on two nodes while `/dev/shm` remained near 7.25 GiB.
`reserved − allocated` on stage 1 was separately 62.87–64.95 vs 41.92–43.24 GiB; neither that difference nor Torch `allocated` accounts for all MI300A memory owners or identifies bytes immediately reusable by a given stream.
Only one full-depth node lead (rank 36, PP2) recorded usable cgroup counters; there is no direct OOM-counter evidence on the pressure nodes.

The full-depth stage-1 last entries were calls 259–262 (backward IDs 249–252); stage 2 last entered calls 261–262 and all stage-3 ranks last entered call 261.
At stage-3 call 261, full-depth nodes still sampled 66.39–81.33 GiB available near entry.
All four final-stage nodes then showed a rise in both node `Shmem` and `/dev/shm` allocated blocks, with the first mount increase exceeding 1 GiB about 201–205 s after entry, well after the last schedule markers.
On the rank-60 node, `Shmem` and `/dev/shm` use rose from 20.57 and 7.27 GiB near entry to 89.31 and 76.01 GiB in the last live sample at +246.15 s; it still had 7.87 GiB available then.
At +246.87 s the supervisor recorded the child exit `-9`, with 87.95 GiB available and 78.23 GiB still used on the mount.
The stage-3 zero-availability sample was on a different node (lead rank 52), not the rank-60 node.
No comparable `/dev/shm` increase was sampled in the control, where all ranks exited backward ID 255 and completed gradient finalization (1.98–5.79 s), norm preparation (4–6 ms), and optimizer step (1.51–2.51 s) as measured by host spans.
The HSA reports lack a usable event timestamp and no kernel fault address was retained; the sample order establishes a lag after host schedule progress, not the order of the first GPU fault and the mount growth.

Static inspection of the libraries in the cached image found the `GPU HANG ANALYSIS` banner in HIP (`libamdhip64.so.7`, SHA-256 `6d1dbee8cb3ad924e4c1bca7734e22f2c93026eb3bc871a7f64a916778d55e36`) and a conditional `dump_gpu_core` call in the ROCr AQL queue exception handler (`libhsa-runtime64.so.1`, SHA-256 `12d49db16881b9505629192231d5b3971e9030b26a326fc2c003e92da7de0c44`).
The ROCr path supports `HSA_COREDUMP_PATTERN`, `HSA_COREDUMP_SHOW_PROGRESS`, `HSA_ENABLE_LIGHTWEIGHT_COREDUMP` and `HSA_DISABLE_COREDUMP_ON_EXCEPTION`; absent a pattern override it consults `/proc/sys/kernel/core_pattern`, and the file path can be relative with a `.gpu` suffix.
The runner's training working directory and compiler temp/cache directories were under the job's `/dev/shm` tree, so a relative core output or an ordinary cache/temp writer could consume that mount.
The frozen declaration did not set a core-pattern override, and neither the compute nodes' effective core policy nor file ownership at the time of the rise was recorded.
Seven stage-1 logs have a hang-analysis banner, but no retained log confirms a completed GPU dump and no dump file was retained in either run's output.
The unrelated pre-existing root-level `core_nid002774_90895` is a CPU `srun` core from job `756602`, not evidence for `764642`.
Existing `/proc/smaps` samples retain only large ranked mappings and neither list open files nor account for unmapped tmpfs files; the late growth is consistent with a diagnostic write but is not attributed.
The retained runtime environment also shows `HSA_NO_SCRATCH_RECLAIM=1` and `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` on sampled ranks, but there is no per-queue scratch byte accounting to link this policy to either event.

The signed `resident_fp8.py` shows two distinct expert lifetimes: autograd keeps FC1 FNUZ rows and saved router probabilities until backward, while `_pending` holds four column-operand lists after dgrad until the per-layer delayed wgrad consumes them.
The quantized weight cache persists by weight version.
`drain()` pops the logical record before issuing GPU work, waits on the producer and previous drain on the stream, records the real payload and scale storages plus the FP32 destinations, then enqueues both native wgrads.
The Python transition is not GPU completion or an allocator free.
The signed schedule also pops P2P activation/gradient queues and releases layer state around backward; the first layer's attention wgrad is delayed past the backward P2P callback, and the signed BF16 reverse exchange relies on a ready event and a consumer stream wait.
None of these source paths identifies the largest live owners or the first GPU failure in `764642`.

###### Proposed full-depth trace boundary (not a launch review)

- Keep the full recipe, signed fixes, image, topology, and all deadlines unchanged; extend only the diagnostics around backward-only calls 259–267, with an entry baseline and the existing success checks.
- Keep coarse host/allocator boundaries on all ranks and cap detailed ownership records on one representative rank per PP1/PP3 node, plus selected P2P peers; log call, backward ID, virtual chunk/layer, operation, stream identity and monotonic time.
- At existing ownership transitions record scalar storage identities, sizes and offsets for saved FNUZ payloads/scales and router probabilities, versioned weight caches, delayed wgrad queue entries and FP32 destinations, BF16 reverse handles' tensors, and P2P producer/receive buffers.
- Deduplicate views within a snapshot; distinguish pointer reuse across generations, logical release, `record_stream` and host enqueue, and do not report any of them as device completion.
- Record available allocator active/reserved/inactive and retry/OOM counters at the same boundaries, without a heap walk, new GPU wait, retained tensors, or global tracing; verify the supported counters against the pinned runtime first.
- In the supervisor, collect bounded allocated-block deltas and open-file metadata by device/inode within job-owned scratch, including job-child deleted-but-open files when visible; separate dump-like paths, private cache/temp paths, unidentified mount growth, and any available driver/queue scratch counters.
- Record the effective core policy and usable OOM counter coverage explicitly; preserve metadata on failure, without reading dump payloads, changing dump policy, or treating missing visibility as a negative result.

The gates for this diagnostic are usable ownership and file-growth attribution, or an explicit record of which counters or paths were unavailable; neither a last host enqueue nor a kernel-load log is enough to name a faulting operation.
No training code, validator, frozen artifact, launch guard, or allocation was changed by the audit.
A new exact outside-sandbox launch review and explicit approval would be required after CPU validation of the proposed instrumentation.

##### Full-depth single-worker compilation: exact launch review

The user requested a full-depth retry with compilation limited to one worker.
The [guarded declaration](../chonk-native-fnuz-compile1-i910bfcf936d3/experiment.toml) keeps the `764642` 42-layer training arguments, full batch and topology, both memory mitigations, image `910…`, signed Megatron `041c1d753028e4190efb342accb98a6f362ee7dd`, and verified private CK prewarm.
The only workload environment changes are `TORCHINDUCTOR_COMPILE_THREADS=1` (was 4), `MAX_JOBS=1` (was 8), `MAKEFLAGS=-j1`, and `CMAKE_BUILD_PARALLEL_LEVEL=1`.
Pinned Inductor takes the inline path at one thread; `MAX_JOBS` caps supported extension/Ninja builds, not independent compilers across ranks or vendor tools that ignore the controls.
Keep `OMP_NUM_THREADS=18` and training placement unchanged.
The validator requires the effective Inductor thread count and the build environment at observer installation and at update entry.
Keep the existing traces, 60-minute allocation, 2,700-second rank-child bound, 600-second identity wait, 240-second CK prewarm, 300-second coordination, and 600-second UCCL host wait.
Slower inline compilation may hit an existing bound; do not extend it or retry automatically.
A terminal pass still requires one finite, unskipped full-size update on all 64 ranks; no checkpoint, throughput measurement, or cache publication is included.

The current checkout's CLI registers `--exclude` twice.
Use the unmodified `764642` frozen runner package, verified against the retained tooling manifest, instead of modifying or bypassing the current parser.
The no-submit plan matched the retained recipe, launch resources, image, and source manifest except for the reviewed serial-build environment and experiment metadata.
191 focused CPU tests passed; the broader suite hit the existing CLI regression and exceeded the local test command bound.
The signed Megatron checkout, signer, parent, tree, and reviewed blobs were verified.
Reviewed guarded declaration SHA-256: `f0ceb344db47401d52a50f82c49c620b12f9a6b1c913fb19666139b336d468f9`.
Reviewed validator SHA-256: `51c554e3d58eaa440ea07eb4cc4611ba5bd05c6832cdccc62ef6ff4b77611d6d`.

Use 16 exclusive x86-64 Beverin `mi300` nodes under `csstaff` in `cscs`, four MI300A ranks per node, 48 CPUs per rank, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
The plan uses `--uenv-passthrough=ignore` for the batch job and the same cached EDF image, with no inherited agent uenv.
The agent cannot run this topology inside its allocation; the batch job will execute outside the agent sandbox with normal host filesystem access.
At review, 16 eligible `cscs` nodes were idle and none of our investigation jobs were in the queue.
Recheck capacity and the 16-node cap before submitting once; do not switch reservations or affect other jobs without a new review.
Report about every three minutes and promptly on terminal status.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, after approval and one-shot guard verification:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-timeout600-i910bfcf936d3/20261126T084820Z-193edd18/tooling \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/python -m apertus_amd.cli run \
  experiments/chonk-native-fnuz-compile1-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-bf16-reverse-ready \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

Artifacts go under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-compile1-i910bfcf936d3/<run-id>/`; private source copies and caches are under job-owned `/dev/shm/apertus-amd/`.
EDF image: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
The user approved this exact outside-sandbox launch.
The pre-submit recheck found 32 eligible idle `cscs` nodes and no other investigation requests we submitted.
The diagnostic was submitted once as job `764827`; the one-shot guard is restored.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-compile1-i910bfcf936d3/20261126T114734Z-cc4c2f7c/) is retained.

###### `764827` training outcome: serial compilation did not clear the late backward failure

All 64 ranks reported one effective Inductor compile thread and the serial build environment at observer installation and update entry, and verified that training mapped their private CK copies.
The two traced dispatches returned on all lanes in 107.11–107.31 s (versus 120.45–122.02 s in `764642`), with the corresponding receive and cached reverse GPU markers complete.
The run still reached the same late-backward window: stage 0 completed schedule call 267, while the last entries on stages 1–3 were in calls 259–262.
The first persisted child failure was stage-0 rank 10's `exit:-11` (SIGSEGV), recorded about 102.83 s after its final schedule exit.
The runner began peer-failure shutdown, with no recorded update on any rank.
No retained rank log in the failure snapshot reported an HSA queue fault or an OOM; the signal and these host boundaries do not identify a faulting operation.
Peer shutdown stalled with 56 durable failure records (rank 10 and 55 peer failures); only job `764827` was cancelled at 24:36.
Slurm recorded `CANCELLED` with step exit `0:9`, and the allocation cleared from `squeue`.
The step exit reflects shutdown, not the original rank-10 `-11` child exit.
No `result.json` or `checks.json` was written.

At matched stage-1 backward ID 249, the four-rank node Torch allocated sums were 222.49–223.79 GiB at the recorded precision in both full-depth runs; reserved sums were 287.47–289.74 GiB in `764827` vs 285.87–288.05 GiB in `764642`.
Three stage-1 nodes sampled zero `MemAvailable`; no usable node cgroup OOM counters were retained for `764827`.
Through the failure snapshot, final-stage `/dev/shm` stayed near 7.27 GiB rather than showing the late rise from `764642`; two stage-0 nodes showed mount use as high as 20.10 and 25.87 GiB, without file attribution.
The runs stopped at different times and did not use identical node placement, so the contrast does not establish that compilation caused the prior fault, that a core dump was written, or that either run was OOM-killed.
No retry, checkpoint, or cache publication was attempted.

##### Full-depth ownership trace: exact launch review

The [guarded declaration](../chonk-native-fnuz-ownership-i910bfcf936d3/experiment.toml) takes `764827` as the control: identical 42-layer arguments, full batch and topology, compile limits, image `910…`, signed source `041c1d753028e4190efb342accb98a6f362ee7dd`, head chunking, FC1 replay, and private CK prewarm.
The only experiment settings added are `APERTUS_CHONK_OWNERSHIP_TRACE=1` and `scratch_telemetry=true`.
The one-shot guard remains in place.

- For backward-only calls 259–267, collect allocator and stream scalars at entry and exit on all 64 ranks, with the actual virtual chunk and backward ID.
- Reuse the bounded schedule-node and optimizer phase observer on all ranks.
- On ranks 0, 4, …, 60 and previous failing rank 10, sample saved FNUZ rows/scales, versioned expert weights, the delayed wgrad queue and its two native GEMMs, FP32 destinations, BF16 reverse inputs/outputs and handle tensors, native P2P sends/receives, and layer release.
- Use at most 128 detailed observations per rank/call plus the boundary records, at most 512 operand entries per observation, and at most four representative storage identities per role.
- Deduplicate views within each observation; reused addresses alone do not join lifetimes across observations.
- Do not re-unpack saved router probabilities, retain tensors, add device waits, or interpret host returns as GPU completion.
- From the supervisor, record allocated blocks and device/inode metadata in job-owned scratch, including deleted-but-open files visible through the rank child's descriptors; use a 15 s cadence and attempt a final sample on child exit or interruption.
- Limit each node-lead tree traversal to 4,096 entries and each rank's descriptor scan to 1,024 descriptors across at most 32 visible processes; retain the 16 largest observed files and aggregate byte counts by category.
- Record kernel core-pattern visibility and available cgroup counters; do not change dump policy or read dump contents.
- Native per-queue scratch inspection is not implemented, and unmapped files outside the job tree, closed deleted files, unobserved in-flight changes, and incomplete scans are attribution limits.

195 focused CPU tests passed.
The complete CPU suite reported 2,310 passed and one failure: the candidate-image CLI test mocks source preparation but does not create the `manifest.json` the runner expects.
CPU tests and signature checks do not qualify the GPU hooks.
This plan uses the current runner to stage the new supervisor telemetry; it removes the duplicate `--exclude` registration in the CLI.
Relative to `764827`'s frozen runner, the unchanged repository `runs.py` already includes optional `--nodelist` support, unused here.
The no-submit plan and the previous frozen inputs were compared, and the current signed Megatron tree, signer, parent, reviewed files and cached image were rechecked.

| Reviewed input | SHA-256 |
| --- | --- |
| `experiments/chonk-native-fnuz-ownership-i910bfcf936d3/experiment.toml` (guarded) | `4c667edccf6a617faac2ff6b3859f1ee9a29fad51e24e45c0f9a52c1e81abfe6` |
| `experiments/validation/chonk_fnuz_oom.py` | `b9df44714166791dde17f4d6756cdc93fb02bc336c5e57c2a752e9e5db270116` |
| `src/apertus_amd/cli.py` | `8c25e19a7c1d4e5a35ccaefdce7bb9f3a0e31550fb9e2dc73b0f985c5aa8b50d` |
| `src/apertus_amd/config.py` | `d21fa84e4d41b20e63ac3451d9ac7777d522b34f7a649d0e2cdb216be1418adb` |
| `src/apertus_amd/memory_telemetry.py` | `d45486523a1ba61fe69cd9aa306b21cde248c5e171bf60bcc41a86acd6612f55` |
| `src/apertus_amd/runs.py` | `5009bac3e1bfade5349c50480cb79a98446b63757a8fc7ae4fc80eee45bbbbaa` |
| `src/apertus_amd/runtime.py` | `4101803e925b91866592215cd0b84bbd5a644327a7588a2af833e7597b6eb406` |

The topology requires a new Slurm allocation outside the agent sandbox, with normal host filesystem access and no agent uenv passthrough.
Use 16 exclusive x86-64 `mi300` nodes under `csstaff` in `cscs`, 4 MI300A ranks/node, 48 CPUs/rank, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
At review, 16 eligible `cscs` nodes were idle and there were no other investigation jobs we submitted.
Recheck capacity and the 16-node cap before any submission, and leave other jobs alone.
Keep the 60-minute allocation, 2,700-second child bound, 240-second node CK prewarm, 300-second coordination and existing UCCL CPU/GPU deadlines.
Do not retry or extend deadlines automatically.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, after explicit approval and one-shot input verification:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-ownership-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-bf16-reverse-ready \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

EDF image: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Artifacts go under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-ownership-i910bfcf936d3/<run-id>/`, with private caches and source copies limited to job-owned `/dev/shm/apertus-amd/`.
Report approximately every three minutes and promptly on failure or completion.
Retain partial observations without treating them as a fit verdict; a fit verdict still requires one finite, unskipped update and passing validation on all 64 ranks.
No checkpoint, cache publication, or benchmark is included.
The user approved the exact outside-sandbox launch.
The pre-submit recheck found 16 eligible idle `cscs` nodes and no other investigation requests we submitted.
The diagnostic was submitted once as job `764998`; the one-shot guard is restored.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-ownership-i910bfcf936d3/20261126T123721Z-231202bc/) is retained.

###### `764998` outcome: late backward faults recurred; dump writes explain the final-stage scratch surge

All 64 ranks verified one effective Inductor compile thread and mapped their private CK objects in training.
The two traced dispatches completed on all lanes in 144.16–144.37 s with the corresponding GPU receive and cached BF16 reverse markers complete.
The workload again lost progress in the late backward drain: stage 0 completed call 267 and all 16 of its ranks entered, but did not exit, gradient finalization.
Stages 1–3 last entered calls 260–262, with no `update_exit` on any rank.
The pre-cancel snapshot showed stage-1 `HSA_STATUS_ERROR_MEMORY_FAULT` on three ranks and `HSA_STATUS_ERROR_EXCEPTION` on one, plus the exception on five final-stage ranks.
The last detailed host markers varied among reverse dispatch, expert backward, FC2 wgrad, and reverse combine; they do not identify the primary GPU fault.
No native P2P post observation was recorded in the scoped trace; that is a coverage gap, not evidence that P2P was idle.
After retaining the failure and scratch evidence, only `764998` was cancelled at 24:05.
Slurm recorded the training step as `CANCELLED` with exit `0:9` during shutdown, and the allocation cleared.
Neither `result.json` nor `checks.json` was written.
No child exit was recorded before cancellation, and no checkpoint, cache publication, or retry was attempted.

On stage 1 at call 259 (backward ID 249), four-rank sums per node were 222.49–223.79 GiB Torch allocated, 246.47–247.58 GiB active, and 284.50–285.92 GiB reserved.
The allocated range matches the two earlier full-depth failures, and about 23–25 GiB per node was active but not allocated in those snapshots.
Observed inactive-split bytes, Torch allocation retries, and Torch OOM counters were zero.
Two stage-1 node leads sampled zero `MemAvailable` while `/dev/shm` stayed near 7.25 GiB; cgroup OOM coverage remained incomplete.
Detailed stage-1 samples show 0.438–0.801 GiB of deduplicated delayed-wgrad column operands per sampled drain entry, and 3.691 GiB of backing FP32 main-gradient storage per sampled wgrad invocation.
Those are per-observation storage sizes, not additive allocations or totals across layers; the same FP32 backing storage can appear in multiple roles or events.
These observations do not establish an OOM or identify what holds the allocator's active-but-not-allocated blocks.

On three stage-3 nodes, `/dev/shm` first exceeded its baseline by 1 GiB about 203–205 s after call-261 entry.
The bounded inventories identified `probe/source/core_<host>_<pid>.gpu` files whose PIDs matched training ranks 51, 53, 54, 55 and 56; those ranks also logged HSA exceptions.
On the nodes led by ranks 48 and 52, paired samples show mount use rising from 7.27 GiB to 64.53 and 56.98 GiB, with 57.26 and 49.72 GiB, respectively, accounted for by `.gpu` file blocks.
The node led by rank 56 also showed a `.gpu` file with at least 41.99 GiB in a paired sample; the fourth final-stage node stayed near baseline.
The observed core pattern was `core_%h_%p`, consistent with the pinned ROCr relative `.gpu` output path.
File and mount sampling are not atomic, and inventories were partial, but inode/block metadata accounts for the late final-stage scratch surge in this run.
This does not prove what caused the earlier loss of progress or that the previous run wrote the same files.
The next useful comparison is the stage-1 working set and stream retirement before call 259; increasing compile or communication deadlines would not address the measured pressure.

##### KDA backward tensor-release A/B: exact launch review

The [guarded component probe](../chonk-kda-backward-release-i910bfcf936d3/experiment.toml) measures the effect of dropping KDA backward temporaries after their last use.
Image `910` ships `fla-core==0.5.2`, and its `fla/ops/kda/chunk_bwd.py` is byte-for-byte identical to the corresponding file in `6c70d55`'s parent `9c8e42e762fce087c27b673af4922795d9edb85e`.
The baseline file has Git blob `fa346b1b1d5739a00b6cfbc845ee7f599f81e9e1` and SHA-256 `069395c9232647f5a4b82fa2dfe7ca077423016d4b641f2696f9d6328dc2e9be`.
The clean detached FLA checkout pins `6c70d55a71e7fb4fca7de990015f6a3046193762`, tree `2a1ffa79752f840d8b0f7a986285e4dce7e8d529`, signed by `FB605768E5C3B6BE52CA4B09B5C8CB8659FA42E6`.
The sole changed blob is `f749ec3938c3df91cc2387b2f02ea81db99c02cc` (SHA-256 `79d34bd5711a71e455a6b0346085c9431f5b224a5766ed839468a8902ead0e21`), with five reference-clearing insertions.
For the candidate, import only that complete file from the frozen Git archive under its canonical module name; all other FLA imports remain in the image.
No patch is applied at runtime, no image is edited, and no package upgrade or training-code change is included.

Use the Chonk KDA core shape `B=2, S=4096, H=HV=28, K=V=128` with synthetic seeded BF16 inputs, fused Q/K normalization and gate/beta handling, safe decay bound `-5`, recompute enabled, and CP1 without recurrent state.
This is a KDA backward component fixture, not a Megatron layer or distributed training replay.
Run baseline/candidate/candidate/baseline in four fresh processes on the same GPU.
Each arm verifies the exact backward call once, performs three warmups, and retains five synchronized backward measurements with a matched allocator reset policy and no profiling in the measured samples.
Report allocated and reserved bytes at backward entry and their backward peaks, including all samples.
Require finite, bitwise-equal output and seven input/parameter gradients across all arms and matched allocated bytes at backward entry.
A material saving requires at least 32 MiB less median peak allocated in both pairings; reserved bytes and wall times are reported separately.
Passing numerics without a memory saving is a valid component result, not a reason to proceed to a full-depth trial.

60 focused CPU tests passed; no GPU execution is implied.
Reviewed guarded declaration SHA-256: `2e715195b161a4f1004b394f2c713fdabc47f464ca04314478fa6c06fcfd8eb3`.
Reviewed validator SHA-256: `173c202a37c3e24aac9300a933cf01d4bed523a25b1dfedf548554f01ee8d96f`.

Use a new exclusive x86-64 Beverin `mi300` node in `cscs`, under `csstaff`, with one MI300A task, 48 CPUs bound to cores, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
Do not reuse the interactive allocation hosting the agent: this diagnostic needs exclusive, disjoint placement for comparable memory samples.
The Slurm launch runs outside the agent sandbox with normal host filesystem access, `--uenv-passthrough=ignore`, and the cached image `910`.
The allocation bound is 35 minutes, the child bound is 1,500 seconds, and the GPU identity wait is 600 seconds.
At review there were 14 eligible idle `cscs` nodes; recheck capacity and the investigation cap before submitting.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, after approval and one-shot input verification:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-kda-backward-release-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/checkouts/fla-kda-release-6c70d55a71e7 \
  --submit --gpus-per-node 1 --cpus-per-task 48 --cpu-bind cores \
  --time 00:35:00 --cache-mode cold --exclude nid002450 --cache-image --reservation cscs
```

The frozen image is `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Artifacts are under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-kda-backward-release-i910bfcf936d3/<run-id>/`; source copies and private compilation caches are in job-owned `/dev/shm/apertus-amd/`.
No checkpoint, shared cache publication, deadline extension, or automatic retry is included.
The user approved the exact outside-sandbox launch.
The pre-submit check found 14 eligible idle `cscs` nodes and no other investigation jobs we submitted.
Job `765106` was submitted once, and the one-shot guard is restored.
The [frozen component run](../../artifacts/experiment-data/runs/chonk-kda-backward-release-i910bfcf936d3/20261126T134947Z-b85b42bf/) is retained.

###### `765106` result: KDA backward release passed parity and reduced peak allocation

Slurm completed in 3:58 with exit `0:0` on `nid002778`; the allocation cleared and the runner and `checks.json` both passed.
All 20 warm samples matched bitwise for the output and seven gradients, with identical backward-entry memory (507.077 MiB allocated, 970 MiB reserved).
Every baseline sample peaked at 1,968.327 MiB allocated and every signed-release sample peaked at 1,464.327 MiB, a reduction of **504 MiB** in both pairings.
Median peak reserved fell from 2,260 to 1,924 MiB in both pairings (**336 MiB**).
The four arm medians were 61.943, 49.409, 48.884, and 63.693 ms in ABBA order; these are synchronized component host timings, not training throughput.
The probe published no cache and qualifies only the isolated KDA backward component.
The saving cannot be multiplied by layer count and does not establish full-depth fit or identify the cause of the prior late-backward faults.
The result supports reviewing a separately approved full-depth trial with the same signed module and no other workload changes.

##### Full-depth signed KDA release: exact launch review

The [guarded trial](../chonk-native-fnuz-kda-release-i910bfcf936d3/experiment.toml) retains the `764998` 42-layer arguments, environment, one-thread compilation, BF16 reverse readiness fix, native FP8 path, head chunking, FC1 replay, private CK prewarm, and ownership and scratch telemetry.
Keep the existing 60-minute allocation, 2,700-second child deadline, 600-second GPU identity wait, 240-second node CK prewarm, 300-second coordination, and unchanged UCCL CPU and GPU deadlines.
The only workload change is selecting the complete signed FLA `6c70d55a71e7fb4fca7de990015f6a3046193762` backward module from the retained `765106` source archive.
The runner checks the archived manifest and member digests, freezes that single file as `auxiliary.py`, and mounts it read-only at `/apertus/auxiliary.py`.
The validator verifies the shipped FLA 0.5.2 baseline bytes, resolves only `fla.ops.kda.chunk_bwd` to the candidate, and checks the origins of all other loaded FLA modules.
It records the first actual KDA backward call and return on each rank using a one-shot host observer that restores the original function before calling it.
No live vendor file, image, source checkout, or existing run is edited.

Both clean source checkouts, their user signature, parent, tree, and reviewed blobs were reverified.
The offline freeze check recovered the same complete bytes as the A/B candidate, and the dry plan matched `764998` except for the auxiliary member, review guard, and validator/tooling metadata.
204 focused CPU tests passed.
The complete CPU suite reported 2,317 passed and one failure in the same candidate-image CLI fixture, whose mocked source preparation omits `manifest.json`.
No full-depth GPU evidence exists for this candidate yet.

| Reviewed input | SHA-256 |
| --- | --- |
| `experiments/chonk-native-fnuz-kda-release-i910bfcf936d3/experiment.toml` (guarded) | `3a871404d940afd9a3c87a8502dcc335fca516674febaf13a106a4f4fea9bdfc` |
| `experiments/validation/chonk_fnuz_oom.py` | `a6342ebe512e649edbe146f668eb4e400b24be00f64b77848463919ed71de928` |
| `src/apertus_amd/config.py` | `3ad9ddcc73153c228d6707e0d105bdace3b82787805479659194497e811cd1c2` |
| `src/apertus_amd/runs.py` | `25041498c39dc6d208fa57940714d31b91e8b58a9f6342ad5b80a37d337ad446` |
| `src/apertus_amd/sources.py` | `89bd9f57179541c15038839eb38b8b3dfbc111ac652b8b812ee94bfdc97eb054` |

Use 16 exclusive x86-64 Beverin `mi300` nodes in `cscs` under `csstaff`, four MI300A ranks per node, 48 CPUs per rank, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
The topology requires a new allocation outside the agent sandbox with normal host filesystem access and `--uenv-passthrough=ignore`.
At review, 14 eligible `cscs` nodes were idle, fewer than the required 16.
A subsequent read-only check found 30 eligible idle nodes; the trial remains guarded pending exact launch approval.
Recheck capacity and the investigation cap immediately before submission, and do not submit with inadequate idle capacity or substitute a different reservation without review.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, after approval and verification:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-kda-release-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-bf16-reverse-ready \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

EDF image: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
The retained FLA archive is `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/sources/6c70d55a71e7fb4fca7de990015f6a3046193762/source.tar`.
Artifacts are under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-kda-release-i910bfcf936d3/<run-id>/`, with private caches in job-owned `/dev/shm/apertus-amd/`.
Report about every three minutes once running, and promptly on failure or completion.
Require one finite, unskipped full-size update and all-rank validation; compare sampled stage-1 headroom and allocator state at backward ID 249 against `764998`.
No checkpoint, cache publication, throughput verdict, deadline extension, or automatic retry is included.
The user approved this exact outside-sandbox launch.
The pre-submit check found 28 eligible idle `cscs` nodes and no other investigation jobs we submitted.
Job `765130` was submitted once, and the one-shot guard is restored.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-kda-release-i910bfcf936d3/20261126T140650Z-a1f8b830/) is retained.

###### `765130` outcome: the KDA release reached more of the drain, but did not complete an update

All 64 ranks verified the signed KDA module, recorded a return from its first training backward call, and mapped their private CK objects.
The two traced dispatches completed in 107.72–108.28 s with their recorded GPU dependencies complete.
All ranks on stages 0 and 3 and 13 of 16 on stage 2 finished their backward schedules and entered gradient finalization; in `764998`, only the 16 stage-0 ranks reached that phase.
No rank finished gradient finalization or recorded an update.
Stage 1 last entered calls 260–264, and the logs showed HSA exceptions on three stage-1 ranks and four final-stage ranks.
The trace does not identify the first failed GPU operation or establish that the KDA change caused the schedule progress difference.

At stage-1 call 259 (backward ID 249), four-rank sums per node were 222.49–223.78 GiB Torch allocated, 247.35–251.89 GiB active, and 285.21–287.76 GiB reserved.
Against `764998`, allocated memory was essentially unchanged and neither active nor reserved memory was lower at that matched boundary.
The stage-1 minimum sampled `MemAvailable` was 0.21 GiB, and observed Torch allocator retry and OOM counters stayed at zero.
The 504 MiB isolated KDA peak reduction remains valid for that component; it does not imply an equivalent reduction in the distributed working set.

Final-stage `/dev/shm` use again grew late, with mount peaks of 56.25 GiB on the node led by rank 52 and 76.92 GiB on the node led by rank 60.
On rank 60's node, the rank-62 PID-matched `.gpu` core file accounted for 66.64 GiB of blocks in a sample with 73.91 GiB mount use versus approximately 7.26 GiB before the rise.
The visible `/sys/fs/cgroup` `oom_kill` counter on that node rose from 0 to 1 shortly before rank 60's recorded child exit `-9`.
This establishes a late OOM kill in the observed cgroup, consistent with the rank-60 exit, but does not name the victim independently or explain the earlier HSA exceptions and stalled training.
Only job `765130` was cancelled at 23:50 after the durable child failure and peer aborts.
Slurm recorded the training step as `CANCELLED` with exit `0:9` during shutdown, and the allocation cleared.
No `result.json`, `checks.json`, checkpoint, cache publication, or retry followed.

##### Single-MI300A KDA core recompute: exact launch review

The [probe declaration](../chonk-kda-core-recompute-i910bfcf936d3/experiment.toml) compares `layernorm linear_attn qkv shared_experts` (A) with `layernorm qkv shared_experts` (B).
It builds the actual BF16 Megatron KDA sublayer through the pinned TE-backed spec at `S4096/B2/hidden3584/H28/D128`, with TP=CP=1 and the same signed FLA backward in both arms.
`layernorm` and `shared_experts` remain in both config lists but do not exercise the enclosing transformer block or MoE here.
The isolated sublayer uses immediate TE weight gradients, not the delayed-wgrad pipeline schedule, DDP main-grad buffers, or the optimizer.

Run A/B/B/A in fresh serial processes on the same GPU with the same private probe JIT cache.
In each process, verify exact fixture inputs and weights, hold four forward graphs, and drain backward oldest first with fixed cotangents.
An untimed pass requires four `qkv` producer replays and four signed FLA backward returns in each arm; `chunk_kda` must replay four times in A and zero times in B.
FLA's internal backward recompute stays on.
Require finite, bitwise-identical outputs, input gradients and all trainable parameter gradients across the four processes.
Then collect five uninstrumented samples per process after three warmup schedules, without flushing the warmed Torch allocator or dropping slow samples.
Report matched forward entry, forward-retained bytes and forward peak, absolute backward peak and its increment above backward entry, and synchronized host time for each phase.
Report allocated and reserved separately, with both paired B−A median deltas.
A passing comparison does not require a saving and is not proof of distributed fit or training throughput.

The clean Megatron and FLA checkout signatures, trees, parents and reviewed blobs match the previous signed runs, including all six Megatron files checked at probe import.
The retained Megatron archive and signed auxiliary file were verified against those inputs; the auxiliary mount is read-only.
158 focused CPU tests passed; the full CPU suite had 2,327 passes and the existing candidate-image fixture failure from an omitted `manifest.json`.
No GPU execution has been performed for this comparison.
Reviewed guarded declaration SHA-256: `d0076b3645fdc21598d2d283faf161d01ff255da1d5400d7b1b4eb9155dfeec9`.
Reviewed validator SHA-256: `9cc13bf3fa35c043c33d27d4a98b733010313d8fb9fe8a2d710a21ce9505a367`.

Use one new exclusive x86-64 Beverin `mi300` node under `csstaff` on `cscs`, with one MI300A task, 48 CPUs bound to cores, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
The pinned image and exclusive GPU cannot be used for this test inside the current sandbox or the existing interactive allocation.
The job executes outside the agent sandbox with normal host filesystem access and `--uenv-passthrough=ignore`.
Use the same bounds as the previous component probe: 35 minutes allocation, 1,500 seconds for the child (all four processes), and 600 seconds for GPU identity.
30 eligible idle `cscs` nodes were visible at review, with no other investigation jobs we submitted; recheck both capacity and the 16-node cap at submission.
Do not touch the unrelated CI and interactive jobs.

After explicit approval and one-shot verification:

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-kda-core-recompute-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-bf16-reverse-ready \
  --submit --gpus-per-node 1 --cpus-per-task 48 --cpu-bind cores \
  --time 00:35:00 --cache-mode cold --exclude nid002450 --cache-image --reservation cscs
```

The cached image is `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
The runner freezes the job, resolved inputs and evidence under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-kda-core-recompute-i910bfcf936d3/<run-id>/`.
Use job-owned `/dev/shm/apertus-amd/` for unpacked source and the private rank JIT cache.
No checkpoint, cache publication, deadline extension, or automatic retry is included.
Report about every three minutes while running and promptly on success or failure.
The user explicitly approved this exact outside-sandbox launch.
The pre-submit check found 30 eligible idle `cscs` nodes and no other investigation jobs we submitted.
Job `765141` was submitted once, the guard is restored, and the [frozen run](../../artifacts/experiment-data/runs/chonk-kda-core-recompute-i910bfcf936d3/20261126T145332Z-d4b39bd2/) is retained.

###### `765141` outcome and corrected one-shot launch

Slurm reported `FAILED` after 56 seconds (`1:0`) and the allocation cleared.
After GPU startup, the standalone Megatron `TransformerConfig` constructor rejected the missing `linear_attention_freq` before module construction or any measured forward.
The failed run did not produce arm evidence, samples, or `checks.json`.

The corrected validator supplies the exact 42-entry full-run frequency in both arms and leaves the comparison itself unchanged.
The focused CPU suite passed 159 tests, and a CPU preflight exercising the signed config classes with dependency shims reproduced the original assertion and passed both corrected configs.
Corrected validator SHA-256: `db5e32d790d4d5136a189f6e12ad42bd2d83f5316c23eaba18a10051ebf52dcd`.
The user approved one corrected launch using the identical command, placement, paths, environment and deadlines above.
This does not authorize any further attempt.
The pre-submit check found 30 eligible idle `cscs` nodes and no other investigation jobs we submitted.
The corrected launch was submitted once as `765143`, and the guard is restored.
The [corrected frozen run](../../artifacts/experiment-data/runs/chonk-kda-core-recompute-i910bfcf936d3/20261126T145714Z-c295df01/) and the original failure are retained separately.

###### `765143` outcome: dropping `linear_attn` raised memory and cut replay time

All four GPU processes completed, collected five warm samples each, and verified the intended replay counts.
Each traced schedule saw four `qkv` producer replays and four signed backward returns; A replayed `chunk_kda` four times, B zero.
All 20 samples had identical forward-entry allocation of 581.802 MiB.
In both pairings B retained 1,358 MiB after four forwards versus 448 MiB for A, an increase of **910 MiB**.
Absolute forward peak increased from 1,872.864 to 2,555.364 MiB, and absolute backward peak increased from 2,746.646 to 3,429.146 MiB (**+682.5 MiB** in each phase).
The backward peak above its own entry fell by 227.5 MiB, but that saving was smaller than the extra memory already live when backward started.
Warm reserved memory did not grow within a sample; it was already 3,598 MiB at entry in both B processes versus 3,130 and 2,870 MiB in A.
Paired median backward host time fell by 5.64–5.87 ms (7.9–8.2%), and combined forward-plus-backward host time fell by 5.43–5.86 ms (5.5–5.9%).
These timings describe only the isolated schedule, not training throughput.

The strict bitwise gate failed only on the finite `conv1d.weight` gradient.
Its hash differed between the two A processes and between the two B processes, while one A and one B matched.
The input and weight fixtures, all four outputs, all four input gradients, and the other nine trainable parameter gradients matched bitwise across all four processes.
The hash-only receipts cannot quantify the convolution-gradient differences or attribute them to the toggle; no numerical acceptance is claimed.
Slurm recorded `FAILED` after 5:19 (`1:0`) because the comparison check rejected the mismatch, not because GPU execution failed.
The allocation cleared, samples and check results were retained, and no cache was published.
Keep `linear_attn` for the memory-constrained 42-layer recipe; these component measurements do not establish distributed fit and do not justify a full-depth trial of this removal.

##### Offline stage-1 allocation audit: warmup establishes the live set, drain raises residency

Compared retained [stock 42-layer `764998`](../../artifacts/experiment-data/runs/chonk-native-fnuz-ownership-i910bfcf936d3/20261126T123721Z-231202bc/), [signed KDA 42-layer `765130`](../../artifacts/experiment-data/runs/chonk-native-fnuz-kda-release-i910bfcf936d3/20261126T140650Z-a1f8b830/), and [passing 24-layer `764651`](../../artifacts/experiment-data/runs/chonk-reduced24-native-fnuz-drain-i910bfcf936d3/20261126T092801Z-b35edd56/).
Grouped PP1 ranks 16–31 by the `node` field in `output/rank-*.json`, summing each four-rank node at the same logical schedule boundary in `gpu-progress-rank-*.jsonl`.
These are not synchronized four-rank samples and nodes are not physically matched across jobs.
The high-level geometry and forward/backward IDs match, but each PP1 VPP chunk has six MoE layers at 42 depth versus three at 24 depth, with a different KDA/SWA mix.

| PP1 boundary | Signed 42-layer allocated / reserved, GiB/node | Passing 24-layer allocated / reserved, GiB/node |
|---|---:|---:|
| Update entry | 97.50–98.20 / 97.81–98.48 | 48.66–49.34 / 48.87–49.57 |
| Return from fill call 9 | 252.00–253.67 / 261.26–262.51 | 127.05–127.53 / 135.12–135.93 |
| Return from last forward, call 256 | 253.29–254.98 / 282.91–284.71 | 128.39–128.86 / 153.33–154.30 |
| Backward-only call 259 entry (B249) | 222.48–223.78 / 285.21–287.76 | 112.60–113.09 / 154.56–156.33 |
| Backward-only call 259 return | 207.61–208.65 / 286.97–289.91 | 105.02–105.54 / 156.67–158.52 |

The stock 42-layer control reproduced the signed run's allocation pattern.
The pinned PP4/VPP2 schedule with four microbatches per virtual group and EP overlap gives PP1 nine fill forwards before its first backward.
Replaying the logged forward and backward IDs leaves five outstanding host-schedule graphs in chunk 0 and four in chunk 1 after calls 9 and 256 in all three runs.
Relative to update entry, those first nine forwards add **153.80–155.59 GiB/node at 42 layers vs 78.19–78.86 GiB/node at 24 layers**.
After the first touch of each chunk (calls 1 and 5), each additional fill forward adds 15.09–15.65 GiB/node at full depth vs 7.73–7.87 GiB/node in the control.
The live allocation plateaus near that level until the drain, rather than growing with all 128 training microbatches.
This localizes the bulk of the depth-dependent growth to what remains live after each **fill forward**, not to a late KDA backward allocation.
These increments include persistent first-use allocations and scheduler state and do not by themselves give a tensor inventory.

At update entry, the rank-16 DDP log prints six padded bucket sizes and FP32 `main_grad` dtype; the buckets sum to 3,010,024,572 elements at 42 layers and 1,500,808,304 at 24.
The corresponding rank-16 baseline is 24.551 and 12.432 GiB allocated.
Counting the model storage (BF16 plus the small FP32 KDA decay buckets), the FP32 gradient buffers, and the routed FP32 optimizer master copies (`EDP=1`; the pinned layer-wise optimizer shards before the BF16 wrapper creates master copies) accounts for 24.203 and 12.078 GiB respectively.
That leaves 0.348 and 0.354 GiB unassigned on this rank; dense master shards and other allocations are not separately measured.
The DDP bucket logs are available on rank 16, so this is a rank-16 budget, not an exact per-node owner inventory.

The full-depth call-259 ownership samples show 0.308 GiB of deduplicated versioned FNUZ weight storage per routed layer on node leads, or 1.846 GiB per six-layer chunk per sampled rank.
The signed adapter populates its weight cache on first use, making these copies consistent with the extra increments on the first call of each chunk; the snapshots do not measure the full first-call increment by owner.
The same lead samples show 0.085–0.154 GiB of saved FC1 row data and scales per layer invocation for that one backward's microbatch.
Across PP1 detail records, all 98 signed and 41 stock observed resident-wgrad drain entries had one handoff queued, and all corresponding drain returns had zero.
This excludes deep buildup in those sampled **host queues**, not outstanding work on GPU streams or unobserved lifetimes.

From call 259 entry to return in `765130`, each node's sampled Torch allocation falls **14.87–15.16 GiB**, but reservation rises **1.50–2.15 GiB**.
Meanwhile `active − allocated` grows **10.07–13.25 GiB/node**, to 34.94–39.94 GiB; stock A shows the same divergence (37.89–38.62 GiB at return).
The signed run's one complete node sample at call 263 return still shows 294.69 GiB reserved: 148.23 GiB allocated, another 68.20 GiB active but not allocated, and 78.26 GiB reserved but not active.
Zero sampled `inactive_split_bytes`, retries and Torch OOMs do not establish immediate cross-stream reuse or rule out other memory consumers.
The active gap is consistent with delayed stream retirement, but the traces lack allocator block states, allocation sites, and free-request/completion events to identify it conclusively.
Around call 259 the node's `Shmem` and `/dev/shm` use were flat at roughly 16.4 GiB and 7.24–7.25 GiB respectively, even as nodes sampled near-zero `MemAvailable`.
This is separate from the later final-stage dump growth and does not identify the first fault or establish a stage-1 OOM.

Next, attribute the first forwards of both chunks and their next non-first forwards by **storage owner** (attention, shared/routed MLP and dispatch, resident weight cache, and unattributed bytes) on a small number of ranks.
Separately, at selected early and late drain boundaries, test whether a bounded allocator block-state/history sample can distinguish `active_awaiting_free` from still-owned blocks and tie free requests to the relevant streams.
Treat any intrusive profiling as diagnostic, never as a fit or throughput run, and do not insert forced syncs or cache flushes into the reference schedule.
No GPU job or configuration change was made for this audit.

##### Stage-1 allocator diagnostic: exact launch review

The [guarded declaration](../chonk-native-fnuz-pp1-allocator-i910bfcf936d3/experiment.toml) matches `765130` in training arguments, signed sources, image, topology, environment and deadlines, except for the validator instrumentation and its `APERTUS_CHONK_PP1_ALLOCATOR_TRACE=1` switch.
The full pipeline and EP placement are necessary to reproduce the forward queue and cross-stream drain; the one-GPU KDA fixture cannot reproduce them.
`linear_attn`, `qkv`, the signed FLA file, the native FNUZ path, the allocator configuration and the overlap schedule remain unchanged.

Sample only PP1 ranks 16 and 28, one rank on each of two nodes.
For fill calls 1, 2, 5 and 6, compare before/after block inventories and take a final fill sample after call 9.
Classify the retained Torch blocks by allocation stack (KDA, other attention, shared experts, routed experts, routing/dispatch/combine, pipeline, or unattributed).
Match the adapter's live row/column weight storage directly by base address and report any unmatched bytes.
Allocation stack is not proof of the current Python owner; cache address matches are direct storage evidence.
Other native or driver allocations outside the Torch allocator will not appear in this inventory.

At drain calls 257, 259, 260 and 263, distinguish active allocations, `active_awaiting_free`, and inactive blocks, and reconcile their byte totals to the allocator counters.
Summarize allocations, free requests/completions, and the largest pending blocks, linking addresses to recent free requests only when the recorded action and size match.
Allocation and request stream IDs do not directly enumerate the streams whose events are still outstanding.
Expect a first-use resident-weight increment during fill and an increase in `active_awaiting_free` during the drain if delayed reuse explains the existing active-byte gap; neither is a measurement from this job yet.

The instrument takes at most 15 snapshots per rank, records Python allocation stacks only in the scoped windows, and caps drain history at 4,096 events per rank.
PyTorch builds each whole allocator snapshot in CPU memory before the validator writes bounded JSON summaries; saturated history can miss older free requests.
It adds no GPU waits, allocator flushes or tensor retention; history and snapshot overhead can still perturb the schedule.
Keep early measurements or incomplete drain traces if training fails; this is not a throughput or fit-qualification run.
The signed checkouts, retained archive members, pinned Torch snapshot API and frozen-input equality were checked offline, and 180 focused CPU tests passed.
Reviewed guarded declaration SHA-256: `491949ba800514313d0c8f615807d4de7c1878b4ca45cbdf60c16849ac3b0161`.
Reviewed validator SHA-256: `d635eb4007028aaa701773039c1c4cf4a1a7175ebb175365343d676919f4c8b6`.

The job runs outside the agent sandbox with normal host filesystem access and `--uenv-passthrough=ignore`.
Use 16 exclusive x86-64 Beverin `mi300` nodes in `cscs` under `csstaff`, with four GPU tasks per node, 48 CPUs per task, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, and all allocatable memory.
Exclude `nid002450`; retain the 60-minute allocation, 2,700-second child bound, and 600-second identity wait.
Recheck `cscs` capacity and the 16-node investigation cap immediately before submitting, without touching unrelated jobs.

After explicit approval and exact-input verification:

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-pp1-allocator-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-bf16-reverse-ready \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image --reservation cscs
```

The cached image is `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Artifacts go under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-pp1-allocator-i910bfcf936d3/<run-id>/`, with incremental data in `output/gpu-progress-rank-{16,28}.jsonl` and private rank caches in job-owned `/dev/shm/apertus-amd/`.
Report at about three-minute intervals while running and promptly on failure or completion.
No checkpoint, cache publication, deadline extension, or retry is included.
The user approved this exact outside-sandbox launch.
The pre-submit check found 27 eligible idle `cscs` nodes and no other investigation jobs we submitted.
Job `765271` was submitted once, the guard is restored, and the [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-pp1-allocator-i910bfcf936d3/20261126T155230Z-387a1340/) is retained.

###### `765271` outcome: image 910 uses a different pending-free state name

The two call-1 entry snapshots reconciled exactly with the Torch allocator counters, with 24.606 and 24.431 GiB allocated on ranks 16 and 28, respectively, and zero pending-free bytes on either rank.
Both observers received `active_pending_free` in the post-forward snapshot, while the validator expected the name `active_awaiting_free` from the pinned Python API docstring.
Both observers recorded the error and disabled their own history collection without stopping training.
This establishes that the pinned runtime returned a pending-free block after the first forward; the failed summaries did not retain its size or any post-forward attribution.
Only `765271` was cancelled at 4:46 after both observers disabled themselves, and the allocation cleared.
No drain measurements, qualified update or `checks.json` were produced; the frozen validator, partial traces and failure result were retained.

For a separately approved attempt, the corrected validator maps the observed `active_pending_free` spelling to the pending-free counter while preserving the raw state and its bytes for audit.
Unknown states still fail the observer explicitly, and snapshot totals must still reconcile to Torch counters.
Read-only inspection of image 910's `libtorch_python.so` confirmed the literal `active_pending_free`; 182 focused CPU checks passed, including both spellings and the unknown-state case.
Corrected validator SHA-256: `f22b1519f3adfe978e3bc503dc4f0385de46cb1df8a825e74ecf1e03e6ff8abb`.
The command, paths, placement, workload, environment and deadlines above are unchanged; a new run requires explicit approval of the corrected validator.
The user explicitly approved the corrected one-shot launch.
The pre-submit check found 22 eligible idle `cscs` nodes and no other investigation jobs we submitted.
Job `765280` was submitted once, the guard is restored, and the [corrected frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-pp1-allocator-i910bfcf936d3/20261126T160209Z-095f562f/) is retained separately.

###### `765280` outcome: fill allocation origins and pending-free drain blocks measured

Both ranks completed all nine fill snapshots with exact allocator reconciliation.
From call 1 entry through call 9 return, live allocation increased by 38.35 GiB on rank 16 and 38.68 GiB on rank 28.
The largest allocation-site group was routing/dispatch/combine (13.02 and 13.17 GiB), followed by resident-expert operations excluding cached weights (6.12 and 6.28 GiB) and KDA (4.38 GiB each).
The two virtual chunks populated 3.693 GiB of resident FNUZ weight storage per rank, all matched by base address, with 1.846 GiB added at each chunk's first forward.
The stack-based categories describe allocation origins, not the references that keep the blocks alive.

At drain entry (call 257), the block snapshots showed 1.20 and 1.46 GiB awaiting free; at call 259 entry the same ranks showed 7.40 and 6.75 GiB.
At both boundaries those blocks accounted exactly for `active − allocated` on the two sampled ranks.
At call 259 entry, routing/dispatch/combine was the largest identifiable origin of pending blocks (1.78 and 1.63 GiB), mostly `internode_dispatch`, but 5.55 and 5.05 GiB were unattributed.
The 4,096-entry history was full and matched recent free-request entries for 2.37 and 2.29 GiB of pending blocks.
The retained metadata does not identify all streams that still held the blocks or prove that pending frees caused the late stall.

Both allocator observers then stopped at call 259 return because the ownership hook had overwritten the observer's chunk-lookup closure with the scheduler callback itself.
The separate ownership counters still measured `active − allocated` at call 259 return: 9.59 and 10.60 GiB on the two sampled ranks, versus 7.40 and 6.75 GiB at entry.
Across the four stage-1 nodes, four-rank live allocation at that call fell from 222.49–223.78 to 207.61–208.65 GiB while reservation increased by 1.89–3.30 GiB per node.
No block-level return samples or later allocator snapshots were recorded.
At least one stage-1 node sampled zero available memory, but no HSA fault, allocator OOM, or completed update was observed before cancellation.
Only `765280` was cancelled at 18:45; the allocation cleared and the partial results were retained.

The local validator now passes one scheduler callback directly to both observers, and 182 focused CPU checks passed, including entry and return chunk IDs for call 259.
No further run was submitted.

##### Stage-1 pending-free attribution: exact launch review

In `765280`, call 259 entry had 4.01/3.63 GiB of pending-free blocks with no Python allocation stack and another 1.54/1.42 GiB with an unclassified stack on ranks 16/28.
On each rank, the twelve largest examples formed six equal-size pairs, each with one `internode_dispatch` allocation and one unclassified block.
Size equality motivates the follow-up but is not an address or lifetime match.

The guarded follow-up uses the same experiment directory and a new immutable run ID.
Relative to `765280`, the only changed frozen inputs are the validator and `APERTUS_CHONK_PP1_LIFETIME_TRACE=1`; the repaired shared chunk callback is included.
Keep Python allocation-state capture from the first fill call, then record a bounded 32,768-event allocator history from call 248 entry through call 263 return on ranks 16 and 28 only.
The pinned DeepEP `internode_dispatch` and `internode_combine` wrappers annotate tensor storage addresses with input/output roles and the observed host and communication stream IDs in that late window.
The wrappers also label allocator events generated on their calling thread, including allocations that do not return a visible tensor.
The summary joins these labels to free requests only within the recorded address lifetime and discards them on free completion or address reuse.
Report allocation-scope, output-role and input-use evidence separately, along with bounded raw Python frames for up to 48 pending blocks per drain snapshot.
Report matched and unmatched bytes as fractions of the full pending-free total, and report history saturation rather than treating missing history as evidence of absence.
An input observation is evidence of use, not allocation origin, and the recorded stream IDs do not independently prove which GPU event prevents reuse.
Early allocations can still lack a visible stack or a generation-safe address match.
Native-stack capture is not included and would require a separate review if the largest blocks remain unattributed.
No GPU waits, cache flushes, or tensor-lifetime changes are added, but stack collection and annotations can perturb host timing.

185 focused CPU tests passed, including address reuse, free completion, storage-role annotations and the call-259 return.
Inspected the pinned Torch annotation API and DeepEP wrapper contract in the cached image; GPU behavior remains unverified.
Verified the signed checkouts and archive members, unchanged workload and topology, and the read-only signed FLA mount.
Guarded declaration SHA-256: `feef29a868fc93010b5921ffc9103ceee9208e28d583dc35d9783ceca9880db4`.
Validator SHA-256: `2cbb04d71a1ca89f2ee94b766d20115c8532142cefa4e5389479a8428f37589a`.

The exact shell command, allowlisted environment and paths are those shown in [the allocator launch review](#stage-1-allocator-diagnostic-exact-launch-review).
It would run outside the agent sandbox with normal host filesystem access on 16 exclusive `cscs` nodes, four MI300A tasks per node and a 60-minute allocation.
The 2,700-second child deadline, 600-second GPU identity deadline, no-checkpoint and no-cache-publication conditions are unchanged.
There were 25 eligible idle `cscs` nodes at review; recheck the reservation and the investigation cap immediately before submission.
The user explicitly approved the exact one-shot launch.
At submission there were 20 eligible idle `cscs` nodes and no other investigation jobs we submitted.
Job `765343` was submitted once, the guard is restored, and the [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-pp1-allocator-i910bfcf936d3/20261126T164455Z-fbb71ad3/) is retained separately.

###### `765343` outcome: backward unpermute buffers identified as DeepEP combine inputs

All 18 fill snapshots and nine drain snapshots reconciled exactly to the Torch allocator counters, including call 259 return on both sampled ranks.
For the largest paired blocks at call 259 entry, raw Python frames identified one allocation as Transformer Engine `unpermute_with_mask_map` in `moe_permute_mask_map_backward`; the address-lifetime match identified its use as DeepEP combine `in.tokens`.
The corresponding equal-size block was a separate DeepEP `internode_dispatch` output.
The unpermute result and the dispatch result were identified by their own stacks and address records, not inferred from equal sizes.

| Rank / boundary | Pending free, GiB | Newly identified TE backward unpermute, GiB | Still without an identified allocation origin, at most GiB |
|---|---:|---:|---:|
| 16 / call 259 entry | 7.400 | 1.530 | 1.600 |
| 28 / call 259 entry | 7.576 | 1.599 | 1.601 |
| 16 / call 259 return | 8.733 | 1.851 | 1.932 |
| 28 / call 259 return | 9.033 | 1.890 | 1.932 |
| 16 / call 263 entry | 17.392 | 3.784 | 3.636 |

The unclassified bytes in the automatic summaries are reduced by the previously unclassified TE blocks identified in the bounded raw examples; the remaining quantity is an upper bound, not a full-stack census.
At call 259 entry, existing categories plus the recovered stacks account for at least 78.37% and 78.87% of pending bytes on ranks 16 and 28.
DeepEP address labels matched 3.317 and 3.456 GiB there, including already-classified blocks, so label totals must not be added to the origin totals.
At call 263 entry, rank 16 had 2.927 GiB with both the TE origin and a matched combine input label, out of the 3.784 GiB identified by the TE stacks alone.
All drain histories reached the 32,768-event cap, so an unmatched block or absent completion record does not prove the event never occurred.
The data identifies a producer and a consumer for the matched blocks, but not the last stream event, avoidable retention, or the cause of the stall.

No update completed; 32 ranks entered gradient finalization and none returned.
All four stage-1 nodes sampled zero available memory while their `/dev/shm` peaks stayed within 7.24–7.35 GiB.
HSA exceptions recurred on three stage-1 and eight final-stage ranks, and final-stage dump writes grew separately.
Rank 60's child exited with `-9`; no increase in a visible cgroup OOM-kill counter was observed, so this run does not establish the cause of that exit or the first GPU fault.
Only job `765343` was cancelled at 22:25 after the durable rank-60 failure, and the allocation cleared.
No cache was published and no retry was submitted.

###### Stage-1 last-consumer check: image-910 event and stream audit (offline)

The pinned image's `/opt/alps/apertus2-rocm/source-pins.txt` identifies UCCL `52d4184c89deb5631be6dac6a9b1c40896c9e26e`.
The in-image `ep_event.hpp` and patched `uccl_ep.cc` confirm that the native `EventHandle` binding has constructors and `current_stream_wait`, but no query or raw event-handle accessor.
The installed `uccl/ep.abi3.so` (`fb347417de0ebbf3b0e87a514fa7896f9dd2eaa23b72fb7ba7f86cd7fed18d89`) corroborates this: the `hipEventQuery` call sites are in `Bench::sync_stream_interruptible` and `BenchFifo::sync_stream_interruptible`, not the event binding.
Do not read the native object's private layout or infer completion from `EventOverlap.current_stream_wait()` returning.

Both async internode paths wait on their existing input dependency, submit their kernels on the UCCL communication stream, and record the returned event there.
The signed reverse paths already wait on that event on Megatron's current stream.
The pinned Python `deep_ep.utils.EventHandle()` records on the current Torch stream by passing its pointer explicitly, unlike the bare extension's no-argument constructor.
The image's `Buffer` passes its Torch-pool communication stream into the native runtime, so the Python and native communication stream pointers can be checked before using a same-stream marker.
For the matched TE backward-unpermute gradient, the signed `moe_dispatch` backward routes it into BF16 DeepEP combine; the combine kernel is the last token-data reader identified in this path, not necessarily the last stream the allocator tracks.
Image-910 `internode_combine` registers its tensors on the DeepEP communication stream and, with `allocate_on_comm_stream`, also on the caller stream.
The cached dispatch branch used by `FusedCombine.backward` does **not** run that same Python `record_stream` tail.
Its output passes from `moe_combine` backward to `mlp` backward; the combine output instead passes through `moe_pre_dispatch` backward (token-gradient pass-through) toward attention and routing backward.
The schedule also records gradients on the consuming node stream and can keep gradients for delayed wgrad, so the existing DeepEP wait alone cannot establish either output's last use.

At call 259 entry on each sampled rank, all nine matched TE combine-input examples reported allocator stream `0`, while all nine equal-size dispatch-output examples reported the DeepEP communication stream.
For every one of those examples the `free_requested` stream matched the allocation stream, including the large TE inputs known to cross streams.
The allocator source at the image-reported Torch revision `11ef10939935619f2c723ba326e3808a750a924e` writes `block->stream` in both free records, creates separate events on the recorded side streams, and retires the block only when the host processes those events.
Thus the free record does not name the stream delaying reuse, and a pending block is not proof that its last tensor reader is still running.
The old summaries do not capture individual allocator events or GPU completion.

For the next diagnostic, target ranks 16 and 28 and calls 257–263.
Correlate each async reverse exchange with its exact existing wait via a short-lived, non-owning association to the Python `EventOverlap` and a unique scalar exchange ID; do not retain the wrapper, native event, tensors, or `extra_tensors`.
Use a bounded pair of new untimed markers: on the existing DeepEP stream after the exchange returns, and on the existing caller stream immediately after its original wait is enqueued.
The first brackets the native producer event from after it on the same stream, and the second proves passage through the existing dependency when it completes.
Neither marker is the native event, and a false or missing query does not prove the native event is incomplete.
For outputs, use matched downstream node boundaries after the actual consumers (including delayed wgrad if it reads an alias), not just the wait as a last-use marker.
Sample with nonblocking queries at existing host boundaries and distinguish completion observed, not ready, query/record failure, and no observation before the host stopped progressing.
Pair scalar exchange/role annotations with the allocator record for the same storage generation and report `free_requested` and `free_completed` separately.
Do not match by size, by address across a missing generation boundary, or by absence from a saturated ring.
No extra GPU waits, stream-lifetime changes, allocator flush, changed timeout, or fit/throughput inference from this instrumentation.

Both clean signed checkouts were reverified against `FB605768E5C3B6BE52CA4B09B5C8CB8659FA42E6`, including the pinned trees and parents, reviewed blobs, and retained archives.
The [public key](../../artifacts/experiment-data/signers/FB605768E5C3B6BE52CA4B09B5C8CB8659FA42E6.asc) was recovered from the signer's GitHub profile, checked against the previously pinned fingerprint, and successfully used from a fresh temporary keyring.
The existing allocator, validator, and source-freeze CPU suites passed (`155 passed`).
No marker code was executed on GPU and no Slurm launch was submitted.
The recipe remains guarded.

###### Stage-1 completion diagnostic: exact launch review

The opt-in completion probe is implemented for backward-only calls 257–263 on ranks 16 and 28.
It keeps the existing all-buffer allocator accounting and samples at most six exchanges or consumers per boundary type per call.
The DeepEP group covers BF16 cached-dispatch outputs, combine outputs, and combine inputs, with a separate TE backward-unpermute cohort only when the allocation stack proves that origin.
The non-DeepEP comparison is the signed KDA backward's incoming `do` storage, excluding generations with an observed EP label.
This comparison is bounded, not a claim that all KDA buffers have the same lifetime.
The probe only annotates downstream gradients that are candidate aliases of sampled DeepEP outputs; the reducer requires the same retained allocation generation before treating them as consumers.
It observes `mlp`, `moe_pre_dispatch`, and `attn` backward boundaries and delayed MLP wgrad when a sampled storage is present.
It retains scalar metadata, diagnostic events, and only a weak reference to each native-event wrapper.

Markers are untimed and queried at existing schedule boundaries without adding a wait, allocator flush, or cache purge.
A completed marker while the generation is still awaiting free excludes ongoing work before that marker, but does not distinguish a later allocator event from delayed host retirement.
The join drops records whose allocation event fell out of the ring and reports unmatched or unobserved work separately from completion.
Matched allocator records and marker receipts are written incrementally, so a failed update can still provide partial diagnostic evidence.
The probe does not extend deadlines, mutate tensor ownership, or measure fit or throughput.

The pinned DeepEP signature and tuple layouts and the signed KDA `do` argument position were checked offline.
The focused CPU batch passed (`178 passed`); these are not GPU results.
The resolved plan and container step match job `765343` except for the opt-in environment flag and revised validator.
The guarded recipe, validator, and site file have these reviewed SHA-256 values:

| Input | SHA-256 |
|---|---|
| `experiments/chonk-native-fnuz-pp1-allocator-i910bfcf936d3/experiment.toml` | `9dc906414842ce98099d74f7f8a208ccbe667bc8c76f833b1b16126413a547ce` |
| `experiments/validation/chonk_fnuz_oom.py` | `757350228308488ee6577ade73382506872ed7e16ddfb7b13e8a08a99bcfec8c` |
| `config.toml` | `41f3c888536d9c99332087b9d3fb80c5d1cfaa86d299bc0457b1dae998769786` |

Proposed: one exclusive `csstaff` / `mi300` / `cscs` allocation, 16 MI300A nodes and four ranks per node, 48 CPUs per rank, 60-minute wall time, 2,700-second child bound, and 600-second identity deadline.
It uses the cached image 910, cold private rank caches, `--uenv-passthrough=ignore`, and the same signed checkout and read-only KDA archive member as `765343`.
Slurm executes the step outside the agent sandbox with normal host filesystem access; only the environment below is passed to the submission tool.
Outputs are frozen under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-pp1-allocator-i910bfcf936d3/<new-run-id>/`, with job-local scratch rooted at `/dev/shm/apertus-amd`.
At review there were 16 eligible idle `cscs` nodes and no other investigation jobs.
Recheck eligibility and the 16-node investigation cap immediately before launch; do not switch reservations, touch other jobs, or retry automatically.
The user approved the exact one-shot launch.
At submission there were 16 eligible idle `cscs` nodes and no other investigation jobs.
Job `766548` was submitted once, the launch guard is restored, and the [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-pp1-allocator-i910bfcf936d3/20261127T110242Z-9d09091d/) is retained separately.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact proposed command after one-shot approval and guard removal is:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-pp1-allocator-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-bf16-reverse-ready \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image --reservation cscs
```

###### `766548` outcome: one pending block outlived the observed consumer work

The run captured 18 fill and nine drain snapshots on ranks 16 and 28, all reconciling to Torch's allocation, active, and reservation counters.
Every drain snapshot had a full 32,768-entry history ring; the generation-matched cohorts are bounded subsets, not a census.
At call 259 entry, ranks 16 and 28 respectively had 6.583 and 4.801 GiB pending, and none of the markers for their matched pending DeepEP generations had reported completion.
At call 259 return, two pending blocks had a completed marker:

| Rank | Buffer | Size | Progress observed before snapshot |
|---|---|---:|---|
| 16 | Cached dispatch output | 158.51 MiB | Producer and existing caller-wait markers completed; MLP backward and delayed wgrad markers did not. |
| 28 | Combine output | 28.00 MiB | Producer, existing caller-wait, `moe_pre_dispatch` backward, and `attn` backward markers all completed. |

This establishes that at least one block remained pending after all its tracked consumer boundaries completed.
It does not establish whether the allocator's own events were complete, whether other work was queued on a tracked stream, or whether the block could safely have been reclaimed sooner.
At call 263 entry on rank 16, about 6.17 GiB of the 14.043 GiB pending matched the three traced DeepEP roles, and their markers had not reported completion.
This is not evidence that the last tensor reader was still executing: each marker is a stream boundary, not a kernel-level timer or the allocator's event.
No KDA comparison markers were emitted, despite evidence that the signed KDA backward ran earlier, so the run does not establish whether the pattern is specific to DeepEP.
Verify the comparison hook on the actual late backward path before proposing another comparison launch.
These data do not support a flush or a tensor-lifetime change.

No update completed; 48 ranks entered gradient finalization and none returned.
All four stage-1 nodes sampled zero available memory while their `/dev/shm` peaks remained between 7.24 and 7.42 GiB.
Eight final-stage ranks logged HSA exceptions, with separate late `/dev/shm` growth on the final-stage nodes.
Rank 55's child exited with `-9` without an observed increase in the visible cgroup OOM-kill counters.
Only job `766548` was cancelled at 23:21 after the durable rank-55 failure, and the allocation cleared.
No cache was published and no retry was submitted.

###### Stage-1 KDA comparison hook correction: exact launch review

The frozen validator for `766548` installed the late comparison around the first-call signature observer.
The first-call observer changed the module attribute back to the original signed function when it ran at call 10, bypassing both observers on later calls.
The pinned image's `ChunkKDAFunction.backward` resolves that same module attribute and supplies `do` as a keyword.
The ownership trace confirms that both sampled ranks reached the backward schedule for layers 26, 27, 29, 30, and 31 at calls 259 and 260, all configured for KDA.
This was a missing observation, not evidence of no KDA work in the window.

The corrected validator composes both observers in the same step-scoped hook on ranks 16 and 28, and only step cleanup restores the original signed function.
Only the first signed invocation emits the existing provenance receipts.
In calls 257–263 the comparison now emits an input receipt even if `do` is absent or not annotatable as a device tensor; a tagged input is paired with a marker after the original signed call returns.
The correction does not change the original backward, precision, schedule, tensor ownership, or marker/query policy.
The regression tests check that the first invocation at call 10 leaves the scoped hook installed and that call 259 then produces the input, marker, and query receipts.
The focused CPU batch passed (`180 passed`); corrected GPU coverage remains untested.

The corrected [validator](../validation/chonk_fnuz_oom.py) has SHA-256 `737479383be52111a4ff1598cd773038dbe7d1fe4db565d54f7cddccad54acad`.
The guarded [recipe](../chonk-native-fnuz-pp1-allocator-i910bfcf936d3/experiment.toml) has SHA-256 `5fe437be3ec788f49a63688051e73b5f4bd8e48e0080539903eba8f227b96a50`.
The resolved training inputs, environment, container and Slurm step match `766548` except for the revised validator; the retained signed source inputs and previous run are unchanged.
The [exact command and paths above](#stage-1-completion-diagnostic-exact-launch-review) are unchanged; this proposal is for that command with the corrected validator digest only and a fresh run directory.
It would run outside the agent sandbox with normal host filesystem access on one exclusive `csstaff` / `mi300` / `cscs` allocation of 16 MI300A nodes for up to 60 minutes.
The child and identity bounds remain 2,700 and 600 seconds respectively.
At review 32 eligible `cscs` nodes were idle and no other investigation jobs were active; recheck capacity and the 16-node investigation cap at submission.
The user separately approved this exact one-shot launch.
At submission there were 16 eligible idle `cscs` nodes and no other investigation jobs.
Job `766576` was submitted once, the guard is restored, and the [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-pp1-allocator-i910bfcf936d3/20261127T115947Z-c60cbe80/) is retained separately.

###### `766576` diagnostic evidence: the sampled KDA inputs did not accumulate pending frees

Both comparison hooks fired in the late window: ranks 16 and 28 successfully tagged 32 and 24 KDA inputs, respectively.
The final snapshot join matched 51 distinct KDA generations (32 and 19 by rank), all marked `free_completed`, with 0–1 µs between the two host allocator records.
This corrects the provisional count of 62: some retained allocator timestamps varied across snapshots for the same annotation ticket, so the final count deduplicates by rank and ticket and verifies the joined address and size.
For 46 matched generations the allocator reported `free_completed` in a snapshot where the last query had not reported marker completion, so the two signals must not be treated as interchangeable.
This is evidence about the sampled KDA input role, not all KDA, attention, or non-DeepEP allocations.

All 18 fill and ten drain allocator snapshots reconciled to the PyTorch counters.
At call 263 return, rank 16 had 18.800 GiB awaiting free, of which 6.33 GiB matched the three sampled DeepEP roles; none of the corresponding markers had reported completion.
At call 259 entry on rank 28, one 194.62 MiB cached-dispatch output was still awaiting free after its producer, caller-wait, MLP backward, and delayed MLP wgrad markers had all reported completion.
This confirms the pending state can persist beyond the observed consumer work, but does not identify the allocator's remaining dependency or explain the bulk of the pending bytes.
The bounded histories cannot establish that the rest of the backlog behaves like either cohort.

No update completed; 47 ranks entered gradient finalization and none returned.
Stage-0 ranks 4, 5, and 7 reported HSA exceptions, and the affected node's `/dev/shm` peaked at 47.94 GiB during late GPU dump activity.
Two stage-1 nodes sampled zero available memory while stage-1 `/dev/shm` peaks stayed at 7.24–7.60 GiB.
Rank 4's child exited with `-9` without an observed increase in the visible cgroup OOM-kill counters; the cause of that exit and the first faulting GPU operation remain unproved.
Only job `766576` was cancelled at 23:31 after the durable rank-4 failure, and the allocation cleared.
No cache was published and no retry was submitted.

##### Offline recompute audit: attention core versus post-combine projection and sum

Cross-checked the retained call-9 return snapshots for PP1 ranks 16 and 28 in `765280` and `766576` against the signed Megatron source and the installed TE Python sources in image 910.
All four snapshots agree on the selected allocation-site byte totals.
The stage executes 14 sliding-window attention layer-forwards and 54 MoE layer-forwards across the two virtual chunks by this boundary.
A full-width `[4096,2,3584]` BF16 activation is 56 MiB, and the corresponding latent-width BF16 tensor is 28 MiB.

**`core_attn` alone is a low-priority fit lever.**
The existing switch checkpoints fused dot-product attention from Q/K/V, not the output gate or projection.
The existing `qkv` replay already discards its output storages after the gate on this path.
The CK forward allocation site accounts for 796.257 MiB per sampled rank, of which 784 MiB is consistent with 14 core outputs and 12.257 MiB with auxiliary state and allocator rounding.
The ungated core output still feeds the output gate's backward, so the checkpoint does not remove that consumer or its need for the output.
The auxiliary-sized remainder is the plausible direct saving suggested by the inventory, not an observed A/B delta or a hard bound on secondary effects.
If revisited, test the real gated SWA layer with `qkv` enabled in both arms, rather than a bare CK attention kernel.

**Replaying only the routed-plus-shared addition is not a good fit candidate.**
The signed schedule retains the detached shared-expert output as a backward root, and already keeps the narrower post-communication latent buffer for the latent projection.
The full-width projected routed tensor instead feeds a plain addition and is not a saved output of TE Linear.
Keeping that projected tensor just to rebuild the sum would ordinarily exchange one full-width saved tensor for another.
The pinned post-MLP RMSNorm saves its input and row statistics, so discarding its input without making it available at backward is not valid.

The larger candidate is to replay **only the local latent projection and addition**, using the existing latent result and shared-expert output, and rebuild the BF16 sum for RMSNorm backward.
Do not replay DeepEP, routing, or either expert.
The observed sum is 54 × 56 MiB = 3,024 MiB (2.953 GiB) per sampled rank; the retained shared output and latent combine output are separate sites at 3,024 MiB and 1,512 MiB.
That makes 2.953 GiB the visible sum budget, not a measured saving: extra retention, an activation clone, or the replay's backward peak could erase the gain.
Start with a matched component A/B with multiple outstanding forwards, preserve the original BF16 rounding and RMSNorm, and verify both forward output and gradients including exactly one deferred latent-projection weight-gradient contribution.
Measure end-of-fill live memory and absolute backward peak before considering full layout.
This was a source and retained-snapshot audit only; no implementation, GPU run, or training change was made.

###### Single-MI300A post-combine replay A/B: exact launch review

The [guarded component probe](../chonk-post-combine-recompute-i910bfcf936d3/experiment.toml) uses the actual signed `MoELayer.postprocess`, Megatron `TELinear` with deferred wgrad, the pinned TE RMSNorm, and the signed residual-scale and dropout-add path.
It supplies fixed BF16 latent, shared-expert, and residual tensors at the post-combine boundary instead of running a model, router, experts, or DeepEP.
The candidate uses the signed `CheckpointWithoutOutput` to replay only the local projection and BF16 addition; TE RMSNorm and residual handling are identical in both arms.
It drops the sum storage only after the forward RMSNorm has read it and registers its reconstruction before the norm backward through the downstream gradient hook.
The fixture measures a single layer with four simultaneously live forwards at S4096/MBS2, latent width 1792, and hidden width 3584.
The four sums represent a 224 MiB target in that fixture, not an assumed result.

Run fresh processes in `A/B/B/A` order, three warmups and five measured trials per process.
Require matched entry allocation, bitwise output and gradient parity for the latent input, shared input, residual input, projection weight and RMSNorm weight, and one queued then one drained projection wgrad per microbatch.
Require lower median fill-exit allocated bytes and lower absolute backward peak in both pairings, with no increase in the maximum across forward and backward.
Record allocated and reserved bytes separately and retain timing and memory comparisons even if a gate rejects the candidate.
The checkpoint and backward order are tested in this fixture, not integrated into the distributed overlap schedule.
This is not a 42-layer fit, production numerical, checkpoint, or throughput verdict.
The fixture does not need the signed FLA override because it runs no attention.

Verified the clean signed Megatron checkout's fingerprint, tree and parent and matched seven reviewed blobs to the retained archive.
The focused CPU suite passed (`188 passed`).
No training source was edited.

| Reviewed input | SHA-256 |
|---|---|
| `experiments/chonk-post-combine-recompute-i910bfcf936d3/experiment.toml` | `4230d1f6bb81a6ed4efc404b263f01e286b605700458c5a19d538bc037a5659a` |
| `experiments/validation/post_combine_recompute.py` | `2afe69ca32b9855da687a5a5afbc0d730318c6c02c8250bfdf627434c2d869ed` |
| `config.toml` | `41f3c888536d9c99332087b9d3fb80c5d1cfaa86d299bc0457b1dae998769786` |

Proposed: one exclusive x86-64 `mi300` node on `cscs` under `csstaff`, one MI300A task, 48 CPUs bound to cores, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
Use pinned cached image 910, a private cold rank cache, 35-minute wall time, a 1,500-second child bound, and a 600-second GPU identity deadline.
Image 910 and the exclusive GPU are not available inside the current sandbox; Slurm will run the job outside it with normal host filesystem access and `--uenv-passthrough=ignore`.
The runner freezes inputs and evidence under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-post-combine-recompute-i910bfcf936d3/<run-id>/` and uses job-owned `/dev/shm/apertus-amd/` scratch.
At review there were 16 eligible idle `cscs` nodes and no submitted investigation jobs; recheck availability and the 16-node cap before submission.
Do not use another allocation, touch unrelated jobs, publish cache, or automatically retry.
The user approved the exact one-shot launch.
At submission there were 16 eligible idle `cscs` nodes and no other investigation jobs.
Job `766673` was submitted once, the launch guard is restored, and the [frozen run](../../artifacts/experiment-data/runs/chonk-post-combine-recompute-i910bfcf936d3/20261127T130008Z-a5f8c188/) is retained separately.

Exact proposed command after separate one-shot approval:

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-post-combine-recompute-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-bf16-reverse-ready \
  --submit --gpus-per-node 1 --cpus-per-task 48 --cpu-bind cores \
  --time 00:35:00 --cache-mode cold --exclude nid002450 --cache-image --reservation cscs
```

###### `766673` outcome: post-combine replay passed the component A/B

Slurm completed cleanly in 2:07 and the allocation cleared.
All four fresh processes completed five warm samples each, and both ABBA pairings had identical allocated-memory deltas.
The output and all five gradient tensors per microbatch matched bitwise, and each backward queued and drained exactly one delayed projection wgrad.
The replay arm ran the local projection and add once per backward and did not replay RMSNorm.

| Median memory (MiB) | Baseline | Replay | Change |
|---|---:|---:|---:|
| Fill-exit allocated | 1,276.382 | 1,052.382 | −224.0 |
| Forward peak allocated | 1,332.382 | 1,164.382 | −168.0 |
| Backward peak allocated, also the overall peak | 1,456.857 | 1,304.357 | −152.5 |
| Overall peak reserved | 1,462.0 | 1,322.0 | −140.0 |

Isolated backward took 1.62–2.05 ms longer per four-microbatch drain across the two pairings; this is not a training throughput measurement.
The component result justifies reviewing a signed schedule integration that preserves stream ordering and drains the projection wgrad exactly once.
It does not establish distributed memory savings or full-depth fit.
No training source changed, no cache was published, and no follow-up run was submitted.

###### Post-combine schedule replay: signed handoff

Worktree: `/ritom/scratch/cscs/boeschf/megatron/amd-chonk-post-combine-recompute`.
Branch: `experiment/amd-chonk-post-combine-recompute`.
Sole parent: signed `041c1d753028e4190efb342accb98a6f362ee7dd`.
Expected tree: `d10bc1e1e764cd5da916011a32bb895071aea5b3`.
Suggested signed subject: `Replay local BF16 MoE post-combine projection and add`.

| Reviewed file | Expected Git blob |
|---|---|
| `megatron/core/models/gpt/fine_grained_callables.py` | `ef7ba17a5b8e1d4708efac59f929b6049d7bdd52` |
| `megatron/core/transformer/moe/moe_layer.py` | `aa30179482133508d184355164c9ef6443ae2800` |
| `megatron/core/transformer/transformer_config.py` | `811fc00891f6de87bbfaef96a3fb40a9f951e30c` |
| `tests/test_utils/python_scripts/qualify_post_combine_replay_schedule.py` | `a1db1153685e312f0000ee071c133346ee94e79e` |

`--moe-recompute-post-combine` defaults off and admits only the eager TP1 BF16 native FNUZ overlap path with non-overlapped shared experts and separate sandwich RMSNorm.
The original forward resolves the dispatcher's reshape before saving the latent input, because a later microbatch can overwrite the dispatcher shape.
Each differentiable training forward has its own checkpoint instance, which replays only the BF16 latent projection and add.
The hook attaches to the normalized/scaled result so the saved sum storage is rebuilt before RMSNorm backward.
`moe_post_combine` still runs on the communication stream, before reverse combine, and the MLP node still drains the delayed projection wgrad through `MoELayer.backward_dw`.
No new stream waits, manual gradient releases, allocator flushes, precision changes, or collective/expert replay were added.

The focused CPU suite passed (192 tests including four offline source checks), the schedule fixture compiled without executing, and the readiness baseline remains clean.
The local schedule fixture uses the real schedule and nodes with TE BF16 projection and RMSNorm, four live forwards and a fifth interleaved with the first backward.
It checks sum discard/restore, one dispatcher reshape per forward, one queue/drain per backward, communication-stream placement, and bitwise output and five-gradient parity with synthetic boundary tensors.
It has not run on GPU and does not exercise native collectives, routed GEMMs, or DDP gradient reduction.

After user signing, verify the clean checkout, signer `FB605768E5C3B6BE52CA4B09B5C8CB8659FA42E6`, sole parent, exact tree/blobs, and frozen archive before requesting approval for an exact GPU launch.
For a full-layout diagnostic, keep the signed FLA and ready DeepEP stack, private CK builds/copies, full optimizer and topology, and match the retained PP1 fill/drain boundary labels.
Measure allocated and reserved bytes separately, verify actual replay and the delayed projection wgrad lifecycle, and record absolute backward peaks without treating the pending-free backlog as available memory.
The 2.95 GiB/GPU estimate applies to fill exit, not backward peak or full-depth fit.
No run is authorized or submitted by this handoff.

###### Signed post-combine schedule A/B: exact launch review

Verified user-signed Megatron commit `2988ed82702cb97eef6e23c1cfa263c69f594d9a` in the clean dedicated worktree against the pinned signer, sole parent, expected tree and all four reviewed blobs above.
The [retained archive](../../artifacts/experiment-data/sources/2988ed82702cb97eef6e23c1cfa263c69f594d9a/) was verified against the reviewed blobs; all other regular-file manifest entries match the retained readiness baseline.

| Reviewed input | SHA-256 |
|---|---|
| Retained `source.tar` | `d6ddcfaa036b6be5d0ca3dd691e20d83cc7061b252f31614f3605ffc86563348` |
| Retained `manifest.json` | `6b8165598bf892c22ea847d7e8b08e3ada3cc53b23bfb71b06b4d3e238bb5090` |
| Guarded [experiment declaration](../chonk-post-combine-schedule-i910bfcf936d3/experiment.toml) | `2d799e77a436da1b86ebf03bfd3f3fc86349aacf3c1e022187818063bff8bf78` |
| [Validator](../validation/post_combine_schedule.py) | `77652dd20f24d40a1ac9636197a68a10ca7b4b53acb6f2c4fc6a098e2b4b52cf` |
| Site `config.toml` | `41f3c888536d9c99332087b9d3fb80c5d1cfaa86d299bc0457b1dae998769786` |

Run the signed local fixture's A/B with four live forwards and a fifth forward interleaved with the first backward.
Require bitwise parity for the output and five gradients, one dispatcher reshape per original forward, discarded storage restored before RMSNorm backward, replay on the communication stream, and exactly one deferred projection wgrad queued and drained per backward.
A successful process and verified source imports are required in addition to the fixture's unique terminal pass marker.
This is a schedule check with synthetic boundaries; it does not run collectives, routed experts, DDP reduction, an optimizer update or FLA, and has no distributed fit or throughput gate.
198 focused CPU checks passed; the signed GPU fixture has not run.

Proposed: one new exclusive x86-64 Beverin `csstaff` / `mi300` node on `cscs`, one MI300A rank, 48 CPUs bound to cores, all allocatable memory, `block:block`, `pmix`, `disable_rdzv_get`, and `nid002450` excluded.
The pinned cached image 910 and exclusive GPU are not available inside the agent sandbox; the Slurm task runs outside it with normal host filesystem access and `--uenv-passthrough=ignore`.
Use a 35-minute allocation, a 1,500-second fixture child bound, a 600-second GPU identity bound, and a private cold rank cache in job-owned `/dev/shm/apertus-amd/`.
The runner reads the retained source archive, freezes the resolved inputs, and retains receipts and logs under `artifacts/experiment-data/runs/chonk-post-combine-schedule-i910bfcf936d3/<run-id>/`.
The submission shell uses the explicit environment below; the rank environment uses the reviewed declaration and site settings.
There were 32 eligible idle `cscs` nodes and no other investigation jobs at review; recheck capacity and the 16-node investigation cap before launch.
The guarded declaration must stay blocked until exact one-shot approval; restore its guard immediately after the attempt.
Do not use the unrelated interactive allocation, publish cache, retry, or extend the deadline.
Report promptly on failure/completion and about every three minutes while running.

Exact proposed command after separate approval:

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-post-combine-schedule-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-post-combine-recompute \
  --submit --gpus-per-node 1 --cpus-per-task 48 --cpu-bind cores \
  --time 00:35:00 --cache-mode cold --exclude nid002450 --cache-image --reservation cscs
```

The user explicitly approved the exact one-shot launch.
At submission there were 32 eligible idle `cscs` nodes and no other investigation jobs.
Job `766681` was submitted once, the launch guard is restored, and the [frozen run](../../artifacts/experiment-data/runs/chonk-post-combine-schedule-i910bfcf936d3/20261127T133349Z-40a78e3e/) is retained separately.

###### `766681` outcome: signed local schedule A/B passed

Slurm accounting reported `COMPLETED` in 1:14 with exit `0:0`, and the rank receipt confirmed cleanup and 202 verified Megatron imports.
All five local schedule microbatches passed bitwise output and five-gradient parity, including the fifth forward interleaved with the first backward.
The signed fixture confirmed that the dispatcher reshape ran only in forward, replay restored the discarded sum before RMSNorm backward on the communication stream, and the existing MLP drain handled exactly one queued projection wgrad per backward.
The private cache was cold and no cache was published.
This passes the local schedule gate with synthetic boundaries, not the distributed, 42-layer fit, or throughput gates.
No follow-up job was submitted.

###### Full-layout post-combine replay: exact launch review

The [guarded diagnostic](../chonk-native-fnuz-post-combine-i910bfcf936d3/experiment.toml) requests one cold full Swiss-AI update: 42 layers, S4096/MBS2/GBS4096, TP1/PP4/VPP2/EP16/ETP1/CP1/DP16/EDP1 and the layer-wise `md_decoupling` optimizer.
The arguments are byte-for-byte the retained `766576` list plus `--moe-recompute-post-combine`.
Keep signed Megatron `2988ed82702cb97eef6e23c1cfa263c69f594d9a`, the complete signed FLA `6c70d55a71e7fb4fca7de990015f6a3046193762` backward member, native FNUZ, native P2P, delayed wgrad, overlapped gradient reduction and the existing TE/CK route.
Require one verified CK build per node and exact private rank copies, with no shared cache publication.
The 600-second UCCL CPU polling allowance is unchanged; GPU deadlines are unchanged.
Compared with `766576`, the diagnostic removes the notification, dependency, P2P, stall, ownership and PP1 allocator-history/completion observers.
It keeps lightweight schedule snapshots, host telemetry, and gradient-finalization and optimizer entry/exit markers.
It does not add GPU waits, allocator flushing or stream-lifetime changes.

At PP1 call 9 return `(f=8,b=None)`, require 54 armed replay checkpoints per rank and record allocated and reserved bytes separately.
Compare against the observed matched `766576` boundaries, without filling in missing samples or treating four-rank sums as simultaneous node measurements.
The baseline PP1 fill-exit allocated sums were 251.985, 253.677, 252.788 and 252.989 GiB across the four logical nodes.
Reset only the allocator peak counters at the first backward-containing call; record absolute allocated and reserved peaks through the final backward call, including any interleaved forwards in that window.
Preserve cumulative high-water marks for historical comparison; the historical baseline did not isolate a backward-phase peak.
Preserve partial receipts on failure.
Require one finite, unskipped update on all 64 ranks, signed KDA/CK/native-CXI evidence, and 128 matched post-combine forward/replay/deferred projection drains per routed layer per rank.
No checkpoint, shared cache, retry, deadline extension or throughput verdict is in scope.

206 focused CPU checks passed, including the historical workload match, exact delayed-wgrad lifecycle, peak and partial-run comparison gates.
Both signed source checkouts and retained archives were verified.

| Reviewed input | SHA-256 |
|---|---|
| Guarded `experiment.toml` | `5aa7c2aaf9239cbb7be636e34dfb9b9133a2b61df7c7b7182d76e302f6474183` |
| `experiments/validation/chonk_fnuz_oom.py` | `da8770f110d96762a1e3479335bb342fcab14f1d69fefab3df1f91ac03531cc8` |
| Site `config.toml` | `41f3c888536d9c99332087b9d3fb80c5d1cfaa86d299bc0457b1dae998769786` |
| `766576` retained `resolved.json` | `7dfe214bcf3aef06968d81f3a7afdfe39f9ae48a8d7c93d6feaaf5ad3a24235e` |

Proposed: 16 exclusive x86-64 Beverin `csstaff` / `mi300` nodes on `cscs`, 64 MI300A ranks, 48 CPUs per rank, all allocatable memory, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, with `nid002450` excluded.
This pinned image and full topology cannot run inside the agent sandbox or its existing single-node allocation.
Slurm will run outside the agent sandbox with normal host filesystem access and `--uenv-passthrough=ignore`.
Keep the 60-minute allocation, the 2,700-second child bound, 600-second GPU identity wait, cached image 910 and cold private rank caches.
The runner freezes inputs and records under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-post-combine-i910bfcf936d3/<run-id>/` and uses job-owned scratch under `/dev/shm/apertus-amd`.
At review there were 32 eligible idle `cscs` nodes and no other investigation jobs.
Recheck capacity and the 16-node investigation cap immediately before submission, restore the one-shot guard after the attempt, and leave unrelated jobs untouched.
Report about every three minutes while running and promptly on failure or completion.

Exact proposed command after explicit one-shot approval:

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-post-combine-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-post-combine-recompute \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image --reservation cscs
```

The user explicitly approved this exact one-shot launch.
At submission there were 32 eligible idle `cscs` nodes and no other investigation jobs.
Job `766684` was submitted once, the launch guard is restored, and the [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-post-combine-i910bfcf936d3/20261127T134744Z-e8fed5d0/) is retained separately.

###### `766684` outcome: distributed fill savings confirmed, update not qualified

All 16 PP1 ranks reached call 9 exit with 54 checkpoints armed per rank and no replay or drain yet.
Relative to `766576`, allocated memory fell **2.949–2.957 GiB per GPU** and reserved memory fell **2.812–2.949 GiB per GPU**.
The four logical PP1 node allocation sums fell from **251.985–253.677 GiB** to **240.178–241.861 GiB**, saving about **11.81 GiB per node**.
These are sums at matching logical positions, not simultaneous measurements.
At call 259 exit all 16 PP1 ranks still showed **1.964–1.974 GiB** lower current allocation, while reserved memory ranged from **2.381 GiB lower to 0.256 GiB higher**.
The 15 PP1 ranks that returned from their final backward schedule call recorded **64.012–65.238 GiB allocated** and **71.672–75.010 GiB reserved** as absolute backward-window peaks.
The retained baseline did not isolate this window, so those ranges are not a backward-peak saving.
The [matched comparison](../../artifacts/experiment-data/runs/chonk-native-fnuz-post-combine-i910bfcf936d3/20261127T134744Z-e8fed5d0/pp1-matched-memory-comparison.json) preserves missing baseline or candidate rows explicitly.

All 64 ranks verified private CK reuse and returned from the signed FLA backward path.
63 ranks reached the final schedule return with 128 forwards, 128 replays and 128 delayed projection drains per local routed layer.
Rank 27 last returned from call 264 (`b=254`) and entered call 265 without a return.
60 ranks entered gradient finalization and none returned; no rank reached the optimizer step or reported a completed update.
PP3 ranks 48, 49, 50, 52, 53 and 54 reported HSA queue hardware exceptions after their last durable host boundary.
The fault notifications are asynchronous and do not identify the first faulting operation or establish that gradient finalization, replay, or memory pressure caused it.
Only job `766684` was cancelled, at 21:58 elapsed, after the queue exceptions and lack of finalization progress.
The one-shot guard remains in place; no retry, cache publication, or deadline change was made.
The observed distributed memory saving stands, but full-depth training, checkpoint/restart and throughput remain unqualified.
The next diagnostic should isolate the late failure with existing gradient-sync/collective boundaries or fault evidence rather than rerun this recipe unchanged.

###### Full-layout replay with three additional node exclusions: exact launch review

The user requested a one-shot placement comparison against `766684`, not a change to the training or diagnostic code.
Keep the original `nid002450` exclusion and add `nid002932` (PP1 ranks 24–27, all without a gradient-finalization entry) and `nid002966` and `nid002968` (PP3 nodes that reported HSA queue exceptions).
The hostnames were verified against the retained node and rank receipts.
`nid002932` also hosted ranks 24–27 in the successful 24-layer control `764651`; the exclusions test a different placement, not a finding of faulty hardware.
Compare matched logical schedule boundaries and finalization progress to `766684`, keeping the original artifacts immutable.
Even a successful run would not identify which host, if any, caused the earlier failure.

The resolved plan matches `766684` except for `resources.exclude` and the one-shot guard, which stays in place pending exact approval.
The existing recipe, validator and runner files match the reviewed run; the signed Megatron and FLA inputs, image 910, workload, private cold caches, allocation limits and child deadlines are unchanged.
At review there were 29 eligible idle `cscs` nodes after exclusions and no other investigation jobs.
Recheck availability and the 16-node cap at submission.
Use 16 exclusive Beverin `csstaff` / `mi300` nodes on `cscs`, with 64 ranks, 48 CPUs per rank, all allocatable memory, `map_ldom:0,1,2,3`, `block:block`, `pmix`, and `disable_rdzv_get`.
The full topology is unavailable inside the agent allocation; Slurm will run outside the agent sandbox with normal host filesystem access and `--uenv-passthrough=ignore`.
Write a new run under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-post-combine-i910bfcf936d3/<new-run-id>/`, using job-owned `/dev/shm/apertus-amd` scratch.
No checkpoint, cache publication, automatic retry, or deadline extension is included.

Exact proposed command after separate approval, with the original guard restored after the one-shot attempt:

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-post-combine-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-post-combine-recompute \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 01:00:00 --cache-mode cold --exclude nid002450,nid002932,nid002966,nid002968 \
  --cache-image --reservation cscs
```

The user approved this exact one-shot placement comparison.
At submission there were 29 eligible idle `cscs` nodes after exclusions and no other investigation jobs.
Job `766731` was submitted once, the guard was restored, and the [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-post-combine-i910bfcf936d3/20261127T142124Z-8a6dbcde/) is retained separately.

###### `766731` outcome: first finite, unskipped 42-layer update

Slurm completed in **17:53** with exit `0:0` and the allocation cleared.
The frozen inputs differed from `766684` only by run ID and the approved exclusion list, and none of the four excluded hosts was allocated.
All **64 ranks** completed gradient finalization and the optimizer step, and the frozen validator passed one finite, unskipped update.
Every rank verified the signed FLA path and reuse of its private node-qualified CK object.
Each local routed layer recorded 128 post-combine replays and 128 delayed projection wgrad drains per rank.
The gradient norm was **2.683361769** on all 64 ranks, and LM loss was **12.707279205** on all 16 final-stage ranks.
Gradient-finalization host spans were **3.29–11.94 s**; cold update host spans were **891.67–891.85 s**, not steady-state throughput.
No HSA queue exception, DeepEP timeout, or HIP OOM was reported in the rank logs.

All 16 PP1 ranks reproduced the fill-exit win with 54 checkpoints armed per rank.
The [offline placement comparison](../../artifacts/experiment-data/runs/chonk-native-fnuz-post-combine-i910bfcf936d3/20261127T142124Z-8a6dbcde/pp1-fill-exit-placement-comparison.json) records **2.947–2.957 GiB/GPU** lower allocated memory versus `766576` and within **9 MiB/GPU** of `766684`.
PP1 absolute backward-window peaks were **64.004–65.244 GiB allocated** and **69.643–76.963 GiB reserved** per GPU.
The no-replay baseline did not isolate this window, so these are not measured backward-peak savings.
This is one accepted full-depth update on the tested placement, not proof that any excluded node was faulty or that results generalize across placements.
The next gate is synchronous distributed `torch_dist` checkpoint/restart, followed by portable cache reuse and the unprofiled warm throughput repeats.
No checkpoint, shared cache generation, or follow-up job was created.

###### Full-layout synchronous `torch_dist` save: exact launch review

Split the checkpoint/restart gate into two independent allocations so a failed save does not launch a restart and the restart can only select the exact accepted checkpoint.
This approval is for the **save only**.
The [guarded save recipe](../chonk-native-fnuz-sync-save-i910bfcf936d3/experiment.toml) adds `--save-interval 1 --ckpt-staging streamed` and a runner-owned `--save` path to `766731`.
The pinned synchronous writer transfers one tensor at a time to pageable CPU memory for serialization instead of preloading the whole shard into pinned memory.
This changes checkpoint staging only; there is no training host offload, async save, extra GPU wait, or retry.
The 42-layer workload, optimizer, native FNUZ, signed Megatron and FLA, image 910, cold private CK artifacts and node exclusions are unchanged.

Require one finite, unskipped update on all 64 ranks followed by exactly one synchronous save at iteration 1 with 4,096 consumed samples.
Require native state-generation receipts for both model chunks, optimizer, scheduler and RNG, and a returned save boundary on every rank.
Check the iteration tracker, backend, shard inventory and all metadata storage extents; hash the sidecars without reading the entire tensor payload on rank zero.
The accepted output must be retained for the next job, which will verify actual restore and a finite, unskipped update 2.
This save check by itself does not establish tensor restoration or numerical equivalence after restart.
No shared compiler-cache publication is in scope.

**209 focused CPU checks passed.**
The signed sources, archives and plan comparison against `766731` were verified.
The checkpoint will be under the new run's `output/checkpoints/` on shared `/ritom` scratch, not in job-local `/dev/shm`.
The quota service's Nov 20 snapshot reported 41.9 TiB used of 272.8 TiB on the user's `/ritom` scratch, with ample room for a checkpoint on the order of a terabyte; this is not a measured checkpoint size.

| Reviewed input | SHA-256 |
|---|---|
| Guarded save `experiment.toml` | `2bb98e587e28128d677771a3a488decbddad09bab583d3ebbaa1f9be7d4b7b1f` |
| `experiments/validation/chonk_fnuz_oom.py` | `04e7fcbb512f36be9fb3c508cc77cec83183d446d725d0831c722c0aae938dc7` |
| Site `config.toml` | `41f3c888536d9c99332087b9d3fb80c5d1cfaa86d299bc0457b1dae998769786` |
| `766731` retained `resolved.json` | `15fa1afabab63f95606e055e32b297279d959d6245e3937c4e03448720dd6a19` |

The exact request is 16 exclusive x86-64 Beverin `csstaff` / `mi300` nodes on `cscs`, four GPU ranks per node, 48 CPUs per rank, all allocatable memory, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, the tested exclusion list and `--uenv-passthrough=ignore`.
Keep the 60-minute allocation, 2,700-second rank child bound and 600-second GPU identity wait.
The full topology and pinned container require Slurm outside the agent sandbox with normal host filesystem access; the submission environment is explicitly allowlisted below.
The runner freezes inputs and records under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-sync-save-i910bfcf936d3/<run-id>/`, with private job scratch under `/dev/shm/apertus-amd`.
At review, 29 eligible `cscs` nodes were idle after exclusions and there were no investigation jobs.
Recheck capacity and the 16-node cap before submission, restore the guard after the one-shot attempt, and report about every three minutes or promptly on failure or completion.

Exact proposed save command after separate approval:

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-sync-save-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-post-combine-recompute \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 01:00:00 --cache-mode cold --exclude nid002450,nid002932,nid002966,nid002968 \
  --cache-image --reservation cscs
```

The user approved this exact save-only launch.
At submission there were 29 eligible idle `cscs` nodes after exclusions and no other investigation jobs.
Job `766741` was submitted once, the guard was restored, and the [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-sync-save-i910bfcf936d3/20261127T144824Z-28413158/) is retained separately.
No restart was submitted.

###### `766741` outcome: update completed, checkpoint plan gather failed

All 64 ranks completed gradient finalization and a finite, unskipped optimizer update, entered the synchronous save, and generated the requested checkpoint state.
Gradient norm was **2.683378935** and LM loss was **12.707298279**.
No rank returned from the save.
Ranks 22 (`nid002930`) and 26 (`nid002934`) reported RCCL/NCCL internal error 3 during the 64-rank checkpoint plan `gather_object` to rank 0.
Their logs show `NET/OFI Couldn't enable endpoint … Invalid resource domain` before the gather returned an error.
This localizes the observed failure to save-plan communication, not tensor serialization or a demonstrated disk-space failure.
The `iter_0000001` directory contained only `common.pt`, with no shards, distributed metadata, or iteration tracker.
The partial output is retained, is not restartable, and must not be selected for load.
Only job `766741` was cancelled, at **18:33**, after both rank errors were recorded.
The launch guard remains in place; no retry or restart was submitted.
Next, inspect the pinned writer's checkpoint planning and finalize collectives for a save-only remedy that leaves the training fabric and tensor path unchanged.

###### Checkpoint-only Gloo metadata: signed handoff

The traceback from `766741` reaches the pinned writer's `save_state_dict_async_plan` at `gather_object(local_plan)`; the writer hadn't reached `prepare_write_data`.
The pinned writer normally passes no process group, which makes the checkpoint planning gather use the default 64-rank RCCL group.
The same wrapper is reused to gather write results and broadcast the save status, so changing only the first gather would leave the second metadata exchange on the original path.
The logs show endpoint enablement failing with `Invalid resource domain`; they do not distinguish endpoint exhaustion from other causes.

Worktree: `/ritom/scratch/cscs/boeschf/megatron/amd-chonk-checkpoint-metadata-gloo`.
Branch: `experiment/amd-chonk-checkpoint-metadata-gloo`.
Sole parent: `2988ed82702cb97eef6e23c1cfa263c69f594d9a`.
Expected tree: `afca813f7f49023396d93c8dbd6c8c8418b32d32`.
Suggested signed subject: `Isolate synchronous torch_dist save metadata on Gloo`.

| Reviewed file | Expected Git blob |
|---|---|
| `megatron/core/dist_checkpointing/strategies/state_dict_saver.py` | `fa200bb87b0b545b073c50483cee5354901fec57` |
| `megatron/core/dist_checkpointing/strategies/torch.py` | `da83fae3edc68a8f5e014781056a3b70ff2d4ec2` |
| `megatron/training/arguments.py` | `f43bb4733c637639dffe62743b189e48942513cc` |
| `megatron/training/checkpointing.py` | `cd8837dbe8dc51bf4b49ed15b311c41c0277c292` |
| `tests/test_utils/python_scripts/qualify_checkpoint_metadata_gloo.py` | `c389ffad48f94605424e5b7ac0052cd1e56b9d21` |

`--ckpt-save-metadata-gloo` defaults off and is restricted to synchronous streamed `torch_dist` saves without cached plans or non-persistent checkpoints.
With it enabled, a temporary world-size Gloo group with a five-minute metadata timeout spans planning and write-result finalization, including a one-element CPU status broadcast.
The existing save barriers, checkpoint sharding, streamed tensor writes, checkpoint format, load path, and all training transports stay unchanged.
There is no runtime patch, offload, fallback or change to the training deadline.

**213 focused CPU checks passed**, including four offline source checks; no unsigned Megatron code was imported or run.
The signed fixture is intended to exercise the real writer with an RCCL default group on multiple nodes, verify both Gloo exchanges and the CPU status broadcast, and load the tiny BF16/FP32 shards and object state bitwise with the unchanged loader.
After signing, verify the exact signer, sole parent, tree, blobs and frozen archive before proposing the separately approved multi-node fixture launch.
A passing fixture would not qualify a 64-rank full checkpoint; that would still require the matched full-depth save and a new, separately approved restart after it passes.
No commit, launch, retry or restart was performed, and the `766741` partial checkpoint remains untouched.

###### Signed Gloo checkpoint writer round-trip: exact launch review

Verified user-signed `3dc64dcdc88860f3ca6bd160e526dd38abc7a561` from the clean dedicated checkout against the pinned signer, sole parent, expected tree and all five reviewed blobs above.
The [retained archive](../../artifacts/experiment-data/sources/3dc64dcdc88860f3ca6bd160e526dd38abc7a561/) matches those blobs; all other regular-file manifest entries match the signed parent.
**220 focused CPU checks passed**; the writer has not run on GPU.

Run the signed fixture on two MI300A nodes with four ranks each.
Require the native streamed writer to gather both save plans and write receipts over the same CPU Gloo group, broadcast save status on CPU, and preserve the default RCCL group.
Require an exact round-trip of the tiny BF16 weight, FP32 optimizer-moment fixture, rank-local object, and iteration via the unchanged loader.
Each rank must report verified source imports and a unique success receipt, and the eight shards and three sidecars must be present.
The Gloo group uses `hsn0`; the fixture keeps the reviewed RCCL/OFI settings for its default process group.
It does not run the model, load FLA, run an optimizer update, or qualify a full-depth restart.
The partial `766741` output is not used.

| Reviewed input | SHA-256 |
|---|---|
| Retained `source.tar` | `4ed58b1db3fee448092739c8c9863e139ee08a56875904bb2626d2328906d620` |
| Retained `manifest.json` | `b533549a0081d8986b086fdbd210dcf3df1c7aebb4f5014c15b2de10d4258d2d` |
| Guarded [experiment declaration](../chonk-ckpt-metadata-gloo-i910bfcf936d3/experiment.toml) | `9588f36511e73bdf7aa33e4083ee5c06d212ee6ae371e077b050fc9bce45131e` |
| [Validator](../validation/checkpoint_metadata_gloo.py) | `412d479ee58e92b2f2152c33d799dd34316428a3c1df2433a5b2da336df7f1ec` |
| Site `config.toml` | `41f3c888536d9c99332087b9d3fb80c5d1cfaa86d299bc0457b1dae998769786` |

Use two new exclusive x86-64 Beverin `csstaff` / `mi300` nodes on `cscs`, four MI300A ranks per node, 48 CPUs per rank, all allocatable memory, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, and the four retained node exclusions.
Keep pinned cached image 910, a 35-minute allocation, a 1,200-second child bound and a 600-second GPU identity wait.
The pinned container and cross-node topology are unavailable inside the agent sandbox and its single-node allocation.
Slurm will execute outside the sandbox with normal host filesystem access and `--uenv-passthrough=ignore`, using the limited submission environment below.
Write the tiny checkpoint under `output/component-checkpoint/` in the new run at `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-ckpt-metadata-gloo-i910bfcf936d3/<run-id>/`, with private cold rank scratch under `/dev/shm/apertus-amd`.
At review there were 16 eligible idle `cscs` nodes after exclusions and no other investigation jobs.
Recheck capacity and the 16-node investigation cap before submission, and restore the one-shot guard after the attempt.
No cache publication, automatic retry, or full-depth save/restart is included in this approval.

Exact proposed command after separate one-shot approval:

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-ckpt-metadata-gloo-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-checkpoint-metadata-gloo \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 00:35:00 --cache-mode cold --exclude nid002450,nid002932,nid002966,nid002968 \
  --cache-image --reservation cscs
```

The user approved this exact component-only launch.
At submission there were 16 eligible idle `cscs` nodes after exclusions and no other investigation jobs.
Job `766749` was submitted once on `nid002920,nid002922`; the [frozen run](../../artifacts/experiment-data/runs/chonk-ckpt-metadata-gloo-i910bfcf936d3/20261127T153445Z-496175db/) matches the signed source, image, validator and reviewed launch settings.
The one-shot guard was restored immediately after submission.

###### `766749` outcome: Gloo plan gather returned; local writer setup failed

All eight image-910 ranks started on the reviewed hosts with 48 bound CPUs per rank and private cold caches.
All eight reached `prepare_write_data` after the observed Gloo `gather_object(local_plan)` returned.
The MCore writer's `multiprocessing.Manager().Queue()` then failed on every rank when the local `SyncManager` tried to bind its Unix socket.
The runner set a 79-byte private `TMPDIR`; image 910's Python adds `/pymp-XXXXXXXX/listener-XXXXXXXX`, giving 111 bytes, beyond Linux's 107-byte pathname limit for this socket.
The rank-side `EOFError` is the consequence of that local server failure, not a Gloo network error.
The same 79-byte `TMPDIR` was present in `766741`, which failed earlier in the RCCL plan gather and never reached writer setup.
No rank reached write-receipt gathering, status broadcast, or reload, and the failed component directory contains only `common.pt`.
Slurm released the allocation after **1:00**; the failed run is retained and is not restartable.

###### Gloo checkpoint writer with shorter private scratch: exact launch review

The only proposed change from `766749` is [the site file](../../config-checkpoint.toml), which moves the job-owned, node-local scratch root from `/dev/shm/apertus-amd` to `/dev/shm/apa`.
Private rank cache layout, job ownership checks, signed Megatron, validator, image, training-free fixture, time bounds, exclusions, and `GLOO_SOCKET_IFNAME=hsn0` are unchanged.
The resulting socket path is 103 bytes for the component and 105 bytes with the current job-ID width and double-digit rank/node IDs.
A local CPU `multiprocessing.Manager` reproduced the original failure and passed queue round-trips at both corrected lengths.
**221 focused CPU checks passed**; no corrected GPU run has been submitted.
The component must still pass both save metadata gathers, CPU status, all-rank imports and exact reload before a full-depth save is reviewed.

The new `config-checkpoint.toml` SHA-256 is `d5c97cb0be9a7a9ab4186eb9d569a7e07a7af3c7bae08e4c18d7448b4ec68877`; all other reviewed input hashes above are unchanged.
The two-node, eight-rank Slurm job still runs outside the sandbox with normal host filesystem access and the same limited submission environment.
The existing one-node agent allocation cannot run the pinned container across two nodes.
Write the fixture to the new run's `output/component-checkpoint/` under the same shared run root, without touching the failed output or publishing a cache.
There were 16 eligible idle `cscs` nodes after exclusions and no other investigation jobs at review; recheck capacity and the 16-node cap before submitting.
Keep the one-shot guard until fresh approval and restore it immediately after the attempt.

Exact proposed command, not yet authorized:

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-ckpt-metadata-gloo-i910bfcf936d3 \
  --site /ritom/scratch/cscs/boeschf/apertus-amd/config-checkpoint.toml \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-checkpoint-metadata-gloo \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 00:35:00 --cache-mode cold --exclude nid002450,nid002932,nid002966,nid002968 \
  --cache-image --reservation cscs
```

The user approved this exact component-only launch with the shorter scratch root.
At submission there were 29 eligible idle `cscs` nodes after exclusions and no other investigation jobs.
Job `766889` was submitted once on `nid002774,nid002776`, and the one-shot guard was restored.
The [frozen run](../../artifacts/experiment-data/runs/chonk-ckpt-metadata-gloo-i910bfcf936d3/20261127T155533Z-6b2a8f08/) differs from the `766749` resolved inputs only in its run ID and the reviewed `/dev/shm/apa` scratch root.

###### `766889` outcome: eight-rank writer round-trip verified offline

All eight signed fixture processes exited successfully on `nid002774,nid002776`.
Each verified both save metadata gathers and the CPU status broadcast on Gloo, the unchanged default RCCL backend, and exact BF16 weight, FP32 optimizer moment, rank-local object and iteration reload through the unchanged loader.
Each rank also verified 172 source imports, and the retained fixture contains eight shards and all three sidecars.

Slurm recorded `FAILED` at **1:01** because the post-run validator required the success marker to occupy a whole line.
On rank 0 the intact marker interrupted an OFI diagnostic, and the remainder of that diagnostic appears on the next line.
The [offline review](../../artifacts/experiment-data/runs/chonk-ckpt-metadata-gloo-i910bfcf936d3/20261127T155533Z-6b2a8f08/offline-roundtrip-review.json) admits that exact interleave while still rejecting duplicates or unrecognized prefixes.
It verified all eight signed receipts against the allocated hosts and recorded hashes of the logs, import receipts and all eleven checkpoint files.
The original Slurm status, validator output and artifacts remain unchanged.
**227 focused CPU checks passed**, including the parser regression tests.

This accepts the two-node writer component evidence, not 64-rank metadata scaling, a training checkpoint, or a fresh restart.
No retry or full-depth job was submitted, and no cache was published.
The next gate is a separately reviewed and approved 16-node synchronous save using the signed Gloo source and shorter private scratch.

###### Full-layout Gloo checkpoint save: exact launch review

The [guarded recipe](../chonk-native-fnuz-sync-save-gloo-i910bfcf936d3/experiment.toml) matches the frozen `766741` workload and placement.
Changes are limited to the signed Gloo source, `--ckpt-save-metadata-gloo`, `GLOO_SOCKET_IFNAME=hsn0`, the shorter private scratch root, and save validation.
Keep the 42-layer workload, batch and optimizer, native FNUZ and P2P, signed FLA backward, image 910, and one verified CK build per node with private rank copies.
Use streamed synchronous `torch_dist` staging and private cold caches; there is no training offload, cache publication, or change to GPU timeouts.

Require one finite, unskipped update on all 64 ranks followed by one returned synchronous save at iteration 1 with 4,096 consumed samples.
Require the model chunks, optimizer, scheduler and RNG state receipts, plus both gathers and the one-element CPU status broadcast on the same world-size Gloo group on every rank.
The save observer checks the existing calls and default RCCL group without adding any collective or GPU wait.
Require the iteration tracker, complete shard inventory, sidecar hashes and in-bounds metadata extents; actual tensor restoration is a separate test.
No previous checkpoint is loaded.

Both clean signed checkouts and retained archives were verified against their pinned signer, parent, tree and reviewed bytes.
The resolved plan was compared to `766741`, and **241 focused CPU checks passed**.

| Reviewed input | SHA-256 |
|---|---|
| Guarded `experiment.toml` | `8efadc5f0707267e32645d603513c637fe25f7888f54281d4cac5e7cd5cbe802` |
| `experiments/validation/chonk_fnuz_oom.py` | `29bdcafac1dce5affe5ab2ae07e615a4101eaf50d368993b0a265fe5d5dfc2c1` |
| `config-checkpoint.toml` | `d5c97cb0be9a7a9ab4186eb9d569a7e07a7af3c7bae08e4c18d7448b4ec68877` |
| `766741` frozen `resolved.json` | `d7e2884c98c1b483cc7454a83c8061e590a9a90742ee06578b4d54904fc104e5` |
| `766889` offline component review | `cdb068424de696c24d944ef16582c2315c338616ddcc887ae4ad034639c24755` |
| Signed Gloo source archive | `4ed58b1db3fee448092739c8c9863e139ee08a56875904bb2626d2328906d620` |
| Signed FLA source archive | `a75422312c4846cf0c43e41c28f9ebf3024b8e2e88de9e67fa27a3efc5efed4a` |

Request 16 exclusive x86-64 Beverin `csstaff` / `mi300` nodes on `cscs`, four MI300A ranks per node, 48 CPUs per rank, all allocatable memory, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, and the four retained exclusions.
Keep the 60-minute allocation, 2,700-second rank child bound, and 600-second GPU identity wait.
The 16-node topology and pinned container cannot run inside the one-node agent sandbox.
Slurm will run outside the sandbox with normal host filesystem access, `--uenv-passthrough=ignore`, and the limited submission environment below.
Retain the new checkpoint under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-sync-save-gloo-i910bfcf936d3/<run-id>/output/checkpoints/`, with private rank caches under `/dev/shm/apa`.
At review 29 eligible reservation nodes were idle after exclusions, with no other investigation jobs.
Recheck capacity and the 16-node investigation cap before submission, restore the guard after the one-shot attempt, and report progress about every three minutes and promptly on failure or completion.
Do not retry, extend deadlines, or submit a restore under this approval.

Exact proposed save-only command, pending explicit approval:

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-sync-save-gloo-i910bfcf936d3 \
  --site /ritom/scratch/cscs/boeschf/apertus-amd/config-checkpoint.toml \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-checkpoint-metadata-gloo \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 01:00:00 --cache-mode cold --exclude nid002450,nid002932,nid002966,nid002968 \
  --cache-image --reservation cscs
```

The user approved this exact save-only command.
At submission 16 eligible `cscs` nodes were idle after exclusions, and no other investigation job was active.
Job `766893` was submitted once and allocated 16 nodes on `cscs`, with none of the four excluded hosts.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-sync-save-gloo-i910bfcf936d3/20261127T161715Z-f0dcc4d0/) matches the reviewed source, FLA member, validator, topology and training inputs.
The one-shot guard was restored, and no restore or other job was submitted.

###### `766893` outcome: CK prewarm path guard rejected the reviewed scratch root

All 64 ranks reached the validator, which rejected their CK prewarm inputs before any CK build, training update, or checkpoint.
The CK guard still required `/dev/shm/apertus-amd`, even though the frozen Gloo recipe and runtime correctly used `/dev/shm/apa` to fit the writer's Unix socket.
Slurm released the allocation after **28 seconds**; the original run, frozen validator, and diagnostics are retained.
No checkpoint directory was created, and this run provides no full-layout Gloo or training evidence.

###### Full-layout Gloo save with corrected CK guard: revised launch review

The only correction is in the Apertus validator: admit `/dev/shm/apa` for the pinned Gloo save profile while retaining the original root for legacy runs and the private rank path checks for both.
No signed source, recipe, site configuration, resource, environment, compiled path, or deadline changed.
The corrected guard and the checkpoint socket budget check passed offline against paths reconstructed from all 64 frozen rank records; **243 focused CPU checks passed**.
The revised validator SHA-256 is `d05c98b2cac700425779e18a66aaf3b6b38293c6a5c411735fa3f12cfaa7ab84`.
The original `766893` resolved inputs have SHA-256 `2dd3d61742abf6f4175b0d6e56d5d14397cc80094d608b0db25d37e77968c270`.
All other reviewed input hashes and the exact command in the preceding launch review are unchanged.
At re-review 16 eligible reservation nodes were idle after exclusions, with no other investigation job active.
The guard remains in place pending fresh explicit approval for one outside-sandbox submission with the revised validator.

The user approved the revised save-only launch.
At submission 16 eligible `cscs` nodes were idle after exclusions, and no other investigation job was active.
Job `766896` was submitted once and received the same 16 eligible hosts as `766893`.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-sync-save-gloo-i910bfcf936d3/20261127T162342Z-34f097e6/) differs from `766893` only in its run ID and validator hash.
The one-shot guard was restored.

###### `766896` outcome: 64-rank Gloo plan gather passed; save did not finalize

All 16 nodes passed CK prewarm and all 64 ranks completed one finite, unskipped 42-layer update, with gradient norm **2.683377743** and LM loss **12.707306862**.
All 64 ranks generated checkpoint state and returned from the Gloo plan gather, passing the boundary that failed on RCCL in `766741`.
No rank entered the write-receipt gather or status broadcast, and no rank returned from the save.
The synchronous writer has an existing default-group barrier between local writes and metadata finalization.
The retained output contains 48 finalized shard files totaling **762,142,911,072 bytes**, 12 temporary shard files totaling **2,447,577,819 bytes**, and `common.pt`.
No distributed metadata or iteration tracker was written, so this output is not restartable.

The unfinished shards correspond to ranks 16–31 on `nid002994,nid002996,nid003000,nid003002`.
Node telemetry recorded minimum available memory between **0 and 707 MB** on those nodes, and samples stalled during the write phase.
Rank 23 on `nid002996` exited with SIGKILL before peer teardown began.
These observations show severe memory pressure, but the retained Slurm and rank logs do not identify the source of SIGKILL or establish that it was an OOM kill.
Only job `766896` was cancelled at **34:00**, after the rank failure and peer teardown started.
The failed outputs are retained, and no retry, restart, or cache publication was performed.

###### Node-local checkpoint writer admission: signed handoff

At the last pre-save sample the four unfinished PP1 nodes had **1.0–5.3 GiB** available, versus **19–74 GiB** on the other nodes.
Their minimum in the first three save minutes was **0–0.67 GiB** available.
Image 910's MSC local file path writes directly to a temporary POSIX file, syncs it, and renames it; the temporary filename is not evidence of a second full-shard memory buffer.
The retained telemetry cannot assign the pressure to staging or writeback, and no kernel OOM record is available.

The opt-in `--ckpt-serialize-node-writers` gates only the synchronous streamed writer's local payload write.
Each node takes a single slot via a job-local lock inode shared by its rank scratch directories, with a bounded acquisition wait and release on failure or process exit.
The gate ends before the existing default-group save barrier and does not cover plan creation, save-side process-manager setup, Gloo metadata, or loading.
The existing checkpoint format, tensors, training memory policy and defaults are unchanged.

The signed fixture will compare four concurrent writers against a one-writer cap on two four-rank nodes.
Each rank writes eight BF16 and eight FP32 items at `3584 × 8960`, about **1.44 GiB payload per rank per arm**, plus object and iteration state.
It holds image, streamed staging and MSC constant, verifies Gloo save stages and exact reload, and records local write intervals, serialization, `fsync`, process memory, node memory, and memory pressure.
The [A/B evidence checker](../validation/checkpoint_writer_slots.py) requires actual four-way overlap in the control and a measured cap of one on both nodes.
The fixture compares incremental writer pressure without starving the nodes with synthetic ballast, so it cannot establish full PP1 headroom by itself.
If the savings are insufficient, the next candidate is byte-bounded checkpoint staging, not a training allocator flush.

Worktree: `/ritom/scratch/cscs/boeschf/megatron/amd-chonk-checkpoint-writer-slots`.
Branch: `experiment/amd-chonk-checkpoint-writer-slots`.
Sole parent: `3dc64dcdc88860f3ca6bd160e526dd38abc7a561`.
Expected tree: `f0ce4362ea23ea8d7e7eb1f8d529c2493bab816e`.
Suggested signed subject: `Serialize streamed checkpoint writers per node`.

| Reviewed path | Git blob |
|---|---|
| `megatron/core/dist_checkpointing/strategies/filesystem_async.py` | `f4b8f44be762a4c0091e52361bcb33e1b49816a7` |
| `megatron/core/dist_checkpointing/strategies/torch.py` | `78941e6720f8dcc0c6057c2789cbc4e6332cef21` |
| `megatron/core/dist_checkpointing/strategies/writer_slot.py` | `fd80e66850a3921395bd39ba038f4adebf9522e0` |
| `megatron/training/arguments.py` | `2843fedce06536b3f4d5d947887a682b4b3d5323` |
| `megatron/training/checkpointing.py` | `82307f8e75d7e3a93da9ccbc681e74a223efb47c` |
| `tests/test_utils/python_scripts/qualify_checkpoint_writer_slots.py` | `d5dfc246e2b8a897112146345863570aaaca8caa` |

**252 focused CPU checks passed**, including AST/compile-only checks of the unsigned Megatron source and CPU checks of the A/B evidence gate.
After user signing, verify the signature, parent, tree, six blobs and archive, then run a local multiprocess lock test from the clean signed source before reviewing an exact two-node command.
No dirty Megatron source was executed and no job was submitted.

###### Signed checkpoint writer A/B: exact launch review

Verified clean user-signed commit `443167846c185f1b277866b925976f594c089198` against the pinned signer, sole parent, proposed tree and all six reviewed blobs.
The retained archive matches those blobs and all other regular-file manifest entries match the signed parent.
The signed CPU helper admitted only one of four competing processes and released the slot after normal return, a writer exception, and SIGKILL.
The CPU test also verified bounded acquisition, stable lock inode and lock-symlink rejection.
**254 focused CPU checks passed**; the signed component has not run on GPU.

The [guarded component](../chonk-ckpt-writer-slots-i910bfcf936d3/experiment.toml) compares four concurrent writers with one per node, keeping MSC, the native synchronous writer, Gloo metadata, and the loader fixed.
It requires both checkpoints, exact all-rank reload, source-import receipts, four-way control overlap and a measured treatment cap of one on each host.
It retains write phase and memory telemetry and about **23 GiB of synthetic tensor payload** across both arms.
There is no model training, FLA override, artificial memory starvation, or full-layout headroom verdict.

| Reviewed input | SHA-256 |
|---|---|
| Signed `source.tar` | `47b2832a9368342fb779d32b747b6718b0f16b3528be4bb3cef0555a94a69094` |
| Signed `manifest.json` | `2bc9af4d411122e8de810c85a1495985576ddf96a3d1071e4542e50596828b2f` |
| Guarded experiment declaration | `9fbd58ce1115b14a623a36c2f640fd9cedaf210439e35a18910f7323f3e0a301` |
| `experiments/validation/checkpoint_writer_slots.py` | `66ad826fd2f9ab1606f3753f973407f85d0fa8f2dca3f5a90eb124834fbc88ca` |
| `config-checkpoint.toml` | `d5c97cb0be9a7a9ab4186eb9d569a7e07a7af3c7bae08e4c18d7448b4ec68877` |

Request two exclusive x86-64 Beverin `csstaff` / `mi300` nodes on `cscs`, four MI300A ranks per node, 48 CPUs per rank, all allocatable memory, and 35 minutes.
Use cached image 910, `GLOO_SOCKET_IFNAME=hsn0`, private cold caches under `/dev/shm/apa`, the four retained exclusions, a 1,200-second child bound and 600-second GPU identity wait.
The one-node agent allocation cannot provide the required cross-node component.
Slurm will run outside the agent sandbox with normal host filesystem access and `--uenv-passthrough=ignore`, with the limited submission environment below.
The new run will retain both checkpoints and the telemetry under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-ckpt-writer-slots-i910bfcf936d3/<run-id>/output/writer-ab/`.
At review there were 29 idle eligible reservation nodes after exclusions and no investigation job active.
Recheck capacity and the 16-node investigation cap before submitting, restore the guard after the one-shot attempt, and do not retry, publish caches, or submit a full layout under this approval.

Exact proposed command, pending separate approval:

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-ckpt-writer-slots-i910bfcf936d3 \
  --site /ritom/scratch/cscs/boeschf/apertus-amd/config-checkpoint.toml \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-checkpoint-writer-slots \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 00:35:00 --cache-mode cold --exclude nid002450,nid002932,nid002966,nid002968 \
  --cache-image --reservation cscs
```

The user approved this exact two-node A/B launch.
At submission there were 29 eligible idle `cscs` nodes after exclusions and no other investigation job was active.
Job `769352` was submitted once on `nid002774,nid002776`, and the one-shot guard was restored.
The [frozen run](../../artifacts/experiment-data/runs/chonk-ckpt-writer-slots-i910bfcf936d3/20261130T085050Z-7e8b3a0f/) matches the reviewed source, image, validator and launch settings.

###### `769352` outcome: optional kernel telemetry stopped the fixture before writing

Both nodes started the signed fixture, but all eight ranks failed in the initial memory snapshot when `/proc/pressure/memory` was absent.
The run ended after **45 seconds** before checkpoint planning or shard writing; only the control directory and empty rank event files were created.
Neither writer concurrency nor GPU round-trip parity was tested.
The run and its frozen inputs were retained, the guard remains restored, and no retry was submitted.

The telemetry-only correction reports PSI as unavailable on `FileNotFoundError` or `PermissionError` while still requiring `/proc/meminfo`, process memory, write lifecycle and exact reload.
It changes only `tests/test_utils/python_scripts/qualify_checkpoint_writer_slots.py`; the signed writer, lock, training path and loader are unchanged.
The unsigned revision was checked by compilation and AST comparison, not executed; **255 focused CPU checks passed**.

Worktree: `/ritom/scratch/cscs/boeschf/megatron/amd-chonk-checkpoint-writer-slots-telemetry`.
Branch: `experiment/amd-chonk-checkpoint-writer-slots-telemetry`.
Sole parent: `443167846c185f1b277866b925976f594c089198`.
Expected tree: `18bd61c7951c957f94280ab48be9f89623265aeb`.
Expected fixture blob: `9a76162a3eeafc4d4d6c2a29bc16a8e5dbecfe3b`.
Suggested signed subject: `Make writer A/B pressure-stall telemetry optional`.
After signing, verify the exact revision and archive and check the optional telemetry path on CPU before presenting a separate two-node launch for approval.

###### Signed writer A/B with optional PSI: exact launch review

Verified the clean user-signed `58e2a1b5105a23ff5ab74acfc5bf446045fdfe64` against the pinned signer, sole parent, tree and reviewed fixture blob.
The retained archive and manifest differ from the parent only at that fixture.
The signed CPU telemetry checks passed with missing, unreadable and available PSI, and the live snapshot retained the required node and process memory counters without PSI.
**255 focused CPU checks passed**; the revised fixture has not run on GPU.

The [guarded recipe](../chonk-ckpt-writer-slots-telemetry-i910bfcf936d3/experiment.toml) matches `769352` except for the signed fixture pin, validator pin and fresh experiment output.
Keep two exclusive Beverin `csstaff` / `mi300` nodes on `cscs`, four MI300A ranks per node, 48 CPUs per rank, all allocatable memory, image 910 and 35 minutes.
Keep `hsn0`, the four exclusions, private cold caches under `/dev/shm/apa`, the 1,200-second child limit and 600-second GPU identity wait.
The existing agent allocation has only one node; Slurm will run the component outside the agent sandbox with normal host filesystem access, `--uenv-passthrough=ignore`, and the limited environment below.
Write both checkpoints and telemetry under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-ckpt-writer-slots-telemetry-i910bfcf936d3/<run-id>/output/writer-ab/`, about 23 GiB of synthetic payload.
The run must establish exact all-rank reload and measured four-versus-one local writer overlap, not full-layout memory headroom.
At review there were 29 eligible idle reservation nodes after exclusions and no other investigation jobs.
Recheck capacity and the 16-node cap before submitting, reinstate the one-shot guard after the attempt, and do not retry or submit any full-layout job under this approval.

| Reviewed input | SHA-256 |
|---|---|
| Signed `source.tar` | `2d832f5feb36f9903ea40d54af7b24f79a947dea46a38e1ddc504d8c4baca61a` |
| Signed `manifest.json` | `075ec12c7bbdf7d78cd539b78c354d916c344963c52aea61eec6521a28630955` |
| Guarded experiment declaration | `63b84b6e00fb853b8a782fe01f5f2cee5f08f5fb7e472a770e85882430a06a77` |
| `experiments/validation/checkpoint_writer_slots.py` | `b5da0a180b10b50008d34b1db92bd755740586ba8bfda1933a041c67b40e1452` |
| `config-checkpoint.toml` | `d5c97cb0be9a7a9ab4186eb9d569a7e07a7af3c7bae08e4c18d7448b4ec68877` |

Exact proposed command, pending separate approval:

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-ckpt-writer-slots-telemetry-i910bfcf936d3 \
  --site /ritom/scratch/cscs/boeschf/apertus-amd/config-checkpoint.toml \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-checkpoint-writer-slots-telemetry \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 00:35:00 --cache-mode cold --exclude nid002450,nid002932,nid002966,nid002968 \
  --cache-image --reservation cscs
```

The user approved this exact component-only launch.
At submission there were 29 eligible idle `cscs` nodes after exclusions and no other investigation job was active.
Job `769395` was submitted once on `nid002774,nid002776`, and the one-shot guard was restored.
The [frozen run](../../artifacts/experiment-data/runs/chonk-ckpt-writer-slots-telemetry-i910bfcf936d3/20261130T090407Z-85f812d8/) matches the reviewed source, image, validator and resources.

###### `769395` outcome: fixture observers hid native writer signatures

All eight ranks recorded PSI as unavailable and reached the control arm's local writer.
The fixture's `_write_item` observer hid the native signature, so the writer omitted the required `serialization_format` argument from image 910's PyTorch API.
The other observer likewise hid the signature used to select the MSC write path, so this attempt did not exercise the intended I/O configuration.
Every control shard was empty, and the later metadata error was secondary to the local write error.
Slurm returned `FAILED` after **1:00** and the allocation cleared.
The one-writer arm was not reached, and no checkpoint, memory comparison, or reload was qualified.
The failed output was retained and no retry was submitted.

The fixture-only correction preserves both native signatures with `functools.wraps`.
The writer, lock, training integration, loader and validation gates are unchanged.
**256 focused CPU checks passed**, including the compile/AST regression test for both signature probes.
No unsigned source was executed.

Worktree: `/ritom/scratch/cscs/boeschf/megatron/amd-chonk-checkpoint-writer-slots-observers`.
Branch: `experiment/amd-chonk-checkpoint-writer-slots-observers`.
Sole parent: `58e2a1b5105a23ff5ab74acfc5bf446045fdfe64`.
Expected tree: `47d45cb33e1cf6d550c3a998ceeb47340488146f`.
Expected `tests/test_utils/python_scripts/qualify_checkpoint_writer_slots.py` blob: `5ab35fe35d20cdb4466b6aa71d78db6cb74d9213`.
Suggested signed subject: `Preserve native writer signatures in checkpoint A/B`.
After user signing, verify the exact revision and archive and check both native signature probes on CPU before presenting a separately approved two-node launch.

###### Signed writer A/B with transparent observers: exact launch review

Verified clean user-signed `201823ff6fe02791f909231dd0bb3d8cf9d0bf75` against the pinned signer, sole parent, tree, and reviewed fixture blob.
The retained source manifest differs from the parent only at that fixture.
The signed observers passed a CPU test with stand-in write bodies carrying the exact image-910 PyTorch and signed MCore writer signatures.
The test verified that both `serialization_format` and `use_msc` reach their targets.
**256 focused CPU checks passed**; this revision has not run on GPU.

The [guarded recipe](../chonk-ckpt-writer-slots-observers-i910bfcf936d3/experiment.toml) matches `769395` except for the signed fixture, validator pin, and fresh experiment output.
Request two exclusive x86-64 Beverin `csstaff` / `mi300` nodes on `cscs`, four MI300A ranks per node, 48 CPUs per rank, all allocatable memory, and 35 minutes.
Keep cached image 910, Gloo on `hsn0`, the four exclusions, private cold caches under `/dev/shm/apa`, a 1,200-second child bound, and a 600-second GPU identity wait.
The one-node agent allocation cannot provide this cross-node component.
Slurm will execute outside the sandbox with normal host filesystem access, `--uenv-passthrough=ignore`, and the limited submission environment below.
Retain about 23 GiB of synthetic payload and the A/B telemetry under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-ckpt-writer-slots-observers-i910bfcf936d3/<run-id>/output/writer-ab/`.
Require measured four-versus-one local write overlap and exact all-rank reload, not a full-layout memory verdict.
At review there were 16 idle eligible reservation nodes after exclusions, and no investigation job was active.
Recheck capacity and the 16-node cap before submitting, restore the guard after the attempt, and do not retry or submit a full-layout job under this approval.

| Reviewed input | SHA-256 |
|---|---|
| Signed `source.tar` | `7d30338ce98cfc1f35a10f4d5c53d47f54dade0adf1d948a6569226531527f17` |
| Signed `manifest.json` | `bc66a8f662493d31d37049e4fb9ceb20af58346d4cc1ec24c76ba6857675884f` |
| Guarded experiment declaration | `047d05177c382d00277df45a5a0d59032fda355bf0676bb78449832a24c44cd7` |
| `experiments/validation/checkpoint_writer_slots.py` | `e1a62c4644b29031b6e660305a76ce06fd05f971156f1e0a68c064af024e7f03` |
| `config-checkpoint.toml` | `d5c97cb0be9a7a9ab4186eb9d569a7e07a7af3c7bae08e4c18d7448b4ec68877` |

Exact proposed command, pending separate approval:

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-ckpt-writer-slots-observers-i910bfcf936d3 \
  --site /ritom/scratch/cscs/boeschf/apertus-amd/config-checkpoint.toml \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-checkpoint-writer-slots-observers \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 00:35:00 --cache-mode cold --exclude nid002450,nid002932,nid002966,nid002968 \
  --cache-image --reservation cscs
```

The user approved this exact component-only launch.
At submission there were 16 eligible idle `cscs` nodes after exclusions and no other investigation job was active.
Job `769428` was submitted once on `nid002774,nid002776`, and the one-shot guard was restored.
The [frozen run](../../artifacts/experiment-data/runs/chonk-ckpt-writer-slots-observers-i910bfcf936d3/20261130T091250Z-f4f9a28d/) matches the reviewed source, image, validator and resources.

###### `769428` outcome: one-writer cap and exact reload passed

Slurm and the validator passed after **1:22**.
Both arms produced eight `torch_dist` shards and all three sidecars, with about **12.33 GB per arm**.
All eight ranks verified exact BF16, FP32, rank-object and iteration reload, both Gloo metadata gathers and CPU status, an unchanged default RCCL group, and signed source imports.
Measured peak writer overlap was **four versus one** on each node.

| Node | Save-window `MemAvailable` drop from arm entry, four → one | Peak `Dirty + Writeback`, four → one |
|---|---:|---:|
| `nid002774` | 3.96–3.97 → 0.13–0.14 GiB | 3.23 → 0.26 GiB |
| `nid002776` | 3.94–3.95 → 0.13 GiB | 3.39 → 0.26 GiB |

The memory drop uses the range of per-rank save-entry observations and the node minimum from the first save entry through the last save return.
The four-writer arm ran first, and the one-writer arm started with about **4.4–5.1 GiB less available memory**, so its absolute minimum was not higher.
Measured save spans were about **19.77 s** and **10.48 s**, respectively; the fixed ordering and single repeat do not establish a save-speed improvement.
PSI was unavailable, as permitted by the fixture.
The [validator output and raw telemetry](../../artifacts/experiment-data/runs/chonk-ckpt-writer-slots-observers-i910bfcf936d3/20261130T091250Z-f4f9a28d/output/) are retained without modification.

This qualifies the writer cap and exact component reload, and supports reduced incremental node memory pressure for this fixture.
It does not establish PP1 save headroom: the component began with **446–451 GiB** available, whereas the failed full layout entered save with **1.0–5.3 GiB** available on PP1.
Before a full-layout retry, assess the headroom needed by writer setup, the largest staged items and filesystem writeback against the retained PP1 measurements.
No full-layout retry, training restore or cache publication was performed.

###### Synchronous in-process writer results: signed handoff

In the retained `766896` telemetry, the tightest PP1 node went from **0.96 GiB** available just before the save to **0.24–0.26 GiB** before its plan gather returned.
Replacing the writer queue cannot recover that earlier memory; it targets the additional process overhead after planning.

The opt-in `--ckpt-sync-local-results` requires `--ckpt-save-metadata-gloo`, which already restricts the path to synchronous streamed `torch_dist`.
Only that opted-in path gives each writing rank a fresh Python `queue.Queue` for write receipts or errors.
The synchronous writer puts its result before returning to the existing RCCL barrier; its finalizer reads the result in the same rank process after the barrier.
The default and asynchronous saves retain the existing multiprocessing queue.
The one-writer cap, streamed tensor copies, MSC, `fsync`, Gloo metadata, checkpoint format, and loader are unchanged.

The candidate adds a `--compare-local-results` component mode to the signed writer fixture.
Both arms use one writer per node and must reload exactly; the local queue arm runs first so it does not inherit the control's process-global manager.
The fixture records writer setup time, node/process memory, and new direct-child RSS when visible; RSS is not unique memory.
A separate tiny injected rank-zero write failure must reach all ranks through the native error path and must not leave distributed metadata or an iteration tracker.
The original component mode and its existing fixture-only safety check are unchanged.

The full-layout [validator](../validation/chonk_fnuz_oom.py) gains measurement-only snapshots at save entry, state generation entry/return, plan-gather return, and writer setup entry/return.
It reports the largest logical checkpoint tensor and largest backing storage per rank without copying or retaining tensors, and does not use memory values to gate the save.
**No full-layout memory floors, memory-dependent aborts, added collectives, or deadlines are introduced.**
The previous runs' frozen validators are unchanged; a future full-layout recipe requires an exact signed source pin and separate launch review.

Worktree: `/ritom/scratch/cscs/boeschf/megatron/amd-chonk-checkpoint-local-results`.
Branch: `experiment/amd-chonk-checkpoint-local-results`.
Sole parent: `201823ff6fe02791f909231dd0bb3d8cf9d0bf75`.
Expected tree: `6770c4312bc15690b8c79206c6044092ca3ac905`.
Suggested signed subject: `Keep synchronous checkpoint writer results in process`.

| Reviewed path | Git blob |
|---|---|
| `megatron/core/dist_checkpointing/strategies/filesystem_async.py` | `57c701173f46362e49a85b204dece0697cc2f15c` |
| `megatron/core/dist_checkpointing/strategies/torch.py` | `8654968a86a98f70e82d78f601cce6eb7fd7fe58` |
| `megatron/training/arguments.py` | `33c36f1347196e4f54727021c7e6b0dbd1313edc` |
| `megatron/training/checkpointing.py` | `001f547350c2be871fcafa2b0d7566063c07bf76` |
| `tests/test_utils/python_scripts/qualify_checkpoint_writer_slots.py` | `d707ccd020007a5669f9521091668e373704e45c` |

**265 focused CPU checks passed**, including source-only checks of the unsigned candidate and runtime checks of the Apertus diagnostics and evidence gate.
After signing, verify the five blobs and retained archive, test the signed local queue on CPU, then present the exact two-node component for approval.
No unsigned Megatron source was executed and no Slurm job was submitted.

###### Signed synchronous result queue A/B: exact launch review

Verified clean user-signed `88028be8e535c4e03108cf700b31c3b9a71a4758` against the pinned signer, sole parent, expected tree and all five reviewed blobs.
The retained archive matches those blobs and all other regular-file manifest entries match the signed parent.
CPU tests of the signed writer methods with stand-ins verified fresh in-process queues, unchanged legacy queue selection, no queue for empty ranks, receipt retrieval, and error handling for failed or incomplete writes.
**266 focused CPU checks passed**; the new queue path has not run on GPU.

The [guarded component](../chonk-ckpt-local-results-i910bfcf936d3/experiment.toml) compares an in-process results queue with the multiprocessing manager while keeping the one-writer cap enabled in both arms.
Require exact all-rank reload, Gloo metadata and an unchanged default RCCL group, plus all-rank propagation of the injected write failure without a completed checkpoint.
Retain writer setup time, memory counters and visible helper-process RSS; helper RSS is not unique memory.
The component does not train the model or establish full-layout memory headroom.
No full-layout memory gate is proposed.

| Reviewed input | SHA-256 |
|---|---|
| Signed `source.tar` | `b2e62063d0cc0b124a66208373d435b11bfb30b4f2fb8fb9998dd47af20b014c` |
| Signed `manifest.json` | `71d3b356ad79812067d969cd9ca78ebee56fd3b63167f4e985eddd8b03025cfc` |
| Guarded experiment declaration | `f8b3905800a3e84809274a0bc3f83cc0eedd3c93956c13b4414c2e4a7d44aa31` |
| `experiments/validation/checkpoint_writer_slots.py` | `30959b378d779dce9db963baf4122cd88228d5f7e8c0bdc140f25b1675b310f9` |
| `config-checkpoint.toml` | `d5c97cb0be9a7a9ab4186eb9d569a7e07a7af3c7bae08e4c18d7448b4ec68877` |

Request two exclusive x86-64 Beverin `csstaff` / `mi300` nodes on `cscs`, four MI300A ranks per node, 48 CPUs per rank, all allocatable memory, and 35 minutes.
Keep cached image 910, `hsn0`, the four retained exclusions, private cold caches under `/dev/shm/apa`, a 1,200-second child bound, and a 600-second GPU identity wait.
The one-node agent allocation cannot provide this cross-node component.
Slurm will run outside the agent sandbox with normal host filesystem access, `--uenv-passthrough=ignore`, and the limited environment below.
Retain about 23 GiB of synthetic tensor payload and telemetry under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-ckpt-local-results-i910bfcf936d3/<run-id>/output/writer-ab/`.
At review there were 13 eligible idle reservation nodes after exclusions and no investigation job active.
Recheck capacity and the 16-node investigation cap, and restore the guard after the one-shot attempt.
No retry, cache publication, or full-layout job is included.

Exact proposed command, pending separate approval:

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-ckpt-local-results-i910bfcf936d3 \
  --site /ritom/scratch/cscs/boeschf/apertus-amd/config-checkpoint.toml \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-checkpoint-local-results \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 00:35:00 --cache-mode cold --exclude nid002450,nid002932,nid002966,nid002968 \
  --cache-image --reservation cscs
```

The user approved this exact component-only launch.
At submission 13 eligible `cscs` nodes were idle after exclusions, with no other investigation job active.
Job `769454` was submitted once on `nid002920,nid002922`, and the one-shot guard was restored.
The [frozen run](../../artifacts/experiment-data/runs/chonk-ckpt-local-results-i910bfcf936d3/20261130T095413Z-d2e81ebf/) matches the reviewed source, validator and launch settings.

###### `769454` outcome: local queue passed and removed manager setup overhead

Slurm and the component validator passed after **1:25**.
Both arms kept one writer per node, produced eight shards and all sidecars, and reloaded exactly on all eight ranks.
Both save metadata gathers and the CPU status used Gloo without replacing the default RCCL group.
The injected rank-zero write failure reached all eight ranks and left seven partial-output shards but no distributed metadata, config sidecar, or iteration tracker.

| Node | Setup-window `MemAvailable` drop, manager → local queue | Rank setup time, manager → local queue |
|---|---:|---:|
| `nid002920` | 2,789 → 39 MiB | 12.44–12.84 s → 0.7–1.7 ms |
| `nid002922` | 2,785 → 0 MiB | 12.51–12.79 s → 0.7–1.7 ms |

Each drop compares the first observed writer-setup entry to the lowest sample through the last observed setup return on that node.
The local arm ran first to avoid inheriting the persistent manager.
The manager arm started two direct child processes per rank, including a manager with about 1.32–1.33 GiB RSS; the local arm started none.
Child RSS includes shared pages and must not be summed as unique node memory.
The [raw receipts and validation](../../artifacts/experiment-data/runs/chonk-ckpt-local-results-i910bfcf936d3/20261130T095413Z-d2e81ebf/output/) are retained.

The component qualifies the queue and native failure path on eight ranks and measures an approximately **2.7 GiB per-node setup-window difference** under fixture conditions.
It does not establish full-layout PP1 headroom or address memory used before writer setup.
Any later full-layout save requires separate approval and will observe memory without adding memory gates.
No full-layout job, restore, or cache publication was performed.

###### Full-layout serialized local-results save: exact launch review

The [guarded recipe](../chonk-native-fnuz-sync-save-local-results-i910bfcf936d3/experiment.toml) matches the frozen `766896` 42-layer workload, topology, environment and time bounds.
Use user-signed Megatron `88028be8e535c4e03108cf700b31c3b9a71a4758`, signed FLA `6c70d55a71e7fb4fca7de990015f6a3046193762`, pinned image 910, private cold caches and the verified per-node CK handoff.
The two checkpoint-only argument additions are `--ckpt-serialize-node-writers` and `--ckpt-sync-local-results`, which passed the component tests.
Keep Gloo save metadata and the existing default-group save barrier, streamed staging, synchronous `torch_dist`, and the native training path.
No prior checkpoint will be loaded, and there is no training offload or cache publication.

Require one finite, unskipped update and an iteration-one save that returns on all 64 ranks.
Verify state, metadata collectives, in-process queue and local lock configuration, tracker, shard inventory, and in-bounds distributed metadata extents.
Save-boundary observations report memory and largest logical item and backing storage; **no measurement is used as a memory gate, and no extra collective or GPU wait is added**.
This is not a restart or throughput run.

Verified both clean signed source checkouts and retained archives, the `769454` component result, the frozen workload comparison, and CK/scratch path checks for all 64 ranks.
**272 focused CPU checks passed.**

| Reviewed input | SHA-256 |
|---|---|
| Guarded experiment declaration | `11c0f65c8bc2e75134cb4ccfaf1ac8c5d1b6778a992d22a16a9fe3d441292bd4` |
| `experiments/validation/chonk_fnuz_oom.py` | `90324730d9a49bfa00040844d48b5fe86c38a9bde98f3cae1d073f33e7da10ed` |
| `config-checkpoint.toml` | `d5c97cb0be9a7a9ab4186eb9d569a7e07a7af3c7bae08e4c18d7448b4ec68877` |
| Signed Megatron `source.tar` | `b2e62063d0cc0b124a66208373d435b11bfb30b4f2fb8fb9998dd47af20b014c` |
| Signed Megatron `manifest.json` | `71d3b356ad79812067d969cd9ca78ebee56fd3b63167f4e985eddd8b03025cfc` |
| Signed FLA `source.tar` | `a75422312c4846cf0c43e41c28f9ebf3024b8e2e88de9e67fa27a3efc5efed4a` |
| Signed FLA `manifest.json` | `6c383647a70e2c6f0b0fc13f14cd5e0ef6e95ca6d3b34d3e7ecdfdf7e1ba6c1b` |
| `766896` frozen `resolved.json` | `adbfd09f2fd71c689168f4f1bb3287b3ee24637b0d0b2128b4a8fb96cac66cec` |
| `769454` component `checks.json` | `4cab62578eccc9a40c775a0c58a2514b7c605dcfd303ebdd7f8e4a2125c2e976` |

Request 16 exclusive x86-64 Beverin `csstaff` / `mi300` nodes on `cscs`, four MI300A ranks per node, 48 CPUs per rank, all allocatable memory, and 60 minutes.
Keep the four exclusions, `hsn0`, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, a 2,700-second child bound, and a 600-second GPU identity wait.
The 16-node topology cannot run in the single-node agent allocation.
Slurm will execute outside the agent sandbox with normal host filesystem access, `--uenv-passthrough=ignore`, and the limited submission environment below.
Write the save beneath `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-native-fnuz-sync-save-local-results-i910bfcf936d3/<run-id>/output/checkpoints/`, with private scratch at `/dev/shm/apa`.
At review there were 29 eligible idle `cscs` nodes and no investigation job active; recheck capacity and the 16-node cap before submitting.
Restore the one-shot guard after the attempt and report about every three minutes, with prompt terminal or failure reporting.
Do not retry, extend deadlines, or launch a restore under this approval.

Exact proposed command, pending approval:

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-sync-save-local-results-i910bfcf936d3 \
  --site /ritom/scratch/cscs/boeschf/apertus-amd/config-checkpoint.toml \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-checkpoint-local-results \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 01:00:00 --cache-mode cold --exclude nid002450,nid002932,nid002966,nid002968 \
  --cache-image --reservation cscs
```

The user approved this exact save-only launch.
At submission, 29 eligible `cscs` nodes were idle after exclusions and no other investigation job was active.
Job `769488` was submitted once on 16 eligible `cscs` nodes and the one-shot guard was restored.
The [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-sync-save-local-results-i910bfcf936d3/20261130T101641Z-22a30940/) matches the reviewed Megatron, FLA, validator, workload and topology.

###### `769488` observations: finite update, pre-plan save failure

All 64 ranks recorded `update_exit` after the frozen validator's finite, unskipped-update check (**grad norm 2.683389425, LM loss 12.707297325**).
All ranks recorded checkpoint state-generation return by `10:34:12 UTC`.
Rank 0 produced a 35,309-byte `common.pt` at `10:34:15.559 UTC`, so it reached the common-state write after save preprocessing.
At `37:33` elapsed RCCL watchdogs reported timeouts in two existing fully parallel save metadata collectives, both before creation of the save-only Gloo group.
Ranks 16–19 timed out in `determine_main_replica_uniform_distribution` (`exchange_utils.py:214`, PP1 DP-with-CP group, sequence 8), exchanging metadata for main-replica assignment.
Ranks 0–15 had advanced to `determine_global_metadata` (`validation.py:484`, default world group, sequence 55), gathering metadata for validation of the resulting assignment.
Both stacks stopped at the one-element size all-gather inside `all_gather_object`, before the corresponding object payload exchange.
These are confirmed collective timeout locations, not evidence that RCCL, OFI, or any one rank caused the underlying stall.
No rank reported Gloo plan-gather entry or writer setup, and no temporary or final shard, distributed metadata, or iteration tracker existed when the watchdogs fired.
Neither the writer cap nor the local result queue was exercised at full layout.
Rank 19 on `nid002928` was the first recorded child failure (`SIGKILL` at `10:55:57.385 UTC`), about 105 seconds after the first PP1 watchdog report.
The other 59 supervisors outside `nid002930` recorded peer-failure teardown; the four supervisors on `nid002930` did not record a terminal sample.
Rank 0 finalized `result.json` as failed at about `55:00` elapsed, recording the 60 available rank results and a collection deadline for the missing ranks 20–23.
At step teardown Slurm reported **one OOM-kill event** and classified tasks 16–19 on `nid002928` as `Out Of Memory`, consistent with the late rank-19 SIGKILL there.
The Slurm message does not identify the OOM victim by PID or establish an earlier OOM kill on `nid002930`.
Slurm accounted the job as `FAILED` after `55:30` (exit `1:0`).
The launcher force-terminated step `769488.0`, reporting tasks 20–23 as `Killed` and CXI service-destroy errors during teardown, not at save entry.
The retained checkpoint tree contains only `progress.txt` and `iter_0000001/common.pt`; it is not restartable.
The retained `result.json` SHA-256 is `572e2e66f3ace45493234a021e758d1f0960fc09191c3ea9208d1d737568d637` and `common.pt` SHA-256 is `d5855dcbed724b4645c1061c90791101dd32230de6ff1d61544cd11f778e0099`.
No retry, restore, or deadline extension was performed.

| PP1 node (ranks) | Save-entry `MemAvailable` | State-generation return |
|---|---:|---:|
| `nid002928` (16–19) | 6.671 GiB | 6.645 GiB |
| `nid002930` (20–23) | 0.136 GiB | 0.123 GiB |
| `nid002934` (24–27) | 1.680 GiB | 1.600 GiB |
| `nid002956` (28–31) | 2.537 GiB | 2.451 GiB |

The last node-lead sample on `nid002930` reported `MemAvailable=0 kB` at `10:34:12.264 UTC`, with no visible cgroup counters.
All four supervisors on that node stopped emitting host samples near that time while the other PP1 nodes continued sampling.
The main loss of headroom preceded the checkpoint: on `nid002930`, adjacent samples during the final backward calls show **20.48 → 10.13 → 0.875 GiB** available at `10:33:46.464`, `10:33:51.557`, and `10:33:56.858 UTC`, before gradient finalization.
Over the same tail, all four PP1 leads show rising GPU allocator reservations while live allocations fall; rank 20 went from **68.13 → 73.56 GiB** reserved and **60.92 → 29.40 GiB** allocated between calls 252 and 265.
That timing identifies a region to investigate, but the counters do not attribute the full node availability drop to GPU reservations, host allocations, or reclaim.
This establishes severe pressure and a telemetry gap, not a kernel OOM kill, transport fault, or a failed node.
For CSCS triage, request kernel and Slurmd evidence for `nid002930` from `10:33:45 UTC` onward on 2026-11-30, including allocator/reclaim stalls, OOM or hung-task reports, and any relevant process exit records for Slurm job `769488`.

###### Checkpoint-free full-layout timing screen: exact launch review

The user deferred checkpoint work and requested performance measurements with writing disabled.
The [guarded timing screen](../chonk-native-fnuz-timing-screen-i910bfcf936d3/experiment.toml) changes the accepted `766731` workload from one to four updates and keeps its architecture, batch, optimizer, learning-rate schedule, native FNUZ, replay, native P2P, delayed wgrad, and overlap flags.
It starts fresh with no `--save`, `--load`, or checkpoint output path, and does not publish a compiler cache.
Keep the signed source, signed FLA backward, and one verified CK build per node with rank-private copies.
Remove the compile trace selector and omit the one-update schedule/allocator instrumentation and host-memory telemetry; retain native per-update logging, a host-only check for skipped/rerun updates, and startup/terminal import and CK evidence.
No memory gate, profiler, additional training collective, or GPU wait is introduced.

No retained generation among the 24 inspected cache manifests matches the signed training archive.
This is a cold-start screen: update 1 is startup-affected, and updates 2–4 are within-run timings, not an estimate certified by portable warm-cache reuse.
Retain all four per-update times and tokens/s/GPU, including slow samples, and use the screen to set a future 60-update budget rather than extrapolating from the single 892.9-second cold update alone.
The steady-state gate remains two unprofiled warm-cache 60-update repeats with windows 11–26 and 45–60.

Reverified both clean signed checkouts, their sole parents, trees and reviewed blobs, and the archive/manifest checksums.
**289 focused CPU checks passed**; the actual serialized runtime profile, no-save argv, all 64 CK scratch paths, and the native log parser against `766731` were verified.

| Reviewed input | SHA-256 |
|---|---|
| Guarded experiment declaration | `e3db77e571c245df29b8371f12b7fc4a5748ab2e51c276aeb4bef71f6993f6e0` |
| `experiments/validation/chonk_fnuz_oom.py` | `190defb26a724c0c82e2b14bc35a0696b90836645180106aaf7dfbac672a3088` |
| `config.toml` | `41f3c888536d9c99332087b9d3fb80c5d1cfaa86d299bc0457b1dae998769786` |
| Megatron archive and manifest | `d6ddcfaa036b6be5d0ca3dd691e20d83cc7061b252f31614f3605ffc86563348` / `6b8165598bf892c22ea847d7e8b08e3ada3cc53b23bfb71b06b4d3e238bb5090` |
| FLA archive and manifest | `a75422312c4846cf0c43e41c28f9ebf3024b8e2e88de9e67fa27a3efc5efed4a` / `6c383647a70e2c6f0b0fc13f14cd5e0ef6e95ca6d3b34d3e7ecdfdf7e1ba6c1b` |

Request 16 exclusive x86-64 Beverin `csstaff` / `mi300` nodes on `cscs` for 60 minutes, with four MI300A ranks per node, 48 CPUs per rank, all allocatable memory, the four retained exclusions, and the unchanged 2,700-second child and 600-second GPU identity bounds.
Slurm must execute outside the agent sandbox with normal host filesystem access because the agent does not have 16 nodes; keep `--uenv-passthrough=ignore`, cached image 910, and the explicit launch environment below.
Keep logs and frozen inputs under `artifacts/experiment-data/runs/chonk-native-fnuz-timing-screen-i910bfcf936d3/<run-id>/`, with private scratch under `/dev/shm/apertus-amd`.
At review there were 16 eligible idle `cscs` nodes and no active investigation allocation; recheck capacity and the 16-node cap immediately before submission.
This review is for one submission only, pending exact approval, with no retry, restore, cache publication, or time extension.

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-timing-screen-i910bfcf936d3 \
  --site /ritom/scratch/cscs/boeschf/apertus-amd/config.toml \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-post-combine-recompute \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 01:00:00 --cache-mode cold --exclude nid002450,nid002932,nid002966,nid002968 \
  --cache-image --reservation cscs
```

The user approved the exact timing-only command above.
The live recheck found 16 eligible idle `cscs` nodes and no active investigation allocation.
Job `769742` was submitted once, began running on 16 eligible nodes, and the launch guard was restored.
The [frozen timing run](../../artifacts/experiment-data/runs/chonk-native-fnuz-timing-screen-i910bfcf936d3/20261130T125129Z-91cff115/) matches the reviewed checkpoint-free profile, validator and FLA backward bytes.

###### `769742` outcome: cold timing sample only

Megatron logged update 1 at **897.3427 s, 292.13 tokens/s/GPU**, with zero skipped or NaN iterations.
During update 2, ranks 48, 50, 51, 60, 61, and 62 reported HSA queue exceptions on `nid003024` and `nid003034`.
The supervisor later recorded rank 51 exiting with `SIGKILL`; these observations identify neither the first faulting operation nor the cause of the signal.
At cancellation, 56 ranks had reported teardown completion; PP1 ranks 20–27 had not.
The user requested cancellation, and Slurm recorded `CANCELLED` at **35:58** elapsed.
The raw logs were retained; no checkpoint directory, cache publication, or update 2–4 timing was produced.
This does not establish steady-state throughput.

###### Checkpoint-free portable cache seed: exact launch review

Keep the `769742` 64-rank training recipe, signed source and FLA, image, transport and instrumentation, but run **one** fresh update so cache capture is not contingent on passing the failed second-update boundary.
The [guarded cache seed](../chonk-native-fnuz-cache-seed-i910bfcf936d3/experiment.toml) uses the new bounded `cache_probe` procedure, with no `--save`, `--load`, or profiling.
Retain one verified CK build per node and rank-private copies.
The validator requires all 64 update, source import, FLA and CK receipts, a finite unskipped native sample, and no checkpoint output.

Only after all training process groups have exited may ranks capture portable artifacts.
Require all rank contributions and at least one complete Triton object, then publish after validation using the existing locked, whole-object, immutable generation publisher.
The reviewed GPU identity gives cache namespace `16a219efa81d559519be5b0e1fd51a706195dfe0be7a3d8c09c965a36a87d516` under `artifacts/experiment-data/cache/`, which was absent at review.
No failed or cancelled run is a source of artifacts.
The bundle includes supported Triton groups, AITER modules and dataset helpers, not arbitrary Inductor, CK or autotuning state.
A later four-update run must pin the verified generation explicitly, validate all 64 private restorations, mount the cache read-only and not fall back to cold; it still rebuilds the separately qualified CK object per node and may compile missing specializations.
A successful warm run tests for recurrence under that start condition; it does not establish a cause for the earlier HSA exceptions or qualify the two 60-update throughput repeats.

Reverified both clean signed checkouts, their sole parents, trees, reviewed blobs and retained archives.
The frozen workload comparison and all 64 CK paths passed, as did **273 focused CPU checks**.
The broader suite did not finish within the local test budget and exposed an older launch fixture that does not supply the manifest required by the existing runner.

| Reviewed input | SHA-256 |
|---|---|
| Guarded seed declaration | `73f61bf7430cc02326619669d162c143369406e9f21dcc57446fd6f5a161d855` |
| Timing/seed validator | `c45ec6404fdfc57d20720754e4a3416c71909f4353a901acc0c39f7d11d426d9` |
| `config.toml` | `41f3c888536d9c99332087b9d3fb80c5d1cfaa86d299bc0457b1dae998769786` |
| `src/apertus_amd/cache.py` | `3978f55c1bba989de1be37922be6483aac5123de0e8b79cf0ccc116d36216fbe` |
| `src/apertus_amd/config.py` | `1408ff378d78494f57f2ae8d75b0838c6c6f011748ede6412aa6e55fe2d44395` |
| `src/apertus_amd/cli.py` | `0d374c0c8b441c7ef30233801c9f9bd16628c94971371c80e953a5ff404530c1` |
| `src/apertus_amd/runs.py` | `4fda3530187ca75ec6c5c93059b6fc8de5b274a3ea673d7eebadd05ede4f7b18` |
| `src/apertus_amd/runtime.py` | `fb25e953b6fcfeb005a339cc530bef5fa7a7c167b6875762895166e425b4ec81` |

Request 16 exclusive x86-64 Beverin `csstaff` / `mi300` nodes on `cscs`, all allocatable memory, 4 ranks/node, 48 CPUs/rank and 60 minutes, with the four retained exclusions and the existing 2,700-second training-child and 600-second GPU identity bounds.
The agent lacks this topology, so Slurm executes outside the agent sandbox with normal host filesystem access, `--uenv-passthrough=ignore`, cached image 910 and the allowlisted environment below.
Use private scratch `/dev/shm/apertus-amd` and retain inputs, publication evidence and logs under `artifacts/experiment-data/runs/chonk-native-fnuz-cache-seed-i910bfcf936d3/<run-id>/`.
There were 29 eligible idle nodes after exclusions and no investigation allocation in use at review; recheck before submission.
The exact approval below is for one cold seed with cache publication only, not a retry, warm run, or checkpoint.

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-cache-seed-i910bfcf936d3 \
  --site /ritom/scratch/cscs/boeschf/apertus-amd/config.toml \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-post-combine-recompute \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 01:00:00 --cache-mode cold --exclude nid002450,nid002932,nid002966,nid002968 \
  --cache-image --reservation cscs
```

The user approved this exact seed-only command, including portable compiler-cache publication.
The live recheck found 29 eligible idle nodes and no active investigation allocation.
Job `769788` was submitted once on 16 eligible nodes, and the one-shot guard was restored.
The [frozen seed run](../../artifacts/experiment-data/runs/chonk-native-fnuz-cache-seed-i910bfcf936d3/20261130T134656Z-82b00dd8/) matches the reviewed no-checkpoint profile and tooling.

###### `769788` outcome and warm cache screen launch review

Slurm completed `769788` at **18:16**, with all 64 rank receipts and validation passing.
The cold update took **886.4765 s**, at **295.71 tokens/s/GPU**, with no skips or NaNs and no checkpoint output.
The publisher merged whole objects and recorded 5,684 differing contributions, which counts collisions across rank contributions, not invalid objects.
The verified generation contains 420 Triton objects, one AITER module and two dataset helpers in a 99,491,840-byte archive.

| Retained item | Identity |
|---|---|
| Namespace | `16a219efa81d559519be5b0e1fd51a706195dfe0be7a3d8c09c965a36a87d516` |
| Exact immutable generation | `dafb8f2fc57cda767df3109ab230e37b549c09895f7eb78b67d3441a36e27b36` |
| Payload SHA-256 | `b3844c4ef3445b5ce8393626b684e53ecc7f45eafc2a2ba55c4340e368edf44a` |
| Manifest SHA-256 | `51103126248f43864f385c112cc2c77584125812d36e92c476370a6a97004cff` |
| Seed `result.json` SHA-256 | `bcbaab2985002e3d176292f1363d99ac3dc5859084b21d88f64ed7f153b7329e` |
| Guarded warm declaration SHA-256 | `5bb804cd00de290c18f90d6915242134e964632d3eeb55e660d12827b96fdfc0` |

The [guarded warm recipe](../chonk-native-fnuz-cache-warm-i910bfcf936d3/experiment.toml) matches the seed's signed pins, runtime tooling, environment and geometry, with four updates and the exact verified generation as the only runtime input changes.
Offline staging and private hydration verified artifact hashes and relocated group paths without changing the published generation.
The warm run must verify hydration on all 64 ranks and has no cold fallback, new publication, checkpoint I/O or profiling.
Hydration does not prove that every compiled object is reused, and missing specializations may still compile.
Compare all four native timing samples with the earlier cold screen and report whether the update-2 failure recurs, without treating one run as a causal test or throughput qualification.

Request the same 16 exclusive `cscs` nodes, 60-minute allocation and 2,700-second training-child bound, with private scratch under `/dev/shm/apertus-amd`.
The agent lacks this topology, so the launch runs outside the agent sandbox with normal host filesystem access and the explicit environment below.
The cache mount is read-only and logs and receipts go under `artifacts/experiment-data/runs/chonk-native-fnuz-cache-warm-i910bfcf936d3/<run-id>/`.
At review there were 29 eligible idle nodes and no active investigation allocation.
Require exact separate approval and recheck before submitting once.

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-cache-warm-i910bfcf936d3 \
  --site /ritom/scratch/cscs/boeschf/apertus-amd/config.toml \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-post-combine-recompute \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 01:00:00 --cache-mode warm \
  --cache-generation dafb8f2fc57cda767df3109ab230e37b549c09895f7eb78b67d3441a36e27b36 \
  --exclude nid002450,nid002932,nid002966,nid002968 --cache-image --reservation cscs
```

The user approved this exact warm-only command, with no checkpoint or cache publication.
The live recheck found 29 eligible idle reservation nodes and no active investigation allocation.
Job `769842` was submitted once on the same 16 hosts as the seed, and the one-shot guard was restored.
The [frozen warm run](../../artifacts/experiment-data/runs/chonk-native-fnuz-cache-warm-i910bfcf936d3/20261130T142301Z-c9f191cb/) matches the reviewed tooling, generation and read-only cache mount.

###### `769842` outcome: hydration passed, no completed warm-start update

All 64 ranks independently verified private hydration of the exact generation (3,363 files, 420 Triton objects and 95,644,433 logical bytes per rank), and all 16 nodes passed CK prewarm.
No update timing or terminal training validation receipt was recorded.
Watchdogs on 48 ranks reported a one-element RCCL all-reduce timeout in the optimizer-success agreement (`logical_and_across_model_parallel_group`, `training.py:2182`) at `14:53:15 UTC`, roughly 20 minutes after entering the collective.
Rank 33 aborted after its watchdog fired; this was the first direct child failure recorded by the runner, not evidence of the first fault.
Slurm reported `769842.0` as `OUT_OF_MEMORY`, naming `nid002926` (tasks 12–15) at teardown, and the batch job ended `FAILED` at **33:06**.
The Slurm messages do not establish the exact OOM victim or timestamp, the cause of the earlier stall, or whether warm hydration contributed.
No HSA queue exception was recorded, and the run never reached the earlier cold run's update-2 boundary.
No checkpoint or cache publication occurred; the generation manifest, archive, completion marker and `CURRENT` pointer were verified unchanged.
The retained failed `result.json` SHA-256 is `763d95ff2ee68ee8705afe89c965d07f50228d6a563f8a8afba773c0b5979eae`.
For CSCS triage, request kernel and Slurmd evidence for `nid002926` from `14:33 UTC` through `14:56 UTC` on 2026-11-30 to locate the OOM incident relative to the optimizer stall.

###### Warm cache repeat excluding `nid002926`: exact launch review

At the user's request, repeat `769842` once with `nid002926` added to the four existing exclusions.
This is a placement comparison, not a claim that `nid002926` is faulty.
Keep the same four updates, signed workload, image, tooling, pinned read-only generation, `cscs` placement policy, and deadlines, with no checkpoint I/O, profiling, cold fallback, or publication.
The validator adds only the exact warm-repeat resource digest; its SHA-256 is `089963bc6f0a958acfce5db6d6d3a905cbc451b3fde5f76759535dda6a357b8a`.
The recipe, runtime tooling, and generation bytes match `769842`, and **274 focused CPU checks passed**.
At review there were 28 eligible idle `cscs` nodes after exclusions and no active investigation allocation.
Recheck capacity and the 16-node cap before submitting once.
The launch runs outside the agent sandbox with normal host filesystem access, requests 16 exclusive nodes for 60 minutes, and requires separate exact approval.
Retain outputs in a fresh run directory of the warm experiment and leave the earlier attempts and generation unchanged.

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-cache-warm-i910bfcf936d3 \
  --site /ritom/scratch/cscs/boeschf/apertus-amd/config.toml \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-post-combine-recompute \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 01:00:00 --cache-mode warm \
  --cache-generation dafb8f2fc57cda767df3109ab230e37b549c09895f7eb78b67d3441a36e27b36 \
  --exclude nid002450,nid002926,nid002932,nid002966,nid002968 --cache-image --reservation cscs
```

The user approved this exact exclusion-only repeat.
The live recheck found 28 eligible idle nodes and no active investigation allocation.
Job `769865` was submitted once on 16 eligible nodes, with none of the five exclusions, and the one-shot guard was restored.
The [frozen repeat](../../artifacts/experiment-data/runs/chonk-native-fnuz-cache-warm-i910bfcf936d3/20261130T154408Z-2919707a/) matches the reviewed workload, tooling and read-only generation.

###### `769865` outcome: update-2 HSA exceptions recur after warm start

All 64 ranks verified hydration of the exact seed generation, and all 16 nodes passed CK prewarm.
Update 1 logged **464.4711 s, 564.39 tokens/s/GPU**, with zero skipped or NaN iterations.
The cold seed logged **886.4765 s, 295.71 tokens/s/GPU**, but the runs used different placements, and the warm repeat still logged Dynamo recompiles.
No update-2 timing was recorded.
The first warm-repeat HSA warnings were the last lines in nine PP3 logs on `nid002994` (ranks 52, 53, 55), `nid002996` (56, 57, 58), and `nid003000` (60, 62, 63).
Those files' modification times fall within **224.16–224.23 s** of the logged update-1 completion.
In the cold `769742` run, the first six PP3 warning logs on `nid003024` and `nid003034` ended within **222.04–222.10 s** of update-1 completion.
The early warning hosts are disjoint; `nid003000` also had later PP1 warnings in the cold run, after peer teardown had begun.
These times locate the host reports, not the first faulting GPU operation or the exact schedule boundary.
Rank 56 on `nid002996` was the first direct failure recorded by the warm-repeat supervisor (`SIGKILL`, around `15:58:48 UTC`), after the HSA warning wave.
Slurm accounted `769865` as `CANCELLED` at **25:00** after the user's stop request, with no OOM report in the retained launcher or Slurm logs.
No checkpoint or cache publication occurred, and the archive, manifest, completion marker and `CURRENT` pointer were unchanged.
No further job was submitted.

The cold-to-warm recurrence rules out a cold start as a prerequisite for this symptom; it does not isolate a kernel, allocator, or hardware cause.
Request CSCS kernel/AMDGPU and Slurmd records around **13:12:48–13:13:49 UTC** for the cold PP3 hosts and **15:58:15–15:58:48 UTC** for the warm PP3 hosts on 2026-11-30.
Ask for the first queue/VM fault, process ID, fault address or reset status where available, and for cgroup OOM and GPU dump activity, so the warning, dump, and kill can be ordered independently.
Prior job `764998` attributed a late `/dev/shm` surge to GPU dumps after an earlier loss of progress, but neither timing run sampled scratch inventory before its failure.
Do not use that earlier dump evidence to attribute the current `SIGKILL`.

For a separately reviewed diagnostic, keep the checkpoint-free recipe, pinned warm generation and all lifetime protections, but stop after two updates.
Record iteration-indexed pipeline fill/drain and gradient-finalization boundaries, plus optimizer entry and return, on every rank.
On selected PP1 and PP3 ranks, use bounded markers for native reverse dispatch/combine, delayed wgrad, and resident-weight version transitions; correlate them with host/cgroup and scratch telemetry from the existing supervisors.
Use existing stream ordering, with no added GPU waits, allocator flush, or headroom gate; publish neither cache nor checkpoint and do not count the run as a throughput sample.
This targets the missing schedule evidence in the `~222–224 s` update-2 window rather than simply excluding more nodes.

###### Two-update warm trace with user-space memory telemetry: exact launch review

The [guarded diagnostic](../chonk-native-fnuz-update2-trace-i910bfcf936d3/experiment.toml) matches `769865` on signed source, image, training geometry, environment, warm cache identity, placement policy and exclusions.
It stops after two updates and uses host-side tracing and independent supervisor telemetry, without access to `dmesg` or Slurmd.
All 64 ranks write timestamped entry and return markers for each combined schedule call, gradient finalization, grad-norm preparation, the optimizer and optimizer-success agreement.
Selected PP1 and PP3 ranks (16, 20, 24, 28, 48, 52, 56, 60, 63) add bounded update-2 host markers for reverse dispatch/combine, expert delayed wgrad and resident forward with cached weight-version state.
Detailed markers cover calls 1–16, every 32nd call, and calls from 240 onward, with a per-rank record cap; missing return markers are not GPU completion evidence.
Allocator readings are host-side statistics only; no GPU waits, events, allocator flushes, extra collectives, lifetime edits or memory gates are added.
The supervisor samples process memory, node `MemAvailable`, visible cgroup OOM counters, PSI and reclaim counters if readable, and the job-owned scratch inventory including dump-file block metadata.
Do not read core contents or change dump policy, and report missing counters as unavailable.
Correlate timestamps, ranks, and PIDs before drawing conclusions; this diagnostic is not a throughput measurement.

Use the same verified read-only cache generation, independent private hydration and per-node CK prewarm.
There is no cold fallback, cache publication, checkpoint I/O, or new source commit.
Outputs are under `artifacts/experiment-data/runs/chonk-native-fnuz-update2-trace-i910bfcf936d3/<run-id>/`, with private scratch under `/dev/shm/apertus-amd`.
Both clean signed checkouts, sole parents, reviewed blobs, archives and the pinned cache were verified; **277 focused CPU checks passed**.

| Reviewed input | SHA-256 |
|---|---|
| Guarded diagnostic declaration | `5104ade2a817d5fda659cade3dc31af50f4aded44ae47c2b0d47a21b9e54e8b5` |
| `experiments/validation/chonk_fnuz_oom.py` | `33c6be6e2f5ec6908c00be0773edc1298f64ed1908d37e777ce199d8ff1bfc1b` |
| `src/apertus_amd/config.py` | `2ee0a6db460f9d1740ad0a7a8265b367f9b4d483ee91814f4ec4b316fcfb72d6` |
| `src/apertus_amd/memory_telemetry.py` | `ec2fe59a25bf762dfedb23ca9a10949ff7a907734cb58da358dd14bca4a34615` |
| `config.toml` | `41f3c888536d9c99332087b9d3fb80c5d1cfaa86d299bc0457b1dae998769786` |

Request 16 exclusive x86-64 Beverin `csstaff` / `mi300` nodes on `cscs` for 60 minutes, with four MI300A ranks/node, 48 CPUs/rank and all allocatable memory.
Keep `block:block`, `pmix`, `disable_rdzv_get`, the 2,700-second child bound and 600-second GPU identity bound.
The topology is unavailable inside the agent sandbox, so this launch executes outside it with normal host filesystem access, using `--uenv-passthrough=ignore`, cached image 910 and the allowlisted environment below.
At review there were **zero eligible idle `cscs` nodes**.
Do not queue or switch placement automatically; recheck that at least 16 eligible nodes are idle and the investigation cap is clear before any separately approved submission.

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-update2-trace-i910bfcf936d3 \
  --site /ritom/scratch/cscs/boeschf/apertus-amd/config.toml \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-post-combine-recompute \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 01:00:00 --cache-mode warm \
  --cache-generation dafb8f2fc57cda767df3109ab230e37b549c09895f7eb78b67d3441a36e27b36 \
  --exclude nid002450,nid002926,nid002932,nid002966,nid002968 --cache-image --reservation cscs
```

The user approved one submission of this exact command once at least 16 eligible `cscs` nodes are idle.
The post-approval capacity check at `16:36 UTC` on 2026-11-30 found zero eligible idle nodes; the two 16-node reservation jobs had scheduled end times around `19:26 UTC`, subject to change.
No job was submitted or queued, no background watcher was started, and the launch guard remains in place.
The user subsequently approved queueing the same exact command without waiting for idle capacity.
The `16:41 UTC` recheck found zero eligible idle nodes and no other active or submitted investigation allocation.
Job `770021` was submitted once and was `PENDING (Resources)` for 16 exclusive `cscs` nodes, with no estimated start time.
The [frozen diagnostic](../../artifacts/experiment-data/runs/chonk-native-fnuz-update2-trace-i910bfcf936d3/20261130T164159Z-02177d19/) matches the reviewed telemetry, pinned read-only warm generation, signed sources and tooling; the one-shot guard was restored.

###### `770021` outcome: trace wrapper failed before the first training step

Slurm ran `770021` on 16 eligible hosts on November 30 and accounted it as `FAILED` after **2:40**.
All 64 ranks verified hydration of the pinned generation, all 16 CK prewarms passed, and all 64 supervisors retained startup memory telemetry.
All 64 rank logs report `AttributeError: 'OptimizerParamScheduler' object has no attribute 'finalize_model_grads_func'`.
The Apertus wrapper at frozen `validation.py:4228` passes `args[4]` to the trace, but the signed Megatron signature at `training.py:1977` puts the scheduler at position 4 and the model config at position 5, both zero-based.
All 64 progress files are empty because hook installation failed before the first update-entry marker.
This is a trace-wrapper error, not a replay of the update-2 HSA failure or evidence of an OOM.
The failed `result.json` SHA-256 is `f60e421fa4ff67f8f10c3bbfd7acaf0d31b4ad67e6eabb8c21c73e771e1cec86`.
The cache generation and `CURRENT` pointer remain unchanged, and no checkpoint or retry was submitted.
A follow-up should bind the trace to the named `config` parameter and CPU-test the integrated wrapper with the pinned `train_step` call shape before a fresh launch review.

###### Matched update-2 trace: corrected control launch review

The [original-layout control](../chonk-native-fnuz-update2-trace-i910bfcf936d3/experiment.toml) and [rebalanced arm](../chonk-native-fnuz-update2-rebalance-i910bfcf936d3/experiment.toml) share the corrected trace, warm generation, and exact host list from `769865` and `770021`.
The wrapper binds the signed `train_step` signature by name and passes its `config` to the tracer, not the optimizer scheduler.
The CPU regression exercises the retained archive's actual signature and call site with a stand-in body, and also exercises keyword arguments.
Both arms have two updates; the only differing training argument is `--pipeline-model-parallel-layout`.
The signed Megatron parser validated both PP4/VPP2 layouts and the unchanged VPP-major order of all 42 decoder layers, with embedding on PP0 and head/loss on PP3.

| Physical stage | VPP chunk lengths, original → rebalanced | Transformer / MoE / KDA, original → rebalanced |
|---|---|---|
| PP0 | 3+5 → 3+6 | 8/5/7 → 9/6/7 |
| PP1 | 6+6 → 5+5 | 12/12/9 → 10/10/7 |
| PP2 | 6+6 → 6+6 | 12/12/9 → 12/12/9 |
| PP3 | 5+5 → 5+6 | 10/10/6 → 11/11/8 |

Compare the two arms sequentially on the same physical hosts and verify observed rank-to-host/GPU and PP mapping before pairing samples.
Align by update, physical stage, and forward/backward virtual-microbatch IDs at fill exit and in late backward/drain, not by elapsed time alone.
For every stage and the worst rank/node overall, report the maximum **sampled** allocated, active, and reserved bytes separately, minimum sampled node `MemAvailable`, and visible reclaim, PSI, cgroup and job-owned scratch growth.
Treat unmatched or missing boundaries as incomplete coverage, and do not treat current allocator samples as unsampled high-water marks.
Determine whether PP1 improves without moving the worst observed pressure to another stage, especially PP3 with its retained head/loss and added layers.
Correlate update-2 host progress and warnings by timestamps, rank, and PID where available; missing host returns do not establish GPU completion or identify the faulting kernel.
Report finite unskipped updates, failures, and any compiler misses or recompiles separately; identical seed bytes do not imply identical cache hits, and one clean arm does not prove the cause of prior HSA faults.

Reviewed both clean signed checkouts, signer, sole parents, trees, changed blobs, archives, and frozen FLA backward; all 11 runtime tooling files match frozen `770021` byte for byte.
Verified the cached image's full digest, the pinned warm payload/manifest/completion marker and unchanged `CURRENT`, the read-only EDF inputs, and the expected private CK paths for all 64 ranks in both plans.
The focused CPU suite with the signed checkout passed **580 checks**, including the signed call-site regression.
The repository test suite reported **2,460 passed, 12 skipped, 1 failed**; the unrelated historical `test_real_cli_freeze_and_receipt_race_boundary` stub supplies no source `manifest.json`, which the checked-in runner also requires.

| Reviewed input | SHA-256 |
|---|---|
| Guarded original declaration | `5104ade2a817d5fda659cade3dc31af50f4aded44ae47c2b0d47a21b9e54e8b5` |
| Guarded rebalanced declaration | `447a64229a5da0eec70cda016f08c11753b72e42e16816d33d3a4556058f7e74` |
| Shared `experiments/validation/chonk_fnuz_oom.py` | `8fec34c01b968a008f7fb8078acbc03c79599930633cbc6fca6e83626a4b00be` |
| `config.toml` | `41f3c888536d9c99332087b9d3fb80c5d1cfaa86d299bc0457b1dae998769786` |
| Canonical resolved resource object, both arms | `da318622b0bf295f44e42ec5aa585d6d0422a63d62496ab86567cc1966a3ca77` |
| Cached `image.sqsh` | `910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490` |
| Warm generation payload / manifest | `b3844c4ef3445b5ce8393626b684e53ecc7f45eafc2a2ba55c4340e368edf44a` / `51103126248f43864f385c112cc2c77584125812d36e92c476370a6a97004cff` |

The control asks for 16 exclusive x86-64 Beverin `csstaff` / `mi300` nodes on `cscs` for 60 minutes, with four MI300A ranks per node, 48 CPUs per rank and all allocatable memory.
It executes outside the agent sandbox with normal host filesystem access because the current agent allocation cannot host the 64-rank topology.
Keep the site binding, block placement, `pmix`, `disable_rdzv_get`, batch `--uenv-passthrough=ignore`, and existing time bounds.
The launch environment is allowlisted below; outputs go to `artifacts/experiment-data/runs/chonk-native-fnuz-update2-trace-i910bfcf936d3/<run-id>/` under the shown workspace, with private rank scratch under `/dev/shm/apertus-amd`.
Keep measurement-only telemetry, one verified CK build per node with private rank copies, and no checkpoint I/O, cache publication, or cold fallback.
At `10:21 UTC` on 2026-12-01 all 16 pinned hosts were `IDLE+RESERVED` and no investigation allocation was running or queued; the unrelated jobs were left untouched.
Recheck the same hosts and the 16-node cap after approval; do not queue or substitute hosts if the gate no longer holds.

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-update2-trace-i910bfcf936d3 \
  --site /ritom/scratch/cscs/boeschf/apertus-amd/config.toml \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-post-combine-recompute \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 01:00:00 --cache-mode warm \
  --cache-generation dafb8f2fc57cda767df3109ab230e37b549c09895f7eb78b67d3441a36e27b36 \
  --nodelist nid002920,nid002922,nid002924,nid002928,nid002930,nid002934,nid002956,nid002960,nid002962,nid002964,nid002984,nid002986,nid002988,nid002994,nid002996,nid003000 \
  --exclude nid002450,nid002926,nid002932,nid002966,nid002968 --cache-image --reservation cscs
```

Both recipes were guarded during review.
The user gave exact one-shot approval for the control command above; the approval used for `770021` was not reused.
At `10:32 UTC`, all 16 pinned hosts were still `IDLE+RESERVED`, no investigation allocation was running or queued, and the reviewed inputs were reverified.
The control was submitted once as Slurm job `770899`; the guard was restored and the [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-update2-trace-i910bfcf936d3/20261201T103248Z-31cee77c/) was verified against the reviewed inputs, including the pinned host list and read-only mounts.
Slurm reported `PENDING (QOSMaxJobsPerUserLimit)` and no estimated start time.
The `normal` QoS allows one running job per user, and the existing interactive agent allocation `770891` occupies that slot.
No QoS, allocation, or unrelated job was changed; there is no startup or update evidence yet.
Review the control evidence before requesting separate exact approval for the rebalanced arm, which remains guarded and unsubmitted.

###### `770899` startup: corrected trace reached update 1

The control started at `10:41:11 UTC` on December 1 on all 16 pinned hosts.
By the `10:48 UTC` check, all 64 ranks had verified warm hydration and entered the traced update, all 16 node CK prewarms had passed, and startup supervisor streams were retained.
The `770021` trace-wrapper error did not recur, and no completed update or HSA error had been logged at that check.
The last forward-only schedule return before the first combined forward/backward call was sampled on all 64 ranks.
The maximum sampled allocated/active/reserved GiB at that boundary in update 1 were PP0 **48.84/48.95/49.61**, PP1 **60.92/61.12/63.50**, PP2 **53.51/53.66/55.92**, and PP3 **45.41/45.41/47.08**.
These are per-stage maxima of the sampled statistics, not whole-update peaks or evidence about update 2.

All 64 ranks returned from update 1 at about `10:51:21.81 UTC`, and the training log confirmed a finite, unskipped update in **462.3757 s**, with LM loss **12.70729** and grad norm **2.683** at log precision.
The logged **566.95 tok/s/GPU** is an instrumented diagnostic sample, not a throughput qualification.
All 64 ranks entered update 2.

| Stage | Update 1 calls ≥240: max sampled allocated / active / reserved (GiB) | Minimum sampled node `MemAvailable` from call 240 through update return (GiB) |
|---|---|---|
| PP0 | 48.96 / 56.94 / 66.42 | 36.69 (`nid002922`) |
| PP1 | 61.36 / 65.35 / 76.71 | 0.00 (`nid002956`) |
| PP2 | 53.91 / 59.64 / 68.61 | 19.90 (`nid002984`) |
| PP3 | 45.83 / 49.38 / 59.01 | 55.39 (`nid002988`) |

The three allocator maxima are taken independently over schedule enter/return samples and need not occur at the same call.
The `0 kB` sample on `nid002956` was at `10:51:20.305 UTC`; the node still completed the update, and its visible node `oom_kill` counter did not increment in the sampled late window.
All four PP1 nodes showed increased direct reclaim and `allocstall_normal` in this window, with no visible node `oom_kill` counter increment.
The last available late-window scratch inventory on each PP1 node showed rank cache and other files, with no observed GPU dump growth in those samples.
Task cgroup and node PSI counters were unavailable in that window.

###### `770899` outcome: update-2 HSA recurrence; cancelled on request

No rank returned from update 2.
All PP3 ranks entered combined schedule call 7 (forward virtual microbatch 6, backward 1) without a schedule return.
All five detailed PP3 ranks recorded a host return from reverse dispatch at about `10:51:30.79 UTC` (about 9 seconds into update 2), with no subsequent detailed marker.
PP1 continued emitting host markers through `10:53:14.84 UTC`; rank 24 on `nid002956` entered resident forward in call 8 without a matching return, while the three other detailed PP1 ranks returned from a resident forward in that call.
This orders host observations, not GPU completion, and does not identify the first faulting operation.

Five PP3 ranks logged `HSA_STATUS_ERROR_EXCEPTION`: 48 and 49 on `nid002988`, and 56, 58 and 59 on `nid002996`.
Their log mtimes were `10:55:45.712` and `10:55:47.090 UTC`, respectively (about 264–265 seconds into update 2), after the loss of traced PP3 progress.
At `10:55:51 UTC`, the two node-lead supervisors sampled **26.32 GiB** and **35.56 GiB** of job-owned dump-like scratch blocks, respectively.
On `nid002988`, the node-wide `oom_kill` counter was unchanged at `10:55:56 UTC` and incremented by one by `10:56:18 UTC`, after both the warning log mtime and the first retained dump-growth sample.
The node-wide counter does not identify the killed process; these samples do not prove what triggered the HSA warning or attribute the earlier loss of progress to an OOM.

The user requested cancellation, and Slurm recorded `CANCELLED` at `10:56:48 UTC` after **15:37**.
At the first post-cancel check, Slurm was still releasing the allocation; 64 nonempty rank traces remained, with no final `result.json` or checkpoint output.
Once cleanup finished, the rank results were collected in `result.json` (SHA-256 `bc53060624f990afb357a2cd1e347f4c112c49e7797b25d97080cc352a8e4c78`).
The result reports a child SIGKILL on rank 51 on `nid002988`, consistent with but not independently attributed to the observed host OOM-counter increment.
The published cache generation and `CURRENT` were unchanged.
The rebalanced arm was not submitted.

###### Matched update-2 trace: rebalanced arm exact launch review

The guarded candidate plan was checked against frozen `770899`: only the pipeline-layout training argument differs.
The matched host list and resource digest, image, signed snapshots, warm generation, corrected validation, and all 11 runtime tooling files match the preceding control review.
Compare complete update-1 fill and late-backward samples across all four stages, then compare update 2 only through the common traced boundaries.
If the rebalanced arm reaches later update-2 boundaries, report that as additional coverage rather than pairing those samples with missing control values.
Keep the same checkpoint-free, read-only warm start, private CK copies, measurement-only observers and deadlines.

At `12:07 UTC` on December 1 all 16 exact hosts were `IDLE+RESERVED` and no investigation job was queued or running.
The interactive agent allocation `770891` occupied the one running-job slot under `normal` QoS, so the candidate may pend under `QOSMaxJobsPerUserLimit` even with idle hosts.
Do not change QoS, other jobs, or hosts; seek explicit approval for this command and whether it may pend on QoS.
The 64-rank topology is unavailable in the agent allocation, so execution is outside the agent sandbox with normal host filesystem access on 16 exclusive Beverin MI300A nodes for at most 60 minutes.
Output goes under `artifacts/experiment-data/runs/chonk-native-fnuz-update2-rebalance-i910bfcf936d3/<run-id>/`, with private scratch under `/dev/shm/apertus-amd`.

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-update2-rebalance-i910bfcf936d3 \
  --site /ritom/scratch/cscs/boeschf/apertus-amd/config.toml \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-post-combine-recompute \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 01:00:00 --cache-mode warm \
  --cache-generation dafb8f2fc57cda767df3109ab230e37b549c09895f7eb78b67d3441a36e27b36 \
  --nodelist nid002920,nid002922,nid002924,nid002928,nid002930,nid002934,nid002956,nid002960,nid002962,nid002964,nid002984,nid002986,nid002988,nid002994,nid002996,nid003000 \
  --exclude nid002450,nid002926,nid002932,nid002966,nid002968 --cache-image --reservation cscs
```

The user approved this exact one-shot submission, including leaving it pending if the QoS slot blocked startup.
At `12:11 UTC`, all 16 pinned hosts were still `IDLE+RESERVED`, no investigation allocation was running or queued, and the reviewed inputs were reverified.
The job was submitted once as `770931` and started at `12:11:28 UTC` on the exact 16 hosts.
Slurm assigned `cscs_qos` without a QoS override in the submitted command.
The candidate guard was restored and the [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-update2-rebalance-i910bfcf936d3/20261201T121121Z-c9a62d67/) was verified against `770899`, including the read-only mounts and layout-only training argument change.

By `12:14 UTC`, all 64 ranks had hydrated the warm cache and entered update 1, and all 16 node CK prewarms had passed.
All 64 recorded rank-to-host and GPU identities matched `770899`.
No completed update or HSA exception had been logged at this check.

At `12:17 UTC`, both arms had all 64 update-1 fill-exit samples, at the same per-stage virtual microbatch IDs.

| Stage | Original max sampled allocated / active / reserved (GiB) | Rebalanced max sampled allocated / active / reserved (GiB) |
|---|---|---|
| PP0 | 48.84 / 48.95 / 49.61 | 53.18 / 53.29 / 53.93 |
| PP1 | 60.92 / 61.12 / 63.50 | 50.74 / 50.92 / 52.98 |
| PP2 | 53.51 / 53.66 / 55.92 | 53.43 / 53.65 / 56.22 |
| PP3 | 45.41 / 45.41 / 47.08 | 47.85 / 47.85 / 49.59 |

PP2 replaced PP1 as the highest sampled stage on all three measures at fill exit, and each overall maximum fell.
This is a matched fill-exit result, not a conclusion about late backward, whole-update memory, or update-2 completion.

All 64 ranks completed rebalanced update 1 and entered update 2.
The rebalanced update 1 was finite and unskipped, with **464.2459 s** elapsed, LM loss **12.68881**, and grad norm **2.682** at log precision.
The diagnostic times (**462.3757 s** original and **464.2459 s** rebalanced) do not establish steady-state throughput or numerical equivalence.
The signed Megatron initializer offsets its seed by physical pipeline rank, so the same CLI seed does not guarantee identical initial weights after moving layers.

| Stage | Original late max allocated / active / reserved (GiB) | Rebalanced late max allocated / active / reserved (GiB) | Minimum sampled node `MemAvailable`, original → rebalanced (GiB) |
|---|---|---|---|
| PP0 | 48.96 / 56.94 / 66.42 | 53.30 / 61.24 / 70.29 | 36.69 → 13.39 |
| PP1 | 61.36 / 65.35 / 76.71 | 51.32 / 54.55 / 65.52 | 0.00 → 33.98 |
| PP2 | 53.91 / 59.64 / 68.61 | 53.84 / 56.59 / 67.50 | 19.90 → 24.70 |
| PP3 | 45.83 / 49.38 / 59.01 | 48.27 / 51.82 / 60.01 | 55.39 → 53.30 |

Device statistics are independent maxima over the sampled schedule enter/return boundaries from call 240 through drain; node minima cover the corresponding window through update return.
PP0 became the tightest in sampled active and reserved bytes and node headroom, but the worst observed pressure fell on all measures, including allocated bytes (new maximum at PP2).
These data do not establish whether rebalancing prevents the update-2 HSA recurrence.

At `12:25 UTC`, no rank had returned from rebalanced update 2.
All stages had advanced beyond their last traced control boundary, but host markers had not advanced since `12:23:06 UTC` at the latest.
The last candidate schedule entries were calls 28–29 on PP0, 24 on PP1 and PP2, and 23 on PP3, versus 13, 8, 8 and 7 in the control.
Those additional candidate calls are not matched memory samples.
Restricted to common update-2 schedule event, call and virtual-microbatch IDs on each rank, the worst sampled reservation fell **76.71 → 73.65 GiB**, but worst sampled allocation rose **61.12 → 62.37 GiB** and active bytes rose **61.36 → 66.24 GiB**.
All three candidate maxima in that matched prefix were on PP0.
At this check, `nid002928` on PP0 had sampled **0 kB** `MemAvailable` in the later candidate window, with no logged HSA exception, tracked dump growth, or sampled node OOM-kill increment.

By `12:26:58 UTC`, the candidate had reproduced `HSA_STATUS_ERROR_EXCEPTION` on 13 ranks: ranks 25 and 27 on PP1 (`nid002956`) and 11 PP3 ranks across all four PP3 hosts.
The associated log mtimes were `12:26:24.456–12:26:30.672 UTC`, about 282–289 seconds into update 2.
The warning ranks last entered PP1 call 24 or PP3 call 23 without a host return, more than three minutes before their warning log mtimes.
The PP1 node lead sampled **6.20 GiB** of dump-like scratch at `12:26:24 UTC`, close to the warning log mtimes; the sampling does not establish sub-second causal order.
No sampled node OOM-kill counter on the warning hosts had incremented at that check.
The job was still `RUNNING`, with no update-2 return on any rank.

The user requested cancellation, and Slurm recorded `CANCELLED` at `12:29:27 UTC` after **17:59**.
At the first post-cancel check, Slurm was still releasing the allocation, and all 64 rank traces were retained.
No retry was submitted.

###### PP0 relief: one-layer follow-up prepared for CPU verification

The [guarded PP0-relief recipe](../chonk-native-fnuz-update2-pp0-relief-i910bfcf936d3/experiment.toml) takes `770931` as its reference and changes only the pipeline-layout training argument.
It moves layer 25, a MoE/KDA layer, from PP0's second virtual chunk to PP1's second virtual chunk.
The signed parser confirms all 42 layers retain their order, PP2 and PP3 are unchanged, and the embedding and loss stay on PP0 and PP3 respectively.

| Stage | Rebalanced → PP0 relief: chunk lengths | Rebalanced → PP0 relief: transformer / MoE / KDA |
|---|---|---|
| PP0 | 3+6 → 3+5 | 9/6/7 → 8/5/6 |
| PP1 | 5+5 → 5+6 | 10/10/7 → 11/11/8 |
| PP2 | 6+6 → 6+6 | 12/12/9 → 12/12/9 |
| PP3 | 5+6 → 5+6 | 11/11/8 → 11/11/8 |

The validator registers the new exact layout under its own experiment name and shares the existing observers and checks.
The prior recipes and frozen runs are unchanged.
Keep the pinned warm read-only generation, host list, signed sources, image, native precision and overlap, checkpoint-free two-update bound, and measurement-only telemetry.
The focused suite passed **583 CPU checks**, including the signed-parser ownership regression.
The complete CPU suite reported **2,463 passed, 12 skipped, and 1 failed**, with only the previously observed historical CLI fixture failure due to a missing source `manifest.json`.
The resolved plan was also checked against frozen `770931`, including read-only cache mounting, all 64 private CK paths, and unchanged runtime tooling.
Compare the worst sampled memory across all stages at matched fill, late-backward, and common update-2 boundaries, checking whether pressure returns to PP1.
This is a proposed memory improvement, not evidence of a memory saving or of an HSA fix.
No GPU run was submitted; an exact launch review and explicit approval are still required.

| Input | SHA-256 |
|---|---|
| Guarded PP0-relief declaration | `420b207b7e7ac2a3747a22257ee4c49847bb1767ed3a57ca46d4713863904ddd` |
| Shared validator with PP0-relief registration | `aa2b678d60a41a0be45f43424a1db4b8cc30feed3c6a205909ae0632b29f151c` |

The exact launch review at `13:04 UTC` on December 1 reverified the clean signed source checkouts, sole parents, trees, reviewed blobs, archives, and pinned cache generation.
All 16 pinned hosts were `IDLE+RESERVED`, and no investigation job was queued or running.
The interactive allocation `770891` remains untouched; Slurm may assign a QoS that delays the start.
Request 16 exclusive x86-64 Beverin `csstaff` / `mi300` nodes on `cscs` for 60 minutes, with four MI300A ranks per node, 48 CPUs per rank and all allocatable memory.
This topology is not available inside the agent allocation; the job executes outside the agent sandbox with normal host filesystem access.
The job uses cached image 910, batch `--uenv-passthrough=ignore`, and the allowlisted environment below.
Outputs go under `artifacts/experiment-data/runs/chonk-native-fnuz-update2-pp0-relief-i910bfcf936d3/<run-id>/` in the shown workspace, with private scratch under `/dev/shm/apertus-amd`.
Recheck the exact hosts and investigation cap after approval; do not substitute hosts or change QoS.

```bash
cd /ritom/scratch/cscs/boeschf/apertus-amd
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-update2-pp0-relief-i910bfcf936d3 \
  --site /ritom/scratch/cscs/boeschf/apertus-amd/config.toml \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-post-combine-recompute \
  --submit --gpus-per-node 4 --cpus-per-task 48 --cpu-bind map_ldom:0,1,2,3 \
  --time 01:00:00 --cache-mode warm \
  --cache-generation dafb8f2fc57cda767df3109ab230e37b549c09895f7eb78b67d3441a36e27b36 \
  --nodelist nid002920,nid002922,nid002924,nid002928,nid002930,nid002934,nid002956,nid002960,nid002962,nid002964,nid002984,nid002986,nid002988,nid002994,nid002996,nid003000 \
  --exclude nid002450,nid002926,nid002932,nid002966,nid002968 --cache-image --reservation cscs
```

The user approved the exact command, including pending for a QoS delay.
The post-approval check at `13:10 UTC` found only four of the 16 exact hosts `IDLE+RESERVED`, with 12 occupied by unrelated job `771028` (scheduled end `16:05:31 UTC`, subject to change).
No submission was attempted at that point because approval to pend for unavailable hosts was not requested in the prior review.
The user then explicitly approved queueing the same command for the pinned hosts.
At `13:11 UTC`, four pinned hosts were still idle, no other investigation job was running or queued, and the reviewed inputs were reverified.
The job was submitted once as `771029`; at `13:12 UTC` it was `PENDING (Resources)` under Slurm-assigned `cscs_qos`, with an estimated start of `16:05:31 UTC`.
The guard was restored and the [frozen run](../../artifacts/experiment-data/runs/chonk-native-fnuz-update2-pp0-relief-i910bfcf936d3/20261201T131157Z-331ea659/) was verified, including the layout-only training argument change, reviewed validator and runtime tooling, and read-only mounts.
No unrelated job was changed.

###### Apertus PR #3 and Megatron `chunk_opt`: offline merge review

[Apertus PR #3](https://github.com/boeschf/apertus-amd/pull/3) was reviewed at head `8efb60d9123130543c32776ebb8e56d4b19f8c39` against `main` `9f47221b5909c4ff9788316a896f15bdeefa4537`.
The offline merge has conflicts in `src/apertus_amd/config.py`, `src/apertus_amd/runs.py`, and `src/apertus_amd/runtime.py`.
Six PR files also overlap uncommitted work in the shared checkout: those three files, `README.md`, `src/apertus_amd/cache.py`, and `tests/test_runtime.py`.
Resolve in a separate worktree and preserve the current work and frozen job `771029`; do not resolve this by replacing either side wholesale.

| Area | Proposed resolution |
|---|---|
| Startup `buddyinfo` and sampler resilience | Take best-effort telemetry with explicit coverage gaps and CPU tests for unavailable `/proc/buddyinfo` and transient sampler errors. The PR still fails final validation on any sampler error; define the intended coverage policy explicitly rather than treating error rows as good samples. |
| Cache root and compatibility | Preserve default `<data-root>/cache`, private rank hydration, the pinned adapter-3 namespace and read-only mounts for warm `cache_probe`, no cold fallback, and publication only after qualified checks and quiescence. If adopting a configurable root and adapter 4, make the new compatibility policy separately selectable and test it with fresh immutable generations. Do not filter out `TORCHDYNAMO_DISABLE` as merely diagnostic. |
| TE CK cache | Do not seed the matched diagnostics from PR-provided CK artifacts. The current path verifies one node build and installs private copies, and does not permit replacement of a pre-existing private CK object. Portable CK reuse needs separate source/ABI, artifact and lifecycle qualification. |
| Slurm uenv | Preserve `--uenv-passthrough=ignore` on Beverin; both clients advertise support and the reviewed launches use it. If another scheduler needs omission, make it site-specific and test both policies. |
| ROCm profiler and image-registration helper | Keep profiling separate from matched diagnostics and throughput measurements, and keep image registration separate from run execution. These utilities do not require changing the active image pin. |
| PR experiments | Keep separate and launch-blocked; the `OOMdebug` directory also needs a lowercase name under the resolver. The recipes use MBS1/GBS512 and do not enable the native resident FNUZ path; the 60-iteration arm includes a checkpoint. Neither is the matched S4096/MBS2/GBS4096 AMD diagnostic. Do not import the cap, allocator flushing or transport tuning into it. |

[Megatron `chunk_opt`](https://github.com/iomaganaris/Megatron-LM-MoE/tree/chunk_opt) was reviewed at `ee4478557587d58376025435c9dada0fe4ac1f4e`.
Its four unsigned commits descend from `e242f3c3c1136aeae498529bfde5e06bda9a7cca`, an ancestor of the signed AMD pin, and change only `megatron/training/initialize.py` and `pretrain_gpt.py`.
The branch merges textually into `2988ed82702cb97eef6e23c1cfa263c69f594d9a`, but the combined change is not an accepted training source.
The Beverin warmup is already in the base and on the signed pin.
The worthwhile source candidate is an opt-in, real GPU/NCCL-only `device_id` binding for eager communicator initialization; exclude fake/CPU paths, preserve the existing warmup and startup behavior when off, CPU-test both paths, and require user signing and a separate startup qualification.
This targets communicator startup and is not evidence of a fix for the post-update-1 HSA failures.
Do not import the `pretrain_gpt.py` allocator hook: it applies a 96 GiB default to any visible GPU even when the variable is unset, and the PR's 72 GiB override is not a proven memory saving or an allowed diagnostic memory gate.
No integration merge, signed source change, push, or GPU submission was made for this review.

#### Reduced 24-layer dense-head probe: launch review

The user requested a reduced-depth run before investigating the full-layout stall.
The [separate declaration](../chonk-reduced24-native-fnuz-dense-fit-i910bfcf936d3/experiment.toml) uses the previously verified signed integration merge `4b21bb5781ee6db66952a9b6ab128b688c7dc1d1`, tree `9f0c1d1a76c9aec1c299c45dc24c14bff8b46060`, from the clean integration worktree.
That pin predates both output-head chunking and expert FC1 replay; it uses the dense native fused loss and stored expert preactivations while retaining the earlier native FNUZ and correctness work.
Relative to frozen `759635`, only the four depth-dependent training arguments change: 24 layers, `Ettt|(ttt|)*6,tttL`, 18 KDA layers in a repeating three-of-four pattern, and 21 MoE layers after the first three dense layers.
The parallel degrees, widths, vocabulary, S4096/MBS2/GBS4096, optimizer, compiler cap, image and placement request are unchanged.
The pinned source's CPU parser confirmed three decoder layers per virtual chunk and the expected embedding and loss placement.
231 focused CPU and scheduler-stub tests passed; the validator SHA-256 is `a13e981c532cb771149593cb32707980debd3a3aabad9eb162e91f445c6fc964`.

Require one finite, unskipped update with no rerun or discard, native CXI and clean completion on all 64 ranks, and no checkpoint or shared cache.
The validator checks effective reduced layout and masks and requires one dense `[4096, 2, 200064]` BF16/FP32 loss tile on the first head call of each final-stage rank.
The same host, device and mapping telemetry is retained so the original loss window and overlapping schedule can be compared.
An OOM, error, timeout or failed check ends the one-shot probe; there is no automatic retry or walltime extension.
This is evidence about a reduced model, not full Chonk fit or throughput.

Request one exclusive Beverin `csstaff` / general `mi300` allocation: 16 nodes, four MI300A ranks per node, 48 CPUs per rank, all allocatable memory, `map_ldom:0,1,2,3`, and `nid002450` excluded.
Use a 60-minute allocation and 2,700-second training deadline.
At review, no investigation job was active or pending and 31 eligible general nodes were idle.
Recheck the combined 16-node investigation cap and idle placement before submission; unrelated jobs and the agent interactive allocation are not used.
The full topology is unavailable inside the agent allocation; Slurm executes **outside the agent sandbox with normal host filesystem access**, with `--uenv-passthrough=ignore` and the pinned container environment.

From `/ritom/scratch/cscs/boeschf/apertus-amd`:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-reduced24-native-fnuz-dense-fit-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-integration \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450
```

Artifacts go to `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-reduced24-native-fnuz-dense-fit-i910bfcf936d3/<run-id>/`, source snapshots to the adjacent `experiment-data/sources/`, and private scratch and rank caches to job-owned `/dev/shm/apertus-amd/`.
The user approved this exact command.
Job `760023` was submitted once after rechecking that no investigation job was active or pending and 31 eligible general nodes were idle.
The [frozen run](../../artifacts/experiment-data/runs/chonk-reduced24-native-fnuz-dense-fit-i910bfcf936d3/20261123T133358Z-6515d26e/) is separate from the full-depth runs, and the launch guard is back in place.

#### `760023` reduced-depth probe: startup failure, fit untested

Slurm recorded `FAILED` after 10:31 with step exit `1:0`.
All 64 ranks recorded their environment, but ranks 4–7, 12–15, 52–55, and 60–63 missed the 300-second GPU identity rendezvous on `nid002424`, `nid002444`, `nid002484`, and `nid002488`.
Those ranks' identity files appeared roughly 7–9 seconds after the first recorded deadline, during failure propagation.
The environment and identity file timestamps show node-wide delays both before and after environment recording, but do not distinguish image/library loading, GPU initialization, or shared-filesystem latency.
In the frozen runner, the interval between those records spans Torch import, device selection and property lookup, and affinity/identity writes.
No training child, dense-loss trace, or optimizer update ran, so this is neither a reduced-model OOM nor a reproduction of the full-size dispatch stall.
The runner wrote a failed result, the allocation is gone, and no retry or deadline extension was submitted.
For another reduced-depth attempt, first distinguish those startup phases with bounded instrumentation; do not substitute a longer training or DeepEP timeout for the missing evidence.

##### GPU identity startup-only diagnostic: launch review

Independent review of `760023` found that every rank eventually wrote the same GPU identity key, all 64 retained their 48-CPU affinity masks, and the four late nodes had completed startup in `759718`.
Eight nodes' environment files appeared about 305 seconds later than the others; several nodes then took another roughly 300 seconds to publish identity.
In `759990`, three nodes showed a similar environment-to-identity delay, but the first-to-last identity spread was about 298 seconds, within the rendezvous budget.
Frozen `759635` used the same image, source snapshot, and startup environment as `760023` and completed that rendezvous with about 0.26 seconds of identity spread.
This is evidence of startup skew, not a depth-dependent training failure.

The [startup-only declaration](../chonk-reduced24-startup-trace-i910bfcf936d3/experiment.toml) preserves the `760023` image, signed source/manifest, startup environment, 16-node/64-rank placement geometry, and 300-second per-rank identity wait.
It adds flushed rank markers to `output/launcher.log`: first in-container Bash, Python/settings, integrity checks, environment publication, Torch import, device enumeration/selection/properties, affinity and identity writes, and identity wait outcome.
Python records UTC and monotonic timestamps, and diagnostic marker writes go through the launcher stream rather than relying solely on files written by the rank.
Stop after collective validation of identities; do not create a cache selection, materialize training source, stage scratch, compile dataset helpers, or launch a training process.
An all-rank success establishes only that this startup attempt completed within its bounds.
If the skew does not recur, do not infer a root cause or a 24-layer fit result.
The updated runner and both diagnostics passed 243 focused CPU and scheduler-stub tests.

Use exclusive general Beverin `mi300` nodes under `csstaff`, four MI300A ranks per node, 48 CPUs per rank, all allocatable memory, and `nid002450` excluded.
The allocation is capped at 25 minutes; the identity wait remains 300 seconds and there is no training child.
The full topology is not available within the agent allocation; Slurm executes **outside the agent sandbox with normal host filesystem access** and does not inherit the agent uenv.
At review there were 28 eligible idle general nodes and no active or pending investigation jobs.
Run this probe and the full-layout notification diagnostic sequentially, never exceeding 16 investigation nodes.
Recheck capacity and review startup evidence before using the full-layout slot; do not run an unchanged reduced training retry.

From `/ritom/scratch/cscs/boeschf/apertus-amd`:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-reduced24-startup-trace-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-integration \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 00:25:00 --cache-mode cold --exclude nid002450
```

Artifacts go to `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-reduced24-startup-trace-i910bfcf936d3/<run-id>/`.
The user approved both exact diagnostic commands, with the startup probe first.
Job `760046` was submitted once after rechecking that no investigation job was active or pending and 37 eligible nodes were idle.
The [frozen startup run](../../artifacts/experiment-data/runs/chonk-reduced24-startup-trace-i910bfcf936d3/20261123T141240Z-ff4e7bb0/) is separate from `760023`, and its launch guard is back in place.
Job `760046` completed in 3:32, and rank zero recorded a startup-only pass on all 64 gfx942 ranks, with no training command, child or cache publication.
The first-to-last Bash marker spread was 5.84 seconds; the identity publication spread was 29.26 seconds.
Torch import took 8.73–34.31 seconds per rank and was the largest measured in-container phase.
GPU enumeration took at most 0.29 seconds, device selection 0.13 seconds, and each measured affinity or identity write at most 0.14 seconds.
Concurrent log lines occasionally joined, but decoding each prefixed JSON object recovered all startup phase markers for all 64 ranks.
The multi-minute skew seen in `760023` did not recur, so its root cause remains unverified; this was not a reduced-model fit run.

##### Cached-image 24-layer dense-head fit: exact launch review

The [separate guarded declaration](../chonk-reduced24-native-fnuz-cached-fit-i910bfcf936d3/experiment.toml) keeps the original `760023` 24-layer workload, signed integration source, training environment and deadlines.
Unlike `760023`, it uses the local SHA-verified copy of image `910…` and enables startup phase logging through training rather than stopping at identity validation.
Cached-image startup worked on the recent 64-rank full-layout launches, but this does not prove the cause of the earlier skew.
The signed clean worktree still has commit `4b21bb5781ee6db66952a9b6ab128b688c7dc1d1`, tree `9f0c1d1a76c9aec1c299c45dc24c14bff8b46060`, and the same three parents and signer as the frozen reduced probe.
The output head remains dense and expert preactivations remain stored; full batch, width, optimizer and parallel degrees are unchanged.
The current validator's reduced path retains the layout, 18 KDA/21 MoE masks, exact dense full-vocabulary BF16/FP32 loss tile, native CXI on all 64 ranks, and finite unskipped update requirements.
It does not enable CK prewarm or the full-layout-specific later traces.
The original declaration and frozen failure remain unchanged.

Use 16 exclusive x86-64 Beverin `mi300` nodes in `cscs` under `csstaff`, with four MI300A ranks per node, 48 CPUs per rank, `map_ldom:0,1,2,3`, `block:block`, `pmix`, `disable_rdzv_get`, all allocatable memory, and `nid002450` excluded.
Keep the 60-minute allocation, 2,700-second child deadline, and original 300-second identity wait.
The current agent allocation cannot run this topology, so Slurm must execute **outside the agent sandbox with normal host filesystem access**, with `--uenv-passthrough=ignore`.
The dry plan matched `760023` except for cached-image staging, startup tracing, reservation, the current frozen runner/validator, and run metadata.
The generated EDF retained the original native environment, injection guards, and mount policy, with no shared compiler cache.
The guarded declaration SHA-256 is `ef4865b83e5a2ba0357727c9cff0779818923d0b934e7a304034306020fa005c` and the validator SHA-256 is `2e6b8ea473a333decadfae1b210c1e58c74620b31ff810fe6047ea5cc36f2806`.
208 focused CPU and scheduler-stub tests passed.
At review there were 32 idle eligible `cscs` nodes and no investigation jobs in the queue.
Recheck combined occupancy before a one-shot submission and leave unrelated jobs untouched.
No checkpoint, cache publication, retry, or automatic deadline extension is authorized.
A pass would establish reduced-model fit only, not full Chonk fit or throughput.

From `/ritom/scratch/cscs/boeschf/apertus-amd`, the exact proposed launch:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-reduced24-native-fnuz-cached-fit-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-integration \
  --submit --gpus-per-node 4 --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 01:00:00 --cache-mode cold --exclude nid002450 --cache-image \
  --reservation cscs
```

EDF image: `/ritom/scratch/cscs/boeschf/apertus-amd/cache/images/sha256/910bfcf936d3f7a1dfd17dc560481cfeff6c5d9a7f5619c14f43b17348a28490/image.sqsh`.
Frozen inputs and rank reports will be under `/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/runs/chonk-reduced24-native-fnuz-cached-fit-i910bfcf936d3/<run-id>/`, with private rank caches in job-owned `/dev/shm/apertus-amd/`.
The user approved the exact outside-sandbox launch.
The pre-submit recheck found no investigation jobs and 32 idle eligible `cscs` nodes.
The probe was submitted once as `762626` and its launch guard is restored.
The [frozen run](../../artifacts/experiment-data/runs/chonk-reduced24-native-fnuz-cached-fit-i910bfcf936d3/20261124T183631Z-f2ed5e9c/) is separate from `760023` and the full-layout runs.

##### `762626` result: first dense head passed; final-stage call 8 timed out

All 64 GPU identities were published within 0.718 s of each other, all ranks initialized native CXI, and all entered the first update.
All 16 final-stage ranks passed the first dense-head trace check at forward-only call 5, including the single `[4096,2,200064]` BF16 input and FP32 native cross-entropy tile.
This reduced model cleared the first dense-head memory boundary without chunking or FC1 replay.
It did not complete the update: all 16 final-stage ranks reported `DeepEP error: timeout (dispatch CPU)` in `internode_prepare` at call 8 `(f=7,b=2)`, 101.10–102.90 s after call entry.
The minimum sampled node availability during that boundary was 47.61 GiB, and no rank logged an OOM.
This does not establish memory fit over the unexecuted portion of the update.

Cold builds of the exact CK backward target appeared on all 32 ranks in stages 2 and 3, and no node CK prewarm was configured.
Stage 2 exited its own call 8 16.39–19.18 s after the paired final-stage errors by cross-node wall clock.
This resembles the older cold full-layout call-8 behavior, but the reduced run did not record matched send or GPU receive markers and does not establish that CK compilation caused the timeout.
It also did not reach the later full-layout boundary isolated in `762603`.

All fatal rank traces were retained before cancelling only `762626` at 11:48.
The step recorded `FAILED` (`1:0`), and rank zero wrote the failed runner result.
No rank completed an update, no `checks.json` fit verdict was written, and no cache was published or follow-up submitted.
Any separate reduced-depth follow-up should address the cold call-8 boundary explicitly rather than repeat this declaration or extend its deadlines.

## Transport review boundary

Worktree: `/ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-transport`.
Branch: `experiment/amd-chonk-fnuz-transport`.
Parent: `e242f3c3c1136aeae498529bfde5e06bda9a7cca`; no expert or integration dependency.
Suggested signed commit subject: `Add native gfx942 FNUZ MoE transport and qualification probes`.

| Reviewed path | Expected Git blob |
| --- | --- |
| `megatron/core/models/gpt/fine_grained_callables.py` | `9e393fd0080cd4c6e8e444112527bc7d1919b1f7` |
| `megatron/core/transformer/moe/fp8_jit.py` | `dd63fca9d3c86216e409bd98c8290f9ed3216e97` |
| `megatron/core/transformer/moe/fused_a2a.py` | `20ff8ab5f7f940973c75ee091c17bf758eaab3e4` |
| `megatron/core/transformer/moe/token_dispatcher.py` | `52b11896f18711b1532e6e0cef789aed38f049c1` |
| `tests/functional_tests/qualify_fnuz_dispatch.py` | `952fe723d1384c50d3015a49ab665987415e7276` |
| `tests/functional_tests/qualify_fnuz_dispatch.md` | `83bf46e154d463386f98a0ff29dc66f98e109734` |

The source selects native FNUZ, `amax/240` with exact FP32 division, scale `1` for all-zero blocks and a `1e-30` nonzero floor, unpacked FP32 scaling, and typed receive dequantization to BF16.
Both native conversion directions appear in the offline gfx942 compilation using the image's Triton.
CPU checks reproduced the two-width oracle and the EP16 zero-send/zero-receive fixtures; actual codec bytes and CXI traffic have not been measured.
Both probes pin verified user-signed commit `696ff8b7c711754f50b748b6ecaccd72fd00d3ba`.
Its signature matches the e242 signer, its sole parent is e242, and all six blobs match the table.
The probes use exact payload, scale, dequantization, routing and reverse-gradient checks, and require an all-rank pass plus confirmed CXI initialization for EP16.
Codec job `756606` on `nid002774` passed in 2:18, with the exact device result and clean teardown in run `20261120T140215Z-ec2c2f1d`.
The pass covers widths 1792 and 2048, strided inputs, empty batches, and the prescribed finite/NaN cases; no EP16 traffic was exercised.
EP16 job `756615` in run `20261120T141018Z-adc0eb0b` passed in 3:48 on `nid[002920,002922,002924,002926]`, disjoint from the expert run.
All 16 ranks emitted one passing result, each with three exact cases, and all reported native CXI initialization.
The width-1792 buffer allocations agreed on every rank: 64,974,592 NVL bytes and 63,350,400 RDMA bytes.
The evidence includes exact payload and FP32 scales, ragged and zero traffic, handle reuse, BF16 reverse paths, FP32 probability gradients, and clean all-rank teardown.
This is transport component acceptance only; the combined training schedule remains unqualified.

Read-only plans:

```bash
uv run --locked apertus plan experiments/chonk-native-fnuz-codec-i910bfcf936d3 \
  --submit --reservation cscs --gpus-per-node 1 --cpus-per-task 48 \
  --cpu-bind cores --time 00:20:00 --cache-mode cold
uv run --locked apertus plan experiments/chonk-native-fnuz-ep16-i910bfcf936d3 \
  --submit --reservation cscs --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 00:25:00 --cache-mode cold
```

The child deadlines are 600 and 900 seconds respectively; EP16 must not start until the codec passes.
Evidence lives under the respective unique `artifacts/experiment-data/runs/<experiment>/<run-id>/output/`, including per-rank `FNUZ_TRANSPORT_RESULT` records.

The proposed exact submissions use the same host/sandbox boundary and launcher allowlist as the approved expert correction.
From the Apertus workspace:

```bash
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-codec-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-transport \
  --submit --reservation cscs --gpus-per-node 1 --cpus-per-task 48 \
  --cpu-bind cores --time 00:20:00 --cache-mode cold
uv run --locked /usr/bin/env -i \
  HOME=/ritom/scratch/cscs/boeschf/apertus-amd/artifacts/experiment-data/pyxis-home-fnuz.Cjg8lEOV \
  USER=boeschf LOGNAME=boeschf PATH=/usr/bin:/bin SCRATCH=/ritom/scratch/cscs/boeschf \
  /ritom/scratch/cscs/boeschf/apertus-amd/.venv/bin/apertus run \
  experiments/chonk-native-fnuz-ep16-i910bfcf936d3 \
  --checkout /ritom/scratch/cscs/boeschf/megatron/amd-chonk-fnuz-transport \
  --submit --reservation cscs --cpus-per-task 48 \
  --cpu-bind map_ldom:0,1,2,3 --time 00:25:00 --cache-mode cold
```
