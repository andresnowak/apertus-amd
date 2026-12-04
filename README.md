# Apertus on AMD

Run Megatron training on CSCS Alps with pinned source, published container images, direct Slurm launches, and reusable compiler caches.
Start with the included small dense checks before creating larger experiments.

## 1. Set up the repositories

You need [uv](https://docs.astral.sh/uv/getting-started/installation/).
The supplied site configuration targets Beverin's MI300A nodes.
`daint-gh200.toml` is a second complete site file for Daint's GH200 nodes; select it with `--site daint-gh200.toml`.
Python 3.12 is managed by uv; PyTorch and ROCm come from the container.

```bash
git clone https://github.com/boeschf/apertus-amd.git
git clone https://github.com/boeschf/Megatron-LM-MoE.git
cd apertus-amd
uv sync --locked

export MEGATRON="$(cd ../Megatron-LM-MoE && pwd)"
git -C "$MEGATRON" checkout --detach c56351143a8e15899ef3d7d7f97867772f8e0e5c
cp config.toml local.toml
export SITE=local.toml
```

This repository provides orchestration; `Megatron-LM-MoE` provides the training code.
The examples select the commit recorded in their `experiment.toml`; the runner reads committed Git objects directly from `--checkout` and ignores uncommitted changes.
The examples exclude the unused `_research` submodule and do not require a recursive clone.
If you already have a checkout containing the selected commit, set `MEGATRON` to that path and reuse it; no clone or branch switch is needed.

## 2. Configure the site and image

`config.toml` is the checked-in site configuration; `local.toml` is the personal copy created by `cp config.toml local.toml` above.
`local.toml` is Git-ignored, so you can keep your account and storage paths there.
It is a complete configuration file, not an overlay: `--site "$SITE"` selects it instead of `config.toml`.
Without `--site`, commands read `config.toml` from the current directory.
Edit `local.toml` for your Slurm account/partition, shared `data_root`, image store, and machine topology.
The supplied topology is four GPUs/ranks per node, 192 logical CPUs, full allocatable memory, and one NUMA domain per rank.
The GH200 site file uses four GPUs/ranks per node, 288 CPUs, full allocatable memory, and one Grace NUMA domain per rank.
Ranks retain visibility of the allocated GPUs and select their device using their Slurm local rank.
For training, the runner preserves and verifies the incoming calling-thread CPU mask across GPU initialization, then derives unset `OMP_NUM_THREADS` and `MAX_JOBS` defaults from that mask while retaining explicit overrides.
Unexpected later mask changes fail before preparation or training children launch; this does not continuously enforce every library/helper thread's affinity.
The CSCS site setting `uenv_passthrough = "ignore"` makes batch submission independent of a uenv loaded in the submitting shell.
The generated container EDF sets `entrypoint = true` and launches a small Bash `exec` wrapper so the image's `BASH_ENV` initializes its runtime defaults, including Slingshot/libfabric settings.
Use the site environment for intentional overrides.
The supplied site enables RCCL P2P explicitly and excludes Open MPI's memory patcher (`OMPI_MCA_memory=^patcher`) to avoid an HSA/libfabric lock inversion during IPC setup.

Images are published to a shared-filesystem registry accessible from the login and compute nodes.
Each image is stored as an immutable, SHA-256-addressed object alongside its manifest and recipe source archive, so users can reuse the same published image across experiments.
Each experiment selects its published image by SHA-256 in `experiment.toml`.
The supplied logical store maps to `/capstor/store/cscs/cscs/public/team-ml/apertus-amd-images` in the site configuration.
To select another published image, update `[image].store` and `[image].sha256` in the experiment and its store path in the site file.
The expected layout is `<store>/objects/sha256/<sha256>/{image.sqsh,manifest.json,source.tar.gz}`.
From the checkout, add `--cache-image` to `plan` and `run` to select `cache/images/sha256/<sha256>/image.sqsh` instead.
Use this only if the checkout is on shared storage accessible to every compute node.
Before launching, `run` copies a missing image from the registry, checks its SHA-256, and publishes the verified copy without replacing an existing file.
On a cache hit it verifies the cached bytes without accessing the registry.
A bad copy stops the launch rather than overwriting the cache or falling back to the registry.
This option is independent of `--cache-mode`, which controls compiler caches.

Images supply training dependencies; the selected Megatron source is staged separately at runtime.
The runner explicitly disables CSCS CXI/libfabric and AWS OFI injection so the image's built-in network libraries are used.
Every generated EDF sets `com.hooks.cxi.enabled = "false"` and `com.hooks.aws_ofi_nccl.enabled = "false"` under `[annotations]`, for all images.
It also sets `com.hooks.netstack.source = "host"` so the separate netstack hook skips its unused artifact mount before container startup.
Despite that source name, the disabled injection hooks leave the image's pinned network libraries selected; this does not enable host-stack injection.
It also sets `HWLOC_COMPONENTS = "-gl"` to prevent hwloc's OpenGL display discovery from blocking OFI initialization.
See [Build and publish images](#build-and-publish-images) to add an image to this registry.

## 3. Plan, then run an experiment

Choose a workload from the [experiment guide](experiments/EXPERIMENTS.md) and inspect its `experiment.toml`.
The following example starts with the small dense restart check.

Inspect an invocation before submitting it; planning writes nothing and starts no jobs:

```bash
uv run --locked apertus plan experiments/dense-baseline-mc56351143a8e-ie84d7ba62309 \
  --site "$SITE" --submit --time 00:30:00

uv run --locked apertus run experiments/dense-baseline-mc56351143a8e-ie84d7ba62309 \
  --site "$SITE" --submit --time 00:30:00 --checkout "$MEGATRON"
```

`run --submit` prints the run directory and submitted job ID, then returns.
Monitor the allocation with `squeue -j JOB_ID` and read the run's `result.json` after completion.
For an allocation you already own, replace `--submit` with `--job-id JOB_ID`; this invocation waits for the training step.
Both modes use the same frozen controller and direct-srun runtime.

After the one-node check, submit the multi-node experiment:

```bash
uv run --locked apertus run experiments/dense-multinode-mc56351143a8e-ie84d7ba62309 \
  --site "$SITE" --submit --time 00:30:00 --checkout "$MEGATRON"
```

If you have reservation access, add `--reservation NAME` when submitting.
To queue a run after another job, use `--dependency afterany:JOB_ID`, or `afterok:JOB_ID` to require its success.
To keep a suspect node out of a new allocation, use `--exclude NODELIST` (for example `--exclude nid002418`); it is recorded in the run's `job.sh` and `resolved.json`.
Resource overrides include `--nodes`, `--gpus-per-node`, `--cpus-per-task`, `--memory-gb`, `--time`, `--cpu-bind`, and `--distribution`.
Each included experiment records its intended allocation in top-level `nodes`; precedence is `--nodes`, then experiment `nodes`, then site `[slurm].nodes`.
Rank placement is block across nodes; the site supplies within-node placement, CPU binding, MPI, and network options.
Keep native batch sizes and parallelism arguments consistent with the selected GPU count.

## Results and cache reuse

### Diagnose distributed collectives

Before investigating a training communication failure, run the image CI's native RCCL all-reduce and GPU-aware MPI all-to-all checks on two nodes:

```bash
uv run --locked apertus run experiments/distributed-collectives-i0662f3a37ef3 \
  --site "$SITE" --submit --time 00:10:00
```

Add `--reservation NAME` when needed, or replace `--submit` with `--job-id JOB_ID` for an existing two-node allocation.
This workload uses image-provided executables and requires no Megatron checkout.
Commands are attempted in independent Slurm steps, each bounded by the experiment's timeout, with per-rank logs and executable hashes under `output/<command-index>/`.
`result.json` records all-rank command outcomes; inspect RCCL's numerical error count and complete size sweep separately from MPI timings.
Compiler caching and training comparisons do not apply to this workload.
Native commands may select an explicit Python `[procedure].validation` script, which is frozen, integrity-checked and mounted read-only at `/apertus/validation.py`.
Such commands invoke the script explicitly; the runner does not automatically call its training or check modes.
Effective transport settings are retained in `output/environment-<rank>.json` for training and in each command's output directory for native tests.
`launch.json` records the host-side `SLURM_NETWORK` setting passed before `srun`.

### Training results

Runs live under `<data-root>/runs/<experiment>/<run>/`.
These run artifacts are the outcome records; experiment-specific guidance lives in [experiments/EXPERIMENTS.md](experiments/EXPERIMENTS.md).
`resolved.json` records inputs, `launch.json` records the Slurm step, and `result.json` separates execution/check outcomes from cache publication.
Logs, checkpoints, per-rank records, and restart checks are in `output/`; batch jobs also write `output/slurm.log`.
Inspect `output/launcher.log` and trial `rank-*.log` files when a run fails.

### Compiler cache

The shared compiler cache reduces startup time by reusing compiled code across compatible runs and experiments.
It stores portable Triton kernel groups, compiled AITER modules, and source-matched Megatron dataset helpers under `<data-root>/cache/`.
Each rank restores these into a private cache in job-owned node-local scratch and compiles any missing specializations there.
After execution and any requested checks pass, the runner collects supported artifacts and atomically publishes a new immutable cache generation.
Mutable autotuning state and arbitrary build trees stay private.
Inherited settings that name a single host path outside the container's mounts, such as cache paths from a shell profile, are dropped before training; each rank records their names as `dropped_host_paths` in `output/environment-<rank>.json`.
Image-baked AITER modules, when exposed through the image's `AITER_JIT_DIR`, seed each private cache without replacing compatible restored modules.
Checks and publication have separate bounded stage waits, and publication runs in a monitored subprocess rather than sharing the short rank-rendezvous deadline.

Cache mode defaults to `auto`: restore a compatible generation if available, otherwise start cold.
`--cache-mode cold` bypasses restoration; `--cache-mode warm` requires an existing compatible generation.
New compiler keys are added to the cache, while existing complete objects win if independent builds differ.
Compatibility includes image, source, GPU target, and configured environment/preparation; different tensor sizes can add new specializations in the same namespace.

A validated, bounded `cache_probe` runs without checkpoint I/O.
Its explicit cold mode publishes after all training children have exited and validation passes.
Its warm mode requires `--cache-generation` with a specific compatible immutable generation, verifies each rank's private hydration, and mounts the shared cache read-only.
The cache-probe compatibility identity also includes the entry point and any pinned auxiliary source.

To compare cold and warm numerical results, run the same restart experiment twice, then pass the successful cold run directory to the warm invocation:

```bash
uv run --locked apertus run experiments/dense-baseline-mc56351143a8e-ie84d7ba62309 \
  --site "$SITE" --job-id JOB_ID --checkout "$MEGATRON" --cache-mode cold
uv run --locked apertus run experiments/dense-baseline-mc56351143a8e-ie84d7ba62309 \
  --site "$SITE" --job-id JOB_ID --checkout "$MEGATRON" --cache-mode warm \
  --compare-run /absolute/path/to/cold-run
```

The restart checker supports dense AdamW, unsharded Torch checkpoints, and TP/PP size one.
Scheduler completion alone does not establish numerical correctness.
After all users of a data root have stopped, its run directories and cache can be deleted to start fresh; shared source snapshots must remain while retained runs depend on them.
A cold run does not replace existing shared cache objects.

## Create an experiment

Copy an example directory and edit its `experiment.toml`.
Name it `<workload>[-variant]-m<source>-i<image>`, using the first 12 hexadecimal characters of the Megatron commit and published image SHA-256.
For image-native commands, omit `-m<source>`; choose a readable workload/variant label and keep the complete directory name within 64 lowercase letters, digits and hyphens.
When changing either pin, rename the experiment directory to match; full hashes in `experiment.toml` remain authoritative.
It owns the intended `nodes`, source commit, image selection, entry point, native Megatron `args`, environment, preparation commands, and procedure.
For ordinary training, replace the entire `[procedure]` table with `kind = "train"`.
For a new batch allocation, `--exclude nid002450` records the excluded node in the resolved resources and forwards it to `sbatch`.

For a component check in the selected committed source, use `[procedure]` with `kind = "probe"` and a positive `timeout` in seconds.
It uses the same source snapshot, device selection, rank rendezvous and private caches as training, but does not hydrate or publish shared caches.
The committed entry point should exit nonzero on failure and print evidence to the per-rank logs.
By default a probe passes no checkpoint arguments.
For a fit probe that needs save timing without cache publication, set `checkpoint = true`, supply a `validation` script, and use a final-only synchronous `torch_dist` save (`--save-interval` equal to `--train-iters`).
The runner supplies the fresh checkpoint directory; inventory and timing do not prove integrity or restoration.
For a bounded probe, `memory_telemetry = true` appends host memory and process-tree samples to `output/host-memory-rank-*.jsonl` from the training supervisors.
Node leads also record `/proc/meminfo`, shared-memory usage, and visible memory cgroups.
An optional `memory_mapping_ranks` list samples the largest resident mappings of the selected training processes, using `/proc/<pid>/smaps` metadata when readable.
Use `kind = "restart"` with an explicit `split` and `validation` script for restart validation, as in the dense examples.
For image-native tests, use `kind = "commands"` with explicit command argument arrays and a timeout in seconds, as in the collectives example.
For source changes, commit them in your Megatron checkout and update `[source].commit`; pushing is not required.
Site settings belong in the site file, and reusable execution logic belongs in `src/apertus_amd/`.

### Experiment validation

Workload-specific instrumentation and checks live under `experiments/validation/`, shared by experiments that need the same validation.
An optional `[procedure].validation` names a self-contained Python script relative to `experiment.toml`.
The runner copies it into the run directory; for training procedures it calls `validation.py train OUTPUT SOURCE ENTRYPOINT [ARGS...]` for each phase, then `validation.py check RUN` after all ranks finish.
The training wrapper can call `apertus_amd.entrypoint.train(..., before_run=...)` to install its instrumentation while retaining the common source verification.
The check command writes `RUN/output/checks.json` and must exit nonzero on failure; cache publication follows successful checks.
For `--compare-run`, the validator also compares against `RUN/reference.json`.
The shared runtime does not interpret model classes, optimizer internals, or checkpoint formats.

## Build and publish images

The image recipes live in a separate repository:

```bash
git clone --branch apps/apertus2-megatron-rocm-imanol \
  https://github.com/boeschf/alps-extended-images.git ../alps-extended-images
./scripts/build.py --source ../alps-extended-images --list
```

Building requires a prepared environment/allocation with Podman, Enroot, and SquashFS tools, plus write access to the publication store.
Use native rootless Podman with subordinate UID/GID mappings and owned node-local storage; package installation needs to assign ownership to users inside the image.
The tools do not allocate compute resources or configure Podman storage.
Run the build commands on that prepared build node, from this repository's root.
Set `TMPDIR` to an owned node-local directory with room for the unpacked image; export staging there avoids slow small-file writes to shared storage.
The final image and evidence go to `--output`; `evidence/export-workspace.json` records the temporary workspace, which is removed after successful export verification and retained on failure.
The build script automatically works around the known Enroot Podman cleanup bug when it detects the affected helper, using a private library copy and recording the patch and hashes in the build evidence.
It discovers the helper location from the installed Enroot launcher or honors `ENROOT_LIBRARY_PATH` for a custom installation.
Actual export failures still fail the build, and publication requires a successful full filesystem-read check.
On a failed import, the private Enroot workaround retains its temporary data and container for diagnosis; on a successful import, cleanup failures now fail the build rather than being hidden.
For a separately supervised build, standalone `build.py --defer-export-cleanup` records exact cleanup objects in `evidence/deferred-cleanup.json` and leaves the export workspace and Enroot container intact.
The caller must verify health and child-process quiescence before cleaning those objects and must enforce its requested cleanup checks before publication; the combined wrapper does not expose this option.
For the audited Enroot daemon-import protocol, the private patch also moves inline container removal into that single cleanup owner; unknown daemon-import bodies are refused rather than partially patched.
Python callers may also pass `phase_gate` to `build()` to refuse a named build/export/read step or automatic export-workspace cleanup before it starts.

### Build a base, then its application image

Choose a new shared output directory for each build; existing output directories are rejected.
The example below builds the Primus 26.8 base and its Apertus2 application image.
Keep both builds on the same node and in the same Podman storage so the application build can find the locally tagged base.
Use the same `IMAGE_PREFIX` for both if you override the default `localhost/alps-images`.

```bash
export RECIPES="$(cd ../alps-extended-images && pwd)"
export BUILDS="$PWD/artifacts/my-image-builds"
export IMAGE_STORE=/path/to/writable/shared/image-store

./scripts/build.py --source "$RECIPES" \
  --output "$BUILDS/primus268-base" base rocm primus 26.8
./scripts/build.py --source "$RECIPES" \
  --output "$BUILDS/apertus268" app apertus-2 megatron-primus268-rocm
```

The build tool snapshots the working recipe context, builds from that snapshot, and verifies the exported image.
Each successful output contains `image.sqsh`, `source.tar.gz`, `provenance.json`, and logs in `evidence/`.
A failed build retains its workspace and logs.
For a standalone ROCm 10 base instead, use selector `base rocm pytorch rocm10.0-ubuntu24.04-py3.12-torch2.13` with its own output directory.

### Publish and select the image

Publication can run independently on a node with access to the build outputs and destination store:

```bash
PUBLISHED_IMAGE=$(./scripts/publish.py "$BUILDS/apertus268/image.sqsh" \
  "$BUILDS/apertus268/source.tar.gz" "$BUILDS/apertus268/provenance.json" \
  --store "$IMAGE_STORE")
printf '%s\n' "$PUBLISHED_IMAGE"
```

The publisher prints `<store>/objects/sha256/<sha256>/image.sqsh` and stores immutable checksum-addressed artifacts.
The registry supports multiple publishers in its owning group (`csstaff` for the shared store).
The publisher ensures group write access and public read/traverse access on the store, `objects/`, and `objects/sha256/`, even under a restrictive umask.
Shared directories use setgid to retain group ownership and sticky bits to protect other publishers' entries; newly created public directories use `03775`, and `.staging` and `.locks` use `03770`.
Individual staging directories remain publisher-private until publication; published object directories use `0755` and artifact files use `0644`.
The store's parent directories must also permit colleagues to traverse them.
Set an entry in your site's `[image_stores]` table to `$IMAGE_STORE`, then set the experiment's `[image].store` to that entry's name and `[image].sha256` to the printed image's parent directory name.
To publish the base for collective tests, pass its three output files to the same publisher and select its checksum in the collective experiment.
Publication verifies artifact integrity; GPU and multi-node correctness require running the workloads described above.

### Register an externally imported image

For a SquashFS you already imported, `scripts/register-image.py` uses the same publisher and adds the store to an existing site file:

```bash
./scripts/register-image.py "$IMPORTED_IMAGE" --reference "$REGISTRY_REFERENCE" \
  --store-name imported --store "$IMAGE_STORE" --site local.toml
```

Keep `publish.py` beside this helper.
The command prints the published image's SHA-256 and leaves the input image in place.
The registry reference is caller-supplied provenance; the helper does not verify that the SquashFS came from that reference.

### Combined build and publish

`scripts/build-publish.py` combines both stages in a temporary workspace, removes it after success, and retains it on failure:

```bash
./scripts/build-publish.py --source "$RECIPES" --store "$IMAGE_STORE" \
  base rocm pytorch rocm10.0-ubuntu24.04-py3.12-torch2.13
```

The scripts are independently copyable; the combined wrapper needs `build.py` and `publish.py` beside it.
Use each script's `--help` for build/export options.

## Development

Run `uv run --locked pytest -q` for CPU and scheduler-stub checks.
Contributor conventions are in [AGENTS.md](AGENTS.md).
