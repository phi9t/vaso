# Operator guide

Choose the path that matches what you have.

| Starting point | Next step |
|---|---|
| A checkout on a development machine | [Inspect a checkout](#inspect-a-checkout-without-a-gpu-estate) |
| Linux build host and upstream access | [Build your first wheels](first-build.md) |
| Access to private release artifacts | [Restore a rootfs and wheels](#restore-a-rootfs-and-wheels) |
| A prepared build estate | [Run more builds](foundry.md#build-variants-unattended) or [qualify a candidate](#build-and-qualify) |

An [estate](estate.md) stores the root filesystem (rootfs), acquired inputs,
logs and outputs across runs. The build and release paths need different
inputs. Use the wheel release for execution. A native build also needs a
module mirror and source archives. Consult
[status and evidence](status.md) before treating a run as qualification.

## Prerequisites

Run the command blocks from the repository root in one Bash session.
Stop at a failed command. Keep the checkout fixed during builds.

For the **restore** example, use Linux x86-64 with Bubblewrap and user
namespaces, Python 3.11 or newer, Bash, GNU coreutils, `curl`, gzip-capable
`tar`, `zstd`, `flock` and `dpkg-deb`. GPU execution needs accessible NVIDIA
devices, a compatible driver and `nvidia-smi` for capacity discovery unless
capacity is declared explicitly. Check device ownership across estates.
The preview single-GPU check used a B200.

Choose a fresh directory on disk with room for downloads, extracted files
and run state. Keep it outside the checkout.

```sh
export VASO_ESTATE_ROOT="$HOME/vaso-estates/restore-cu129"
```

## Restore a rootfs and wheels

This path requires network access and private GHCR credentials. The puller
reads `GHCR_TOKEN` or `$VASO_ESTATE_ROOT/publish/ghcr-token`. Store a token
file with mode `600` as described in [publication](agents/publication.md).
Local [rootfs construction](first-build.md) uses Docker and upstream
sources independently of these credentials.

Use the [artifact inventory](../tools/publish/published-artifacts.json)
to select the `cu129` rootfs and the `cu129` Torch release. Set
`ROOTFS_OCI_DIGEST` and `RELEASE_OCI_DIGEST` to the respective `sha256:…`
values after `@` in their `reference` fields. Pull each digest into its own
directory.

```sh
tools/publish/install_oras.sh
tools/publish/artifact_store.py pull \
  --artifact rootfs --line cu129 \
  --digest "$ROOTFS_OCI_DIGEST" \
  --target-dir "$VASO_ESTATE_ROOT/downloads/rootfs-cu129"
tools/publish/artifact_store.py pull \
  --artifact release --profile torch --line cu129 \
  --digest "$RELEASE_OCI_DIGEST" \
  --target-dir "$VASO_ESTATE_ROOT/downloads/release-torch-cu129"
```

The puller verifies hashes and reassembles split archive layers. In the
rootfs inventory entry, `archive` is the filename under
`$VASO_ESTATE_ROOT/downloads/rootfs-cu129/`. Set `ROOTFS_ARCHIVE` to that
full path and `ROOTFS_ARCHIVE_SHA256` to the 64-character `archive_sha256`.
The archive checksum covers the reassembled file. The OCI digest above
covers the manifest. Keep the restored sidecar and bundle metadata together.

```sh
insula/rootfs/prepare.sh restore \
  --bundle "$ROOTFS_ARCHIVE" \
  --line cu129 --digest "$ROOTFS_ARCHIVE_SHA256" --fetch
```

Preparation verifies the archive, ecosystem and tools, then installs the
line at `$VASO_ESTATE_ROOT/rootfs-lines/cu129`. `--fetch` authorizes
acquiring missing pinned tooling. You can omit it if the tools already
exist in `sources/foundry-tools`. Repeating the same selection verifies
and reuses the rootfs. Use a fresh estate for a mismatch, damage or missing
`rootfs-preparation.json` receipt. Leave live roots in place.

Each attempt retains `result.json`, external command logs and any ecosystem
report under `$VASO_ESTATE_ROOT/agents/rootfs-prepare/`. The JSON result
includes the attempt path. SIGINT and SIGTERM stop owned processes and
remove staged work. After a crash, retrying reconciles the interrupted
attempt once any surviving process releases its lock.

Check a Torch release on an idle GPU.

```sh
foundry/insula.sh --line cu129 \
  --release "$VASO_ESTATE_ROOT/downloads/release-torch-cu129" \
  --gpus 1 -- python3 -c \
  'import torch, triton; assert torch.cuda.is_available(); print(torch.__version__, triton.__version__)'
```

The runner creates a virtual environment with bundled Python, installs the
hashed requirements offline and prints the Torch and Triton versions after
the CUDA availability check. Use separate release directories for JAX.
For `cu130`, select that line's matching rootfs and release.

## Enter generic insula execution

A prepared rootfs also supports commands without a build profile. This
example projects the current checkout as the workspace.

```sh
insula/run.sh --line cu129 --workspace "$PWD" -- /bin/sh -c 'pwd'
```

See the [Insula guide](insula.md) for projections, environment, networking
and leases. `--print-argv` previews a request without executing it.

## Build and qualify

Follow the [first build](first-build.md) for a new estate. The
[Foundry guide](foundry.md#build-variants-unattended) covers matrix builds,
detached runs, cache reuse and progress reports.

For a prepared build estate, run the release gate and then check
reproducibility. These checks can launch expensive native builds. Follow
[build stability](agents/build-stability.md) and preserve existing input
identity. A determinism check compares independent runs. Inspect the Bazel
events if you also need to verify that native actions ran without cache hits.

```sh
tools/agents/triumvirate-gate.sh --release --profile torch --line cu129 \
  --acceptance-out "$VASO_ESTATE_ROOT/acceptance-torch-cu129.json"
tools/release/determinism_check.sh --profile torch --line cu129 \
  --work-dir "$VASO_ESTATE_ROOT/determinism/torch-cu129" \
  --out "$VASO_ESTATE_ROOT/determinism/torch-cu129.json"
```

Once both profile output bases exist, run the cross-framework decoder
workload without rebuilding native packages.

```sh
foundry/workloads/nanogpt_speedrun/run.sh \
  --estate-root "$VASO_ESTATE_ROOT" --line cu129 --mode benchmark
```

Retain the attempt's complete `attestation/` directory as a CI artifact, including
on failure. Replay it without a GPU.

```sh
python3 -B foundry/workloads/nanogpt_speedrun/attest.py \
  --verify-bundle /absolute/path/to/attempt/attestation
```

The [speedrun guide](../foundry/workloads/nanogpt_speedrun/README.md) documents
prerequisites, stage deadlines, bounded resume, evidence packaging, matrix scope,
and the rules for numerical and performance claims. Attestations are local and
unsigned. Release qualification is a separate step.

`tools/ci/nightly.sh` wraps both profiles and both CUDA lines. It is
operator-triggered and flocked, runs release gates under leases, and only runs
determinism after those gates pass. Estate-local leases do not guarantee global
physical-GPU ownership.

For candidate-bound repeated execution, use the
[candidate qualification runner](release-qualification.md). It runs the approved
single-GPU preview policy and retains the deferred eight-GPU protocol.

Keep failures and retries as separate records. Treat missing inputs, denied
access, digest mismatches and busy GPUs as failed prerequisites. Preserve
verified artifacts. Publication requires the complete evidence set and
promotion authority.

## Inspect a checkout without a GPU estate

Check the source tree and inspect the full build plan without provisioning
input caches or reserving a GPU.

```sh
python3 -B tools/ci/check_source.py
foundry/build.sh --line all --profile all --explain
```

See [development](development.md) for host tests. For a CPU execution
check against an existing rootfs, follow the
[Bubblewrap acceptance procedure](verification.md#real-insula-operational-acceptance).
