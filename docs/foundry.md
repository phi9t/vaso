# Foundry build reference

Start with the [first build](first-build.md) for a new estate. Use this
reference to change the selection, run more builds in a prepared estate,
understand cache hits or invoke an individual Bazel target. Run commands
from the repository root.

## Build variants unattended

A **variant** pairs one CUDA line with one profile. Preview all four
variants, including the required local archives and expected paths, without
an estate or a download. Add `--json` for a machine-readable plan.

```sh
foundry/build.sh --line all --profile all --explain
```

| Option | Choices | Effect |
|---|---|---|
| `--line` | `cu129` (default), `cu130`, `all` | Selects a CUDA ecosystem and prepared rootfs per line |
| `--profile` | `torch` (default), `jax`, `all` | Torch requests PyTorch, torchvision, torchaudio and Triton wheels. JAX requests the jaxlib release wheelhouse. |
| `--estate-root` | Absolute path or `VASO_ESTATE_ROOT` | Stores prepared roots, inputs, caches, logs and outputs |
| `--seed-estate` | Path to a source estate | Allows reuse of source blobs after SHA-256 verification |
| `--fetch` | Off by default | Allows separate acquisition of missing modules and eligible pinned sources |
| `--explain` | Optional `--json` | Print selection, local pins and paths without starting a run. JSON includes build arguments. |
| `--status` | Read-only | Show the latest attempt, including failures. |
| `--check-wheels` | Read-only | Require the latest build to have a complete wheel inventory, check sizes and ZIP metadata, then print paths. |
| `--prepare-only` | Off by default | Stops after preflight and input preparation |

The [selection module](../foundry/tools/build_selection.py) defines the lines,
profiles, targets and explicit tokens that enable expensive actions.
[The runner](../foundry/tools/build_variants.py) checks the estate, driver,
rootfs locks and tools. It then prepares inputs once and runs one offline
Bazel invocation per variant, serially, inside Insula.

### Build JAX without a source seed

Use a prepared `cu129` rootfs as in the [first build](first-build.md).
The JAX plan lists no local-only archive pins. Use `--fetch` for acquisition.
Preparation still needs a working module mirror or access to upstream hosts.

```sh
foundry/build.sh --line cu129 --profile jax --prepare-only --fetch
foundry/build.sh --line cu129 --profile jax
```

### Build the full matrix

Prepare both rootfs lines in the same estate. If you followed the Torch
example, construct the second line below and keep `seed` set to the estate
with the PyTorch archive. If that archive is already in the target estate's
repository cache, you can omit `--seed-estate "$seed"`.

```sh
insula/rootfs/prepare.sh build --line cu130 --fetch
foundry/build.sh --line all --profile all --prepare-only --fetch \
  --seed-estate "$seed"
foundry/build.sh --line all --profile all
```

For normal development, repeat the build command with only the affected
line and profile. The runner reuses eligible outputs in the same estate.

### How input preparation works

1. With `--fetch`, the runner first checks any required local archives.
   A missing archive stops the run before module acquisition.
2. [The module mirror](../foundry/tools/bcr_mirror.py) checks the pinned
   Bazel Central Registry (BCR) files in `sources/bcr` and seeds the
   repository cache. It can acquire missing files on the host with the
   runner's `--fetch`. `--seed-estate` alone does not import the mirror.
3. [Input discovery](../foundry/tools/build_inputs.py) reads the module
   declarations, package rules and runtime dependencies. It adds the
   Python pin from the verified `rules_python` archive. JAX also needs its
   nested archives and Python wheels in `sources/jax/distdir`.
4. The runner checks source hashes in the current and seed estates. It
   searches the repository cache, `vaso/cache/build-inputs/<sha256>`
   and source archive directories. Offline runs write `missing-inputs.json`
   when this inventory is incomplete.
5. With `--fetch`, missing sources with usable HTTPS URLs pass through
   `insula/run.sh --phase fetch` with an explicit SHA-256. Failures remain
   in the logs even if another mirror succeeds. The runner verifies bytes
   before installation and ignores partial downloads. Completed downloads
   can supply a retry if repository cache installation failed.

### Bazel execution and cache reuse

| State | Scope | Reused when |
|---|---|---|
| Repository cache and source archives | Estate | A source hash matches |
| Output base | CUDA line and profile | The same variant runs again in this estate |
| Bazel disk cache | CUDA line, shared across profiles | A complete action key and declared inputs match |

Bazel 9.2 runs local actions. A PyTorch action runs its committed
CMake/Ninja plan and emits a prefix tree and a wheel. Its individual
C++ compilations happen inside the action. A change to source, plan,
toolchain, rootfs identity or dependency manifest can rerun that entire
action. torchvision and torchaudio depend on the PyTorch prefix. Independent
actions remain reusable. Release-wheel repair runs separately, so a
provenance-only change can reuse compiled output.

```text
[15 / 26] Building native PyTorch wheel ...; 584s local, disk-cache
```

Here Bazel has finished 15 of 26 actions. The PyTorch action has been
running locally for 584 seconds. `disk-cache` means the backend is enabled.
Look at the completed run's Bazel events for evidence of cache hits.

### Rebuild with empty native caches

Use a **complete** seed estate with both prepared rootfs lines, a pinned
BCR mirror and all source inputs. This step needs more than the PyTorch
archive from the first build.

```sh
foundry/full_rebuild.sh --seed-estate "$VASO_ESTATE_ROOT"
```

The wrapper prints the new estate path. It links the seed's rootfs lines,
copies the BCR mirror and passes `--seed-estate` for the remaining sources.
Keep the seed's rootfs files available and immutable. Output bases, action
caches, nested build caches and native state start empty. The default parent
is the seed's parent. Override it with `--estate-parent`. Environment
equivalents are `VASO_FULL_REBUILD_SEED_ESTATE` and
`VASO_FULL_REBUILD_ESTATE_PARENT`. Use the printed **new** path with
`--estate-root` when checking status.

### Monitor or recover a run

Only one variant runner can own an estate at a time. The runner closes
stdin and never prompts. For a detached launch in a fully prepared estate,
give the launcher its own log so a retry preserves earlier output.

```sh
runs="$VASO_ESTATE_ROOT/agents/build-variants"
mkdir -p "$runs"
launcher=$(mktemp "$runs/launcher.XXXXXXXX")
nohup foundry/build.sh --line all --profile all \
  > "$launcher" 2>&1 < /dev/null &
echo "$launcher"
```

Check progress from the same checkout and estate.

```sh
foundry/build.sh --estate-root "$VASO_ESTATE_ROOT" --status
```

Use `--status-interval SECONDS` on the **launch** command to change the
30-second update interval. `--color auto|always|never` controls terminal
color. Each attempt has a directory under `agents/build-variants/`.

| Record | Use |
|---|---|
| `latest.json` in the parent directory | Read the latest phase, current stage, counts and path to the full summary |
| `summary.json` | Inspect the exact targets, stage logs, per-variant states, Bazel event paths and wheel inventory |
| `events.jsonl` | Follow the runner's append-only history |
| `<line>-<profile>-events.jsonl` | Inspect Bazel events for that variant |
| `result.txt` | Review the terminal result and failure log excerpts |

The CLI returns 2 on a malformed pointer or unreadable report. It falls
back to older history only if the pointer or selected summary file is
missing. A failed stage stops the matrix and keeps earlier results.
Successful preparation yields `prepared`. A `built` run has materialized
wheels for every requested target with matching recorded sizes. Runtime
and content checks belong to [qualification](operator-guide.md#build-and-qualify).

Keep the checkout fixed during the run. Changes to tracked or non-ignored
untracked files fail the next fingerprint check. Foundry excludes untracked
files under the top-level `.scratch/` so retained work can grow there.
Cancellation signals the stage process group and allows 15 seconds for
shutdown before killing the remaining processes. If the runner dies before
writing a final state, the next lock owner marks the stale run `abandoned`.

## Build interface

Use the [first build](first-build.md) for construction and the
[operator guide](operator-guide.md#restore-a-rootfs-and-wheels) for a
pinned bundle. Both routes run `insula/rootfs/prepare.sh`, which installs
the tools from `insula/rootfs/foundry_tools.lock.json` and verifies the
rootfs before making the complete selection visible. The installed
`/opt/vaso/foundry-tools.json` records tool identities and file digests.

The variant runner handles the BCR mirror automatically. To inspect an
existing mirror, use `--check`. To seed the repository cache from those
files, use `--offline`. Running this specialist command without either
flag permits acquisition.

```sh
python3 -B foundry/tools/bcr_mirror.py --estate-root "$VASO_ESTATE_ROOT" --check
python3 -B foundry/tools/bcr_mirror.py --estate-root "$VASO_ESTATE_ROOT" --offline
```

To work on a single target, invoke `foundry/run.sh` with an explicit
profile, line and token. This example enables the expensive PyTorch action
in a prepared build estate. The token is a Bazel build setting.

```sh
export VASO_CUDA_LINE=cu129
export VASO_PROFILE=torch
foundry/run.sh --bazel-build //native/pytorch:pytorch_action \
  --//native/pytorch:token=build-native-pytorch
```

Inspect the package's `BUILD.bazel` for other targets and tokens.
`VASO_PROFILE=jax` selects the JAX graph. `run.sh --jaxlib-prefetch`
provisions the nested archive and Python wheel inputs for a direct build.
`VASO_JAXLIB_MAX_JOBS` selects up to 96 CPU slots through lease-owned
runtime state. This scheduling choice is outside native input identity.

## Deploy published wheels

The [restore walkthrough](operator-guide.md#restore-a-rootfs-and-wheels)
covers private GHCR acquisition and a single-GPU smoke test. The release
runner installs verified requirements offline with bundled Python. It can
run independently of the build output bases and native prefixes.

The [deployment report](../tools/publish/fresh-estate-verification.json)
records digest pulls and single-GPU checks on both CUDA lines. The
[multi-GPU report](../tools/publish/multigpu-qualification.json) and
[CUDA 13 JAX retry](../tools/publish/cu130-jax-qualification-retry.json)
preserve the original timeout and later passing attempt separately.
Check [status and evidence](status.md) for the scope of these results.

## Module and data ownership

Paths are relative to `foundry/`.

| Path | Contract |
|---|---|
| `MODULE.bazel`, `tools/graph_repo.bzl` | Materialize checked graph nodes as Bazel repositories |
| `locks/` | Profile package, version, source, and dependency selections |
| `native/` | Adapted package rules, patches, and shared plan executor |
| `plans/` | Committed plans, schema, and native input/key snapshots |
| `toolchains/` | Declared compiler/tool requirements and input closures |
| `workloads/` | Checks of built artifacts, ABI, functionality, and GPUs |
| `examples/` | Consumers exercising prefix/wheel interfaces |
| `tools/` | Build-contract validation and graph materialization |
| `docs/recipes/` | Package-specific reference recipes and provenance |

The top-level `insula/` owns estate placement, rootfs construction, and generic execution.
Compatibility paths under `rootfs/` and `tools/{estate,overlay_root}.py` expose
the same implementation to existing Bazel labels and callers. The ecosystem
lock remains at its existing input path and is linked from insula, preserving
native input identity.

The compiler policy uses rootfs GCC for PyTorch and Triton's host code,
and rootfs Clang for jaxlib. LLVM library and source identity have a
separate contract. See `tools/compiler_pathways.json`, selected plans and
[toolchain decisions](reference/foundry/toolchain-and-profiles.md).

## Verification and build stability

For native changes, follow [build stability](agents/build-stability.md).
Run the impact check and plan-key snapshot, use an owned output base
and keep sandbox paths fixed. See [development](development.md) for host
checks, [verification](verification.md) for operational acceptance and
[the operator guide](operator-guide.md#build-and-qualify) for GPU workloads.

## Consumer examples

The [consumer examples](../foundry/examples/consumers/) exercise native
prefixes and wheels from C/C++, Rust and Python. Workloads cover CUTLASS
GEMM, rasterization, scatter and NVSHMEM.

## Reference material

Foundry adapts Spack recipes and graphs into checked-in definitions.
Keep the recipe provenance and graph-to-Bazel mapping when changing a
package. Capture tools, `migration_ledger.json` and `formal/build_migration/`
are historical adaptation aids. The ordinary `--bazel-build` path uses the
checked-in profile lock directly.

For direct `run.sh` invocations, `VASO_BAZEL_OB` and
`VASO_BAZEL_DISK_CACHE` select absolute host directories on owned storage.
Their sandbox paths stay `/vaso-bazel-ob` and
`/vaso/lines/<line>/cache/bazel/disk-cache`. Keep the mount points as
directories so they resolve inside the rootfs. The variant runner selects
its own paths inside the estate.
