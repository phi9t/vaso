# Build your first wheels

Start with JAX on CUDA 12.9 to build from public source pins. The Torch
profile uses the same workflow and **also needs a specific PyTorch source
archive**. This guide covers both paths.

Run the commands from the checkout root in one Bash session. Stop at the
first failed command. Keep your checkout unchanged during a run.

## 1. Inspect the checkout and plan

Use a clean Git checkout and Python 3.11 or newer. This step works without
Docker, a GPU, a private registry login or a prepared estate.

```bash
git status --short
git rev-parse HEAD
python3 -B tools/ci/check_source.py
profile=jax
foundry/build.sh --line cu129 --profile "$profile" --explain --fetch
```

Expect an empty Git status and record the commit. A **line** selects a CUDA
ecosystem. A **profile** selects packages. Look for
`//native/jaxlib:jaxlib_release_wheels`. The plural matters because the
target produces a wheelhouse. For a tour of how a Bazel target, its sources
and its build plan fit together, [follow the PyTorch example](code-tour.md#follow-one-build).

### Before downloading sources

Use a Linux x86-64 host with working unprivileged Bubblewrap namespaces,
NVIDIA driver libraries and `/dev/nvidia*` devices. The build runner requests
zero GPU leases, but its preflight still requires the driver and devices,
even for `--prepare-only`. Runtime GPU qualification is separate.

You need Bash, Git, Python 3.11 or newer, GNU coreutils, `tar`, `zstd`,
`curl`, `flock`, `dpkg-deb`, Docker access and network access to the pinned
images, packages and sources. Check both Docker's storage and the disk
where you plan to build. Foundry checks for 100 GiB free on the estate
volume at preflight. Reserve extra space for images, sources, compilation
and caches so that check will still pass after provisioning.

## 2. Choose an input path

For **JAX**, run the following block to start without a seed. The declared
sources have HTTPS routes, and the build will verify downloaded bytes against
their pins. Upstream availability and the module mirror are still required.

```bash
profile=jax
seed_args=()
```

### Torch only

Use the following block **only for Torch** if you have the
pinned PyTorch archive. Set `seed` to a directory containing
`sources/pytorch/distdir/` with the file from the preview. This can be a
small seed directory with just the one archive. Only verified source bytes
are imported.

```bash
profile=torch
seed="$HOME/vaso-seed"
seed_args=(--seed-estate "$seed")
set -o pipefail
foundry/build.sh --line cu129 --profile torch --explain --json |
  python3 -c '
import json, sys
for item in json.load(sys.stdin)["local_inputs"]:
    print(item["sha256"], item["filename"], sep="  ")
' | (cd "$seed/sources/pytorch/distdir" && sha256sum --check -)
```

Expect `OK` before continuing. The [manifest](../foundry/native/pytorch/pytorch-v2.14.0-2b3ec348-submodules.json)
identifies the recursive archive, upstream commit and submodules. A GitHub
tag tarball omits submodules. Even packing a clean recursive checkout with
the documented options produced a different digest in testing. There is no
verified public download for this input. If you lack a matching seed, use
JAX or obtain the exact archive from a trusted build estate. Keep the pin
unchanged.

## 3. Prepare the root filesystem

Choose a new disk-backed directory you own outside the checkout, the seed,
`/tmp` and `/var/tmp`. Adjust the example if your home filesystem is small.

```bash
export VASO_ESTATE_ROOT="$HOME/vaso-estates/$profile-cu129"
export VASO_CUDA_LINE=cu129
python3 -B insula/estate/estate.py \
  --root "$VASO_ESTATE_ROOT" --required-gib 100 --materialize
insula/rootfs/prepare.sh build --line cu129 --fetch
```

Materialization creates the directory layout. The second command constructs
the Linux root filesystem (**rootfs**) from the CUDA lock with Docker,
installs the pinned build tools and verifies the result. Look for `prepared`
or `reused` in its JSON output. The line lives at
`$VASO_ESTATE_ROOT/rootfs-lines/cu129`. Matching retries verify it in place.

## 4. Prepare inputs, then build offline

```bash
foundry/build.sh --line cu129 --profile "$profile" "${seed_args[@]}" --fetch --prepare-only
```

This checks the host and rootfs, prepares the Bazel module mirror in the
new estate, and uses verified local or downloaded source files to populate
the repository cache. `--fetch` authorizes downloading missing
modules and eligible pinned inputs.
Wait for `PREPARED` before starting the full profile.

```bash
foundry/build.sh --line cu129 --profile "$profile"
```

The second invocation rechecks the inputs offline, then runs one Bazel
build for the chosen profile inside Insula. In another terminal, point at the
same estate to follow its progress. For the Torch path, use `torch-cu129`.

```bash
foundry/build.sh --estate-root "$HOME/vaso-estates/jax-cu129" --status
```

Expect a final `BUILT` and a zero exit code from the **build** command.
`--status` reports the most recent attempt, including a failed attempt.
Its own exit code only tells you whether it could read the report.

## 5. Locate and check the wheels

Run this before starting another attempt. It selects the same latest run
as `--status` and prints the wheel paths only after the checks pass.

```bash
foundry/build.sh --check-wheels
```

The check requires a completed matrix, one or more wheels per requested
target, the recorded sizes and a `.dist-info/WHEEL` entry in each ZIP.
It reads the archive directory without installing packages. It does not
establish content integrity, importability or runtime compatibility.

Keep the summary path with your commit. The wheels live in Bazel's output
base, so later builds can replace them. Use the
[operator guide](operator-guide.md#build-and-qualify) for runtime tests and
the [qualification policy](release-qualification.md) for release evidence.

## Recover from a failed attempt

| Symptom | Where to look and what to do |
|---|---|
| Rootfs construction failed | Open the printed attempt directory under `agents/rootfs-prepare/`. Correct the cause and retry. Use a fresh estate if an existing line conflicts with this checkout. |
| Preflight failed | Read the named stage log. Check free space, driver paths and rootfs selection before retrying. |
| Module mirror or source missing | Rerun step 4's preparation with `--fetch` and the correct seed. Offline archive failures list missing pins in `missing-inputs.json` after the mirror check passes. |
| Build stopped | Read `result.txt` and the failed stage log beside the summary. After fixing the cause, repeat the build in the same estate to reuse valid cache entries. |
| Another runner owns the estate | Check `--status`. Wait for the active run to exit before retrying. |

For another CUDA line or a rebuild with empty native caches, see
[Foundry build variants](foundry.md#build-variants-unattended).
