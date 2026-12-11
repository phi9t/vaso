# Vaso

Vaso builds **PyTorch, Triton and JAX from source** for Linux on NVIDIA GPUs.
It can also run an ordinary command in a prepared Linux filesystem. Both paths
use the same execution environment.

- **Insula** decides what a process sees. It mounts a prepared filesystem
  (the *rootfs*), a workspace, selected storage and optional GPU devices
  using [Bubblewrap](https://github.com/containers/bubblewrap).
- **Foundry** decides what to build. It selects pinned sources and package
  plans, then runs Bazel inside Insula. Spack recipes inform those plans.
- The **estate** is a directory on the host. It keeps downloads, rootfs
  bundles, build caches and run records alive across processes.

## See a build before running it

From the checkout root on Linux with Bash and Python 3.11 or newer, run

```bash
foundry/build.sh --line cu129 --profile torch --explain
```

This shows the targets, local archives you need to supply, execution order,
and output locations. The preview works offline without a GPU, an
estate or registry access. JSON also includes the build arguments. Look for `//native/pytorch:pytorch_release_wheel`.
The [code tour](docs/code-tour.md#follow-one-build) traces it to the CUDA
12.9 plan, the compiler action and the wheel.

To compare all four combinations or check the source with Git installed, run

```bash
foundry/build.sh --line all --profile all --explain --json
python3 -B tools/ci/check_source.py
```

## Choose a path

| Goal | Start here |
| --- | --- |
| Build your first wheel from source | [First build](docs/first-build.md) covers the host, source archives, rootfs, build and recovery. |
| Run an existing wheel bundle | [Operator guide](docs/operator-guide.md) covers the private package restore path. |
| Run your own command | [Insula](docs/insula.md) explains how to mount a project and run it without a Docker daemon. |
| Change Vaso | [Contributing](CONTRIBUTING.md) maps changes to tests. The [code tour](docs/code-tour.md) follows the implementation. |

## What a build does

```mermaid
flowchart TD
    Select["Choose CUDA line and profile"] --> Inputs["Collect pinned archives"]
    Select --> Plans["Select package plans and Bazel targets"]
    Root["Prepare or restore a rootfs"] --> Run["Run Bazel in Insula"]
    Inputs --> Run
    Plans --> Run
    Run --> Wheels["Assemble release wheels"]
    Run --> Logs["Save events, logs and run summary"]
    Wheels --> Test["Install and qualify on target hardware"]
```

Choose a CUDA line (`cu129` or `cu130`) and a profile (`torch` includes
Triton, `jax` builds the JAX family). A first build needs a prepared rootfs
and pinned sources. With `--fetch`, JAX has no local-only archive pins.
For Torch, [supply the pinned PyTorch archive](docs/first-build.md#torch-only)
from a prepared seed. After staging, both profiles reuse their inputs offline.
[Foundry](docs/foundry.md) explains the flags and the [estate
guide](docs/estate.md) explains what to keep between builds.

For a PyTorch 2.15 source wheel on CUDA 12.6, follow the
[source build guide](foundry/native/pytorch215/README.md). The default
profile targets Pascal (SM61). H100 users can select the experimental
[Hopper profile](foundry/native/pytorch215/README.md#hopper-performance-profile)
and run its separate two-GPU qualification.

## Release status

**Source preview.** The offline checks exercise the checkout. Native builds
and GPU qualification have separate acceptance criteria. The recorded
prebuilt packages require private registry access. Read [status and
evidence](docs/status.md) before choosing a deployment target.

[Documentation](docs/README.md) · [Architecture](docs/architecture.md) ·
[Glossary](GLOSSARY.md) · [MIT license](LICENSE)
