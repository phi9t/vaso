# Pinned PyTorch source-wheel builds

`foundry/build.sh --source` is the explicit Vaso source-wheel path for the
PyTorch 2.15 / CUDA 12.6 source profiles. It preserves the established 2.14
Bazel release actions. This path executes PyTorch's PEP517/CMake/Ninja wheel
build inside Insula with an externally provisioned, sealed developer rootfs;
it does not claim the existing Bazel dependency graph has been migrated.

```sh
foundry/build.sh --source --site /path/to/site.json --jobs 3 build
foundry/build.sh --source --site /path/to/site.json status
foundry/build.sh --source --site /path/to/site.json --resume build
```

The external site JSON provides `estate_root`, `rootfs`, and `source_archive`.
The source archive SHA256 and compiler flags are owned by
`profiles/cu126-sm61-r4.json`, not supplied by ambient environment. All tools
and providers must be inside the selected rootfs at `/opt/vaso`; the rootfs
manifest is `opt/vaso/build-manifest.json`. This source profile uses CPython
3.12, CUDA 12.6, SM61, system NCCL, cuDNN and Kineto. Optional CPU-quantization,
FlashAttention, sparse-Lt, NVSHMEM and vendor backends are deliberately off.

The controller checks source archive identity, uses safe extraction, verifies
critical submodule files, and owns one writer lock per profile. Preparation is
idempotent. Resume requires identical source/profile/rootfs manifest identities.
Each attempt has a separate log and an atomic `status.json`; interruptions and
timeouts terminate the owned process group. No GPU is required for compilation.

A produced wheel is marked `runtime_qualified=false` until separate CUDA/NCCL,
training and profiler tests pass. Build success must not be inferred from a
successful compiler probe, generated Ninja graph or availability of an API name.
The side-by-side CUDA13 CUPTI experiment is not enabled for SM61: CUDA13.3's
published CUPTI Activity and Callback support begins at compute capability 7.5.

The r2 profile carries one exact, hash-checked Kineto source edit: formatting
device JSON braces with the already-used fmt library avoids GCC 12's
`-Wrestrict` diagnostic on literal-plus-rvalue-string concatenation. The
original warning-as-error flags remain intact. Patch preimage and postimage
are part of the profile; an upstream source mismatch fails before compilation.
The initial failed profile and its logs are retained separately.

The r3 profile additionally verifies required CUDA/CUPTI/cuDNN/NCCL/NVML and
Python development headers before starting an expensive source build. NVML
headers are a build input, not permission to update the host NVIDIA driver.

## Metadata identity migration

The v2 source-build receipt stores exact UTF-8 profile, rootfs-manifest, driver, and entry-script bytes instead of hashing individual small files. Source edits compare literal pre/postimages; archive and wheel SHA-256 checks remain. Old v1 receipts intentionally do not resume under the new driver: create a fresh named build rather than rewriting an active receipt. Existing running builds and their checkouts are not modified by this migration.


## CUDA 12.6 developer-header closure and Pascal qualification

The r4 profile also requires the complete 44-header nested NCCL tree, along
with CUDA 12.6 profiler API headers (cudaProfiler.h and cuda_profiler_api.h)
at both include paths. Missing or altered headers fail before native
compilation; stage pinned upstream packages into a **new** rootfs and seal
its manifest rather than modifying an existing build's rootfs. The
provider_headers.py preparer materializes and validates the complete declared
header tree from a separate pinned source directory before sealing.

PyTorch 2.15 defaults to the nccl2 backend on this fixture: its collectives
are captured by a c10d FlightRecorderHook and dumped using
_dump_fr_trace(backend="nccl2"). The legacy _dump_nccl_trace()
API returns an empty ring in this case. Runtime acceptance requires
nonempty entries from the correct backend, both GPUs, and actual kernels;
no old installation or Kineto-only result substitutes for Flight Recorder.

## Hopper performance profile

Select the separate Hopper profile explicitly:

```sh
foundry/build.sh --source --site /path/to/site.json \
  --profile foundry/native/pytorch215/profiles/cu126-sm90-perf-r4.json \
  --jobs 32 build
```

This profile builds explicit SM90 code and enables bundled FlashAttention,
memory-efficient SDPA, and TensorPipe with its pinned libuv 1.51.0. The last
feature supplies the TCPStore backend used by the normal torchrun agent.
It retains the source-built system NCCL, CUDA 12.6, cuDNN and Kineto inputs.
Gloo's independent libuv transport option is not needed for TCPStore support.

The archive pin identifies a complete recursive PyTorch v2.15.0 archive:
upstream commit 31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457 and all pinned
submodules, including FlashAttention and TensorPipe/libuv. Prepare the
matching declared archive and developer rootfs before calling the source
build. This is the focused PEP517/CMake/Ninja route; it does not qualify
the full canonical Bazel dependency graph. Use a fresh profile/build
directory when compiler flags change, preserving the prior working wheel.

Qualification passes the profile's architecture to the two-rank worker.
When enabled in the profile, it additionally requires a libuv TCPStore
server/client exchange and forced BF16 FlashAttention/memory-efficient
forward and backward passes. Each fused attention check compares output
and all three input gradients against math SDPA with relative L2 error
at most 0.02 and records the actual backend operator plus CUDA kernels.
Enabling a flag alone does not establish runtime qualification.

For the separately built, pinned Triton 3.9 runtime on an R535 H100 driver,
both assembler paths must select the captured CUDA 12.6 assembler:

```sh
export TRITON_PTXAS_PATH=/opt/vaso/cuda/bin/ptxas
export TRITON_PTXAS_BLACKWELL_PATH=/opt/vaso/cuda/bin/ptxas
```

This Triton source selects the BLACKWELL-named tool for SM90 too. The
setting belongs to this tested runtime/driver combination. A libuv-enabled
wheel uses torchrun without the legacy USE_LIBUV=0 workaround. Keep
throughput measurement separate from profiler and numerical-reference
qualification.

The checked-in `runtime_python.sh` entry point captures the measured deployment
layout: the Torch/Triton wheel target at `/opt/vaso/torch-runtime`, Python build
dependencies at `/opt/vaso/python-deps`, and the CUDA SDK at `/opt/vaso/cuda`.
Install it as `/opt/vaso/bin/run-python` while assembling a fresh runtime rootfs.
It selects both assembler paths, defaults the libuv store to enabled, and
retains explicitly supplied cache paths and thread counts. Compiler caches
live in the writable `/project` projection. Supply that projection and the
normal Insula driver mount; the launcher does not create allocations or
modify a host driver.
