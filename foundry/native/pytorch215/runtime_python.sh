#!/bin/bash
# Entry point for the captured cu126 SM90 perf-r4 wheel/rootfs layout.
set -euo pipefail
export PATH=/opt/vaso/torch-runtime/bin:/opt/vaso/cmake/bin:/opt/vaso/python-deps/bin:/opt/vaso/cuda/bin:/usr/local/bin:/usr/bin:/bin
export PYTHONPATH=/opt/vaso/torch-runtime:/opt/vaso/python-deps
export LD_LIBRARY_PATH=/run/insula/nvidia:/opt/vaso/cuda/lib64:/usr/local/lib
export CUDA_HOME=/opt/vaso/cuda
export CC=gcc CXX=g++
export TRITON_LIBCUDA_PATH=/run/insula/nvidia
export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-/opt/vaso/cuda/bin/ptxas}"
export TRITON_PTXAS_BLACKWELL_PATH="${TRITON_PTXAS_BLACKWELL_PATH:-/opt/vaso/cuda/bin/ptxas}"
export CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-LAZY}"
export USE_LIBUV="${USE_LIBUV:-1}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-/project/vaso-cache/perf-r4/cuda}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/project/vaso-cache/perf-r4/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/project/vaso-cache/perf-r4/inductor}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
exec /usr/local/bin/python3 "$@"
