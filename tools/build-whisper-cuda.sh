#!/usr/bin/env bash
# Builds the GPU Whisper backend as target/release/inferr-whisper-cuda (picked up by `cuda: true`).
# Kernels are compiled for this machine's GPU only (CMAKE_CUDA_ARCHITECTURES=native): ggml's
# default list of architectures multiplies the CUDA compile time. Needs the CUDA toolkit.
# usage: tools/build-whisper-cuda.sh [arch list, e.g. "86;89"]
set -eu
cd "$(dirname "$0")/.."
CMAKE_CUDA_ARCHITECTURES="${1:-native}" cargo build --release -p inferr-whisper --features cuda \
  --target-dir target/whisper-cuda
exe=inferr-whisper$( [ "${OS:-}" = Windows_NT ] && echo .exe )
cp "target/whisper-cuda/release/$exe" "target/release/${exe/whisper/whisper-cuda}"
echo "built target/release/${exe/whisper/whisper-cuda}"
