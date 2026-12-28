#!/usr/bin/env bash
# Writes the machine-local .cargo/config.toml that the whisper backend needs:
# - libclang for bindgen (wheel in a gitignored uv env, no LLVM install)
# - on MSVC, CMake release flags: cmake-rs replaces CMAKE_C_FLAGS_RELEASE with flags that lack
#   /O2, which built whisper.cpp unoptimized (65 s for 8 s of audio).
set -eu
cd "$(dirname "$0")/.."
[ -d .local/clang ] || uv venv -q .local/clang
uv pip install -q --python .local/clang libclang
dir="$(cd .local/clang && pwd)"
mkdir -p .cargo
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    lib="$(cygpath -w "$dir/Lib/site-packages/clang/native")"
    # force: a stale LIBCLANG_PATH in the user environment would otherwise win over cargo's [env]
    cat > .cargo/config.toml <<CFG
[env]
LIBCLANG_PATH = { value = '$lib', force = true }
CMAKE_C_FLAGS_RELEASE = "-nologo -MD -O2 -Ob2 -DNDEBUG"
CMAKE_CXX_FLAGS_RELEASE = "-nologo -MD -O2 -Ob2 -DNDEBUG /EHsc"
CFG
    ;;
  *)
    lib="$(ls -d "$dir"/lib/python*/site-packages/clang/native)"
    printf '[env]\nLIBCLANG_PATH = { value = %s, force = true }\n' "'$lib'" > .cargo/config.toml
    ;;
esac
echo "wrote .cargo/config.toml (LIBCLANG_PATH -> $lib)"
