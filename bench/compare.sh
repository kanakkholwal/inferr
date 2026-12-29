#!/usr/bin/env bash
# Decode/prefill comparison: llama.cpp CUDA vs inferr, same models, back to back.
# usage: bench/compare.sh [model-file ...]   (default: LFM3 + Qwen3.5-4B)
set -u
cd "$(dirname "$0")/.."
D="${MODELS:-$APPDATA/com.nexonauts.airlock/models/llm}"
BOSF="${BOS:+--bos}"   # BOS=1 bench/compare.sh ... for models that need it on raw prompts
models=("$@")
[ ${#models[@]} -eq 0 ] && models=(LFM3-1.7B-Q4_K_M.gguf Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf)
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
for f in "${models[@]}"; do
  echo "== $f"
  ./vendor/llama-cuda/llama-bench.exe -m "$D/$f" -ngl 99 -fa 1 -p 512 -n 128 -r 3 2>&1 | grep -E "pp512|tg128" | awk -F'|' '{print "  llama.cpp", $8, $9}'
  ./target/release/inferr.exe gen -m "$D/$f" -n 129 $BOSF 2>&1 | grep -E "decode" | sed 's/^/  inferr short: /'
  ./target/release/inferr.exe gen -m "$D/$f" -f bench/prompt_long.txt -n 33 $BOSF 2>&1 | grep -E "prefill" | sed 's/^/  inferr long:  /'
  ./target/release/inferr.exe spec -m "$D/$f" -f bench/p_code.txt -n 300 --chat 2>&1 | grep greedy | sed 's/^/  inferr spec code: /'
done
