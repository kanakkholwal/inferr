#!/usr/bin/env bash
# Compares inferr tokenization with llama-tokenize on a few tricky strings for each model.
D="${MODELS:-$APPDATA/com.nexonauts.airlock/models/llm}"
texts=("Hello world" "  two  spaces and\ttabs" $'line1\n\nline3\n' "café naïve 日本語 🤖 émoji" "def f(x):\n    return x**2  # comment" "The year 2026: 12,345.67 items")
for f in LFM3-1.7B-Q4_K_M.gguf Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf gemma-4-E4B-it-Q4_K_M.gguf; do
  ok=0; bad=0
  for t in "${texts[@]}"; do
    a=$(./target/release/inferr.exe tok -m "$D/$f" -p "$t" 2>/dev/null | tr -d ' ')
    b=$(./vendor/llama-cuda/llama-tokenize.exe -m "$D/$f" -p "$t" --ids --no-bos --no-escape 2>/dev/null | tail -1 | tr -d ' ')
    if [ "$a" = "$b" ]; then ok=$((ok+1)); else bad=$((bad+1)); echo "  MISMATCH [$t]: inferr $a vs llama $b"; fi
  done
  echo "$f: $ok match, $bad mismatch"
done
