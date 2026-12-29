#!/usr/bin/env bash
# GPU regression over the local models: logits vs the f32 CPU reference (short and long prompts),
# GEMM prefill vs graph prefill on a 1000-token prompt, speculative output == greedy, prompt cache
# exactness. Prints one row per check and exits 1 on any failure. ~15 min on the 3050 laptop.
# usage: tools/regress.sh [model-file ...]
set -u
cd "$(dirname "$0")/.."
D="${MODELS:-$APPDATA/com.nexonauts.airlock/models/llm}"
BIN=./target/release/inferr.exe
fails=0

report() { # name check verdict detail
  printf "%-8s %-26s %-4s %s\n" "$1" "$2" "$3" "$4"
  [ "$3" = PASS ] || fails=$((fails + 1))
}

# argmax must agree unless the CPU reference itself is a near-tie (gap below the path noise)
judge_check() { # name label limit output
  local line; line=$(echo "$4" | grep "argmax gpu" | tail -1)
  [ -z "$line" ] && { report "$1" "$2" FAIL "no output"; return; }
  local d g c gap
  d=$(echo "$line" | sed -E 's/.*max abs diff ([0-9.]+).*/\1/')
  g=$(echo "$line" | sed -E 's/.*argmax gpu ([0-9]+).*/\1/')
  c=$(echo "$line" | sed -E 's/.*cpu ([0-9]+) \(cpu gap.*/\1/')
  gap=$(echo "$line" | sed -E 's/.*cpu gap ([0-9.]+).*/\1/')
  if awk -v d="$d" -v l="$3" -v g="$g" -v c="$c" -v gap="$gap" 'BEGIN{exit !(d < l && (g == c || gap < 0.35))}'; then
    report "$1" "$2" PASS "diff $d"
  else
    report "$1" "$2" FAIL "diff $d argmax $g vs $c gap $gap"
  fi
}

judge_path() { # name limit output
  local line; line=$(echo "$3" | grep "gemm vs graph" | tail -1)
  local d a b
  d=$(echo "$line" | sed -E 's/.*max diff ([0-9.]+).*/\1/')
  a=$(echo "$line" | sed -E 's/.*argmax ([0-9]+) vs.*/\1/')
  b=$(echo "$line" | sed -E 's/.*vs ([0-9]+)$/\1/')
  if [ -n "$line" ] && awk -v d="$d" -v l="$2" -v a="$a" -v b="$b" 'BEGIN{exit !(d < l && a == b)}'; then
    report "$1" "gemm vs graph (1000 tok)" PASS "diff $d"
  else
    report "$1" "gemm vs graph (1000 tok)" FAIL "${line:-no output}"
  fi
}

run_model() { # file short-name bos limit long-cpu-prompt
  local f="$D/$1" n=$2 b=$3 lim=$4 long=$5 out
  [ -f "$f" ] || { echo "skip $1 (not found)"; return; }
  out=$(BOS=$b "$BIN" check -m "$f" -f bench/prompt_tiny.txt --nt 16 2>&1); judge_check "$n" "cpu check (graphs, 25 tok)" "$lim" "$out"
  out=$(BOS=$b INFERR_FORCE_GEMM=1 "$BIN" check -m "$f" -f "$long" --nt 16 2>&1); judge_check "$n" "cpu check (gemm, $(basename "$long" .txt))" "$lim" "$out"
  out=$(BOS=$b INFERR_FORCE_GEMM=1 "$BIN" pathcheck -m "$f" -f bench/prompt_long.txt 2>&1); judge_path "$n" "$lim" "$out"
  out=$(CHAT=1 SIZES=1,2,4 "$BIN" spec -m "$f" -f bench/p_code.txt -n 200 2>&1 | grep "identical")
  if echo "$out" | grep -q "identical: true"; then report "$n" "spec == greedy" PASS ""; else report "$n" "spec == greedy" FAIL "$out"; fi
  out=$(BOS=$b "$BIN" cachetest -m "$f" -f bench/prompt_long.txt 2>&1 | tail -1)
  if echo "$out" | grep -q "logits max diff 0$"; then report "$n" "prompt cache exact" PASS ""; else report "$n" "prompt cache exact" FAIL "$out"; fi
}

models=("$@")
[ ${#models[@]} -eq 0 ] && models=(LFM3-1.7B-Q4_K_M.gguf Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf gemma-4-E4B-it-Q4_K_M.gguf)
for m in "${models[@]}"; do
  case "$m" in
    LFM3*) run_model "$m" lfm3 "" 1.0 bench/prompt_465.txt ;;   # 465 tokens: past the 256 sliding window
    *Qwen3.5*) run_model "$m" qwen35 "" 1.0 bench/prompt_mid.txt ;;
    gemma-4*) run_model "$m" gemma4 1 1.5 bench/prompt_mid.txt ;;  # CPU reference too slow past ~100 tokens
    *) run_model "$m" "${m%%.*}" "" 1.0 bench/prompt_mid.txt ;;
  esac
done
echo "failures: $fails"
[ "$fails" -eq 0 ]
