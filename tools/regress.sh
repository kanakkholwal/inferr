#!/usr/bin/env bash
# GPU regression over the local models: logits vs the f32 CPU reference (short and long prompts),
# GEMM prefill vs graph prefill on a 1000-token prompt, speculative output == greedy, prompt cache
# exactness, tight-VRAM w4 GEMMs vs the CPU reference. One row per check, exit 1 on any failure.
# ~17 min on the 3050 laptop.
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
  local d a b gap
  d=$(echo "$line" | sed -E 's/.*max diff ([0-9.]+).*/\1/')
  a=$(echo "$line" | sed -E 's/.*argmax ([0-9]+) vs.*/\1/')
  b=$(echo "$line" | sed -E 's/.*vs ([0-9]+) \(gap.*/\1/')
  gap=$(echo "$line" | sed -E 's/.*\(gap ([0-9.]+)\)$/\1/')
  # a flipped argmax is fine when the graph path's own top-2 gap is within path noise
  if [ -n "$line" ] && awk -v d="$d" -v l="$2" -v a="$a" -v b="$b" -v gap="$gap" 'BEGIN{exit !(d < l && (a == b || gap < 0.35))}'; then
    report "$1" "gemm vs graph (1000 tok)" PASS "diff $d$([ "$a" != "$b" ] && echo " (near-tie, gap $gap)")"
  else
    report "$1" "gemm vs graph (1000 tok)" FAIL "${line:-no output}"
  fi
}

run_model() { # file short-name bos limit long-cpu-prompt
  local f="$D/$1" n=$2 lim=$4 long=$5 out bos=""
  [ -n "$3" ] && bos=--bos
  [ -f "$f" ] || { echo "skip $1 (not found)"; return; }
  out=$("$BIN" check -m "$f" -f bench/prompt_tiny.txt --nt 16 $bos 2>&1); judge_check "$n" "cpu check (graphs, 25 tok)" "$lim" "$out"
  out=$(INFERR_FORCE_GEMM=1 "$BIN" check -m "$f" -f "$long" --nt 16 $bos 2>&1); judge_check "$n" "cpu check (gemm, $(basename "$long" .txt))" "$lim" "$out"
  out=$(INFERR_FORCE_GEMM=1 INFERR_FORCE_W4=1 "$BIN" check -m "$f" -f "$long" --nt 16 $bos 2>&1); judge_check "$n" "cpu check (w4, $(basename "$long" .txt))" "$lim" "$out"
  out=$(INFERR_FORCE_GEMM=1 "$BIN" pathcheck -m "$f" -f bench/prompt_long.txt $bos 2>&1); judge_path "$n" "$lim" "$out"
  out=$("$BIN" spec -m "$f" -f bench/p_code.txt -n 200 --chat --sizes 1,2,4 2>&1 | grep "identical")
  if echo "$out" | grep -q "identical: true"; then report "$n" "spec == greedy" PASS ""; else report "$n" "spec == greedy" FAIL "$out"; fi
  out=$("$BIN" cachetest -m "$f" -f bench/prompt_long.txt $bos 2>&1 | tail -1)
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
