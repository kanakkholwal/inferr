#!/usr/bin/env bash
# Peak extra VRAM (nvidia-smi used minus idle baseline) while a command runs.
# usage: bench/vram.sh <cmd...>
base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
"$@" > /tmp/vram_cmd.log 2>&1 &
pid=$!
peak=$base
while kill -0 $pid 2>/dev/null; do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$u" -gt "$peak" ] && peak=$u
  sleep 0.2
done
echo "peak extra VRAM: $((peak - base)) MiB (baseline $base MiB)"
