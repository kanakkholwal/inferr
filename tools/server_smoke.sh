#!/usr/bin/env bash
# Starts serve on a spare port and checks every route: native chat (plain + stream), each backend
# chat model in the models folder, speech round trip, image routing, and that no backend process
# outlives the server. usage: tools/server_smoke.sh [chat-model.gguf]
set -u
cd "$(dirname "$0")/.."
D="${MODELS:-$APPDATA/com.nexonauts.airlock/models/llm}"
M="${1:-$D/LFM3-1.7B-Q4_K_M.gguf}"
PORT=8093; U=http://127.0.0.1:$PORT/v1; fails=0
ok() { printf "%-34s %s\n" "$1" "$2"; [ "$2" = PASS ] || fails=$((fails + 1)); }
./target/release/serve.exe -m "$M" --port $PORT > /tmp/inferr_smoke.log 2>&1 &
for i in $(seq 1 120); do grep -q "serving on" /tmp/inferr_smoke.log && break; sleep 1; done
models=$(curl -s $U/models)
native=$(echo "$models" | python -c "import json,sys; print(next(m['id'] for m in json.load(sys.stdin)['data'] if m['backend']=='native-cuda'))")
body='{"model":"MODEL","messages":[{"role":"user","content":"Say hello in three words."}],"max_tokens":24,"temperature":0}'
for id in $native $(echo "$models" | python -c "import json,sys; print(' '.join(m['id'] for m in json.load(sys.stdin)['data'] if m['backend']=='llamacpp'))"); do
  t=$(curl -s $U/chat/completions -H "Content-Type: application/json" -d "${body/MODEL/$id}" | python -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['message']['content'].strip())" 2>/dev/null)
  [ -n "$t" ] && ok "chat $id" PASS || ok "chat $id" FAIL
done
n=$(curl -sN $U/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Count to five."}],"max_tokens":20,"stream":true}' | grep -c "^data:")
[ "$n" -gt 3 ] && ok "chat stream ($n events)" PASS || ok "chat stream" FAIL
if echo "$models" | grep -q '"backend":"kokoro"' && echo "$models" | grep -q '"backend":"whisper"'; then
  curl -s -o /tmp/inferr_smoke.wav $U/audio/speech -H "Content-Type: application/json" -d '{"input":"The quick brown fox.","voice":"af_heart"}'
  t=$(curl -s $U/audio/transcriptions -F file=@/tmp/inferr_smoke.wav -F response_format=text)
  echo "$t" | grep -qi "quick brown fox" && ok "speech -> transcription" PASS || ok "speech -> transcription" "FAIL ($t)"
  # streamed WAV: header rate comes from the backend's sample_rate announcement (Kokoro: 24 kHz)
  curl -s -o /tmp/inferr_smoke_stream.wav $U/audio/speech -H "Content-Type: application/json" -d '{"input":"One. Two.","voice":"af_heart","stream":true}'
  r=$(python -c "import struct,sys; b=open(sys.argv[1],'rb').read(); print(struct.unpack('<I',b[24:28])[0], len(b))" /tmp/inferr_smoke_stream.wav 2>&1)
  [ "${r%% *}" = 24000 ] && [ "${r##* }" -gt 20000 ] && ok "speech stream (rate, bytes: $r)" PASS || ok "speech stream" "FAIL ($r)"
fi
code=$(curl -s -o /dev/null -w "%{http_code}" $U/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":[{"type":"text","text":"?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]}')
vision=$(grep -l "mmproj:" "${INFERR_MODELS_DIR:-$LOCALAPPDATA/inferr/models}"/*.yaml 2>/dev/null | head -1)
if [ -n "$vision" ]; then
  # bench/red_blue.png: left half red, right half blue
  img=$(base64 -w0 bench/red_blue.png)
  t=$(curl -s $U/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"What two colors are in this image? Answer in a few words.\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,$img\"}}]}],\"max_tokens\":30,\"temperature\":0}" | python -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['message']['content'])" 2>&1)
  echo "$t" | grep -qi red && echo "$t" | grep -qi blue && ok "image -> vision model" PASS || ok "image -> vision model" "FAIL ($t)"
else
  [ "$code" = 400 ] && ok "image without vision model -> 400" PASS || ok "image routing" "FAIL ($code)"
fi
taskkill //F //IM serve.exe > /dev/null 2>&1; sleep 1
left=$(tasklist | grep -ciE "inferr-|llama-server")
[ "$left" = 0 ] && ok "backends exit with server" PASS || ok "backends exit with server" "FAIL ($left left)"
echo "failures: $fails"; [ "$fails" -eq 0 ]
