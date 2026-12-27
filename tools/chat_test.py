"""Smoke test for `serve`: models, non-stream, stream (SSE), multi-turn prefix reuse, sampling."""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8090/v1"


def post(path, body, stream=False):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)


def chat(msgs, **kw):
    t = time.time()
    r = json.load(post("/chat/completions", {"messages": msgs, **kw}))
    return r, time.time() - t


models = json.load(urllib.request.urlopen(BASE + "/models"))
print("models:", [m["id"] for m in models["data"]])

msgs = [{"role": "user", "content": "Name three uses of a lighthouse in one short sentence each."}]
r, dt = chat(msgs, max_tokens=120)
ans = r["choices"][0]["message"]["content"]
print(f"\n[non-stream {dt:.2f}s] usage={r['usage']}\n{ans}")

# second turn: prompt extends the first, so the server should skip re-prefilling it
msgs += [{"role": "assistant", "content": ans}, {"role": "user", "content": "Now make the second one funnier."}]
r, dt = chat(msgs, max_tokens=80)
print(f"\n[turn 2 {dt:.2f}s] usage={r['usage']}\n{r['choices'][0]['message']['content']}")

print("\n[stream]")
t = time.time()
first = None
n = 0
with post("/chat/completions", {"messages": [{"role": "user", "content": "Count from 1 to 20 separated by commas."}], "max_tokens": 80, "stream": True}) as resp:
    for line in resp:
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        ev = json.loads(line[6:])
        piece = ev["choices"][0]["delta"].get("content", "")
        if piece:
            first = first or time.time() - t
            n += 1
            print(piece, end="", flush=True)
        if "usage" in ev:
            print(f"\nusage={ev['usage']}")
print(f"time to first token {first:.3f}s, {n} chunks, total {time.time() - t:.2f}s")

r, dt = chat([{"role": "user", "content": "Write a haiku about rain."}], max_tokens=60, temperature=0.8, top_p=0.95, seed=7)
print(f"\n[sampled t=0.8 {dt:.2f}s]\n{r['choices'][0]['message']['content']}")
