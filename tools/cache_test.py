"""Prompt-cache check: shared long system prompt across conversations. Prints TTFT and cache stats;
writes answers to argv[2] so a run with INFERR_CACHE_MB=0 can be diffed against a cached run."""
import json
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8090/v1"
OUT = sys.argv[2] if len(sys.argv) > 2 else "cache_answers.json"
system = open(sys.argv[1], encoding="utf-8").read()


def stream(msgs, max_tokens=48):
    body = {"messages": msgs, "max_tokens": max_tokens, "stream": True}
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    ttft, text, usage = None, "", {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            piece = ev["choices"][0]["delta"].get("content", "")
            if piece and ttft is None:
                ttft = time.time() - t
            text += piece
            usage = ev.get("usage", usage)
    return text, ttft, usage


answers = []
sys_msg = {"role": "system", "content": system}
conv1 = [sys_msg, {"role": "user", "content": "In one sentence, what is this document about?"}]
conv2 = [sys_msg, {"role": "user", "content": "List two techniques it mentions, comma separated."}]
for name, msgs in [("conv1 cold", conv1), ("conv2 shares system", conv2), ("conv1 again", conv1), ("conv2 again", conv2)]:
    text, ttft, u = stream(msgs)
    inf = u.get("inferr", {})
    print(f"{name:20} ttft {ttft:.3f}s prompt {u.get('prompt_tokens')} reused {inf.get('reused_prompt_tokens')} cached {inf.get('cached_prompt_tokens')}")
    answers.append(text)
json.dump(answers, open(OUT, "w", encoding="utf-8"), indent=1)
