import json, re, sys, time, urllib.request, wave
port, models = sys.argv[1], sys.argv[2:]
refs = json.load(open("bench/audio/refs.json"))
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
def words(n):
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000: return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " and " + words(n % 100))
    if 1100 <= n < 2100 and n % 100: return words(n // 100) + " " + words(n % 100)  # years
    return words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + words(n % 1000))
def norm(s):
    s = s.lower().replace("%", " percent").replace("dr.", "doctor")
    s = re.sub(r"\$([\d.]+)( million)?", lambda m: m.group(1) + (m.group(2) or "") + " dollars", s)
    s = re.sub(r"(\d+):(\d+)", lambda m: words(int(m.group(1))) + " " + words(int(m.group(2))), s)
    s = re.sub(r"(\d+)\.(\d+)", lambda m: words(int(m.group(1))) + " point " + " ".join(ONES[int(c)] for c in m.group(2)), s)
    s = re.sub(r"\d+", lambda m: words(int(m.group(0))), s)
    s = s.replace(" and ", " ").replace("-", " ")
    return re.sub(r"[^a-z' ]", " ", s).replace("'", "").split()
def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[len(h)], len(r)
def transcribe(model, path):
    b = "----x"; data = open(path, "rb").read()
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n").encode() + data + \
        f"\r\n--{b}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n--{b}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\ntext\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/transcriptions", body, {"Content-Type": f"multipart/form-data; boundary={b}"})
    return urllib.request.urlopen(req).read().decode()
def dur(path):
    with wave.open(path) as w: return w.getnframes() / w.getframerate()
for m in models:
    t0 = time.time(); transcribe(m, "bench/audio/short.wav"); load = time.time() - t0
    tot = aud = 0.0; err = {False: [0, 0], True: [0, 0]}; bad = []
    for name, ref in refs.items():
        p = f"bench/audio/{name}.wav"
        t = time.time(); hyp = transcribe(m, p); tot += time.time() - t; aud += dur(p)
        e, n = wer(ref, hyp); k = name.endswith("_noisy"); err[k][0] += e; err[k][1] += n
        if e: bad.append(f"{name}: {hyp.strip()[:90]}")
    print(f"{m:22} first call {load*1000:5.0f} ms | {aud:.0f}s audio in {tot*1000:5.0f} ms ({aud/tot:4.1f}x realtime) | WER clean {100*err[False][0]/err[False][1]:4.1f}% noisy {100*err[True][0]/err[True][1]:4.1f}%")
    for x in bad: print("    ", x)
