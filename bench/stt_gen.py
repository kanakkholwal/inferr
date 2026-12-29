import json, sys, urllib.request, wave, numpy as np
port = sys.argv[1]
clips = {
    "report": ("af_heart", "The quarterly report shows revenue grew by twelve percent, reaching four point two million dollars."),
    "meeting": ("am_michael", "Please schedule the meeting with Doctor Patel for Thursday at three thirty in the afternoon."),
    "tech": ("bf_emma", "Rust's borrow checker prevents data races at compile time, while CUDA kernels run thousands of threads in parallel."),
    "short": ("bm_george", "Turn off the kitchen lights."),
    "story": ("af_bella", "The old lighthouse stood on the northern cliff for nearly two hundred years. Every night the keeper climbed one hundred and twelve steps to light the lamp, and every morning he wrote the weather in a leather notebook. When the storm of nineteen fifty three arrived, the waves reached the windows, but the light never went out."),
}
refs = {"jfk": "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country."}
def read(path):
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32), w.getframerate()
def write(path, x, rate):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(np.clip(x, -32768, 32767).astype(np.int16).tobytes())
def noisy(name, snr_db=10):
    x, rate = read(f"bench/audio/{name}.wav")
    rng = np.random.default_rng(7)
    p = np.mean(x ** 2)
    write(f"bench/audio/{name}_noisy.wav", x + rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), x.shape), rate)
    refs[f"{name}_noisy"] = refs[name]
for name, (voice, text) in clips.items():
    body = json.dumps({"input": text, "voice": voice}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/speech", body, {"Content-Type": "application/json"})
    open(f"bench/audio/{name}.wav", "wb").write(urllib.request.urlopen(req).read())
    refs[name] = text
for name in ["report", "tech", "story", "jfk"]:
    noisy(name)
json.dump(refs, open("bench/audio/refs.json", "w"), indent=1)
print(len(refs), "clips")
