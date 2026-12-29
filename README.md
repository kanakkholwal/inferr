# inferr

Local LLM inference engine in Rust + CUDA for GGUF models, tuned for small laptop GPUs (4 GB VRAM).

Goal: faster decode and lower memory than llama.cpp on the same hardware.

## Results

RTX 3050 Laptop (4 GB), Ryzen 7 7435HS, 16 GB RAM, Windows 11. Q4_K_M models, greedy decode.

| Model | Decode (inferr / llama.cpp) | Prefill ~1000 tok / pp512 (inferr / llama.cpp) | Peak VRAM (inferr / llama.cpp) |
|---|---|---|---|
| LFM3 1.7B | **144 / 126** tok/s | 4294 / 4607 tok/s | **1349 / 1450** MiB |
| Qwen3.5 4B | **54-57 / 49** tok/s | 1108-1480 / 1755 tok/s | **3083 / 3286** MiB |
| Gemma 4 E4B | **50.9 / 45.5** tok/s | 1163-1430 / 2786 tok/s | **2951 / 3290** MiB |

- `bench/compare.sh`, both engines back to back (2026-12-29). Prefill on the 4 GB card depends on free VRAM at that moment (it sets the chunk size), so ranges are shown; llama.cpp prefill also varies ~30% run to run. Peak VRAM: nvidia-smi delta over a 1000-token prompt + 256 generated tokens.
- Speculative decoding (n-gram drafts, matches greedy except at rare numerical near-ties): LFM3 code edits 2.1x (~305 tok/s), Gemma 4 1.24-1.4x.
- Prompt cache: a reused 1000-token prefix restores in 3-12 ms instead of a 0.3-4.7 s prefill.
- Resources: decode uses under 10% of one CPU core (blocking GPU sync); the server idles at 43-99 MiB
  RAM and peaks at 264-574 MiB while loading (weights are streamed to the GPU, not kept in RAM).
- First token: ~55 ms for a 50-token prompt (LFM3), ~100 ms for 34 tokens (Qwen3.5); prompts up to
  64 tokens run as graph steps, longer ones through GEMM.

## Supported

- Architectures: LFM3 (shortconv + attention), Qwen3.5 (Gated DeltaNet + attention), Gemma 4 (per-layer embeddings, SWA, shared KV).
- Weights: Q4_K, Q5_K, Q6_K, F16, BF16, F32.
- Tokenizers: GPT-2 byte-level BPE and Gemma SentencePiece BPE, read from the GGUF.
- Tested on NVIDIA Ampere (sm_86) under Windows.

## How it works

- Kernels are compiled at runtime with NVRTC per model shape; PTX is cached in `%LOCALAPPDATA%\inferr\ptx`.
- Decode: one CUDA graph per step. Fused norm + residual prologues, int8 dp4a matvec, occupancy-sized grids.
- Multi-token steps (spec verify, short prefill): int8 `mma.sync`.
- Long prefill: dequant to fp16 + cuBLAS GEMM (fp16 FFN end to end) and tensor-core flash attention; falls back to graphs when VRAM is too tight for 64-token chunks.
- KV cache grows on demand. Recurrent state (conv, DeltaNet) supports rollback for speculative decoding.
- Prompt cache: LRU of host-RAM snapshots of KV and recurrent state.

## Plug-in backends

The server runs the native CUDA LLM in-process and everything else as separate backend processes
speaking [LocalAI](https://github.com/mudler/LocalAI)'s gRPC `backend.proto`, so backends work in
both servers. Backends start on first use, unload when idle, and are evicted least-recently-used
when a GPU backend needs VRAM. On Windows they run in a job object, so they exit with the server.

| Backend | Does | Runs on | Speed (Ryzen 7 7435HS) |
|---|---|---|---|
| `inferr-whisper` | speech-to-text (whisper.cpp; encoder window sized to the clip) | GPU, or CPU when VRAM is short | small q8_0: 9 s clip in 0.33 s on GPU (31x real time, 324 MiB VRAM), 3x real time on CPU |
| `inferr-kokoro` | text-to-speech (Kokoro-82M, ONNX Runtime, GPL-free G2P); streams per sentence | CPU | ~4x real time, first audio ~0.6 s |
| `inferr-llamacpp` | chat, and images with an `mmproj` (tested: LFM3-VL-2B), for any model llama.cpp runs | any llama.cpp build | llama.cpp's |

Each model is a YAML file in the models folder (default `%LOCALAPPDATA%\inferr\models`):

```yaml
name: whisper-1
backend: whisper              # inferr-whisper beside serve, or a path to any LocalAI backend
cuda: true                    # use inferr-whisper-cuda when built; it falls back to CPU if VRAM is short
parameters:
  model: whisper/ggml-small-q8_0.bin
known_usecases: [transcript]  # chat | transcript | tts
vram_mb: 610                  # VRAM to free (evicting idle GPU backends) before loading; 0 = none
```

A chat model served by llama.cpp (any architecture it supports, on any GPU it supports):

```yaml
name: some-model
backend: llamacpp
parameters:
  model: /path/to/model.gguf
mmproj: mmproj-model-f16.gguf   # optional: image input; requests with images route here
context_size: 8192
gpu_layers: 99
options: ["server:/path/to/llama-server"]   # or INFERR_LLAMA_SERVER, or beside the backend exe
```

## Build

Requires Rust (2024 edition), an NVIDIA driver and the CUDA 13 toolkit (NVRTC + cuBLAS DLLs on `PATH`).
The Whisper backend also needs CMake and [uv](https://docs.astral.sh/uv/): the setup script installs
libclang into a local env and, on MSVC, sets the CMake flags whisper.cpp needs to build optimized.

```sh
tools/setup-build.sh          # once; writes the machine-local .cargo/config.toml
cargo build --release
tools/build-whisper-cuda.sh   # optional GPU Whisper, kernels for this GPU only (~10 min once, ~1 min after)
```

Whisper models on the test set (10 clips, 89 s, clean + 10 dB noise), GPU: small q8_0 matches small f16
(WER 3.8% clean, 0.9% noisy) at 60% of the VRAM; base q8_0 is 1.7x faster but 5.5% WER on noisy audio.

## Usage

```sh
# generate
inferr gen -m model.gguf -p "Explain KV caching" -n 256
inferr gen -m model.gguf -f prompt.txt -n 256 --chat     # apply the model's chat format

# speculative vs greedy benchmark (checks outputs match)
inferr spec -m model.gguf -f bench/p_code.txt -n 200 --chat [--sizes 1,2,4]

# correctness against the f32 CPU reference
inferr check -m model.gguf -f bench/prompt_mid.txt

# OpenAI-compatible server
serve -m model.gguf [--models DIR] [--port 8090] [-c 8192] [--idle-secs 300]
```

| Endpoint | Served by |
|---|---|
| `GET /v1/models` | all configured models |
| `POST /v1/chat/completions` (SSE streaming) | native CUDA LLM |
| `POST /v1/audio/transcriptions` (multipart; json, text, verbose_json) | `transcript` backends |
| `POST /v1/audio/speech` (WAV; `stream: true` or `response_format: pcm` streams per sentence) | `tts` backends |

Environment:

| Variable | Effect |
|---|---|
| `INFERR_CACHE_MB` | Prompt cache size in host RAM (default 256) |
| `INFERR_NO_GEMM=1` | Force graph prefill |
| `INFERR_FORCE_GEMM=1` | GEMM prefill even when free VRAM looks too low (testing) |
| `INFERR_NP` | Prefill chunk size (default sized to free VRAM) |
| `VERBOSE=1` | Print kernel and buffer choices |
| `INFERR_WHISPER_THREADS` | Whisper CPU threads (default: physical cores) |
| `INFERR_WHISPER_FULL_CTX=1` | Whisper encodes the full 30 s window (slower, most robust) |
| `INFERR_SPIN=1` | Spin-wait on GPU syncs (one CPU core busy) instead of blocking |

CLI flags: `--chat` (chat format), `--bos` (BOS on raw prompts), `--sizes` (spec verify widths),
`--prof` (per-kernel profile). `inferr tmpl` compares the built-in chat format with the GGUF's own.

## Testing

```sh
cargo test --release --workspace   # unit tests + tokenizer parity with llama.cpp (needs the models)
tools/regress.sh                   # GPU: CPU-reference checks (short + 465-token), GEMM vs graph
                                   # prefill at 1000 tokens, spec == greedy, prompt cache exact
tools/server_smoke.sh              # every HTTP route, each backend chat model, process cleanup
```

## Layout

```
crates/core          GGUF loader, tokenizers, model configs, f32 CPU reference
crates/cuda          native CUDA engine
  src/cuda/mod.rs    shared types, kernel param mirrors, launch! macro
  src/cuda/load.rs   weight upload and buffers
  src/cuda/kernels.rs  NVRTC compile + PTX cache, kernel tables
  src/cuda/step.rs   decode/verify step graph: one method per mixer (conv, gdn, attn) + ffn
  src/cuda/prefill/  GEMM prefill: plan + buffers, gemm, per-mixer forward over a chunk
  src/cuda/state.rs  control block, KV growth, snapshots for the prompt cache
  src/settings.rs    every INFERR_* env knob, read once
  kernels/           common.cuh (shared helpers), decode_matvec.cu, decode_ops.cu, prefill.cu
  examples/          bandwidth and GEMM microbenchmarks
crates/server        OpenAI API: ChatBackend trait (native CUDA or remote gRPC), audio routes,
                     backend manager (lazy start, idle unload, VRAM eviction)
crates/proto         LocalAI backend.proto (vendored, MIT) + shared backend helpers
crates/backends      backend process supervisor and gRPC client
crates/whisper       inferr-whisper backend
crates/kokoro        inferr-kokoro backend
bench/, tools/       benchmark scripts, build setup, tokenizer and server tests
```
