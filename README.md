# inferr

Local LLM inference engine in Rust + CUDA for GGUF models, tuned for small laptop GPUs (4 GB VRAM).

Goal: faster decode and lower memory than llama.cpp on the same hardware.

## Results

RTX 3050 Laptop (4 GB), Ryzen 7 7435HS, 16 GB RAM, Windows 11. Q4_K_M models, greedy decode.

| Model | Decode (inferr / llama.cpp) | Prefill pp512 (inferr / llama.cpp) | Peak VRAM (inferr / llama.cpp) |
|---|---|---|---|
| LFM3 1.7B | **145 / 131** tok/s | 3710 / 4834 tok/s | **1349 / 1450** MiB |
| Qwen3.5 4B | **58.1 / 51.5** tok/s | 1241 / 1898 tok/s | **3083 / 3286** MiB |
| Gemma 4 E4B | **50.7 / 46.9** tok/s | 672 / 2720 tok/s | **2951 / 3290** MiB |

- Best of several runs. Peak VRAM: nvidia-smi delta over a 1000-token prompt + 256 generated tokens.
- Gemma 4 prefill needs ~230 MB free VRAM for the GEMM path; below that it uses graphs (~310 tok/s).
- Speculative decoding (n-gram drafts, matches greedy except at rare numerical near-ties): LFM3 code edits 2.1x (~305 tok/s), Gemma 4 1.24-1.4x.
- Prompt cache: a reused 1000-token prefix restores in 3-12 ms instead of a 0.3-4.7 s prefill.

## Supported

- Architectures: LFM3 (shortconv + attention), Qwen3.5 (Gated DeltaNet + attention), Gemma 4 (per-layer embeddings, SWA, shared KV).
- Weights: Q4_K, Q5_K, Q6_K, F16, BF16, F32.
- Tokenizers: GPT-2 byte-level BPE and Gemma SentencePiece BPE, read from the GGUF.
- Tested on NVIDIA Ampere (sm_86) under Windows.

## How it works

- Kernels are compiled at runtime with NVRTC per model shape; PTX is cached in `%LOCALAPPDATA%\inferr\ptx`.
- Decode: one CUDA graph per step. Fused norm + residual prologues, int8 dp4a matvec, occupancy-sized grids.
- Multi-token steps (spec verify, short prefill): int8 `mma.sync`.
- Long prefill: dequant to fp16 + cuBLAS GEMM, falls back to graphs when VRAM is too tight for 64-token chunks.
- KV cache grows on demand. Recurrent state (conv, DeltaNet) supports rollback for speculative decoding.
- Prompt cache: LRU of host-RAM snapshots of KV and recurrent state.

## Build

Requires Rust (2024 edition), an NVIDIA driver and the CUDA 13 toolkit (NVRTC + cuBLAS DLLs on `PATH`).

```sh
cargo build --release
```

## Usage

```sh
# generate
inferr gen -m model.gguf -p "Explain KV caching" -n 256
CHAT=1 inferr gen -m model.gguf -f prompt.txt -n 256     # apply the model's chat template

# speculative vs greedy benchmark (checks outputs match)
CHAT=1 inferr spec -m model.gguf -f bench/p_code.txt -n 200

# correctness against the f32 CPU reference
inferr check -m model.gguf -f bench/prompt_mid.txt

# OpenAI-compatible server: GET /v1/models, POST /v1/chat/completions (SSE streaming)
serve -m model.gguf --port 8090 -c 8192
```

Environment:

| Variable | Effect |
|---|---|
| `CHAT=1` | Wrap the prompt in the chat template |
| `BOS=1` | Prepend BOS to raw prompts |
| `INFERR_CACHE_MB` | Prompt cache size in host RAM (default 256) |
| `INFERR_NO_GEMM=1` | Force graph prefill |
| `INFERR_NP` | Prefill chunk size (default sized to free VRAM) |
| `VERBOSE=1` | Print kernel and buffer choices |

## Layout

```
src/cuda.rs          model on GPU, decode graphs, kernel dispatch
src/prefill_host.rs  GEMM prefill
src/engine.rs        generation loop, sampling, prompt cache, chat templates
src/spec.rs          n-gram speculative decoding
src/cpu_ref.rs       f32 reference forward pass
src/gguf.rs          GGUF loader
src/tokenizer.rs     BPE tokenizers
kernels/*.cu         CUDA kernels (decode, prefill)
src/bin/             inferr CLI, serve, microbenchmarks
bench/, tools/       benchmark scripts, tokenizer and server tests
```
