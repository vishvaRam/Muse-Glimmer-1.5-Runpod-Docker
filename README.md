# Muse Glimmer 1.5 — Muse Inference Docker Server (RunPod)

[![Docker Image](https://img.shields.io/badge/Docker-vishva123%2Fmuse--inference-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/vishva123/muse-inference)
[![RunPod Template](https://img.shields.io/badge/RunPod-One--Click%20Template-673AB7)](https://console.runpod.io/hub/template/0lc388oa3f?ref=iabrlp7z)

A lightweight, vLLM-style Docker setup for serving **Meta Muse Glimmer 1.5 (`glimmer_1_5`)** using **Muse Inference** (ExecuTorch CUDA backend) on 24 GB NVIDIA GPUs such as the **RTX 3090**.

All server configuration is passed via CLI flags in the container start command—no `.env` file or environment variable overrides required.

---

## Project Structure

```text
.
├── Dockerfile           # Slim CUDA 13.2 + muse-inference image
├── entrypoint.sh        # Parses --pull-model/--variant and forwards flags to muse-inference serve
├── run.txt              # Example standalone serve command
├── inference-test.py    # Interactive multi-turn chat & throughput benchmark script
└── inference-img.py     # Multilingual OCR client (saves clean Markdown + benchmarks)
```

---

## Features

- **vLLM-style CLI passthrough:** Pass `--pull-model`, `--variant`, and all `muse-inference serve` flags directly in RunPod's **Container start command**.
- **24 GB VRAM optimized:** Configured with 4-bit KV cache (`q4_gs32_zpf16`), single concurrency, and DFlash2 speculative decoding (`--dflash-n-draft 15`).
- **OpenAI-compatible API:** Serves `/v1/models` and `/v1/chat/completions` with streaming, reasoning separation (`reasoning_content`), tool calling, and vision input.
- **RunPod network volume friendly:** Caches downloaded `.pte` exports under `/workspace/.cache/huggingface`.

---

## Build & Push Image

Built on `vishva123/nvidia-cuda-13.2-cudnn-devel-ubuntu24.04-python-3.12`.

### Using `rpweld` (RunPod)
```bash
rpweld build \
  --run-timeout-seconds 3600 \
  --max-rootfs-bytes 53687091200 \
  --max-layer-bytes 53687091200 \
  -t vishva123/muse-inference:glimmer-1.5-cuda13.2 \
  --no-cache \
  --push .
```

### Using Docker
```bash
docker build -t vishva123/muse-inference:glimmer-1.5-cuda13.2 .
docker push vishva123/muse-inference:glimmer-1.5-cuda13.2
```

---

## RunPod Template Configuration

- **Container Image:** `vishva123/muse-inference:glimmer-1.5-cuda13.2`
- **Expose HTTP Ports:** `8000`
- **Container Disk:** `70 GB` (recommended to hold the pulled `.pte`/`.ptd` export)
- **Container Start Command (RTX 3090 / 24 GB VRAM):**

```text
--pull-model glimmer_1_5
--variant cuda-int4-text-vision
--host 0.0.0.0
--port 8000
--context 32768
--default-max-tokens 16384
--concurrency 1
--prefix-cache-entries 0
--prefix-checkpoint-prompt-end every
--kv-storage q4_gs32_zpf16
--dflash
--dflash-n-draft 15
--helion-kernels
```

### Common Flag Adjustments

| Flag | Purpose | Notes |
| --- | --- | --- |
| `--variant` | Export variant | Use `cuda-int4-text-vision` for multimodal OCR/images, or `cuda-int4-text` for text-only (lower VRAM). |
| `--context` | Max context window | `32768` is safe for 24 GB with DFlash2 + vision. Raise to `65536` if your workload fits within VRAM. |
| `--concurrency` | Simultaneous sessions | Keep at `1` on 24 GB VRAM. |
| `--prefix-cache-entries` | Cached prompt prefixes | Set to `0` for ungrouped/single-shot workloads (OCR, benchmarks) to keep VRAM flat. |
| `--kv-storage` | KV cache precision (`.pte`) | `q4_gs32_zpf16` packs the 13 full-attention layers in 4 bits (~1/3 the memory). |
| `--dflash --dflash-n-draft 15` | DFlash2 speculative decoding | Matches the 16-token draft block size. Pass `--no-dflash` to disable and save VRAM. |
| `--helion-kernels` | CUDA prefill kernels | Enabled by default for faster prefill on matching NVIDIA GPUs. |

> **Note:** `muse-inference serve` does not have a `--gpu-memory-utilization` flag. Control VRAM through `--context`, `--concurrency`, `--prefix-cache-entries`, `--kv-storage`, and `--no-dflash`.

---

## Standalone Local Usage (`run.txt`)

To run `muse-inference serve` directly inside a dev container after running `muse-inference pull glimmer_1_5 --variant cuda-int4-text-vision`:

```bash
muse-inference serve \
  --host 0.0.0.0 \
  --port 1234 \
  --context 65536 \
  --default-max-tokens 16384 \
  --concurrency 1 \
  --prefix-cache-entries 4 \
  --prefix-checkpoint-prompt-end every \
  --kv-storage q4_gs32_zpf16 \
  --dflash \
  --dflash-n-draft 15 \
  --helion-kernels
```

---

## Verified Benchmark (RTX 3090 24 GB)

Running `vishva123/muse-inference:glimmer-1.5-cuda13.2` with `glimmer_1_5` (`cuda-int4-text-vision`), `--context 32768`, `--kv-storage q4_gs32_zpf16`, `--prefix-cache-entries 0`, and DFlash2 enabled:

```text
TTFT              : 1.275 s (1274.9 ms)
Decode time       : 32.749 s
Total time        : 34.024 s
Prompt tokens     : 1558
Output tokens     : 2858 (server usage)
  - Reasoning len : 727 chars
  - Answer len    : 10,044 chars
Decode throughput : 87.27 tok/s
E2E throughput    : 84.00 tok/s
```

### About VRAM Growth During Early Requests
In server logs, you will see `offgraph_kv` doubling capacity on demand (`1024 → 2048 → 4096 → 8192 → 16384`) and re-capturing the `forward_16` CUDA graph at each step. This is normal dynamic KV pool allocation—not a memory leak—and plateaus once it reaches your configured `--context` limit.

---

## Client Scripts

Both scripts use the standard `openai` Python SDK and print TTFT, latency, token counts, and throughput after each run. Update `BASE_URL` to match your server port (`http://127.0.0.1:8000/v1`, `http://127.0.0.1:1234/v1`, or `https://<pod-id>-8000.proxy.runpod.net/v1`).

### 1. Interactive Multi-Turn Chat (`inference-test.py`)
```bash
uv run inference-test.py
```
- Streams `[Reasoning]` and `[Answer]` separately to the terminal.
- Keeps full conversation history across turns (`reset` clears history, `exit`/`quit` stops).

### 2. Multilingual Image OCR (`inference-img.py`)
```bash
uv run inference-img.py
```
- Uses magic-byte detection (`PNG`, `JPEG`, `WebP`, `GIF`) to avoid `image signature does not match mime_type` 400 errors.
- Uses `reasoning_effort="low"` (recommended for extraction/OCR).
- Saves only the final OCR Markdown output (`delta.content`) as UTF-8 alongside the image (e.g., `Tamil.png` → `Tamil.md`), excluding the reasoning trace.

---

## Quick Verification

Confirm the server is healthy and list the active model ID:

```bash
curl http://127.0.0.1:8000/v1/models
```

---

## Client Tips for Muse Glimmer 1.5

- **`reasoning_effort`**: Valid values are `low`, `medium`, `high`, and `xhigh` (default is `xhigh`). Set it explicitly to control latency and token usage.
- **Streaming:** Always use `stream=True` on `high`/`xhigh` requests to avoid HTTP client or proxy timeouts during long reasoning traces.
- **`.pte` vs `.ptn` flags:** The pulled `cuda-int4-text-vision` export is a `.pte` file. Flags prefixed with `--native-*` (such as `--native-kv-storage q4_1`) only apply to `.ptn` models and are ignored for `.pte`.
