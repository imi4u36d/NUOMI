# NUOMI — Native Apple M5 Max Metal 4 LLM Inference Engine

Zero-dependency, pure **C++20 / Objective-C++ + custom Metal 4 (MSL + Apple M5 `MetalPerformancePrimitives` `tensor_ops::matmul2d`)** inference engine built from scratch for Apple Silicon Unified Memory Architecture (UMA).

First-class target: **[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)** (all 4 RCO non-uniform mixed-precision builds: `IQ2_S`, `Q2_K_XL`, `IQ3_XXS`, `IQ3_S`, plus split `ngram` BF16/Q8_0 table, built-in `blk.40` MTP speculative decoding, and `mmproj-Qwen4-35B-A3B-BF16.gguf` multimodal vision projector).

---

## Key Features & Architecture

- **Zero-Copy UMA `mmap` Loader (`src/gguf.cpp`, `src/metal_context.mm`)**: Memory-maps multi-part GGUF v3 shards (`-00001-of-00002.gguf`, `-00002-of-00002.gguf`, `--ple`) directly into shared `MTLBuffer` via `newBufferWithBytesNoCopy` with zero host-to-GPU copies.
- **All 16 GSQ-RCO / GGUF Quantization Formats (`src/quant_cpu.cpp`, `shaders/nuomi_quant_gemv.metal`)**:
  - `F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`.
  - Specialized `M=1` fast-path (`gemv1_*`), multi-token GEMV (`gemv_*`), and parallel 8-expert Top-K MoE kernels (`moe_gemv_*`, `moe_down_*`).
- **Apple M5 Neural Accelerator Prefill (`shaders/nuomi_mpp_gemm.metal`)**:
  - Runtime-compiled Metal 4 (`MTLLanguageVersion4_0`) shaders using `<metal_tensor>` and `mpp::tensor_ops::matmul2d` with register-backed `cooperative_tensor` accumulation.
- **Full `qwen4exp` Hybrid Architecture (`src/qwen4_model.cpp`, `shaders/nuomi_qwen4_ops.metal`)**:
  - **Hyper-Connections (`hc=4`)**: Grouped RMSNorm, merged `hc_*_down_inject` & separate projections, pre-gated stream mean, and `2*sigmoid(inject)` residual combine.
  - **Gated DeltaNet (GDN, 30 layers)**: Depthwise causal conv1d + SiLU + L2-norm + `softplus`/`ssm_a` decay + register-resident delta-rule recurrence (`hk = hv % H_k`, `scale = 1/sqrt(128)`) + `sigmoid`-gated RMSNorm.
  - **Qwen Sparse Attention (QSA, 10 layers)**: Interleaved `[q|gate]`, partial IMRoPE (`rope_dim=64`, `sections=[11,11,10,0]`, `freq_base=1e7`), 4-token micro-block k-pool Lightning Indexer, Top-K sparse selection, and online-softmax GQA FlashAttention.
  - **PLE / Engram Conditional Memory**: 16-head prime-modulo multiplicative-XOR n-gram hash (with EOS reset & image token ID), signed-sqrt gating, and dilated (`dilation=3, kernel=4`) causal depthwise conv1d.
  - **256-Expert Top-8 MoE + Gated Shared Expert**: Full GPU-resident Top-K softmax routing with zero CPU sync.
  - **MTP Speculative Decoding (`blk.40`)**: Drafts tokens via `blk.40` (`nextn.*`) and verifies in parallel on the trunk with exact recurrent GDN/PLE + KV rollback.
  - **Multimodal Vision (`src/vision.mm`)**: Native Apple `ImageIO` / `CoreGraphics` decoding + 27-layer ViT + 2D M-RoPE + `qwen3vl_merger` (`mmproj-Qwen4-35B-A3B-BF16.gguf`).
- **Zero-Dependency CLI & OpenAI HTTP/1.1 Server (`src/main.cpp`, `src/server.cpp`)**:
  - GPT-2 byte-level BPE tokenizer, Qwen4 chat template (`reasoning_effort`: `off`/`low`/`high`/`xhigh`), `GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions` (streaming SSE + non-streaming).

---

## Build & Verify

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Run the verification suite and Apple M5 Max benchmark:

```bash
./build/test_gguf_quant   # Multi-part GGUF + all 16 quant types (dequant, GEMV, MPP matmul2d)
./build/test_qwen4_ops    # HC, GDN, QSA (dense+sparse), PLE, MoE, MTP blk.40, Vision
./build/test_qwen4_e2e    # End-to-end greedy GPU==CPU, MTP rollback==CPU, PNG vision, OpenAI HTTP/SSE
./build/bench_m5          # Apple M5 Max bandwidth, MPP TFLOPS, and full 40-layer Qwen4-35B-A3B bench
```

---

## Running `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`

Download one GSQ-RCO build (e.g. `IQ3_XXS`, 99.6% task recovery) and the shared n-gram table:

```bash
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --include "*IQ3_XXS*.gguf" "ngram/*BF16*" --local-dir ./models

ln -s ngram/Qwen4-35B-A3B-ngram-BF16.gguf ./models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
```

Inspect, run CLI inference (with MTP speculative decoding), or launch the OpenAI server:

```bash
./build/nuomi inspect ./models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf

./build/nuomi run \
  -m ./models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  -p "Explain Riemannian Constrained Optimization for mixed-precision quantization." \
  --mtp --draft-n 3 --reasoning-effort high

./build/nuomi serve \
  -m ./models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --port 8080 --mtp
```

You can also generate a self-contained synthetic multi-part `qwen4exp` + `ngram` + `mmproj` suite for testing without downloading 15GB+ checkpoints:

```bash
./build/nuomi gen-synth -o ./synth_qwen4
```

---

## Web 解码测试台

`原型/NUOMI解码测试台.html` 是一个零依赖的单文件页面，直接打开即可对本地服务做流式压测，实时显示：

- **首字时间（TTFT）**：浏览器端逐 SSE 事件实测，含 HTTP 往返；
- **预填充速度**：服务端引擎统计（`prefill_ms`）；
- **解码速度**：服务端引擎统计（`decode_ms`），同时给出客户端逐 token 间隔、p50/p95；
- 逐轮历史表格、解码速度趋势、CSV 导出、请求取消与 JSON/SSE 两种模式。

用法：先启动服务，再用浏览器打开页面，点击「连接」后发送请求。

```bash
./build/nuomi serve -m ./models/<model>-00001-of-00002.gguf --port 8080 --draft-n 3
open 原型/NUOMI解码测试台.html
```

页面通过服务端的 CORS 头直接访问 `http://127.0.0.1:8080`；SSE 流末尾会额外发送一个
`event: metrics` 块（`usage` + `timings`），页面据此展示服务端口径的预填充/解码速度。

---

## Apple M5 Max Measured Benchmark (`./build/bench_m5`)

Measured on **Apple M5 Max (128 GB UMA, macOS 27.2, Metal 4)**:

- **Raw UMA copy (incompressible random payload, 256 MB)**: `~540 GB/s` (read+write)
- **Metal 4 MPP `matmul2d` (FP16 → F32)**: **`~44–48 TFLOPS`** (`M=512..1024, N=4096, K=2048`)
- **Exact-Dimension 40-Layer `Qwen4-35B-A3B` (`IQ3_XXS`, 256 experts Top-8, 30 GDN + 10 QSA, 248k vocab)**:
  - **Decode (`T=1, ctx=128`)**: `6.5–6.7 ms/tok` GPU time (**`149–153 tok/s`** L2-warm), **wall-clock `7.2–7.3 ms/tok` (`136–139 tok/s`)**
  - **Cold distinct weights (1.66 GB, T=1)**: `~6.5–6.8 ms/tok`
  - **Verify (`T=3, ctx=128`, MTP draft_n=3)**: `9.6–9.9 ms/step` → **`264–270 tok/s`** at 2.6 accepted tok/step
  - **Prefill (`T=128`, MPP)**: `~160 ms` TTFT (**`~800 tok/s`**)
  - **Active-DRAM-BW analytical ceiling**: `2.39 GB/tok @ ~475 GB/s ≈ 199 tok/s`

### Decode optimization notes

- The GEMV dispatcher uses `2r` for `N` in `[4K, 64K)` (measured faster than `4r` on the
  GDN/QSA shapes), `4r` for the 248k-row output projection, and `sk4` for `N < 4K`.
- HC `down_inject` uses 512-thread threadgroups (16 simdgroups split K) for the skinny-N /
  long-K case. Resources stay hazard-tracked: `MTLResourceHazardTrackingModeUntracked` is
  faster on dense decode but faults under the MPP prefill tensor path, so it is not enabled.
- `forward_gpu_core` commits every 8 layers with an `MTLEvent`-ordered command-buffer chain
  so CPU encoding overlaps GPU execution; `NUOMI_SERIAL=1` switches to a serial encoder,
  `NUOMI_CHUNK=<layers>` controls the bench chunk size.
- Both MoE and dense GEMV kernels are weight-processing bound at `T=1`; batching tokens
  (`T=2..4`) reuses deduplicated expert weights via the grouped MoE kernels.
- `NUOMI_SYNTH_FULL=1 ./build/nuomi gen-synth -o DIR` emits a full-size (40 layer / 256 expert /
  248k vocab) synthetic checkpoint for end-to-end perf testing without the real weights.

