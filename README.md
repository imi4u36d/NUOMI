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
- **Multi-Request Serving (`--slots N`)**: `N > 1` enables batched decode on one model: up to N sequence slots share the per-step dense/output weight reads (T<=N forward), while QSA/GDN/PLE state updates run per slot. Measured 8 x 256-token requests at **249 tok/s aggregate** (vs 192 tok/s with 8 independent model slots, 114 tok/s single-request non-MTP) and a 2.5 GB process footprint. `--slots 1` keeps the single-sequence MTP path (~187 tok/s short-context).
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
  --port 8080 --slots 8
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
  - **Decode (`T=1, ctx=128`)**: `6.2–6.5 ms/tok` GPU time (**`153–161 tok/s`** L2-warm), **wall-clock `6.9–7.2 ms/tok` (`139–145 tok/s`)**
  - **Cold distinct weights (1.66 GB, T=1)**: `~6.2–6.8 ms/tok`
  - **Verify (`T=3, ctx=128`, MTP draft_n=3)**: `8.9–9.2 ms/step` → **`~285–292 tok/s`** at 2.6 accepted tok/step
  - **Prefill (`T=128`, MPP)**: `~125–129 ms` TTFT (**`~1000 tok/s`**)
  - **Active-DRAM-BW analytical ceiling**: `2.39 GB/tok @ ~480 GB/s ≈ 200 tok/s`

### Prefill optimization notes

- Prefill MoE now uses **expert-major token grouping** (`moe_build_expert_groups` +
  `moe_gate_up_swiglu_grouped_x` / `moe_down_slots_grouped_x` / `moe_slots_reduce_weighted`).
  At `T=128` every expert is selected ~4 times, so each expert weight block is read and
  unpacked once instead of once per `(token, slot)`: measured **4.43 ms → 1.86 ms per layer**
  on random (incompressible) weights, a ~2.4× cut of the dominant prefill cost.
  `NUOMI_NO_GROUPED_PREFILL=1` falls back to the token-major path for A/B testing.
- The MPP dequant-to-F16 scratch cap was raised from 256 MB to 2 GB: the 248k-vocab
  `Q6_K` output projection (407 MB) previously fell back to sixteen chunked GEMVs at
  `T=128` (**50.3 ms**), versus **6.9 ms** for one dequant + `matmul2d` pass.
  `NUOMI_NO_MPP=1` forces prefill through the quantized-GEMV path for A/B; the F16
  dequant pass changes logits slightly versus GEMV, which can flip Top-K expert routing
  on random synthetic weights.
- A freshly started process pays ~1 s of cold mmap page-in for the ~2.4 GB of active
  weights (the same prompt then prefills in ~75 ms warm). For `serve`,
  `NUOMI_PREFETCH=1` starts a background `MADV_WILLNEED` readahead (the huge PLE n-gram
  shard is skipped; it is already `MADV_RANDOM`).


### Decode optimization notes

- MTP `draft_n=3` is the default (CLI and server). On the real `IQ3_S` model at
  `temp=0`, the measured sweep was `d0 127`, `d1 118` (MTP with one draft is slower than
  no MTP), `d2 196`, `d3 207–217`, `d4 149–161`, `d5 131–140` tok/s.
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
- Batched decode (`T>=5`) processes dense projections in 8-token chunks on vectorized GEMV
  kernels: `N>=4096` uses `gemv_m8_2r` (two rows per simdgroup, eight token accumulators,
  each weight row decoded once); smaller N uses two `M<=4` passes (`gemv_m_*`, weights are
  SLC-resident there, so more rows in flight per threadgroup wins). The old generic `gemv_`
  path uses scalar per-lane decoders and measured up to 2x slower per weight byte.
  `bench_batch_decode` (random-token greedy decode, `--ctx 512`, steady clocks) measured
  ~21.7 ms/step at 8 slots (~369 tok/s, down from ~26.7 ms / 299 tok/s), ~385 tok/s at 12
  slots, and ~421 tok/s at 16 slots (~38.0 ms/step). Long benchmark sessions can throttle
  the GPU, so compare paired runs. `NUOMI_NO_GEMV_M8=1` / `NUOMI_NO_GEMV_M4_SPLIT=1`
  restore the older paths; HC and shared-expert fused kernels are bypassed at `T>4`
  (`NUOMI_NO_HC_FUSED=1` / `NUOMI_NO_SH_FUSED=1` force the fallback).
- Batched decode also collapses the per-slot state updates (GDN conv + recurrent, QSA
  prepare/indexer/flash, PLE conv) into one dispatch each via `*_slots` kernels that take
  a token→slot map and per-slot state strides (~700 fewer tiny launches per step).
  `NUOMI_BATCH_LEGACY=1` restores the per-slot launches.
- `./build/bench_batch_decode <model.gguf> --slots 8 --ctx 512 --prompt 128 --steps 32`
  measures steady-state aggregate decode throughput; `NUOMI_PROFILE_BATCH=1` prints the
  per-component GPU breakdown (HC / GDN / QSA / router+shared / MoE / output).
- `NUOMI_SYNTH_FULL=1 ./build/nuomi gen-synth -o DIR` emits a full-size (40 layer / 256 expert /
  248k vocab) synthetic checkpoint for end-to-end perf testing without the real weights.

