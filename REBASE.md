# Sovereign `llama.cpp` — Modular Fork & Rebase Guide

`sovereign/main` is our unified, rebase-friendly `llama.cpp` fork carrying hardware acceleration kernels and the native C++/CUDA Baton-chunked RL training engine across heterogeneous GPUs:

- **`gpu1` (Tesla V100-SXM2-32GB, `sm_70` + Quadro K620 `sm_50`):** `Muse-Glimmer-1.5-30B` (`Q4_K` + DFlash-2 + `mmproj`) inference & Baton RL backward.
- **`dgx5` (NVIDIA GB10, `sm_121`):** `Mistral 5 Nano` (`nemochonk.cpp`, 95B-A7B MXFP4 + MTP + Pixtral `mmproj`) inference & Baton RL backward.

## Clean Commit Stack (Branched off `origin/master`)

Keep every customization strictly isolated in linear, topic-scoped commits on top of upstream `origin/master` so rebasing onto new upstream `ggml-org/llama.cpp` releases is mechanical and conflict-free:

1. **`hw/volta-sm70`** — Volta `sm_70` inference kernels (`mmq-volta-q4k.{cu,cuh}`, `fattn-volta-q4_1.{cu,cuh}`) and `cc == GGML_CUDA_CC_VOLTA`-guarded hooks in `ggml/src/ggml-cuda/` (zero impact on `sm_121` / `sm_80` / `sm_90`).
2. **`baton/core-and-glimmer`** — Modular Baton RL stack:
   - **Architecture-agnostic core (`baton-core`):**
     - `ggml/src/ggml-cuda/volta-rl-lse.{cuh,cu}` (exact full-vocab LSE + DFlash-safe GPU logits snapshot)
     - `ggml/src/ggml-cuda/volta-rl-bwd-ops.{cuh,cu}` (RMSNorm/RoPE/SwiGLU/gate backward, chunked softcap TIS LM-head, dynamic loss-scaled FP32 AdamW, batch-invariant `uint4` FP16 LoRA GEMM)
     - `include/llama.h`, `src/llama-adapter.{h,cpp}`, `src/llama-context.{h,cpp}`, `common/sampling.{h,cpp}`
     - `tools/server/{server.cpp,server-task.{h,cpp},server-context.{h,cpp},server-schema.cpp}` (`/rl/rollout`, `/rl/teacher_lp`, `/rl/lora/{init,load,export}`, `/rl/steering/set`, `/rl/baton_step`, `/rl/baton_fd_check`)
     - `scripts/llama_cpp_baton_client.py`, `scripts/test_m3_baton_step.py`
   - **Glimmer architecture backend (`baton-arch-glimmer`):**
     - `ggml/src/ggml-cuda/volta-rl-bwd-q4k.{cuh,cu}`, `volta-rl-bwd-fattn.{cuh,cu}`, `volta-rl-baton.{cuh,cu}`
3. **`hw/gb10-sm121`** — GB10 `sm_121a` NemoChonk inference optimizations (`mmv-sm121-bf16p12.{cuh,cu}`, guarded by `cc >= GGML_CUDA_CC_BLACKWELL`):
   - **Lossless 12-bit BF16 weight packing (`SM121_BF16_PACK12=1`, default `MAX_M=4`):** automatic 3-mode axis selection (`GLOBAL` / `ROW` / `COL` exponent window to crush dead-ReLU² neuron escapes 84×–310×, 100.000% bit-identical BF16 reconstruction verified via `SM121_BF16_PACK12_VERIFY=1`, `0.15%` multi-escape fallback cutoff, lazy GPU cache evicted on `ggml_backend_cuda_buffer_free_buffer`).
   - **Draft-only asymmetric INT4 `G=64` `lm_head` (`MTP_DRAFT_LM_HEAD_Q4=1`):** tagged via `GGML_HINT_MTP_DRAFT_LM_HEAD` (`op_params[2] = 0x4D545034`) in `nemochonk.cpp` `draft == true`; cuts MTP draft `lm_head` from `1.61 GB -> 432 MiB` while keeping target trunk verification 100% bit-exact BF16 (`pack12`).
4. **`baton/arch-nemochonk`** — Full 40-layer NemoChonk (`Mistral 5 Nano` 95B-A7B MXFP4) Baton RL backend plugging into `llama_rl_baton_step` / `/rl/baton_step`:
   - `ggml/src/ggml-cuda/nemochonk-rl-ops.{cuh,cu}`: `RL_EXACT_K=1` batch-invariant BF16/F32/MXFP4/F16 exact-K forward GEMMs (`0.00000000` `/rl/rollout` vs `/rl/teacher_lp` across dense + 3D routed-MoE LoRA + built-in MTP `k=2`), plus tiled BF16 `dX` and MXFP4 `dX_id` backward kernels.
   - `ggml/src/ggml-cuda/nemochonk-rl-baton.{cuh,cu}`: 40L multi-leg reverse-mode Baton engine covering 3-stream mHC, 32× `r=3` Householder GDP (`conv1d+silu`, per-head `L2Norm`, 16-tok segment-checkpointed recurrence with cross-leg `H_state`/`dH_carry`/`conv_state`/`dconv_carry`), 8× DSA Sparse-MQA (`H=16, H_kv=1, Hd=256, NoPE`, Lightning Indexer `top_k=2048`), 4× Dense soft-tanh `ReLU²` (`limit=16`), 28× MoE (`512` MXFP4 experts `top_k=10`, shared expert, latent `768`, exact smooth sigmoid-router backward, 3D FP16 expert LoRA `r_exp`), 262,144-vocab chunked FP32 TIS/OPD LM-head, and FP32 AdamW + in-place FP16 sync.
   - `include/llama.h`, `src/llama-adapter.cpp`, `src/llama-context.cpp`, `tools/server/server-context.cpp`: `llama_adapter_lora_init_rl_ext(..., r_exp, ...)` and `/rl/lora/init` `"r_exp"` supporting 864 dense + 3D routed-MoE LoRA tensors + in-place 3D reload/export.
   - `scripts/test_m3_nemochonk_baton.py`: end-to-end M1+M2+M3 verification suite.
5. **`baton/nemochonk-sm121-opt`** — `sm_121a` GB10 Tensor Core & memory-roofline acceleration for 40L NemoChonk Baton RL (`15.85 -> 800.06 bwd tok/s` on `g=4×1024`, beating the `790 tok/s` PyTorch baseline while strictly preserving `#268` precision Red Lines & `< sm_80` Volta build cleanliness):
   - **Grouped Tensor Core MXFP4 MoE (`nemochonk-rl-ops.{cuh,cu}`):** GPU counting-sort + `BN=64` tile worklist, double-buffered coalesced `uint32_t` raw weight prefetch (`sRaw[2]`), bank-conflict-free `+8` padded SMEM (`sW`, `sXhi/sXlo`, `sDY`), 15-bit Split-BF16 forward inputs (`__launch_bounds__(256, 3)`), contiguous expert-permuted activations, and deterministic atomic-free `inv_perm` reduction.
   - **Ultra-Fused 3D MoE LoRA + Direct-BF16 Cache (`nemochonk-rl-ops.{cuh,cu}`, `nemochonk-rl-baton.cu`):** forward fuses `up_lora_B + ReLU² clamp (hardware tanh.approx.f32 on sm_75+) + mc_uexp BF16 save + down_lora_A`; backward fuses direct-BF16 `mc_uexp` load + `down_lora_dA/dX + ReLU² bwd + up_lora_dB/dtmp` (eliminating `-32.4 GB` DRAM traffic) with 4-token double-buffered SMEM reduction (`0.25` barriers/token) and direct-BF16 `mc_oexp` reduce backward.
   - **Exact Prefix-Shared `g`-Group Batching + Zero-Recompute Cache (`nemochonk-rl-baton.cu`):** batched `nb_batch_ctx` sharing prefix legs `0..P-1` once across all `g` rollouts, dual-SMEM strict-FP32 MQA backward (`2` barriers/key), 2-way column-split strict-FP32 GDP recurrence (`48` blocks = 100% GB10 SMs) with double-buffered `sm_red[2]`, strict IEEE-754 `CUBLAS_COMPUTE_32F_PEDANTIC` router, selective Split-BF16 `dY` on mHC-output projections, single-launch multi-tensor float4 FP32 AdamW (`105 ms` / `593.64M` params), and dynamic `10,300 MiB` unified shrink-to-fit UMA cache (`PEAK UMA = 86.54 GiB`, `VmSwap = 0 kB`).
   - `scripts/bench_nemochonk_baton.py`: apples-to-apples throughput & UMA benchmark across `T=256`, `T=1024`, `T=4096`, and `g=4×1024 (768p+256c)`.
6. **`baton/nemochonk-dist-mm`** — Distributed Spark RL integration, multimodal Pixtral `[IMG]` parity, long-context sparse-DSA GPU kernels, and `RL_EXACT_K=2` fast-parity mode:
   - **Distributed Gradients & Lazy Optimizer State (`nemochonk-rl-baton.{cuh,cu}`, `ggml-cuda.cu`, `include/llama.h`, `src/llama-context.{h,cpp}`, `server-context.cpp`):** `POST /rl/baton_grads_export` (`ggml_cuda_nemochonk_rl_baton_copy_grad` -> GGUF v3), lazy optimizer allocation when `do_step=0` (`-8.8 GiB` UMA), `NB_CACHE_MB=4096` / `NB_S_CACHE_MB=2560` unified Baton cache cap + post-step transient buffer release keeping peak UMA `<= 88 GiB` even at `-np 8 -c 524288` with `mmproj`.
   - **Multimodal `[IMG]` Parity + Server-Side `rl_mm_cache` (`server-context.{h,cpp}`, `server-task.h`):** `POST /rl/encode_image` (`get_media_marker()`, `cache_only` -> 64-bit FNV-1a hex `mm_id` LRU `512`-entry cache eliminating `~1.8 GB` HTTP base64 payloads), `mm_id` resolution across `/rl/rollout`, `/rl/teacher_lp`, and `/rl/baton_step`, `common_speculative_process(slot.spec, sbatch)` MTP position sync on `rl_mm_spans`, and per-slot `bt.id_slot == slot.id` non-starving multi-slot decode.
   - **Long-Context Sparse-DSA (`N > 2048`) Fixes & GPU Acceleration (`nemochonk-rl-baton.cu`, `lightning-indexer.cu`, `fattn.cu`, `fattn-common.cuh`):** Fixed `blk.{il}.indexer.proj.weight` `GGML_TYPE_F32` (was mis-typed `BF16` causing `max_abs=6.035`), replaced host `std::nth_element` + `cudaStreamSynchronize` stalls with tiled 64-key/block `k_nb_indexer_scores` + pure-GPU 4-pass 8-bit exact Radix-Select Top-K (`k_nb_sparse_topk_radix`, `230×` faster: `16K` sparse-DSA backward in `91.8s` / `178 tok/s`, `0` host syncs!), and `RL_EXACT_K` guards in `lightning-indexer.cu`, `fattn.cu`, `fattn-common.cuh`.
   - **`RL_EXACT_K=2` Fast-Parity Mode (`nemochonk-rl-ops.{cuh,cu}`, `mm.cu`, `gated_delta_net.cu`):** Tensor-Core BF16 + `SM121_BF16_PACK12` + chunked GDN MMA + `nemochonk_moe_sort_and_tile_strided` dispatching `k_nb_mxfp4_grouped_fwd_wmma` (`488 tok/s` prefill, `kl_k1 ~ -0.0008..-0.0011`, while preserving `RL_EXACT_K=1` `0.00000000` strict bit-exact parity).
   - **Upstream Recurrent-Memory MTP Leak Fix (`src/llama-memory-recurrent.cpp`):** Zero `cells[i].rs_max = 0; cells[i].rs_pend = 0; cells[i].rs_rep = 0;` on empty cell release in `seq_rm()`, eliminating stale `draft-mtp` pending-token state leakage across `/rl/teacher_lp` and slot reuse (`RL_EXACT_K=1` + `mtp_k=2` `rollout` vs `teacher_lp` drops from `0.0969` -> `0.00000000`!).
7. **`baton/glimmer-split-kv4`** — Meta-native Split 4-bit Global (`Q4_1`) + 16-bit (`F16`) SWA KV cache for `Muse Glimmer 1.5` (52L: `39` SWA `window=2048` + `13` Global NoPE, `H=32, H_kv=2, Hd=128`) across BOTH `llama-server` rollout/inference AND C++ Baton STE backward (`sm_70` V100 through `sm_121a` GB10):
   - **Split Global vs SWA KV Types (`include/llama.h`, `common/{common.h,arg.cpp,common.cpp}`, `src/{llama-memory.h,llama-kv-cache-iswa.{h,cpp},llama-model.cpp,llama-context.cpp}`):** Added `-ctks/--cache-type-k-swa` and `-ctvs/--cache-type-v-swa` (`LLAMA_ARG_CACHE_TYPE_{K,V}_SWA`, default `GGML_TYPE_COUNT` = inherit `-ctk/-ctv`), wiring `type_k_swa`/`type_v_swa` into `llama_kv_cache_iswa` (`kv_base` Global uses `-ctk/-ctv`; `kv_swa` uses `-ctks/-ctvs`). Launch Meta-native Split KV with `-ctk q4_1 -ctv q4_1 -ctks f16 -ctvs f16` (`3.20×` Global KV reduction: `13,312 -> 4,160 B/tok`).
   - **3-Way Bit-Exact `Q4_1` Quantizer (`ggml/src/ggml-cuda/cpy-utils.cuh`, `volta-rl-bwd-fattn.{cuh,cu}`):** Unified FP16 clamping (`±65504.0f`) and `d_h`/`m_h` FP16-effective scale quantization across `ggml` KV writes, C++ Baton (`volta_quantize_f32_to_q4_1`), and `ink_rl/kernels/kv4_global_triton.py` (`0` byte differences across `8,192` blocks!), plus FP16-max clamp on dequant (`0` `+INF`/`NaN` on extreme activations).
   - **Portable `sm_70..sm_121` `Q4_1` Global FlashAttention + STE Backward (`volta-rl-bwd-fattn.{cuh,cu}`, `volta-rl-baton.{cuh,cu}`, `src/llama-context.cpp`):** Preserved Volta `sm_70` `HMMA.884` fast paths 100% intact and implemented portable exact FP32/SMEM-tiled forward + `dQ` + `dKV` STE kernels for `sm_75, sm_80, sm_90, sm_120, sm_121`. Auto-enables `mdesc.global_kv_q4_1 = 1` when `-ctk q4_1 -ctv q4_1` is active, dequantizing ONLY the active leg's `T` tokens (`256 KiB` @ `T=512`) into existing scratch for exact FP32 STE gradients into `W_k`/`W_v` LoRA.
   - `scripts/test_glimmer_split_kv4.py`: 5-gate GPU & PyTorch Autograd STE parity verification suite.
8. **`hw/m5-decode-hillclimb`** — GB10 `sm_121a` physical-roofline decode hillclimb for `Mistral 5 Nano` (`NemoChonk` 95B-A7B MXFP4 + `864`-tensor LoRA + MTP, pushing `B=8 mtp=0 LoRA=ON` `59.8 -> 104.9 tok/s`, stock `RL_EXACT_K=0` `41.2 -> 104.9 tok/s`, `B=8 mtp=2 LoRA=ON` steady `255 -> 125.9 ms/step` / `151.5 steady tok/s` = `95.9%` GB10 roofline, `B=16 mtp=0 LoRA=ON` `174.2 tok/s`, with `64/64` exact golden match and `0.00000000` `RL_EXACT_K=1` preservation):
   - **Zero-Sync Fast 3D MoE + Fused Dense F16 LoRA (`nemochonk-rl-ops.{cuh,cu}`, `mm.cu`, `fusion.cu`):** Vectorized zero-sync CUDA-Graph-safe `nemochonk_fast_f16_mm_id` (`K <= 64` & `K % 256 == 0`), multi-CTA 1-row/2-row `nemochonk_fast_dense_lora_a_f16`, and allocator-safe `{MUL_MAT[_ID], SCALE, ADD}` graph fusion (`k_nemochonk_fast_dense_lora_b32_scale_add` & `k_nemochonk_fast_f16_mm_id_smallk<true>`), eliminating `~3,500` kernel launches/step (`convert_unary`, `splitKreduce`, `scale_f32`, `k_bin_bcast`) and restricting slow scalar exact-K overrides to `RL_EXACT_K=1` only.
   - **16-Row Cooperative `bf16p12` TC Kernel & Marlin-FP16 `draft_q4` (`mmv-sm121-bf16p12.cu`):** Added `k_bf16p12_tc_128B_16r` (`M=5..24`, 4 warps cooperating on `BK=256`, `12.7–21.1 KB` SMEM = 4–6 CTAs/SM, `229.6 GB/s` on `262K×3072` LM head, default `SM121_BF16_PACK12_MAX_M=24`) and `k_draft_q4_smemx_h2` (`M=5..8`, `4.70 -> 3.26 ms` per MTP draft LM head), all `#if __CUDA_ARCH__ >= 800` guarded.
   - **8-Core Parallel Multi-Slot Sampling + O(1) Host `rl_lse` (`common/sampling.{h,cpp}`, `common/speculative.cpp`, `tools/server/server-context.cpp`, `src/llama-context.cpp`):** Persistent 8-worker `common_parallel_for()`, 1-pass greedy `argmax`, parallelized `post_decode()`/`draft()` sampling (deterministic sequential commit), and host `logits - rl_lse` fast-path (raising GPU active utilization `80.0% -> 98.0%`).
   - **GDP Dead-Column Skip & Odd-K `MXFP4` `mmq_few` (`src/models/nemochonk.cpp`, `ggml/src/ggml-cuda/{gated_delta_net.cu,mmq-few.cu}`):** Hints `op_params[3] = v` (`64 < 128`) on zero-padded NemoChonk GDP so `gated_delta_net_cuda` skips identically-zero columns `[64..127]` (`4.66 -> 2.57 ms/step`, bit-exact across all modes), and enables `nunits_stage=1` (`unit1=true`) in `mmq-few.cu` for odd-unit `MXFP4` `MUL_MAT_ID` (`up_exps` `K=768`).
   - `scripts/bench_m5_decode_hillclimb.py`: reproducible concurrency/MTP/LoRA benchmark & golden/parity verification harness.
9. **`baton/rl-rollout-stream`** — True SSE token streaming (`"stream": true`, default `false`) and mid-turn disconnect cancellation on `POST /rl/rollout` (`tools/server/server-context.cpp`):
   - Emits `Content-Type: text/event-stream` with incremental `{"type":"delta","token_ids":[...],"n_decoded":...}` events per decode/MTP step (0 extra GPU syncs, 15s SSE keepalive pings during long prefills) and a terminal `{"type":"done",...}` event carrying both flat float lists (`lp_pol`/`lp_smp`) and lossless IEEE-754 `lp_pol_f32_b64`/`lp_smp_f32_b64` + full completion metadata (`comp_ids`, `has_eos`, `kv_reused`, `n_prompt`, `n_decoded`, `n_drafted`, `n_accepted`, `timings`, `completions`).
   - Preserves `fin->tokens`/`fin->content` in `send_final_response()` when `rl_logprobs=true`, pins `task.id_slot`, and binds `res->set_req(&req)` so client socket close immediately triggers `SERVER_TASK_TYPE_CANCEL` freeing the slot in `< 350 ms` with zero orphan GPU work.
   - `scripts/test_rl_rollout_stream.py`: 3-gate live parity (`RL_EXACT_K=1` `0.000000`), mid-turn disconnect cancel, and `B=8 mtp=2 LoRA=ON` zero-regression suite.
10. **`hw/m5-longctx-hillclimb`** — Long-context (`64K–204K+`), multi-session mixed-length (`B=8` non-unified & `--kv-unified`), and long-context prefill (`+2K/+8K/+24K` tool-result prefill) hillclimb for `Mistral 5 Nano` (`NemoChonk` 95B-A7B MXFP4 + FP8 KV + MTP, pushing `204K B=1 mtp=2` prefill `570.3 -> 936.1 tok/s` [`+64.1%`, cold `200K` `1,030.8 tok/s` at `-ub 1024`] and decode `31.34 -> 41.21–42.79 tok/s` [`80.60 -> 58.92–59.74 ms/step`, `-21 ms/step`], and Track 3 `-np 8 RL_EXACT_K=2 LoRA=ON` prefill `488 -> 955–1,020 tok/s` [`2.0×`] with `64/64` golden exact, `200K` needle `PASS`, `RL_EXACT_K=1` `0.000000`, and `sm_75` clean):
    - **Sparse FlashAttention Enablement (`src/llama-graph.cpp:3763`):** Fixed `build_attn` passing literal `n_kv_max = 0` when `top_k != nullptr` (`const int64_t n_kv_max = (top_k && !kv_rows) ? top_k->ne[0] : 0;`), cutting `206K` FA decode `10.29 -> 0.30 ms/step` (**34×**) and prefill `3,407 -> 345 ms` (**10×**).
    - **Vectorized Sparse FP8→FP16 Row Conversion (`ggml/src/ggml-cuda/{convert.cu,fattn-common.cuh}`):** Implemented `convert_f8_e4m3_f16_rows` / `ggml_get_to_fp16_rows_cuda(GGML_TYPE_F8_E4M3)` (`10.69 -> 0.40 ms/step`, **26.7×**) plus multi-stream sparse row conversion in `fattn-common.cuh` for non-unified `-np 8` Track 3.
    - **Tensor-Core & Specialized-Tile Lightning Indexer (`ggml/src/ggml-cuda/lightning-indexer.cu`):** Added FP16→FP32 Tensor-Core `lightning_indexer_kernel_mma_tok` (`mma.m16n8k16`, `#if __CUDA_ARCH__ >= 800`, `n_batch >= 9`) + block-level `-INF` mask early skip + specialized `TOKENS_PER_BLOCK = 1 / 4 / 8` zero-shuffle tiles with vectorized `uint32_t` FP8→`half2` loads (all bypassed under `RL_EXACT_K=1` for `0.000000` parity).
    - **`gdn_mma` Unlocked for NemoChonk `H_k = 24` (`ggml/src/ggml-cuda/{gated-delta-net-mma.{cuh,cu},gated_delta_net.cu}`):** Added `active_cols` (`64`) slicing (`2 × 24 = 48` CTAs = 100% GB10 SMs) to `select_gdn_mma_path` (`670 -> ~120 ms` on long prefill).
    - **Vectorized `float4` + Warp-Batched Radix Top-K (`ggml/src/ggml-cuda/top-k.cu`):** Added `float4` loads + register warp-reduced `-INF` (`0x007FFFFF`) counting in `top_k_radix_histogram` and `float4` + warp-ballot batched `atomicAdd` in `top_k_radix_gather` (up to 32× fewer global atomics, bit-exact selection).
    - `scripts/bench_m5_longctx_hillclimb.py`: reproducible `64K–300K` solo, needle-in-a-haystack, mixed-length `B=4/8`, and incremental tool-result prefill benchmark + `nsys` harness.

## Rebase Workflow (New Upstream Release)

```bash
git fetch origin master
git checkout sovereign/main
git rebase origin/master
```

Because custom kernels and Baton engines live in dedicated `volta-rl-*.{cu,cuh}` / `mmq-volta-q4k.{cu,cuh}` / `fattn-volta-q4_1.{cu,cuh}` files, any upstream merge conflict is confined to 1–3 dispatch hook lines in `fusion.cu`, `mm.cu`, `ggml-cuda.cu`, or `server-context.cpp`.

## Hardware Build Commands

### `dgx5` (NVIDIA GB10, ARM64, CUDA 13.0, `sm_121`)
```bash
CUDA_MPS_PIPE_DIRECTORY=/tmp/nomps PATH=/usr/local/cuda/bin:$PATH cmake -B build -G Ninja \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DCMAKE_CUDA_ARCHITECTURES="121a"
CUDA_MPS_PIPE_DIRECTORY=/tmp/nomps PATH=/usr/local/cuda/bin:$PATH cmake --build build --target llama-server llama-bench -j16
```

### `gpu1` (Tesla V100-SXM2-32GB `sm_70` + Quadro K620 `sm_50`)
```bash
cmake -B build \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DCMAKE_CUDA_ARCHITECTURES="70;50"
cmake --build build --target llama-server -j2
```

## Mandatory Post-Rebase Verification Gates
- **Production Inference — Glimmer `gpu1` (no `VOLTA_RL_EXACT_K`):** `gate.py --skip-needles` -> `GATE GREEN` (5/5).
- **Production Inference — NemoChonk `dgx5` (`SM121_BF16_PACK12=1 MTP_DRAFT_LM_HEAD_Q4=1`, no `RL_EXACT_K`):** `llama-bench -p 0 -n 128` `>= 26.0 tok/s`, `SM121_BF16_PACK12_VERIFY=1` `0` bit mismatches.
- **Baton RL Parity — Glimmer (`VOLTA_RL_EXACT_K=1`):** `test_m3_baton_step.py` -> 52L FD `max_rel_err < 5e-3`, DFlash-2 & `B != 0` LoRA `rollout` vs `teacher_lp` **`0.00000000`**, 10-step live RL convergence, `VmSwap = 0`.
- **Baton RL Parity — NemoChonk (`RL_EXACT_K=1`):** `test_m3_nemochonk_baton.py` -> 7-subsystem 40L 3-leg FD `max_rel_err < 5e-3`, 864-tensor dense+3D-MoE `B != 0` + MTP `rollout` vs `teacher_lp` **`0.00000000`**, 10-step `g=4` live RL convergence, GGUF export/load round-trip **`0.00000000`**, `VmSwap = 0`.
