# Mobile Tuning Specification (`accord-engine-experimental-mobile`)

> Language: **English** | [日本語](MOBILE_TUNING_SPEC.ja.md)

This document records the technical scope, kernel changes, runtime constraints, and measured results for `accord-engine-experimental-mobile`, an MIT-licensed experimental fork of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) for Accord `ACRD 0.6.0` (C-ABI v4).

---

## 1. Why This Repository Exists

### 1.1 Real-Device Blockers on Adreno 825 (Snapdragon 8s Gen 4)

Testing on Snapdragon 8s Gen 4 (`SM8735`) devices with Adreno 825 GPUs (Nothing Phone (3) 16 GB on Android 17 and POCO F7 12 GB on Android 16) surfaced two separate platform blockers.

**Why Vulkan is disabled by default on Adreno Gen 8 Android builds:**

- Android NDK r30 bundles an older `glslc` (`shaderc v2022.3`) that disables `GL_EXT_integer_dot_product` (`dp4a`), `GL_EXT_bfloat16`, and `GL_KHR_cooperative_matrix`.
- Even when compiled with a newer `shaderc v2026.6` and `Vulkan-Hpp v1.4.335`, proprietary Adreno Gen 8 Vulkan drivers (`vulkan.adreno.so` / `libllvm-qgl.so`) exhibit two confirmed upstream defects:
  - `VK_KHR_cooperative_matrix` triggers shader compiler crashes and unsupported accumulator errors (upstream `llama.cpp` issue `#29952`).
  - Even with cooperative matrix disabled, quantized `MUL_MAT` (`q4_0`, `q8_0`, `q4_K`, `q5_K`, `iq4_xs`, `mxfp4`) produces severe numerical corruption (`error 1.0` to `9.5`) at `n >= 2` (issue `#30654`) and triggers GPU device faults under offload (issue `#30649`).
- On stock Android firmware, these GPU faults trip the `kgsl-3d` / GMU watchdog and force a full hardware reboot on the first prefill request (reproduced on a 39-token prefill on Nothing Phone (3)).
- Because Accord's `backend = "auto"` prioritizes `vulkan` over `opencl` and `cpu`, standard Android builds exclude Vulkan and default to ARM CPU (KleidiAI).

**Why upstream `ggml-opencl` alone was insufficient on Adreno 825:**

- `get_adreno_gpu_gen()` did not recognize `"825"` as `A8X`.
- `cvt.cl` `*_trans4_ns` transpose kernels aliased `ushort8` and `uint4` through `uchar*`, corrupting repacked weights.
- The Qualcomm OpenCL compiler (`E031.47`) miscompiled immediate bitmasks and shifts inside `Q4_K` and `Q5_K` `get_scale_min_k4`, yielding errors of `0.73` to `0.95` and `NaN` or garbled output.
- Missing `Q8_0` `GET_ROWS` caused two CPU fallbacks per Full Attention layer (QSA indexer KV cache), splitting 4-layer graphs into 3 splits and 11-layer graphs into 7 splits.
- `X2E`-only dispatch gates blocked small-batch MoE GEMV above `n_tokens = 4`, DP4A Prefill, and long-context FlashAttention fast paths on `A8X`.

### 1.2 Separation from `accord-engine-llamacpp`

Accord maintains two MIT-licensed `llama.cpp` plugins with distinct roles:

- **`accord-engine-llamacpp`** keeps `ggml/` strictly zero-diff against upstream `llama.cpp`. This keeps rebasing onto new upstream releases and model architectures low-friction.
- **`accord-engine-experimental-mobile`** isolates mobile DSP and UMA kernel changes under `ggml/src/ggml-hexagon/` while keeping `tools/accord-worker/` aligned with the same `ACRD 0.6.0` (C-ABI v4) contract. Separating these layers prevents mobile driver workarounds from slowing down maintenance of the standard plugin.

### 1.3 Best-Effort Status and Exit Policy

This repository is a best-effort mobile proving ground and reference build. No long-term maintenance guarantee is implied. Its purpose is to demonstrate practical mobile performance and uncover driver or kernel gaps until upstream `ggml-org/llama.cpp` or dedicated mobile `ACRD` engines match or surpass its speed and stability. Once upstream catches up, this fork's role is complete and users should move to the upstream-tracking `accord-engine-llamacpp` plugin.

---

## 2. Scope of Kernel Changes vs. Upstream `llama.cpp`

### 2.0 Current Base (`5dbb1917`): Targeted `ggml-hexagon` Fixes and Native `IQ4_XS`

After syncing onto upstream `ggml-org/llama.cpp` commit `5dbb1917` (which adds native Hexagon `IQ4_XS` support via `#34280` and INT8 `HMX_W8A8` matmul), the earlier 32-file Adreno 825 OpenCL experiment was reverted for upstream compatibility, leaving `ggml/src/ggml-opencl/` at clean upstream `5dbb1917` with zero diff.

All active `ggml/` modifications on `main` live strictly under `ggml/src/ggml-hexagon/` (7 files):

1. **Runtime FP16 HMX hardware probe on Hexagon `v73`** (`htp/main.c`, `htp/htp-ops.h`, `htp/htp-ctx.h`, `htp-common.h`, `ggml-hexagon.cpp`, `htp-kparams.cpp`):
   - Several Snapdragon `v73` SoCs (`SM8735` Snapdragon 8s Gen 4, `SM8635`, `SM7675`, `SM7750`) include INT8 HMX (`HMX_W8A8`) without an FP16 HMX datapath, causing `HMX_F16` matmuls to output zeros.
   - At session start after HMX power-up, `libggml-htp-v73.so` runs a single `32x32` FP16 tile multiply (`sum(k=0..31, 1.0 * 1.0) = 32.0 / 0x5000` per element). If the probe does not return `0x5000`, the session automatically routes FP16 HMX ops (`F32`/`BF16`/`F16` matmul, FlashAttention, GDN, SSM_SCAN, Conv2D, Lightning Indexer) to HVX while keeping INT8 `HMX_W8A8` enabled for quantized matmuls.
2. **Tiled `F32`/`BF16` HMX weight dispatch fix** (`htp/matmul-hmx-f16.c`):
   - `hmx_f16_get_dequant_worker_fn()` now returns `NULL` for already-tiled `HTP_TYPE_F32` and `HTP_TYPE_BF16` weights (matching `HTP_TYPE_F16`), skipping redundant re-quantization on chips with FP16 HMX.
3. **Graceful `fastrpc_mmap` failure handling** (`ggml-hexagon.cpp`, cherry-picked from upstream PR `#34583`):
   - `ggml_backend_hexagon_graph_compute()` catches buffer mapping exceptions, resets the op batch, flushes pending work, and returns `GGML_STATUS_FAILED` instead of crashing.

**On-load `--hexagon-transcode` (`off|low-bloat|lossless|approx`, env `ACCORD_HEXAGON_TRANSCODE`):**

- Because upstream `5dbb1917` natively supports `IQ4_XS` (`19` native Hexagon formats total), `IQ4_XS` stays strictly native (zero transcode) in **all** modes, and the legacy `IQ4_XS -> IQ4_NL` transcoder path has been removed.
- Unsupported IQ formats transcode cleanly on upload while keeping raw wire bytes in `--cache-dir`:
  - `off` / `low-bloat`: `19` native formats, `0` transcoded (`IQ4_XS` native; `low-bloat` is kept for backward CLI compatibility and permits only expansion `<= 1.15x`, which currently matches 0 formats).
  - `lossless`: `+2` formats (`IQ3_S -> Q4_K`, `IQ3_XXS -> Q6_K`, total `21`).
  - `approx`: `+3` formats (`IQ3_S -> Q4_K`, `IQ3_XXS -> Q4_K`, `IQ2_S -> Q6_K`, total `22`).

### 2.1 Historical Adreno 825 (`A8X`) OpenCL Passes (Reverted)

The historical OpenCL kernel optimizations (32 files under `ggml/src/ggml-opencl/` relative to upstream `a97b379`) were reverted for upstream compatibility (`ggml/src/ggml-opencl/` has zero diff on `main`) and are recorded below for reference:

#### Pass 1: Correctness and Single-Split Foundation

- Added `"825"` to `A8X` detection in `cl-common.h`.
- Fixed `cvt.cl` `*_trans4_ns` pointer aliasing between vector types and `uchar*`.
- Worked around the `E031.47` compiler miscompilation of `get_scale_min_k4` by passing runtime bitmasks (`mask_d6`, `mask_d4`, `mask_hi2`) as kernel arguments in `Q4_K` and `Q5_K` kernels.
- Extended small-batch MoE GEMV (`use_adreno_moe_gemv_small_batch`) to `(X2E || A8X) && n_tokens <= 8` so 5-token speculative verify windows stay on GEMV instead of falling back to 32-column padded prefill GEMM.
- Added `Q8_0` `GET_ROWS` (AoS and SoA) to eliminate CPU fallbacks in Full Attention layers, reducing graph splits from `3 -> 1` on 4 layers and `7 -> 1` on 11 layers.
- Extended `kernel_gemv_noshuffle_q8_0_f32_mc` to 8 columns (`A8X` when `ne01 <= 4096 || ne00 <= 512`), and enabled `k_floor_256`, `f32_mc`, and `Q4_K` MoE `wimg` on `A8X`.
- Verification on Adreno 825 (`test-backend-ops -b GPUOpenCL`): `GET_ROWS 48/48`, `MUL_MAT 2583/2583`, `MUL_MAT_ID 907/907`, `FLASH_ATTN_EXT 3142/3142`, and `GATED_DELTA_NET` all passed.

#### Pass 2: DP4A Prefill, FlashAttention, and Qualcomm Hints

- Enabled `A8X` DP4A Prefill for MoE (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `MXFP4`) and Dense (`Q8_0`, `Q4_K`, `Q5_K`, `Q4_0`, `IQ4_NL`).
- Set the `A8X` `Q8_0` MoE GEMM crossover to `ne12 >= 33` based on device measurements (GEMV is faster at `n <= 32`; DP4A GEMM wins `1.37x` to `6.14x` at `n >= 64`).
- Enabled `FA_C8`, `FA_CL_C=16`, `Q5_K_MC3`, and `Q8_0` weight `q_img` caching on `A8X`.
- Enabled `cl_qcom_perf_hint` (`CL_PERF_HINT_HIGH_QCOM`) and `cl_qcom_priority_hint` (`CL_PRIORITY_HINT_HIGH_QCOM`) by default on Android when advertised by the OpenCL device (opt out with `GGML_OPENCL_QCOM_PERF_HINT=0`).
- Microbenchmark verification on POCO F7 (Adreno 825): MoE Prefill `2.85x` to `6.01x` (`MXFP4 997 GFLOPS`), Dense Prefill `1.18x` to `1.92x` (`Q8_0 1.77 TFLOPS`), `DK=128 GQA=8` 32k FlashAttention `4.0x` (`80.3 -> 20.3 ms`), accuracy `4,703/4,703 PASS`.

#### Pass 3: Long-Context KV, Sparsity, and Memory Footprint

- Added `Q8_0` KV `decompose_dispatch` (`kernel_fa_q8_rows_q8_0` and `flash_attn_v_transpose_q8_from_q8_0` reusing `kq_p8` and `kq_int8`), accelerating `kv=32k nb=256 Q8_0` from `2,241.3 ms` to `275.4 ms` (`8.14x`), and to `214.9 ms` (`639.7 GFLOPS`, `10.43x`) with vectorized AoS restore.
- Added `DK=256 Q8_0 vec_mq_split` (`GQA` in `{4, 8, 12, 16}`, `nb = 1..8`, uniform `-INF` mask skip), reaching `5.66x` (full) and `24.11x` (masked) at `nb = 1`, and `4.47x` at `nb = 5` (`374.8 -> 83.9 ms`).
- Added 32-column tiling for `F16` `kqv_direct` and `nb = 1..8` `mq_decode`, speeding up `F16` `nb = 2/5/8` by `5.54x`, `2.28x`, and `1.43x` (`35.4`, `88.2`, and `140.8 ms`).
- Removed `379.1 MiB` of unused pre-allocated scratch buffers (`prealloc_{quant,scales}_trans` and eager `prealloc_act_trans`, lowering `MemAvailable` drop from `557.0 MiB` to `177.9 MiB`), fixed a `Q8_0` split-K `q_img` use-after-free, expanded weight image caching (`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`), and added an activation `SubBuffer`/`ImagePool` with eviction (`1,601/1,601 PASS`).
- Added QSA sparse tile early-skip across `mul_mm_q8_kq_p8`, `mul_mm_q8_kq_p8_dk512`, `mul_mm_f16_f32_kq_p8`, `mul_mm_q8_f32_kqv`, and `flash_attn_pv_direct`, a barrier-free Qualcomm subgroup shuffle fast path for `lightning_indexer` (`n_heads = 4`), and GDN `tgpp = 0` for `nt <= 8` (`731/731 PASS`).

### 2.2 Explicitly Rejected Experiments

The following changes were measured on real hardware and rejected so they are not repeated:

| Experiment | Measured Result on Target Hardware | Disposition |
|---|---|---|
| `Q6_K_MC3` on Adreno 825 (`A8X`) | `2.35x` slower than existing `Q6_K` kernel | Rejected |
| `mq_decode_x2e` on Adreno 825 (`A8X`) | `-17.2%` decode regression | Rejected |
| Proprietary Adreno Gen 8 Vulkan (`ggml-vulkan`) | Quantized `MUL_MAT` corruption at `n >= 2` (`#30654`), GPU fault and device reboot on first prefill (`#29952`, `#30649`) | Disabled by default on Android |
| Enabling `"825"` `A8X` without `cvt.cl` / `E031.47` fixes | `ERR = 0.73–0.95`, `NaN` and garbled output | Rejected (fixed in prior experiment build) |
| Setting `cpu_cores = "8"` on 8-core Snapdragon 8s Gen 4 | `ggml-cpu` barrier spinning starves `adbd`, causing `200–1,416 ms` USB latency spikes | Use `6` threads (leave 2 cores for OS and I/O) |
| Compiling with `-march=armv9-a` on Snapdragon 8s Gen 4 Android | SVE/SVE2 is not exposed to Android 17 user space (`SIGILL` risk) | Use `armv8.6-a+dotprod+fp16+i8mm+bf16` with KleidiAI |
| Embedded `MTP` on a mobile CPU Tail stage | Regresses decode from `11.54–11.92 tok/s` (`--no-draft`) to `5.62–8.73 tok/s` | Use `--no-draft` on mobile CPU Tail, or place mobile in a middle stage with GPU MTP on Tail |

---

## 3. Unified `ACRD 0.6.0` (C-ABI v4) Roles and Backend Selection

### 3.1 Single-Binary Multi-Role Design

`accord-engine-experimental-mobile` links against `accord-wire-c` C-ABI v4 (`ACRD_CABI_VERSION = 4`, 9 symbols) and advertises `"roles": ["head", "stage", "tail", "expert"]` in a single binary.

- **Stage roles (`head`, `stage`, `tail`)**: Run layer-sliced models via `acrd_serve_stage_tcp`, with `--virtual-slice`, per-turn KV and recurrent state save/restore, `StageOutputStep`, and Tail speculative drafting (`mtp`, `dflash2`, `draft`).
- **Expert role (`--accord-expert-worker`)**: Serves horizontal Expert Parallelism (EP) via `acrd_serve_expert_tcp` (default `--listen 0.0.0.0:30552`). Each non-empty layer allocates one contiguous 3D weight slab (`gate_3d`, `up_3d`, `down_3d`) and evaluates requests using a 4-node `ggml_mul_mat_id` graph (3 nodes for `SiLU_NoGate`) with valid slot IDs (zero `-1` sentinels) and expert-aligned sub-batches up to `1,536` pairs per graph. Supports `SwiGLU`, `GeGLU`, `ReGLU` (`RELU2`), and `SiLU_NoGate` (`RELU2` / `ACRD_EXPERT_ACT_RELU2` computes gated `ReGLU`, i.e., `relu(gate) * up`, not ungated `relu(x)^2`).

### 3.2 Practical CPU vs. OpenCL Backend Split

> **Historical note**: The Adreno 825 OpenCL figures and OpenCL-specific optimizations below are recorded from earlier OpenCL experiments (since reverted for upstream compatibility); current `main` focuses on Hexagon `v73` + CPU.

Real-device measurements show clear workload strengths between CPU and OpenCL on mobile devices:

| Backend | Supported EP Formats | Strengths (Measured) | Limitations |
|---|---|---|---|
| **CPU** (ARMv8.6-A / KleidiAI) | `27` formats (including `iq4_xs`) | Best for **EP Decode** (`0.076–0.210 ms/layer` for 2 pairs on 6 threads). Works across Pixel (Tensor), MediaTek (Mali), and Qualcomm devices without vendor GPU drivers. | Slower on large prefill batches and high-layer-count long-context stage residency than Adreno GPU. |
| **OpenCL** (Adreno 825) | `12` formats (`iq4_xs` unsupported) | Best for **Stage GPU residency** (3-stage long-context pipeline with `VmRSS ~140–260 MiB`) and **EP Prefill** (`30.59–46.09 ms/layer` on `q4_K`). | EP Decode incurs roughly `0.5–1.3 ms/layer` of OpenCL/KGSL dispatch overhead; requires Qualcomm `libOpenCL.so`. |

### 3.3 Historical OpenCL `whole_slab` Constraints

> **Historical note**: The Adreno 825 OpenCL-specific behaviors and optimizations below are recorded from earlier OpenCL experiments (since reverted for upstream compatibility); current `main` focuses on Hexagon `v73` + CPU.

On OpenCL (`GGML_OPENCL_SOA_Q`), quantized 3D weight tensors are repacked into SoA layouts upon upload and cannot be partially overwritten slice by slice:

- The expert worker stages incoming expert weights in host buffers per layer and performs a single whole-slab `ggml_backend_tensor_set` once all experts in that layer arrive (or on `FINAL`), freeing host staging memory immediately after upload.
- `KEEP_EXISTING` in-place reuse succeeds with zero upload when every requested expert in a layer is already present in the uploaded device slab. Partial changes trigger a clean fresh slab allocation for that layer.
- To activate Adreno MoE router reordering inside the 4-node graph, OpenCL slabs use `"ffn_*_exps_as"` tensor names and a strided `ids` 2D view (`capacity * sizeof(int32_t)`).
- During partial cache restores on OpenCL `whole_slab` backends, simultaneously retained host staging buffers are capped at `1` layer and `256 MiB` to avoid doubling process RSS.

### 3.4 Optional Local Disk Cache (`.efx`)

An optional local storage cache (`--cache-dir <dir>`, `--cache-max-gib <F>`) is built into `--accord-expert-worker` across backends (including CPU and Hexagon):

- **Default zero-disk**: Omitting `--cache-dir` performs no `.efx` cache reads or writes, avoiding flash wear.
- **Format and integrity**: Each expert is stored as a separate `.efx` file with an 88-byte `ACRDEF01` header, geometry and format metadata, and a fast 64-bit payload checksum. Writes use temporary files plus atomic rename.
- **Eviction and self-healing**: When `--cache-max-gib` is set, older files from inactive models are evicted before active-model entries. Any corrupt or truncated file fails checksum validation, is deleted automatically, and is marked missing so the host streams a fresh copy.

---

## 4. Android Build and Unprivileged APK Runtime Requirements

### 4.1 Cross-Compilation Requirements

- **Toolchain**: Android NDK r30 (`ANDROID_ABI=arm64-v8a`, `ANDROID_PLATFORM=android-28`).
- **16 KB page alignment**: Link both `accord` / `accord-wire-c` and `accord-engine-experimental-mobile` with `-Wl,-z,max-page-size=16384` so ELF `LOAD` segments align to `0x4000` (required on Android 15/16+ 16 KB page-size devices).
- **Current Hexagon & CPU CMake flags**: Enable `-DLLAMA_BUILD_ACCORD_WORKER=ON`, `-DGGML_HEXAGON=ON`, `-DHEXAGON_SDK_ROOT=<path>`, `-DGGML_CPU_ARM_ARCH="armv8.6-a+dotprod+fp16+i8mm+bf16"`, and `-DGGML_CPU_KLEIDIAI=ON` (avoid `-march=armv9-a` because SVE/SVE2 is unavailable in Android user space; keep Vulkan disabled on Adreno Gen 8), and pass `-DACCORD_WIRE_C_INCLUDE_DIR` and `-DACCORD_WIRE_C_LIB` to link the static C-ABI v4 archive (`libaccord_wire_c.a`). See [ACCORD_PLUGIN_README.md](ACCORD_PLUGIN_README.md) §6 for the full CMake command.
- **Legacy OpenCL experiment (optional / reverted)**: For builds targeting the earlier reverted OpenCL backend, point CMake to `opencl-android` headers and stub `libOpenCL.so` (`-DGGML_OPENCL=ON`).

### 4.2 Unprivileged Android APK Runtime Rules

When running inside an unprivileged Android APK sandbox (no root, no `adb shell`):

1. **Library search order**: Set `LD_LIBRARY_PATH=/system/lib64:/vendor/lib64` with `/system/lib64` strictly ahead of `/vendor/lib64`. Placing `/vendor/lib64` first causes `liblog.so` and vendor `libc++.so` symbol collisions on Android 17 (APEX Bionic), whereas keeping `/system/lib64` first resolves system libraries cleanly while leaving `/vendor/lib64/libOpenCL.so` loadable.
2. **Writable non-FUSE OpenCL kernel cache**: Compiled `.clbin` kernels must live in non-FUSE app-private storage (never `/sdcard`). The Android app sets `ACCORD_HOME=<app-files>/accord` and `GGML_OPENCL_KERNEL_CACHE_DIR=<app-files>/accord/cl-cache`, and the worker automatically sets `GGML_OPENCL_KERNEL_CACHE_DIR=<ACCORD_HOME>/cl-cache` when unset so `ggml-opencl` caches compiled binaries there.
3. **Optional native library manifest entry**: Declare the following inside `<application>` in `AndroidManifest.xml` so the app installs and runs on devices without OpenCL:

```xml
<uses-native-library
    android:name="libOpenCL.so"
    android:required="false" />
```

4. **Mobile app shells**: The Android (`Accord/mobile/android/`) and iOS (`Accord/mobile/ios/`) app shells live in the main `Accord` repository. Both are engine-neutral and bundle this engine binary or static library at build time.

---

## 5. Measured Benchmark Summary

All numbers below were measured on physical devices. Each row states its hardware, model, transport, and runtime settings.

### 5.1 Stage Pipeline 64k Full Suite (Adreno 825 OpenCL + Windows CUDA)

> **Historical note**: The Adreno 825 OpenCL numbers and OpenCL-specific optimizations in this section are recorded from earlier OpenCL experiments (since reverted for upstream compatibility); current `main` focuses on Hexagon `v73` + CPU.

- **Setup**: Windows 11 host (Core i5-14600K, 64 GiB DDR4, RTX 4070 Ti SUPER 16 GB CUDA, layers `0..2` CPU + `10..40` CUDA with embedded MTP) + POCO F7 (Snapdragon 8s Gen 4, 12 GB LPDDR5X, Adreno 825 OpenCL, 8 layers `2..10`, `-ngl 999 --op-offload`, USB `adb forward`).
- **Model & Settings**: `Qwen4-35B-A3B-UD-Q4_K_XL`, `ctx = 65536`, `wire = q8_0`.
- **Baseline**: Pass 2 OpenCL build on Nothing Phone (3) (same Snapdragon 8s Gen 4 / Adreno 825 SoC, USB `rndis0`, `kv = q8`).

| Metric | Pass 2 Baseline (`kv = q8`) | Pass 3 (`kv = q8`) | Pass 3 (stage `kv = f16`) | Best Delta vs. Baseline |
|---|---:|---:|---:|---:|
| `48k Dec` (tok/s) | 13.36 | **22.66** | 17.05 | **+69.6%** |
| `48k PP` (tok/s) | 37.9 | **79.8** | 79.7 | **2.11x** |
| `pp8192` (tok/s) | 258.0 | **342.5** | 340.9 | **+32.8%** |
| Full Suite Wall Time (s) | 1,058.1 | 637.3 | **623.0** | **-41.1%** |
| `Real Avg` (tok/s) | 21.46 | **22.25** | 21.38 | **+3.7%** |
| Garbled outputs | 0 | **0** | **0** | PASS |
| Host min OS free RAM (GiB) | 30.51 | 30.19 | 30.16 | PASS |
| POCO F7 battery temp (°C) | — | 34.6 → 37.9 | 37.9 → 39.5 | PASS |

*Note: `adb forward` adds roughly 3–6 ms RTT per window compared to `rndis0` USB tethering.*

### 5.2 Unprivileged Android APK `--selftest` (Two Devices)

> **Historical note**: The Adreno 825 OpenCL numbers and OpenCL-specific optimizations below are recorded from earlier OpenCL experiments (since reverted for upstream compatibility); current `main` focuses on Hexagon `v73` + CPU.

- **Devices**: Nothing Phone (3) (Android 17, 16 GB) and POCO F7 (Android 16, 12 GB), running the unprivileged `Accord` Android APK sandbox bundling `accord-engine-experimental-mobile`.

| Backend | Supported Formats | Measured Key Results | Status |
|---|---|---|---|
| **CPU 6T** (ARMv8.6-A KleidiAI) | `27` | Decode (2 pairs): `0.076–0.147 ms/layer` (up to `0.210 ms/layer` across quants) | `ALL PASS` |
| **OpenCL** (Adreno 825) | `12` | `q4_K` Prefill: `30.59 ms/layer` (Nothing Phone (3)) / `46.09 ms/layer` (POCO F7); `VmRSS = 196–220 MiB`; `323` `.clbin` kernels cached | `ALL PASS` |

### 5.3 Real 35B Expert Offload (EP) A/B and UFS Cache Restart

- **Setup**: Windows 11 host (Core i5-14600K + RTX 4070 Ti SUPER 16 GB) + POCO F7 (Android 16, USB 2.0, CPU 6 threads).
- **Workload**: `Qwen4-35B-A3B-UD-Q4_K_XL`, 40/40 layers at 25% expert offload (`2,560` experts, `4.98 GiB`, POCO F7 `MemAvailable` `6.57 -> 2.36 GiB`), `wire_quant = q8_0`, greedy evaluation across 3 prompts.

| Transport / Phase | Measured Result | Notes |
|---|---|---|
| `adb forward` (A/B arms) | `9.41 / 9.86 tok/s` | Baseline USB TCP tunnel |
| USB AOA raw bulk (`0x18D1:0x2D01`) | **`12.16 / 12.24 tok/s`** | **+23.3% to +30.1%** vs. `adb forward`; 12/12 runs 100% SHA-256 bit-identical |
| UFS `--cache-dir` cold PID restart | **`6.55 s`** (`~778 MiB/s`) | Restored `2,560/2,560` experts (`4.98 GiB`) with `0.00 GiB` over USB (`24.8x` faster than initial `162.36 s` USB load) |

### 5.4 Hexagon DSP v73 (`5dbb1917` Sync + INT8-Only HMX Probe, POCO F7)

- **Device**: POCO F7 (Snapdragon 8s Gen 4 / `SM8735`, Hexagon `v73`, 4 HVX, 1 INT8-only HMX, 8 MB VTCM, Android 16, 12 GB LPDDR5X).
- **Build**: `accord-engine-experimental-mobile` (`arm64-v8a`, 16 KB `0x4000` ELF `LOAD` alignment) + `libggml-hexagon.so` + `libggml-htp-v73.so` (Hexagon SDK `6.7.0.0`, `GGML_HEXAGON_OPPOLL` unset).

| Check / Workload | Measured Result | Notes |
|---|---|---|
| `--accord-expert-worker --selftest --backend hexagon --threads 6 --hexagon-transcode off` | **`ALL PASS (hexagon)`** | `native=19`, `transcoded=0`, `iq4_xs=native` (`cos=0.999959`), F32 `grouped-padded`/`ragged-fallback`/`grouped-T5` PASS via HVX |
| `--accord-expert-worker --selftest --backend hexagon --threads 6 --hexagon-transcode low-bloat` | **`ALL PASS (hexagon)`** | `native=19`, `transcoded=0`, `iq4_xs=native` |
| `--accord-expert-worker --selftest --backend hexagon --threads 6 --hexagon-transcode lossless` | **`ALL PASS (hexagon)`** | `native=19`, `transcoded=2` (`IQ3_S -> Q4_K`, `IQ3_XXS -> Q6_K`), `iq4_xs=native` |
| `--accord-expert-worker --selftest --backend hexagon --threads 6 --hexagon-transcode approx` | **`ALL PASS (hexagon)`** | `native=19`, `transcoded=3` (`IQ3_S -> Q4_K`, `IQ3_XXS -> Q4_K`, `IQ2_S -> Q6_K`), `iq4_xs=native` |
| `--accord-expert-worker --selftest-perf --backend hexagon --threads 6 --quant iq4_xs` (`2048x1536x32`, 8 layers) | **`decode-1T-k4 26.14 GB/s`** (`767.0 us`), **`decode-1T-k8 30.35 GB/s`** (`1321.5 us`), `prefill-T128-P512 12.33 GB/s`, `prefill-T192-P1536 10.34 GB/s` | Native `IQ4_XS` (`1296.0 MiB` slabs, wall `3.77 s`, `PASS`) |
