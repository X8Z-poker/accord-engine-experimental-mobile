# `accord-engine-experimental-mobile`

[日本語版はこちら (ACCORD_PLUGIN_README.ja.md)](ACCORD_PLUGIN_README.ja.md)

`accord-engine-experimental-mobile` is a best-effort, MIT-licensed mobile experimental [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`5dbb1917`) plugin fork for [`Accord`](https://github.com/X8Z-poker/Accord) (`ACRD 0.6.0` / C-ABI v4). It isolates 7 targeted Qualcomm Hexagon HTP `v73` patch files under `ggml/src/ggml-hexagon/` and load-time IQ weight transcoding (`--hexagon-transcode`) under `tools/accord-worker/`. See [MOBILE_TUNING_SPEC.md](MOBILE_TUNING_SPEC.md) ([日本語版](MOBILE_TUNING_SPEC.ja.md)) and [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) for kernel details and diff boundaries.

| Target Environment | Recommended Plugin |
| :--- | :--- |
| Desktop (Windows / Linux / macOS), iOS / iPadOS Metal, Android CPU-only (KleidiAI), or standard Hexagon HTP `v75+` | [`accord-engine-llamacpp`](https://github.com/X8Z-poker/accord-engine-llamacpp) (`ggml/` zero-diff) |
| Android **Hexagon HTP `v73`** with INT8-only HMX (`SM8735`, `SM8635`, `SM7675`, `SM7750`), Android `v73` 2-session partitioning, or `--hexagon-transcode` (`IQ3_S` / `IQ3_XXS` / `IQ2_S`) | **`accord-engine-experimental-mobile`** (temporary best-effort) |

Register the binary with `accord` (or place it in the same directory as `accord`):

```bash
accord plugin add /path/to/accord-engine-experimental-mobile
accord plugin ls
```

> **Disclaimer**: This is a temporary best-effort fork whose adapter and Hexagon DSP patches were written with AI coding agents without human line-by-line review or a third-party security audit.
> Hardware verification is limited to the maintainer's personal mobile devices.
> This software is provided **AS IS** under the MIT License without warranty, liability, or any ongoing maintenance commitment; switch to [`accord-engine-llamacpp`](https://github.com/X8Z-poker/accord-engine-llamacpp) once upstream `llama.cpp` covers your SoC.

---

## 1. Execution Modes & Argument Passing

### 1.1 Top-Level Binary Dispatch

`--accord-expert-worker` takes priority first; otherwise, the executable scans arguments before a literal `--` separator left-to-right and dispatches on the first matching flag:

- `--accord-expert-worker` (or `accord-expert-worker`, checked first): Runs the Expert Fabric TCP worker (`op = 24..=27`). Flags are passed directly with no `--` separator. When spawned remotely via `StartExpertWorker`, `--cache-dir` and `--mmap-slab-dir` are rejected over the network; configure local paths in the worker's `<ACCORD_HOME>/local.toml` (`[local].expert_cache_dir`, `[local].expert_cache_max_gib`).
- `--accord-capabilities`: Prints the static capability manifest JSON (`protocol: "acrd-0.6"`) to `stdout` without initializing accelerators and exits `0`.
- `--accord-probe`: Loads registered `ggml` backends, prints hardware discovery JSON (`schema_version: 1`) to `stdout`, and exits `0`.
- `--help` / `-h`: Prints top-level usage to `stderr` and exits `0` (must appear before `--`).
- Default (`accord-worker` or `[outer flags] [-- <engine_args...>]`): Runs the Stage PP host or worker process (`head`, `stage`, and `tail`, including same-process `--head-output`).

### 1.2 Stage PP Argument Precedence & Restrictions

- **Outer flags (before `--`)**: Generated automatically by `accord`. Passing raw `llama.cpp` flags (`-ngl`, `-fa`, `--cpu-moe`, `-b`, `-ub`, `-ot`) before `--` fails outer validation.
- **Inner `<engine_args>` (after `--`)**: For **Stage PP** workers, merged in order (`cluster.toml [local].engine_args` -> worker `local.toml [local].engine_args` -> `cluster.toml [islands.<id>].engine_args` -> `accord up -- <ARGS>`) and evaluated left-to-right (**last-wins**), logging `[accord-wrapper:experimental-mobile] override: ...` on overrides. Note: `accord` does **not** forward `local.toml [local].engine_args` to `--accord-expert-worker` (`StartExpertWorker` receives only `cluster.toml [islands.<id>].engine_args`); if the same node can run both roles, avoid putting role-specific incompatible flags in `[local].engine_args`.
- **Flags forbidden after `--`**: The 25 Accord-managed boundary and topology flags (`--listen`, `--bind`, `--worker-id`, `--island`, `--edge-kind`, `--allowed-initiator-id`, `--allowed-initiator-roles`, `--secret-file`, `--stage-id`, `--role`, `--first-layer`, `--end-layer`, `--head-output`, `--model`, `--slice`, `--manifest-id`, `--slice-sha256`, `--virtual-slice`, `--plan-epoch`, `--wire-quant`, `--tap-layers`, `--draft-sha256`, `--devices`, `--device-vram-budgets`, `--device-splits`) and outer-only flags (`--backend`, `--vram-budget-bytes`, `--spill-budget-bytes`, `--trace-stage`, `--trace-stage-log`) are rejected after `--`.
- **RAM budget interaction caveat**: Passing `--ram-budget-bytes` or `--memory-cap-bytes` after `--` clears any outer `--ram-keep-mib` constraint unless `--ram-keep-mib` is also re-specified after `--`.

---

## 2. Mobile-Specific Options & Automatic Safety Guards

### 2.1 Hexagon Load-Time Weight Transcoding (`--hexagon-transcode`)

Passed to `--accord-expert-worker` (or via `ACCORD_HEXAGON_TRANSCODE`, CLI overrides env; default `lossless`). Translates IQ wire formats unsupported by `ggml-hexagon` `MUL_MAT_ID` into Hexagon-native storage types during `ExpertLoad` (`op = 26`) or `.efx` cache restore. Base `5dbb1917` executes `IQ4_XS` natively in all modes (19 Hexagon-native types). When `--cache-dir` is enabled, `.efx` files store the pre-transcode wire payload so changing modes does not invalidate disk cache entries.

| Mode | Total Types | Transcoded Wire -> Storage Mappings (Byte Expansion Ratio) | Notes |
| :--- | :--- | :--- | :--- |
| `off` | `19` | None (`1.00x` native formats only, including `IQ4_XS` and `IQ4_NL`) | Rejects `IQ3_S`, `IQ3_XXS`, and `IQ2_S` on Hexagon. |
| `low-bloat` (`low_bloat`) | `19` | None (`<= 1.15x` cap; `0` transcoded formats since `IQ4_XS` became native) | Useful in multi-worker clusters so hosts place `> 1.15x` IQ formats on `1.00x` CPU/GPU workers instead. |
| `lossless` *(default)* | `21` | `IQ3_S -> Q4_K` (`1.31x`, exact odd values), `IQ3_XXS -> Q6_K` (`2.14x`, exact half-grid) | Bit-exact dequantized grid preservation; expansion ratios are factored into slab memory budgeting. |
| `approx` | `22` | `IQ3_S -> Q4_K` (`1.31x`, exact), `IQ3_XXS -> Q4_K` (`1.47x`, `14/16` grid points exact, `+/-62 -> +/-60`), `IQ2_S -> Q6_K` (`2.56x`) | Reduces `IQ3_XXS` VMEM footprint vs. `lossless` and unlocks `IQ2_S`. |

### 2.2 Multi-Session Hexagon Partitioning (`--hexagon-sessions`)

- `--hexagon-sessions <auto|1..4>` (EP Worker CLI flag, or `ACCORD_HEXAGON_SESSIONS` env var when CLI flag is omitted; active when `--backend hexagon`, `--device` is unset, and `--gpu 0`, provided `GGML_HEXAGON_DEVICES` is not already set in the environment).
- `auto` uses `1` session when the effective memory budget is `<= 3.1 GiB`, and `clamp(ceil(budget_gib / 3.0), 1, 4)` above `3.1 GiB` (for example opening `HTP0:0,HTP0:1` for `~5.84 GiB` net combined static `max_vmem` across 2 virtual sessions: `3000 MiB × 2` minus per-session opqueue/fence `shm_buf`, vs. `~5.86 GiB` gross).
- Layers are partitioned into contiguous ranges using Painter's Partition dynamic programming to minimize inter-session FastRPC context switches.
- On Android Hexagon `v73` (where upstream `llama.cpp` clamps `opt_arch < 75` to 1 session), setting `GGML_HEXAGON_DEVICES` via `--hexagon-sessions 2..4` (or setting `GGML_HEXAGON_ALLOW_V73_MULTI=1`) unlocks multi-session initialization and automatically switches `GGML_HEXAGON_FA_SELECT` default from `3` to `2` for multi-session stability.

### 2.3 Automatic Mobile Safety Guards

| Target | Built-In Guard | Override Knob |
| :--- | :--- | :--- |
| Hexagon `v73` INT8-only HMX SoCs | Startup runs a `32x32` FP16 HMX tile probe; SoCs lacking FP16 HMX (`SM8735` etc.) automatically route FP16 matmuls to HVX while keeping INT8 `HMX_W8A8` enabled for quantized weights. | Automatic per session (inspect via `GGML_HEXAGON_VERBOSE=1`). |
| Hexagon Stage PP (`--backend hexagon`) | Enforces 5-layer OOM guard: `GGML_HEXAGON_HOSTBUF=0` (if unset), `mp.no_host = true`, `n_batch = 512` / `n_ubatch = 256`, UMA cap `min(Avail - 2 GiB, 60% Avail)` with `2750 MiB` single-session VMEM clamp, low-RAM `LLAMA_LOAD_MODE_MMAP`, and always-on `LLAMA_LAZY_MODE_ON` for PLE tables. | `GGML_HEXAGON_HOSTBUF=1`, `-- --host-buf`, `-b` / `-ub`, `--vram-budget-bytes`, `GGML_HEXAGON_MBUF`. |
| iOS / iPadOS Metal (`TARGET_OS_IPHONE`) | Caps available process headroom at `74%` (`<= 10 GiB` RAM) or `88%` (`> 10 GiB` RAM) of `hw.memsize`. `--mmap-slabs` maps read-only weights at `0 B` Jetsam `phys_footprint` (`metal_working_set - 640 MiB`); Stage PP aborts cleanly before load if `est_kv + 320 MiB > safe_ios_avail - 256 MiB`. | `--no-mmap-slabs`, `--max-ram-gib`, `-- --vram-margin`. |
| Android Adreno Gen 8 GPU | Standard Android builds disable Vulkan (`-DGGML_VULKAN=OFF`) by default to prevent proprietary Adreno Gen 8 driver faults and device reboots. | Use `--backend hexagon` or `--backend cpu` on Android. |

---

## 3. Expert Worker & Stage PP CLI Reference

### 3.1 EP Worker CLI Flags (`--accord-expert-worker`)

Pass these flags directly after `--accord-expert-worker` (without `--`).

| Flag | Default | Valid Values | Description & Caveats |
| :--- | :--- | :--- | :--- |
| `--listen <HOST:PORT>` | `0.0.0.0:30552` | `<host:port>` or `tcp://<host:port>` | TCP listen address for Expert Fabric RPCs (`op = 24..=27`). |
| `--backend <NAME>` | `cpu` | `cpu`, `hexagon` (`htp`), `opencl` (`cl`), `metal`, `vulkan` (`vk`), `cuda`, `hip` (`rocm`), `auto` | Compute backend for `ggml_mul_mat_id` 3D expert slabs. |
| `--hexagon-transcode <MODE>` | `lossless` (or `ACCORD_HEXAGON_TRANSCODE`) | `off`, `low-bloat` (`low_bloat`), `lossless`, `approx` (supports `=VAL`) | Load-time IQ weight transcoding policy on Hexagon (ignored on non-Hexagon backends). |
| `--hexagon-sessions <SPEC>` | `auto` (or `ACCORD_HEXAGON_SESSIONS`) | `auto`, `1..4` (supports `=VAL`) | Contiguous multi-session Hexagon partitioning (`HTP0:0..N-1`). |
| `--threads <N>` | `auto` (physical cores) | `1..GGML_MAX_N_THREADS` | CPU threadpool count. On Android big.LITTLE / prime-core SoCs, pin performance cores (e.g. `--threads 6` or `7`). |
| `--poll <0..100>` | `50` | `0..100` | CPU threadpool spin-poll level (`0` disables busy-spin to save battery/thermals; `50` default). |
| `--max-ram-gib <FLOAT>` | `auto` | `> 0.0` | Soft memory cap in GiB for expert slabs (`auto` uses `min(Avail - 2 GiB, 60% Avail)` on Android UMA / Hexagon). |
| `--cache-dir <DIR>` | disabled | Non-empty directory path | Local `.efx` SSD/UFS cache directory for instant weight reload across restarts. **Worker `local.toml` or standalone CLI only** (rejected over remote `StartExpertWorker`). |
| `--cache-max-gib <FLOAT>` | unlimited | `> 0.0` | Disk space cap in GiB for `--cache-dir`. |
| `--mmap-slabs`, `--no-mmap-slabs`, `--mmap-slabs=<BOOL>` | `off` (`true` on iOS Metal via `accord`) | Bare flags or `=BOOL` | Read-only file-backed `mmap` slabs (**Metal** and **CPU** backends only; unsupported on Hexagon and OpenCL). |
| `--mmap-slab-dir <DIR>` | `<cache-dir>/mmap_slabs` or `<TMPDIR>/accord_mmap_slabs_*` | Non-empty directory path | Backing file directory for `--mmap-slabs` (implies `--mmap-slabs`; **local/standalone only**). |
| `--no-residency` | `off` | Bare flag | Sets `GGML_METAL_NO_RESIDENCY=1` before Metal initialization. |
| `--gpu <INDEX>` | `0` | `>= 0` | Device index within the selected non-CPU backend (clears `--device`). |
| `--device <NAME\|INDEX>` | unset | Non-negative index or substring | Selects a `ggml` device by index or name/description substring. |
| `--worker-id`, `--peer-id <ID>` | `accord-expert-worker` | Non-empty peer ID | Responder peer ID for ACRD mutual authentication. |
| `--allowed-initiator-id <ID>` | empty (any) | Peer ID string | Optional initiator peer ID filter. |
| `--secret-file <PATH>` | empty (env fallback) | File path (`0600` on Unix) | Path to 64-character hex HMAC secret file. |
| `--io-timeout-secs <N>` | `300` | `0..86400` (`0` -> `300s`) | Per-connection socket I/O timeout in seconds (raise to `600` for manual multi-GiB Wi-Fi/USB loads). |
| `--selftest`, `--selftest-mmap-ladder`, `--selftest-perf` | `off` | Bare flags (+ `--quant`, `--embd`, `--ff`, `--experts`, `--layers`, `--active-k`, `--iters` for `--selftest-perf`) | Built-in parity, TCP loopback, `mmap` ladder, and Decode/Prefill microbenchmark modes (`--selftest-perf` runs up to 4 cases; 3 when `active_k == 8` or `experts < 8`). |
| `--help`, `-h` | — | Bare flag | Prints `--accord-expert-worker` usage to `stderr` and exits `0`. |

### 3.2 Stage PP CLI Flags (Tunable After `--` & Outer Summary)

| Category | Flag / Aliases | Default | Valid Values & Notes |
| :--- | :--- | :--- | :--- |
| Device & Threads | `--device`, `--gpu`, `-dev <N>` | `0` | `0..255`. Single-accelerator device index (rejected when multi-GPU `--devices` with 2+ devices is active). |
| Device & Threads | `--cpu-cores`, `-t`, `--threads`, `--cpu-threads <SPEC>` | `auto` | Count `1..4096` or range/CSV (`4-7`). Decode thread count. |
| Device & Threads | `-tb`, `--threads-batch <SPEC>` | `auto` (`--threads`) | `0`, `auto`, count, or range/CSV (after `--` only). |
| Context & KV | `--ctx`, `--max-context`, `-c`, `--ctx-size <N>` | `8192` | `64..16777216`. Match `--ctx` on `accord up` so gateway and workers agree. |
| Context & KV | `--kv`, `--kv-cache`, `-ctk <FMT>` | `auto` (`f16`) | `auto`, `f16` (`fp16`), `bf16`, `q8_0` (`q8`), `q4_0` (`q4`), `f32` (`fp32`) (`-ctk` is after `--` only). |
| Batch & FA | `--max-chunk`, `-b`, `--batch-size <N>` | `auto` by backend/OS (`512` Hexagon / mobile CPU, `1024` Vulkan / Metal / OpenCL / desktop CPU, `2048` CUDA / HIP) | `1..INT_MAX`. Logical prefill batch ceiling (`cp.n_batch`). |
| Batch & FA | `-ub`, `--ubatch-size <N>` | `auto` by backend/OS (`256` Hexagon / iOS Metal, `512` OpenCL / CPU / mobile Vulkan, `1024` CUDA / HIP / desktop Vulkan / macOS Metal) | `1..INT_MAX` (after `--` only). Physical micro-batch size (`cp.n_ubatch`). |
| Batch & FA | `--flash-attn`, `-fa [MODE]` | `auto` | Bare `-fa` (`on`), `auto`, `on`/`1`/`true`, `off`/`0`/`false` (after `--` only). |
| Batch & FA | `--max-window <N>`, `--io-timeout-secs <N>` | `16` / `600` | Speculative verify window (`1..16`) and Stage TCP I/O timeout (`0..86400`, `0` -> `600s`). |
| Memory & MoE | `--vram-reserve-mib`, `--vram-margin`, `--vram-margin-mb <N\|auto>` | `auto` | `640` iOS Metal `mmap` (`256` non-mmap), `512` UMA OpenCL, `1024` dGPU; Hexagon clamps single-session VMEM to `2750 MiB` unless `--vram-budget-bytes` or `GGML_HEXAGON_MBUF` is set. |
| Memory & MoE | `--ram-budget-bytes`, `--memory-cap-bytes <B\|auto>`, `--ram-keep-mib <M\|auto>` | `auto` | Host RAM cap and free-RAM floor (`min(ram_budget_mib, avail_ram_mib - ram_keep_mib)`). |
| Memory & MoE | `-ngl`, `--n-gpu-layers <auto\|all\|N>` | `auto` | After `--` only. `auto` keeps dense/KV on accelerator and spills excess MoE layers to CPU RAM. |
| Memory & MoE | `--cpu-moe [BOOL]`, `--n-cpu-moe` / `-ncmoe <N>`, `--op-offload [BOOL]` / `--no-op-offload`, `--moe-cache-size <SIZE>`, `-ot` / `--override-tensor <SPEC>` | `false` / `0` / `auto` / `0` (auto on GPU EP Host) / empty | After `--` only. Host MoE placement, host op offload (`auto` = `false` with CPU MoE), VRAM ClassLRU MoE cache (auto-sized from VRAM headroom on non-Hexagon GPU MoE backends when `ACCORD_REMOTE_EXPERTS` is set), and raw tensor buffer overrides. |
| Memory & MoE | `--mmap [BOOL]` / `--no-mmap`, `--mlock [BOOL]` / `--no-mlock`, `--no-host [BOOL]` / `--host-buf [BOOL]` | `auto` / `false` / `auto` (`no_host=true` on Hexagon) | After `--` only. Model mapping, RAM locking, and host-buffer suppression. |
| Drafter & Logs | `--drafter <auto\|none\|mtp\|dflash2\|draft>`, `--no-draft`, `--draft-model <PATH>`, `--draft-max` / `--draft-n-max <auto\|0\|N>`, `--draft-p-min <F>`, `--draft-ngl` / `-ngld <SPEC>`, `--verbose-llama-log [BOOL]` | `auto` / — / empty / `0` (`auto`) / `0.05` / `auto` / `false` | Speculative drafting (`--draft-max 0` means `auto`, use `--drafter none` to disable) and upstream `llama.cpp` log verbosity. |

Outer Accord-managed Stage PP flags (accepted **before `--` only**): `--model`/`--slice`, `--listen`/`--bind` (Stage PP default `127.0.0.1:30552`; EP Worker default `0.0.0.0:30552`), `--worker-id`, `--island`, `--allowed-initiator-id`, `--stage-id`, `--role` (`head|stage|tail`), `--first-layer`, `--end-layer`, `--head-output` (same-process output head + drafter on Stage 0), `--wire-quant`, `--tap-layers`, `--manifest-id`, `--slice-sha256`, `--virtual-slice`, `--plan-epoch`, `--backend`, `--devices`, `--device-vram-budgets`, `--device-splits`, `--vram-budget-bytes`, `--spill-budget-bytes`, `--trace-stage` (plus compatibility no-ops `--edge-kind`, `--allowed-initiator-roles`, `--draft-sha256`, `--trace-stage-log`). Stage PP mode does **not** accept `--secret-file` on the CLI; stage authentication uses either the C API secret parameter or `ACCORD_EDGE_SECRET_FILE` / `ACCORD_CLUSTER_SECRET` (whereas `--accord-expert-worker` accepts `--secret-file <PATH>` directly).

---

## 4. Environment Variables

### 4.1 Accord Worker Variables

| Variable | Default | Scope | Description |
| :--- | :--- | :--- | :--- |
| `ACCORD_HEXAGON_TRANSCODE` | `lossless` | EP Worker (Hexagon) | Default `--hexagon-transcode` mode (`off`, `low-bloat`, `lossless`, `approx`) when omitted on the CLI. |
| `ACCORD_HEXAGON_SESSIONS` | `auto` | EP Worker (Hexagon) | Default `--hexagon-sessions` count (`auto` or `1..4`) when omitted on the CLI. |
| `ACCORD_EDGE_SECRET_FILE` | unset | Stage / EP Worker | 64-character hex HMAC secret file (`0600` on Unix) read by `accord-wire-c` when `--secret-file` is omitted. |
| `ACCORD_CLUSTER_SECRET` | unset | Stage / EP Worker | Fallback 64-character hex secret string when no secret file is set. |
| `ACCORD_REMOTE_EXPERTS`, `ACCORD_REMOTE_EXPERTS_SECRET`, `ACCORD_REMOTE_EXPERTS_SECRET_FILE` | unset | EP Host | Target EP worker TCP address (`host:port`; first entry used) and 64-character hex shared HMAC secret (or `0600` secret file). |
| `ACCORD_REMOTE_EXPERTS_QUANT`, `ACCORD_REMOTE_EXPERTS_FRAC`, `ACCORD_REMOTE_EXPERTS_MAX_GIB`, `ACCORD_REMOTE_EXPERTS_TIMEOUT_S` | `q8_0` / `0.35` / worker cap / `0` (`300s`) | EP Host | Activation wire quant (`q8_0`/`q8`, `bf16`, `f16`/`fp16`, `f32`/`fp32`), offload fraction (`0.0..=1.0`), remote RAM cap in GiB, and client RPC timeout in seconds. |
| `ACCORD_REMOTE_EXPERTS_RECONNECT_MAX` | `3` | EP Host | Maximum bounded reconnect and `KEEP_EXISTING` resync attempts on transport drops (`0..=10`, clamped; `0` disables reconnect). |
| `ACCORD_HOME`, `TMPDIR` | OS default / `/data/local/tmp` (Android) | Stage / EP Worker | Accord data root (`<ACCORD_HOME>/cl-cache` on Android OpenCL) and temporary slab/selftest directory. |

### 4.2 Qualcomm Hexagon (`GGML_HEXAGON_*`) & Mobile Backend Variables

| Variable | Default | Description & Mobile Tuning Notes |
| :--- | :--- | :--- |
| `GGML_HEXAGON_ALLOW_V73_MULTI` | `0` (auto-enabled when `GGML_HEXAGON_DEVICES` is set) | Unlocks `opt_ndev > 1` on Android Hexagon `v73` SoCs (automatically bypassed when `--hexagon-sessions 2..4` populates `GGML_HEXAGON_DEVICES`). |
| `GGML_HEXAGON_DEVICES` | `HTP0` (or `HTP0:0,HTP0:1,..` via `--hexagon-sessions`) | Comma-separated Hexagon virtual session specifiers. If set explicitly in the environment, `--hexagon-sessions` does not overwrite it. |
| `GGML_HEXAGON_HOSTBUF` | `0` (auto-set when unset on Stage PP `hexagon` / Android `auto` and Android `--accord-probe`) | Controls FastRPC `rpcmem` host buffers. Auto-set to `0` on Stage PP (`hexagon` or Android `auto`) and Android `--accord-probe` to avoid `v73` IOVA exhaustion and `RMS_NORM` corruption (EP worker keeps `ggml-hexagon` default `true`); override with `1`. |
| `GGML_HEXAGON_VMEM` | `3000` MiB (`< v75`) / `3200` MiB (`>= v75`) | Per-session static FastRPC VMEM ceiling in MiB (before subtracting per-session opqueue/fence `shm_buf`). |
| `GGML_HEXAGON_MBUF` | `512M,1G,0` (upstream allocator) | 3-element CSV `dyn,static,total` cap (default `512M,1G,0`). Only the 3rd element (`total`) affects device memory (passing a single value like `4G` only changes `dyn`); when `total > 0`, Accord auto-fit sizes from `total - 512 MiB` instead of `MemAvailable`. |
| `GGML_HEXAGON_FA_SELECT` | `3` (`2` on `v73` multi-session) | Flash Attention kernel selector (automatically lowered to `2` when opening multiple virtual sessions on `v73`). |
| `GGML_HEXAGON_LIBHTP_DIR` | binary dir or system | Directory containing `libggml-htp-v*.so` DSP skel libraries (checked first and overwrites `ADSP_LIBRARY_PATH`; does not read `ADSP_LIBRARY_PATH` as input). |
| `GGML_HEXAGON_VERBOSE` | `0` | Prints HTP session and HMX probe diagnostics when set to `1`. |
| `GGML_METAL_NO_RESIDENCY`, `GGML_OPENCL_KERNEL_CACHE_DIR` | `0` / `<ACCORD_HOME>/cl-cache` | Disables Metal residency sets (`1`) and sets the compiled OpenCL kernel cache path on Android. |

Purely upstream tuning knobs and general engine options are documented in the upstream [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) docs and `--help`.

---

## 5. Mobile Configuration Examples

### 5.1 Android Hexagon `v73` EP Worker (2 Virtual Sessions + Local `.efx` Cache)

Configure `<ACCORD_HOME>/local.toml` on an Android 12 GB+ phone (`SM8735` / Hexagon `v73`) so `accord link` opens 2 virtual Hexagon sessions (`~5.84 GiB` net combined VMEM from `3000 MiB × 2` minus per-session `shm_buf`) and caches weights on UFS storage:

```toml
[local]
engine = "accord-engine-experimental-mobile"
backend = "hexagon"
expert_cache_dir = "/data/local/tmp/accord/ep-cache"
expert_cache_max_gib = 16.0
```

Because `accord` does **not** forward `local.toml [local].engine_args` to `--accord-expert-worker` (avoiding stage-only flag conflicts if the phone also runs Stage PP), pass EP worker flags via `cluster.toml [islands.<id>].engine_args` on the host (or via `ACCORD_HEXAGON_SESSIONS` / `ACCORD_HEXAGON_TRANSCODE`, or standalone CLI):

```toml
[islands.phone_hex]
role = "expert"
engine_args = ["--hexagon-sessions", "2", "--hexagon-transcode", "lossless"]
```

### 5.2 Standalone Android CPU (KleidiAI) EP Worker

Pin performance cores (`--threads 6`) and reduce spin-polling (`--poll 20`) to control sustained thermals over Wi-Fi / USB-LAN (example IP uses RFC 5737 `TEST-NET-1`):

```bash
./accord-engine-experimental-mobile --accord-expert-worker \
  --listen 192.0.2.45:30552 \
  --backend cpu \
  --threads 6 \
  --poll 20 \
  --max-ram-gib 5.5 \
  --cache-dir /data/local/tmp/accord/ep-cache \
  --secret-file /data/local/tmp/accord/ep_secret.hex \
  --io-timeout-secs 600
```

### 5.3 Hexagon Stage PP Memory & Context Passthrough

Keep 3 GiB of free Android system RAM (`--ram-keep-mib 3072`) and use quantized KV cache on a mobile Stage PP worker:

```bash
accord up /models/Qwen3.6-35B-A3B-IQ4_XS.gguf \
  -c cluster.toml --ctx 8192 --kv q8 \
  -- -fa on --ram-keep-mib 3072
```

---

## 6. Android Build Requirements & Repository Guides

<details>
<summary>Android Build Requirements & Verification</summary>

All Android `arm64-v8a` binaries **must** satisfy these platform rules:

1. **Android NDK**: API 28+ (`minSdk = 28`), built out-of-tree.
2. **16 KB ELF Page Alignment**: Link every executable and shared library with `-Wl,-z,max-page-size=16384` so all ELF `LOAD` segments align to `0x4000` (mandatory on Android 15/16 16 KB page-size kernels).
3. **Do NOT pass `-march=armv9-a`**: Android user space on many SoCs (including `SM8735`) does not expose `sve`/`sve2` and will crash with `SIGILL`. Use `ARMv8.0` baseline or `armv8.6-a+dotprod+fp16+i8mm+bf16` with runtime KleidiAI dispatch.
4. **Keep Vulkan disabled on Adreno Gen 8**: Do not set `-DGGML_VULKAN=ON` for Adreno Gen 8 targets.

First, build `accord-wire-c` (C-ABI v4) from [`X8Z-poker/Accord`](https://github.com/X8Z-poker/Accord) for Android (`aarch64-linux-android`) and/or the host test target:

```bash
cd /path/to/Accord
cargo build --release -p accord-wire-c --target aarch64-linux-android
cargo build --release -p accord-wire-c
```

Next, from the `accord-engine-experimental-mobile` repository root, configure and build against the Android `aarch64` build of `accord-wire-c` (keep `-DGGML_VULKAN=OFF` on Adreno Gen 8; `-DHEXAGON_SDK_ROOT` must be passed as a CMake variable pointing to an existing directory when `-DGGML_HEXAGON=ON`, otherwise configuration fails with `FATAL_ERROR`):

```bash
cd /path/to/accord-engine-experimental-mobile
cmake -S . -B /path/to/build-android \
  -DCMAKE_TOOLCHAIN_FILE=/path/to/android-ndk/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_ACCORD_WORKER=ON \
  -DGGML_HEXAGON=ON \
  -DHEXAGON_SDK_ROOT=/path/to/hexagon-sdk \
  -DGGML_CPU_ARM_ARCH="armv8.6-a+dotprod+fp16+i8mm+bf16" \
  -DGGML_CPU_KLEIDIAI=ON \
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-z,max-page-size=16384" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-z,max-page-size=16384" \
  -DACCORD_WIRE_C_INCLUDE_DIR=/path/to/Accord/crates/accord-wire-c/include \
  -DACCORD_WIRE_C_LIB=/path/to/Accord/target/aarch64-linux-android/release/libaccord_wire_c.a
cmake --build /path/to/build-android --target accord-engine-experimental-mobile -j
```

Configure and build a host test build at `/path/to/build-host` (on Windows MSVC, pass `accord_wire_c.dll.lib` to `-DACCORD_WIRE_C_LIB` and place `accord_wire_c.dll` next to `accord-engine-experimental-mobile.exe`), then verify wrapper unit tests, runtime probes, Expert Fabric self-test, and `0x4000` ELF alignment (also inspect ARM64 shared libraries such as `libggml-hexagon.so` or dynamically built `libggml*.so` / `libllama.so`; `libggml-htp-v*.so` are Hexagon DSP ELFs written under `<build>/ggml/src/ggml-hexagon/`, not `bin/`, and are outside the ARM64 16 KB check):

```bash
cmake -S . -B /path/to/build-host \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_ACCORD_WORKER=ON \
  -DACCORD_WIRE_C_INCLUDE_DIR=/path/to/Accord/crates/accord-wire-c/include \
  -DACCORD_WIRE_C_LIB=/path/to/Accord/target/release/libaccord_wire_c.a
cmake --build /path/to/build-host --target accord-engine-experimental-mobile accord_llamacpp_wrapper_test -j
ctest --test-dir /path/to/build-host -R accord_llamacpp_wrapper_test --output-on-failure
/path/to/build-host/bin/accord-engine-experimental-mobile --accord-capabilities
/path/to/build-host/bin/accord-engine-experimental-mobile --accord-probe
/path/to/build-host/bin/accord-engine-experimental-mobile --accord-expert-worker --backend cpu --selftest
llvm-readelf -lW /path/to/build-android/bin/accord-engine-experimental-mobile | grep LOAD
```

</details>

- [AGENTS.md](AGENTS.md) — Mobile experimental plugin rules, diff boundaries, and verification checklist.
- [MOBILE_TUNING_SPEC.md](MOBILE_TUNING_SPEC.md) ([日本語版](MOBILE_TUNING_SPEC.ja.md)) — Hexagon `v73` DSP patches, memory guards, and measured device notes.
- [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) — Upstream `llama.cpp` synchronization workflow.
- [LICENSE](LICENSE) — MIT License.
