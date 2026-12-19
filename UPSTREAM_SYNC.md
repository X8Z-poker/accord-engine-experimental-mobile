# Upstream `llama.cpp` Synchronization Guide (`accord-engine-experimental-mobile`)

This repository is the **Accord-Tuned (mobile experimental)** fork of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT License).

> For upstream-tracking builds with **zero modifications under `ggml/`**, use the sibling **`accord-engine-llamacpp`** repository instead. This repository pins a verified upstream base commit (`5dbb1917`) and carries small, targeted mobile Hexagon DSP fixes under `ggml/src/ggml-hexagon/` plus optional `--hexagon-transcode` support on top of the clean `ACRD 0.6.0` worker.

## Patch Footprint

All Accord-specific changes fall into four groups:

0. **Targeted mobile Hexagon DSP fixes (`ggml/src/ggml-hexagon/` only)**
   - `htp/main.c`, `htp/htp-ops.h`, `htp/htp-ctx.h`, `htp-common.h`, `ggml-hexagon.cpp`, `htp-kparams.cpp`: runtime one-tile FP16 HMX probe on `v73` (`32x32` ones * ones == `32.0`) to detect INT8-only HMX silicon (`SM8735`, `SM8635`, `SM7675`, `SM7750`) and route FP16 HMX ops to HVX while keeping INT8 `HMX_W8A8` enabled for quantized matmuls.
   - `htp/matmul-hmx-f16.c`: skip redundant dequantization for already-tiled `HTP_TYPE_F32` and `HTP_TYPE_BF16` weights in `hmx_f16_get_dequant_worker_fn()`.
   - `ggml-hexagon.cpp`: return `GGML_STATUS_FAILED` cleanly on `fastrpc_mmap` failure in `ggml_backend_hexagon_graph_compute()` (cherry-picked from upstream PR `#34583`).
   - All other `ggml/` directories (`ggml-opencl`, `ggml-cpu`, `ggml-cuda`, `ggml-vulkan`, `ggml-metal`) are zero-diff against upstream `5dbb1917`.

1. **Plugin directory (self-contained, zero upstream conflicts)**
   - `tools/accord-worker/acrd_worker.cpp`
   - `tools/accord-worker/acrd_expert_worker.cpp`, `acrd_expert_worker.hpp`, `acrd_expert_cache.hpp`, `acrd_expert_mmap.hpp`, `acrd_expert_transcode.hpp`
   - `tools/accord-worker/acrd_wrapper.hpp`
   - `tools/accord-worker/acrd_drafter.hpp`
   - `tools/accord-worker/acrd_dflash2.hpp`
   - `tools/accord-worker/acrd_ext_mtp.hpp`
   - `tools/accord-worker/acrd_worker_ios.h`
   - `tools/accord-worker/acrd_wrapper_test.cpp`
   - `tools/accord-worker/CMakeLists.txt`
   - `tools/CMakeLists.txt` (1 optional `LLAMA_BUILD_ACCORD_WORKER` subdirectory hook)
   - `tests/CMakeLists.txt` (optional `test-accord-remote-experts` target), `tests/test-accord-remote-experts.cpp`
   - `.github/FUNDING.yml`, `SECURITY.md`, `CONTRIBUTING.md`, `AGENTS.md` (keep ours on upstream rebase), `ACCORD_PLUGIN_README.md`, `ACCORD_PLUGIN_README.ja.md`, `MOBILE_TUNING_SPEC.md`, `MOBILE_TUNING_SPEC.ja.md`, `UPSTREAM_SYNC.md`, `README.md` (short fork banner prepended)
   - `CODEOWNERS` removed in this fork to prevent accidental notifications to upstream `ggml-org/llama.cpp` maintainers on fork PRs (keep removed on upstream rebase)

2. **Consolidated stage-window helper, remote expert hook & C API**
   - `src/llama-accord-stage.h` (all layer-window bounds, tensor skip, memory filter, and stage early-return helpers)
   - `src/accord-remote-experts.h`, `src/accord-remote-experts.cpp` (Expert Fabric host client hook with sticky RPC error tracking and bounded reconnect)
   - `src/CMakeLists.txt` (optional `LLAMA_ACCORD_REMOTE_EXPERTS` integration)
   - `include/llama.h` (`il_load_start`, `il_load_end`, `load_output_head`, `skip_output_head`, `il_start`, `il_end`, `llama_model_stage_hc_mult`, `llama_model_stage_size_breakdown`, `llama_model_stage_estimate_kv_bytes`, `llama_model_n_mtp_layers`)
   - `src/llama-cparams.h`, `src/llama-model.cpp` (includes `accord_output_head_graph` for same-process `HeadOutput`), `src/llama-context.cpp`, `src/llama-batch.cpp`, `src/llama-graph.cpp`, `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`

3. **Per-architecture layer-window hooks (thin diffs)**
   - `src/models/{qwen35,qwen4exp,qwen35moe,qwen3moe,llama,qwen2,qwen3,gemma3,gemma4,phi3,glm4,mistral3}.cpp`
   - Each model graph uses the helpers in `src/llama-accord-stage.h` so upstream refactors merge cleanly with minimal conflict surface.

## Rebase Checklist

1. Fetch upstream `ggml-org/llama.cpp` and create a staging branch off the target upstream commit.
2. Rebase or cherry-pick the consolidated core patch (`src/llama-accord-stage.h`, `include/llama.h`, `src/llama-*.cpp`, `src/models/*.cpp`) and verify each of the 12 model graphs still:
   - Loads `tok_embd` on Head (`il_load_start == 0`) and on Tail when embedded MTP layers exist (`il_load_end == n_layer && n_layer_all > n_layer`).
   - Loads MTP/NextN blocks (`n_layer..n_layer_all`) on Tail and skips them on non-final stages.
   - Leaves single-stage runs (`il_load_end == -1`, `il_start == 0, il_end == -1`, `load_output_head == false`, `skip_output_head == false`) byte-identical to upstream.
   - Forces `has_logits = false` in `llama_context::output_reserve()` for non-final stages (`(il_end >= 0 && il_end < n_layer) || skip_output_head`).
   - Preserves same-process `HeadOutput` support (`load_output_head` / `skip_output_head`, `accord_output_head_graph`, overlapped prefill, and `HeadLocalTapQueue` FIFO in `acrd_worker.cpp`).
   - Keeps `LLM_GRAPH_TYPE_DECODER_MTP` token-embedding lookup intact when `il_start > 0`.
3. Re-apply `tools/CMakeLists.txt` and `tools/accord-worker/`.
4. Verify builds and gates:
   - `cmake --build <build> --target accord_llamacpp_wrapper_test test-accord-remote-experts accord-engine-experimental-mobile`
   - `ctest --test-dir <build> -R "accord_llamacpp_wrapper_test|test-accord-remote-experts" --output-on-failure`
   - `accord-engine-experimental-mobile --accord-capabilities` and `--accord-probe`
   - Live single-stage, 2-stage, rollback, drafter, and `--accord-expert-worker --selftest` parity checks against `accord` (`accord-wire-c` C-ABI v4).
   - License & hygiene audit (MIT-licensed, zero private LAN IPs or personal paths).
