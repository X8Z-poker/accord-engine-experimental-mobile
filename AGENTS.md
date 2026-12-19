# AGENTS.md — accord-engine-experimental-mobile

This repository is the **MIT-licensed mobile experimental `ACRD 0.6.0` (C-ABI v4) plugin fork** of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp). Upstream `ggml-org/llama.cpp` PR-submission rules do not apply here.

## 1. Repository Role and Diff Boundaries

- **Targeted mobile kernel scope**: Unlike the upstream-tracking `accord-engine-llamacpp` plugin (which keeps `ggml/` strictly zero-diff), this repository permits targeted mobile DSP fixes under `ggml/src/ggml-hexagon/` (all other `ggml/` directories stay zero-diff against upstream). Keep desktop backends (CPU, CUDA, Vulkan, HIP) and single-stage desktop defaults (`il_load_end == -1`, `il_start == 0`, `il_end == -1`) behavior-identical to upstream `llama.cpp`.
- **Keep shared `tools/accord-worker/` files aligned with `accord-engine-llamacpp`**: Maintain the shared Accord stage worker, expert worker (`--accord-expert-worker`), disk cache (`acrd_expert_cache.hpp`), `mmap` slabs (`acrd_expert_mmap.hpp`), iOS static symbols (`acrd_worker_ios.h`), and drafter code in sync with `accord-engine-llamacpp`, while isolating this fork's mobile-only load-time IQ weight transcoder (`acrd_expert_transcode.hpp`, `--hexagon-transcode`) inside `tools/accord-worker/`.
- **Thin core stage hooks**: Keep shared multi-stage helpers consolidated in `src/llama-accord-stage.h` and minimize per-file changes under `src/` and `src/models/`.
- See [MOBILE_TUNING_SPEC.md](MOBILE_TUNING_SPEC.md), [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md), and [ACCORD_PLUGIN_README.md](ACCORD_PLUGIN_README.md) before modifying Hexagon DSP kernels or core hooks (keep this `AGENTS.md` on rebase).

## 2. License and Repository Hygiene

- **MIT License**: Do not copy code, kernels, or test assets from copyleft (GPL/AGPL) or non-MIT third-party engines.
- **No private IPs or personal paths**: Never include RFC 1918 LAN IPs (`10/8`, `172.16/12`, `192.168/16`) or personal home directory paths in code, tests, examples, or docs. Use `127.0.0.1` or RFC 5737 `TEST-NET` (`192.0.2.x`, `198.51.100.x`, `203.0.113.x`) for examples.
- **No unrequested `git push`**: Keep changes as local commits until the user explicitly asks to push.

## 3. Code Style and Verification

- Write standard, portable C++17 using public `llama.h`, `ggml*.h`, and `accord_wire.h` APIs in `tools/accord-worker/` (avoid depending on `common/` internals).
- Build outside the repository tree; do not leave untracked build artifacts or temporary files in the repo.
- For Android `arm64-v8a` builds, enforce 16 KB ELF page alignment (`-Wl,-z,max-page-size=16384`) and avoid `-march=armv9-a` or Adreno Gen 8 Vulkan defaults.
- After changes, verify:
  1. `accord_llamacpp_wrapper_test` passes.
  2. `accord-engine-experimental-mobile --accord-capabilities` and `--accord-probe` succeed.
  3. `accord-engine-experimental-mobile --accord-expert-worker --selftest` passes (CPU and Hexagon where available).
  4. Any Hexagon DSP kernel change passes `test-backend-ops -b HTP0` (or equivalent real-device Hexagon parity checks) without regressions.
  5. Android binaries verify `0x4000` (16 KB) ELF `LOAD` alignment.
  6. Zero license or hygiene leaks across modified files.
