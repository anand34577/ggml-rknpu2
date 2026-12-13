# Changelog

All notable changes to ggml-rknpu2. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed
- **Built on llama.cpp b13235** (`6790357`, December 2026), up from `d89651a`. Newer model
  architectures load now, among them LiquidAI LFM3 and models built on it. The backend patch is
  rebased onto it.
- **Rockchip runtime 2.5.0**, up from 2.3.2. The matmul API is unchanged.
- **`llama-npu` uses only the fast CPU cores** on RK3588 (Cortex-A76) and RK3576 (Cortex-A72).
  llama.cpp used all eight cores, and the slow ones held back answer generation. Cores are
  picked from the kernel's `cpu_capacity`, or from the core types in `/proc/cpuinfo`. Passing
  `-t` or `-C` turns this off.
- **The NPU memory cap follows the board's RAM**: half of it, at most 3 GB as before. A 4 GB
  board used to allow a 3 GB NPU copy next to the model and could run out of memory.
- **Faster first prompt**: the one-time conversion of the weights to the NPU layout runs on one
  thread per NPU core in parallel (3 on RK3588, 2 on RK3576) instead of one, and transposes in
  cache-friendly blocks.
- README no longer promises byte-identical answers on every model: the NPU rounds in 16-bit, so
  a long answer from a bigger model can differ where two words were almost equally likely.

### Fixed
- Set the `fast_async_host_input` device capability that newer llama.cpp added.

## [0.1.0] - 2026-10-24

First public release.

### Added
- **NPU backend for llama.cpp** on RK3588, RK3576, RK3566, RK3568 and RK3562. Prompt
  processing (batches of 128 tokens or more) runs on the NPU, answer generation stays on the
  CPU. Large matrix multiplications are split across all NPU cores (3 on RK3588, 2 on RK3576).
- **Works with any GGUF model.** Quantized weights (Q4_0, Q4_K, Q8_0 and the rest) are unpacked
  to 16-bit for the NPU once, when the model loads.
- **Never changes the answer.** Shapes the NPU can't take, weights that don't fit and runtime
  errors all fall back to the CPU.
- **One-line installer** for the board. Downloads a ready build (Ubuntu 22.04, Debian 12 or
  newer) or builds from source on older systems, and fetches Rockchip's NPU runtime from
  Rockchip. No root needed.
- **`llama-npu` command**: `chat`, `serve`, `bench`, `check`, `devices`, `update` and
  `uninstall`. Takes a `.gguf` file or a Hugging Face model name, and sets the llama.cpp
  options the NPU needs.
- **`llama-npu check`** finds the chip, NPU driver, permissions and runtime, and says how to fix
  what's missing.
- Settings through environment variables: NPU memory cap, cores, batch sizes, chip override.
- Built on llama.cpp `d89651a` and Rockchip runtime 2.3.2.

[Unreleased]: https://github.com/anand34577/ggml-rknpu2/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/anand34577/ggml-rknpu2/releases/tag/v0.1.0
