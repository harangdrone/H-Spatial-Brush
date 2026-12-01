# H-Spatial Brush — changes from upstream

This is the H-Spatial fork of [Brush](https://github.com/ArthurBrussee/brush) (Apache-2.0, © Arthur Brussee and contributors).
It is the training engine used by [H-Spatial Studio](https://github.com/harangdrone/H-Spatial-Studio).
Our branch is `hs-main`; `main` mirrors upstream so we can keep following it.

## hs-v1.0.0-dev.1

Base: upstream `main` at [`d43bd1e`](https://github.com/ArthurBrussee/brush/commit/d43bd1e6b232c4d85112bdf7ad1c317b3973915e) (2026-11-22, workspace version 1.0.0, not yet released upstream).

- **Per-image exposure compensation** (`--exposure-compensation`, off by default): learns a 3×4 colour (RGB affine) transform per training image so brightness/colour differences between photos do not end up baked into the splats. The mean transform is pinned to identity every step so the scene colours do not drift. It only affects training; exported splats are unchanged. Without the flag, behaviour is identical to upstream `d43bd1e`.
  Modified files: `crates/brush-train/src/{config,train}.rs`, `crates/brush-dataset/src/{scene,scene_loader}.rs`, `crates/brush-bench-test/{src/benches,tests/fusion,tests/integration}.rs`.
- Build: `hs-release.yml` builds `brush-cli` for Windows x64, macOS arm64/x64 and Linux x64 and uploads them to a pre-release. Upstream's cargo-dist `release.yml` is removed in this fork so tags do not publish upstream-style releases.
