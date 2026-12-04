# H-Spatial Brush — changes from upstream

This is the H-Spatial fork of [Brush](https://github.com/ArthurBrussee/brush) (Apache-2.0, © Arthur Brussee and contributors).
It is the training engine used by [H-Spatial Studio](https://github.com/harangdrone/H-SpatialStudio).
Our branch is `hs-main`; `main` mirrors upstream so we can keep following it.

## hs-v1.0.0-dev.3

Same upstream base as dev.1, plus everything in dev.2 and:

- **Exposure compensation on very large photos** (fix): the per-image colour transform was applied with a `[h·w, 3] × [3, 3]` matmul. Its backward pass is a product with a reduction axis as long as the image (23 M for 24 MP photos), which ran as one long GPU dispatch and tripped the Windows GPU watchdog, losing the device a few seconds into training. It is now three broadcast multiply-adds, whose backward pass uses parallel sum reductions. Same result; also about 20% faster with `--exposure-compensation` on.
  Modified file: `crates/brush-train/src/train.rs`.

## hs-v1.0.0-dev.2

Same upstream base as dev.1, plus:

- **3D-filter floor applied once** (fix): `refine()` baked the Mip-Splatting scale floor into the splats and then attached a fresh floor, so the floor stacked up at every refine and splats kept growing and fading. The old floor is now dropped before refine and baked exactly once at the freeze point. Result: far fewer large, faint splats and much less haze from new viewpoints, at the same held-out score.
  Modified file: `crates/brush-train/src/train.rs`.
- **Smaller default screen-size split** (`--split-at-screen-size`, default 0.5 → 0.3): splats covering more than 30% of the image are split. Removes remaining haze blobs seen from new viewpoints; held-out score unchanged.
  Modified file: `crates/brush-train/src/config.rs`.
- **Opacity / scale regularization** (`--opacity-reg`, `--scale-reg`, default 0 = off): L1 penalties on the opacity and relative size of the splats rendered in each step.
  Modified files: `crates/brush-train/src/{config,train}.rs`.
- **Export opacity threshold** (`--export-min-opacity`, default 0 = keep all): leaves splats below the given final opacity out of exported files. Note that faint, large splats often carry real distant haze, so values above ~0.02 can visibly change the background.
  Modified files: `crates/brush-serde/src/{export,lib}.rs`, `crates/brush-process/src/{config,train_stream}.rs`.

## hs-v1.0.0-dev.1

Base: upstream `main` at [`d43bd1e`](https://github.com/ArthurBrussee/brush/commit/d43bd1e6b232c4d85112bdf7ad1c317b3973915e) (2026-11-22, workspace version 1.0.0, not yet released upstream).

- **Per-image exposure compensation** (`--exposure-compensation`, off by default): learns a 3×4 colour (RGB affine) transform per training image so brightness/colour differences between photos do not end up baked into the splats. The mean transform is pinned to identity every step so the scene colours do not drift. It only affects training; exported splats are unchanged. Without the flag, behaviour is identical to upstream `d43bd1e`.
  Modified files: `crates/brush-train/src/{config,train}.rs`, `crates/brush-dataset/src/{scene,scene_loader}.rs`, `crates/brush-bench-test/{src/benches,tests/fusion,tests/integration}.rs`.
- Build: `hs-release.yml` builds `brush-cli` for Windows x64, macOS arm64/x64 and Linux x64 and uploads them to a pre-release. Upstream's cargo-dist `release.yml` is removed in this fork so tags do not publish upstream-style releases.
