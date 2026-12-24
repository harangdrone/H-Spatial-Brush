# H-Spatial Brush — changes from upstream

This is the H-Spatial fork of [Brush](https://github.com/ArthurBrussee/brush) (Apache-2.0, © Arthur Brussee and contributors).
It is the training engine used by [H-Spatial Studio](https://github.com/harangdrone/H-SpatialStudio).
Our branch is `hs-main`; `main` mirrors upstream so we can keep following it.

## hs-v1.0.0-dev.5

Same upstream base as dev.1, plus everything in dev.4 and:

- **LPIPS loss and Rerun viewer are optional features** (build): `brush-cli`, `brush-process`, `brush-train` and `brush-rerun` have the cargo features `lpips` and `rerun`, on by default. The released packages are built with `--no-default-features`, so they contain neither; `--lpips-loss-weight` is then ignored with a warning and `--rerun-enabled` has no effect. Training results are unchanged.
  Modified files: `apps/brush-cli/Cargo.toml`, `crates/brush-process/Cargo.toml`, `crates/brush-train/Cargo.toml`, `crates/brush-train/src/train.rs`, `crates/brush-rerun/Cargo.toml`, `crates/brush-rerun/build.rs`, `.github/workflows/hs-release.yml`.
- **LPIPS weights are read from a file**: `crates/lpips/burn_mapped.bpk` is no longer in the repository. With the `lpips` feature, the weights are read from the file named by the environment variable `BRUSH_LPIPS_WEIGHTS` (a burnpack file as written by `lpips-convert`). The release workflow stops if a model weight file is in the repository.
  Modified files: `crates/lpips/src/lib.rs`, `.gitignore`, `.github/workflows/hs-release.yml`.
- **Option values with spaces** (fix): values that contain spaces, such as a path on a disk whose name has a space, are kept intact when `args.txt` of a dataset is merged with the command-line settings.
  Modified file: `crates/brush-process/src/args_file.rs`.
- **Third-party license texts in the packages**: each package contains `THIRD-PARTY-LICENSES.txt`, the license texts of the crates linked into `brush-cli` for that target, and `RUST-STANDARD-LIBRARY-COPYRIGHT.html`. They are collected by `tools/third_party_licenses.py`, which stops the packaging when a text is missing.
  New files: `tools/third_party_licenses.py`, `tools/license-texts/`.

- **Unused FP4/FP8 support removed from cubecl-common** (build): `cubecl-common` is built from the copy in `third_party/cubecl`, which leaves out FP4/FP8 conversion and the `float8` dependency (see `third_party/cubecl/CHANGES.md`). Training results are unchanged.
  Modified files: `Cargo.toml`, `Cargo.lock`; added `third_party/cubecl/`.

## hs-v1.0.0-dev.4

Same upstream base as dev.1, plus everything in dev.3 and:

- **Adam moments in bf16 by default** (memory): the optimizer's first and second moments are stored as bf16 pairs packed into f32 slots, with stochastic rounding so they are not biased. Opacity and the per-splat SH second moment stay f32. Peak training memory on an M1 Pro, 7000 steps: 7.56 → 7.12 GB (1.57 M splats) and 9.9 → 8.4 GB (2.47 M splats); speed and PSNR unchanged. Set `HS_ADAM_MOMENTS=f32` to keep full f32 moments.
  Modified files: `crates/brush-train/src/adam_kernel.rs`, `crates/brush-train/src/adam_scaled.rs`.
- **Faster training steps** (speed, same results): the SSIM loss backward runs in two passes; the rasterize backward kernel walks each tile in two pixel strips; each Adam step is one custom kernel; the SH gradient mean square comes out of the project backward kernel. 7000 steps on 113 photos: about 0.185 → 0.12–0.145 s per step. The old paths stay behind `HS_RBWD=legacy` and `HS_ADAM=legacy` for comparison.
  Modified files: `crates/brush-loss/src/lib.rs`, `crates/brush-render/src/bwd/`, `crates/brush-train/src/`.
- **Growth budget** (option, off by default): `--growth-budget` grows the splat count on a schedule up to `--max-splats`, reached at 90% of the growth window, instead of growing only splats above the gradient threshold. Extra splats are picked by refine weight among visible splats, at most doubling per refine (after Taming 3DGS, Mallick et al. 2024, and 3DGS-MCMC, Kheradmand et al. 2024). M1 Pro, 7000 steps, quick profile: 113 photos with cap 2.2 M: 1.57 → 2.20 M splats, PSNR 27.61 → 27.74, 0.116 → 0.139 s/step, peak 6.1 → 7.7 GB; 132 photos with cap 3.4 M: 2.46 → 3.40 M splats, PSNR 24.04 → 24.22, 0.154 → 0.206 s/step, peak 8.0 → 10.1 GB. Run-to-run PSNR noise is about 0.1–0.2 dB.
  Modified files: `crates/brush-train/src/config.rs`, `crates/brush-train/src/train.rs`.
- **Failure exit code** (robustness): if training stops before the last step, `brush-cli` now exits non-zero instead of 0 — `3` when the GPU ran out of memory, `1` for any other failure — and prints one line `HS_FAIL <oom|error> iter=<step> splats=<count> msg="<first line>"`. Previously a crash on the trainer thread only closed its message channel and the CLI reported success.
  Modified files: `apps/brush-cli/src/lib.rs`.
- **GPU memory guard** (option, off by default): `--gpu-mem-budget <GB>` (pass the card's total memory). At each refine the memory reserved on the device is checked; once it passes 75% of the budget, the splat count is frozen where it is and training continues, logging `HS_MEM growth_stopped iter=… splats=… reserved_gb=… budget_gb=…`. The margin leaves room for per-frame buffers whose size swings with splat size on screen. `--growth-budget` and the oversized-splat split follow the frozen count.
  Modified files: `crates/brush-train/src/config.rs`, `crates/brush-train/src/train.rs`.
- **Resumable checkpoints** (option, off by default): `--checkpoint-every <steps>` saves the splats plus the trainer state (Adam moments, step count, growth state, bounds) at the first refine on or after each multiple, to `<export-path>/checkpoint/train.hsck` (written to a temporary file and renamed, only the latest kept; logs `HS_CKPT iter=… splats=… mb=… path=…`). `--resume <file>` carries on from that step with the same dataset and settings. `--max-splats` may be lower than when the checkpoint was written: the least opaque splats are dropped, with their optimizer state, to fit (`HS_RESUME …`). About 385 bytes per splat on disk (SH 3; 531,727 splats = 204 MB); the image loader order and exposure correction restart. Without `RUST_LOG`, the CLI now shows the trainer's warnings so these lines are visible.
  Modified files: `crates/brush-train/src/checkpoint.rs` (new), `crates/brush-train/src/train.rs`, `crates/brush-train/src/lib.rs`, `crates/brush-train/Cargo.toml`, `crates/brush-process/src/config.rs`, `crates/brush-process/src/train_stream.rs`, `apps/brush-cli/src/lib.rs`.
- **Checkpoint read in chunks** (fix): each tensor is copied off the GPU in 64 MB row chunks when a checkpoint is saved, instead of in one piece. A single read of a large SH tensor needed a staging buffer over 1 GB and could run out of GPU memory at the save step with several million splats. The file format is unchanged.
  Modified file: `crates/brush-train/src/train.rs`.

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
