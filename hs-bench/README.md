# hs-bench — engine benchmark

Trains the same fixed datasets with a `brush-cli` build and records, for every run:

| Measure | How |
|---|---|
| Quality | Every 8th photo (sorted by name) is held out of training (`--eval-split-every 8`). Its render is scored against the photo: PSNR, SSIM, and colour-matched PSNR (a 3×4 colour fit per image first, so exposure differences do not count). |
| Novel views | The same held-out cameras moved sideways and up and turned (`sets.json` → `novel`), rendered from the trained splats. Not scored — for spotting haze and floaters that held-out photos do not show. |
| Speed | Seconds per training step between the first and last intermediate export (loading and the final eval excluded), plus wall time. |
| Memory | NVIDIA: peak whole-GPU `memory.used` (nvidia-smi, every second). macOS: peak memory footprint of the process (`/usr/bin/time -l`, includes GPU buffers). |
| Size | Splat count and size of the final PLY. |

A run counts only if it finishes all steps; otherwise `note` says where it stopped.

## Datasets

`prepare` runs [H-Spatial Studio](https://github.com/harangdrone/H-SpatialStudio)'s pipeline up to undistortion (High quality preset, same as the app) and freezes the result as `datasets/<set>/` (undistorted photos + COLMAP `sparse/0` + `manifest.json` with file hashes). `run` refuses to train if the poses or image list changed, so results stay comparable. Re-preparing a set (`--force`) starts a new series.

Sets are listed in `sets.json`. The photos themselves are not in this repository.

## Profiles

| Profile | Steps | Max image size | SH | Splat cap |
|---|---|---|---|---|
| `quick` | 7,000 | 1,600 px | 3 | none |
| `full` | 30,000 | full size | 3 | same rule as Studio High quality (GPU memory) |

The per-photo exposure compensation flag is used when Studio turned it on for that set (recorded in the manifest).

## Use

Needs Python 3.10+ with numpy, scipy and Pillow (`prepare` also needs the Studio app's requirements and COLMAP — set `HD_COLMAP` if it is not next to Studio).

```
python bench.py prepare cafe132 "<photo folder>" --root <bench root> --studio <H-SpatialStudio checkout>
python bench.py run cafe132 --root <bench root> --brush <path to brush-cli> --profile quick --label dev.3
python bench.py run cafe132 --root <bench root> --brush <other build> --label my-change -- --opacity-reg 0.01
python bench.py compare --root <bench root> --set cafe132 --sheet novel_compare.jpg
```

Anything after `--` is passed to brush-cli as is. `results.csv` collects one row per run; each run folder has `cmd.txt`, `log.txt`, `metrics.json`, `per_image.json` and `novel/`. The final PLY and eval renders are deleted unless `--keep-ply` / `--keep-eval`.

Comparing builds: use the same machine, set and profile. Speed and memory are only comparable on the same GPU.

## Speed profile

Stage times (GPU synced at each stage, so the window runs slower than normal):

```
HS_PROFILE=3000:300 HS_PROFILE_OUT=prof.json brush-cli <dataset> --total-train-iters 3300 ...
```

Kernel times per stage (slow; keep the window short):

```
CUBECL_DEBUG_OPTION=profile CUBECL_DEBUG_LOG=kern.log HS_PROFILE=3000:10 brush-cli <dataset> --total-train-iters 3010 ...
python3 hs-bench/kernels.py kern.log
```
