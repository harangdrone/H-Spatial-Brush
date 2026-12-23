use std::f32::consts::FRAC_1_SQRT_2;

use crate::{
    adam_scaled::{AdamScaled, AdamState, MomentumState},
    checkpoint::{BlobInfo, Header as CkHeader, MomentInfo, TrainCheckpoint, most_opaque},
    config::TrainConfig,
    msg::{RefineStats, TrainStepStats},
    multinomial::multinomial_sample,
    quat_vec::quaternion_vec_multiply,
    splat_init::bounds_from_pos,
    stats::RefineRecord,
};
use brush_dataset::scene::SceneBatch;
use brush_loss::{ImageLossConfig, image_loss};
use brush_render::bwd::render_splats;
use brush_render::gaussian_splats::Splats;
use brush_render::{AlphaMode, bounding_box::BoundingBox, sh::sh_coeffs_for_degree};
use burn::{
    module::Param,
    tensor::{
        Bool, DType, Device, Distribution, Gradients, IndexingUpdateOp::Assign, Int, Tensor, TensorData,
        activation::sigmoid, s,
    },
};

use anyhow::Context as _;
use hashbrown::HashSet;
use rand::SeedableRng;
use tracing::{Instrument, trace_span};

pub const BOUND_PERCENTILE: f32 = 0.8;

const MIN_OPACITY: f32 = 1.0 / 255.0;

/// Fraction of training after which the Mip-Splatting 3D-filter floor stops
/// being recomputed and is held frozen (still applied), so splats settle
/// against a fixed target instead of chasing a moving floor.
const MIN_SCALE_FREEZE_FRAC: f32 = 0.9;
/// Fraction of the growth window after which `growth_budget` targets the full
/// `max_splats` budget; the rest of the window only replaces pruned splats.
const GROWTH_BUDGET_FULL_FRAC: f32 = 0.9;
/// Share of `gpu_mem_budget` at which splat growth is frozen.
const GPU_MEM_FREEZE_FRAC: f64 = 0.75;

/// The three per-parameter Adam states of a [`Splats`] module, owned directly
/// so the trainer can update LR scaling every step and surgically edit the
/// momentum tensors during refine — all GPU-side, no record round-trips.
struct SplatOptim {
    adam: AdamScaled,
    transforms: AdamState<2>,
    sh_coeffs: AdamState<3>,
    opacities: AdamState<1>,
}

/// Step one parameter: pull its gradient, run Adam on the inner
/// (autodiff-free) tensor, and re-wrap tracking. Parameters without a
/// gradient this step are left untouched.
fn step_param<const D: usize>(
    adam: &AdamScaled,
    lr: f64,
    param: Param<Tensor<D>>,
    state: &mut AdamState<D>,
    grads: &mut Gradients,
    grad_sq_mean: Option<Tensor<D>>,
) -> Param<Tensor<D>> {
    param.map(|t| {
        let Some(grad) = t.grad_remove(grads) else {
            return t;
        };
        let stepped = adam.step(lr, t.inner(), &grad, grad_sq_mean, state);
        Tensor::from_inner(stepped).require_grad()
    })
}

pub struct SplatTrainer {
    config: TrainConfig,
    /// Per-step multiplier of the exponential mean-LR schedule:
    /// `lr(n) = lr_mean * decay^(n-1)`.
    lr_mean_decay: f64,
    /// Per-column LR scales for `transforms` (`means(3) + rotations(4) +
    /// log_scales(3)`) with the mean columns zeroed, and a mask of those
    /// columns: the scheduled mean LR is mixed in on the device each step so
    /// the optimizer never waits on a host upload.
    lr_scaling_fixed: Tensor<2>,
    lr_mean_columns: Tensor<2>,
    refine_record: Option<RefineRecord>,
    /// Splat count at the first refine of the growth window, the start of the
    /// `growth_budget` schedule.
    growth_budget_base: Option<u32>,
    /// Splat count frozen by the GPU memory guard, once it trips.
    mem_cap: Option<u32>,
    optim: Option<SplatOptim>,
    ssim_enabled: bool,
    bounds: BoundingBox,
    step_count: u32,
    max_sh_degree: u32,
    rng: rand::rngs::StdRng,
    /// Per-train-view (world center, focal in px at native res) for the
    /// Mip-Splatting 3D filter. Empty disables it. The floor itself lives on
    /// the splats (recomputed at each refine), not here.
    view_cams: Vec<(glam::Vec3, f32)>,
    /// Per-train-view colour correction `[views, 3, 4]` (RGB affine), only
    /// when `exposure_compensation` is on. Created in `set_view_cams`.
    exposure: Option<ExposureOptim>,
    device: Device,
    #[cfg(all(feature = "lpips", not(target_family = "wasm")))]
    lpips: Option<lpips::LpipsModel>,
}

/// Learnable per-view exposure correction and its optimizer state.
struct ExposureOptim {
    param: Param<Tensor<3>>,
    adam: AdamScaled,
    state: AdamState<3>,
    /// Per-step multiplier of the exponential LR schedule.
    decay: f64,
}

fn inv_sigmoid(x: Tensor<1>) -> Tensor<1> {
    (x.clone() / (1.0f32 - x)).log()
}

/// Per-splat world-space scale floor for the Mip-Splatting 3D filter:
/// `f_i = sqrt(factor) · min_v(||mean_i - cam_v|| / focal_px_v)`. `means` and
/// the result are on the inner (non-autodiff) backend; `f` is a frozen
/// constant. Returns `None` if disabled or there are no cameras.
fn compute_min_scale(
    means: &Tensor<2>,
    view_cams: &[(glam::Vec3, f32)],
    factor: f32,
) -> Option<Tensor<1>> {
    if factor <= 0.0 || view_cams.is_empty() {
        return None;
    }
    let device = means.device();
    let n = means.dims()[0] as i32;

    let mut min_ratio: Option<Tensor<1>> = None;
    for (center, focal) in view_cams {
        let c = Tensor::<1>::from_floats([center.x, center.y, center.z], &device).reshape([1, 3]);
        let diff = means.clone() - c;
        let dist = diff.clone().mul(diff).sum_dim(1).sqrt().reshape([n]);
        let ratio = dist.div_scalar(focal.max(1e-6));
        min_ratio = Some(match min_ratio {
            Some(m) => m.min_pair(ratio),
            None => ratio,
        });
    }
    min_ratio.map(|r| r.mul_scalar(factor.sqrt()))
}

pub async fn get_splat_bounds(splats: Splats, percentile: f32) -> BoundingBox {
    let means: Vec<f32> = splats
        .means()
        .into_data_async()
        .await
        .expect("Failed to fetch splat data")
        .try_to_vec()
        .expect("Failed to get means");
    bounds_from_pos(percentile, &means)
}

impl SplatTrainer {
    pub fn new(config: &TrainConfig, device: &Device, bounds: BoundingBox) -> Self {
        Self::new_seeded(config, device, bounds, 42)
    }

    pub fn new_seeded(
        config: &TrainConfig,
        device: &Device,
        bounds: BoundingBox,
        seed: u64,
    ) -> Self {
        // The per-step decay reaching lr_mean_end at the last iteration. With
        // one iteration or fewer there is nothing to decay over (and the
        // exponent 1/iters would be undefined), so hold the LR.
        let decay = if config.total_train_iters > 1 {
            (config.lr_mean_end / config.lr_mean).powf(1.0 / config.total_train_iters as f64)
        } else {
            1.0
        };

        let ssim_enabled = config.ssim_weight > 0.0;

        // Optimizer state lives on the inner device.
        let opt_device = device.clone().inner();
        let (rot, scale) = (config.lr_rotation as f32, config.lr_scale as f32);
        let lr_scaling_fixed = Tensor::<1>::from_floats(
            [0.0, 0.0, 0.0, rot, rot, rot, rot, scale, scale, scale],
            &opt_device,
        )
        .reshape([1, 10]);
        let lr_mean_columns = Tensor::<1>::from_floats(
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            &opt_device,
        )
        .reshape([1, 10]);

        // Growth is gated on the global iter. LOD phases run past
        // total_train_iters but their refines should never grow — clamp
        // here so growth_stop is never effectively past end-of-training,
        // and growth_start never past growth_stop.
        let mut config = config.clone();
        config.growth_stop_iter = config.growth_stop_iter.min(config.total_train_iters);
        config.growth_start_iter = config.growth_start_iter.min(config.growth_stop_iter);

        #[cfg(all(feature = "lpips", not(target_family = "wasm")))]
        let lpips = (config.lpips_loss_weight > 0.0).then(|| lpips::load_vgg_lpips(device));
        #[cfg(not(feature = "lpips"))]
        if config.lpips_loss_weight > 0.0 {
            log::warn!("--lpips-loss-weight is ignored: this build does not include the LPIPS loss");
        }

        Self {
            config,
            lr_mean_decay: decay,
            lr_scaling_fixed,
            lr_mean_columns,
            optim: None,
            refine_record: None,
            growth_budget_base: None,
            mem_cap: None,
            ssim_enabled,
            bounds,
            step_count: 0,
            max_sh_degree: 0,
            rng: rand::rngs::StdRng::seed_from_u64(seed),
            view_cams: Vec::new(),
            exposure: None,
            device: device.clone(),
            #[cfg(all(feature = "lpips", not(target_family = "wasm")))]
            lpips,
        }
    }

    /// Percentile bounding box of the splats, refreshed on each refine.
    pub fn bounds(&self) -> BoundingBox {
        self.bounds
    }

    /// Supply per-train-view (world center, focal-px at native res) to enable
    /// the Mip-Splatting 3D filter (gated on `config.min_scale_factor > 0`).
    pub fn set_view_cams(&mut self, view_cams: Vec<(glam::Vec3, f32)>) {
        if self.config.exposure_compensation && !view_cams.is_empty() {
            let n = view_cams.len();
            // Identity affine per view: [[1,0,0,0],[0,1,0,0],[0,0,1,0]].
            let mut eye = vec![0.0f32; n * 12];
            for v in 0..n {
                eye[v * 12] = 1.0;
                eye[v * 12 + 5] = 1.0;
                eye[v * 12 + 10] = 1.0;
            }
            let device = if self.device.is_autodiff() {
                self.device.clone()
            } else {
                self.device.clone().autodiff()
            };
            let t = Tensor::<3>::from_data(TensorData::new(eye, [n, 3, 4]), &device);
            let iters = self.config.total_train_iters.max(1) as f64;
            let decay = if self.config.lr_exposure > 0.0 && self.config.lr_exposure_end > 0.0 {
                (self.config.lr_exposure_end / self.config.lr_exposure).powf(1.0 / iters)
            } else {
                1.0
            };
            self.exposure = Some(ExposureOptim {
                param: Param::from_tensor(t.require_grad()),
                adam: AdamScaled::new(1e-15),
                state: AdamState::new(None, false),
                decay,
            });
        }
        self.view_cams = view_cams;
    }

    pub async fn step(&mut self, batch: SceneBatch, splats: Splats) -> (Splats, TrainStepStats) {
        let mut splats = splats;

        // Track max SH degree from the first splats we see.
        if self.step_count == 0 {
            self.max_sh_degree = splats.sh_degree();
        }
        self.step_count += 1;

        let [img_h, img_w] = batch.img_size();
        let camera = batch.camera;
        let view_index = batch.view_index as usize;

        let device = splats.device();
        let has_alpha = batch.has_alpha;
        // GT lives on the GPU as packed `[H, W]` u32 (RGBA u8). All mixing
        // (bg compositing, alpha matching, mask) is folded into the loss
        // kernels; no f32 GT image is ever materialised here.
        // GT is pure data — never differentiated. Build it on the inner
        // backend so it doesn't inherit the autodiff device's residual
        // checkpointing flag (the LPIPS `unpack_gt_rgb` path, via
        // `unwrap_wgpu_int`, expects a clean Wgpu tensor).
        let gt_packed: Tensor<2, Int> =
            Tensor::from_data(batch.img_packed, &device.clone().inner());
        let img_size = glam::uvec2(img_w as u32, img_h as u32);
        let base = &self.config.background_color;
        let base_bg = glam::Vec3::new(base[0], base[1], base[2]);
        let background = sample_background_color(
            base_bg,
            self.config.background_noise_strength,
            &mut self.rng,
        );

        let median_scale = self.bounds.median_size();

        let lr_mean = self.config.lr_mean
            * self.lr_mean_decay.powi(self.step_count as i32 - 1)
            * median_scale as f64;
        let masked_alpha = batch.alpha_mode == AlphaMode::Masked;
        let do_alpha_match = has_alpha && !masked_alpha && self.config.match_alpha_weight > 0.0;

        // The optimizer runs with base LR 1 and these per-column scales.
        let lr_scaling =
            self.lr_scaling_fixed.clone() + self.lr_mean_columns.clone() * lr_mean as f32;

        let (
            mut grads,
            visible,
            opacities,
            num_visible,
            loss_inner,
            refine_weight,
            max_radius,
            coeffs_grad_sq,
        ) = {
            // The splats already carry their 3D-filter floor (set at refine);
            // the render path folds it in. Optimizer/refine work on raw params.
            let render_input = splats.clone();
            let diff_out = render_splats(render_input, &camera, img_size, background)
                .instrument(trace_span!("Forward"))
                .await;
            crate::prof::mark(&device, "forward");

            let pred_image = diff_out.img;
            // Per-view exposure correction: rgb' = A·rgb + b, alpha unchanged.
            let pred_image = match &self.exposure {
                Some(exp) if view_index < exp.param.dims()[0] => {
                    let [h, w, c] = pred_image.dims();
                    let m: Tensor<2> = exp
                        .param
                        .val()
                        .slice(s![view_index..view_index + 1, .., ..])
                        .reshape([3, 4]);
                    // out[c] = sum_j A[c][j]·in[j] + b[c], written as three
                    // broadcast multiply-adds instead of a [h·w,3]x[3,3] matmul.
                    // The matmul's backward for A is a [3,h·w]x[h·w,3] product
                    // with a reduction axis as long as the image (23M+ for
                    // 24 MP photos); cubecl runs it as one long dispatch, which
                    // trips the Windows GPU watchdog (TDR) and loses the device.
                    // Broadcast ops backprop through parallel sum reductions.
                    let at = m.clone().slice(s![.., 0..3]).transpose(); // [j, c]
                    let b = m.slice(s![.., 3..4]).reshape([1, 1, 3]);
                    let src = pred_image.clone().slice(s![.., .., 0..3]);
                    let mut rgb = b.expand([h, w, 3]);
                    for j in 0..3 {
                        let col = src.clone().slice(s![.., .., j..j + 1]); // [h, w, 1]
                        let row = at.clone().slice(s![j..j + 1, ..]).reshape([1, 1, 3]);
                        rgb = rgb + col * row;
                    }
                    if c > 3 {
                        let rest = pred_image.slice(s![.., .., 3..c]);
                        Tensor::cat(vec![rgb, rest], 2)
                    } else {
                        rgb
                    }
                }
                _ => pred_image,
            };
            let refine_weight_holder = diff_out.refine_weight_holder;
            let visible = diff_out.visible;
            let max_radius = diff_out.max_radius;
            let opacities = diff_out.opacities;

            // RGB loss is `(1 - w) * L1 + (-w) * SSIM` per pixel. Bg
            // compositing always runs in the kernel; for synthesised opaque
            // alpha or zero bg it's a no-op. Mask multiplies the loss-map
            // by `gt.a`; for synthesised opaque alpha that's a no-op too.
            // Alpha matching needs a real alpha source (synthesised
            // a = 1 would pull predicted alpha to fully opaque); we feed
            // `pred` with 4 channels and the kernel's `c == 3` workgroup
            // emits `|pred.a - gt.a|` into the alpha channel.
            let (l1_w, ssim_w) = if self.ssim_enabled {
                (1.0 - self.config.ssim_weight, -self.config.ssim_weight)
            } else {
                (1.0, 0.0)
            };
            // Only composite when there's a real alpha channel and a non-zero
            // bg to mix in; the kernel skips the per-pixel `(1-a)*bg` math
            // entirely when this is None.
            let composite_bg = (has_alpha && background != glam::Vec3::ZERO).then_some(background);
            let cfg = ImageLossConfig {
                l1_weight: l1_w,
                ssim_weight: ssim_w,
                composite_bg,
                mask: masked_alpha,
                alpha_weight: if do_alpha_match {
                    self.config.match_alpha_weight
                } else {
                    0.0
                },
            };
            // The kernel takes the RGBA image as rendered.
            // `loss` is only reassigned by the LPIPS path below, which is
            // compiled out on wasm — so `mut` is unused there.
            #[cfg_attr(any(not(feature = "lpips"), target_family = "wasm"), allow(unused_mut))]
            let mut loss = image_loss(pred_image.clone(), gt_packed.clone(), cfg);

            // LPIPS still needs an f32 RGB tensor for VGG. Materialising it
            // here costs ~99 MB at 4K, only when LPIPS is enabled.
            #[cfg(all(feature = "lpips", not(target_family = "wasm")))]
            if let Some(lpips) = &self.lpips {
                let gt_rgb = brush_loss::unpack_gt_rgb(gt_packed.clone(), composite_bg);
                let gt_rgb_diff: Tensor<3> = Tensor::from_inner(gt_rgb);
                loss = loss
                    + lpips.lpips(
                        pred_image.clone().slice(s![.., .., 0..3]).unsqueeze_dim(0),
                        gt_rgb_diff.unsqueeze_dim(0),
                    ) * self.config.lpips_loss_weight;
            }

            // Opacity / size penalties on the splats this view sees (mean over
            // them). Splats only ever seen from far away still get one, just
            // less often, so nothing unseen is pushed out between its views.
            let (opacity_reg, scale_reg) = (self.config.opacity_reg, self.config.scale_reg);
            if opacity_reg > 0.0 || scale_reg > 0.0 {
                let vis: Tensor<1> = Tensor::from_inner(visible.clone());
                let n_vis = diff_out.num_visible.max(1) as f32;
                if opacity_reg > 0.0 {
                    loss = loss + (splats.opacities() * vis.clone()).sum() * (opacity_reg / n_vis);
                }
                if scale_reg > 0.0 {
                    let n = splats.num_splats() as i32;
                    let size = splats.scales().mean_dim(1).reshape([n]);
                    loss =
                        loss + (size * vis).sum() * (scale_reg / (n_vis * median_scale.max(1e-6)));
                }
            }

            // Strip the autodiff graph off the loss so consumers can read the
            // scalar later without keeping the backward pass alive.
            let loss_inner = loss.clone().inner();
            if crate::prof::active() {
                // Force the lazy loss graph so its time is not booked to backward.
                let _ = loss_inner.clone().into_data_async().await;
                crate::prof::mark(&device, "loss");
            }
            // HS_LOSS_AB=1: alternate the loss-backward kernels step by step
            // (identical gradients) so the profile compares them in one run.
            let ab_legacy = crate::prof::active()
                && std::env::var("HS_LOSS_AB").is_ok()
                && self.step_count.is_multiple_of(2);
            if crate::prof::active() && std::env::var("HS_LOSS_AB").is_ok() {
                brush_loss::set_legacy_backward(ab_legacy);
            }
            let mut bwd_label = if ab_legacy {
                "backward_old"
            } else {
                "backward"
            };
            // HS_RBWD_AB=1: alternate the rasterize-backward kernels step by step.
            if crate::prof::active() && std::env::var("HS_RBWD_AB").is_ok() {
                let legacy = !self.step_count.is_multiple_of(2);
                brush_render::bwd::set_legacy_rasterize_backward(legacy);
                if legacy {
                    bwd_label = "backward_rbwd_old";
                }
            }
            // HS_SHSQ_AB=1: alternate the SH grad-square paths step by step.
            if crate::prof::active() && std::env::var("HS_SHSQ_AB").is_ok() {
                let legacy = !self.step_count.is_multiple_of(2);
                brush_render::bwd::set_legacy_coeffs_sq(legacy);
                if legacy {
                    bwd_label = "backward_shsq_old";
                }
            }
            let mut grads = splats.bwd_validate(loss).await;
            crate::prof::mark(&device, bwd_label);

            let refine_weight = refine_weight_holder
                .grad_remove(&mut grads)
                .expect("XY gradients need to be calculated.")
                .without_autodiff();
            // Reduced in the backward off the compact rows, so the dense SH
            // gradient never gets squared just to be summed away.
            let coeffs_grad_sq = diff_out
                .coeffs_grad_sq_holder
                .grad_remove(&mut grads)
                .map(Tensor::without_autodiff);

            (
                grads,
                visible,
                opacities,
                diff_out.num_visible,
                loss_inner,
                refine_weight,
                max_radius,
                coeffs_grad_sq,
            )
        };

        if let Some(exp) = self.exposure.as_mut() {
            let lr = self.config.lr_exposure * exp.decay.powi(self.step_count as i32 - 1);
            let param = exp.param.clone();
            let stepped = step_param(&exp.adam, lr, param, &mut exp.state, &mut grads, None);
            // Fix the gauge: a shared colour shift across all views could be
            // traded against the splat colours, letting the exported model
            // drift. Keep the mean correction at identity so the splats hold
            // the "average" exposure.
            exp.param = stepped.map(|t| {
                let inner = t.inner();
                let n = inner.dims()[0];
                let mean = inner.clone().mean_dim(0); // [1, 3, 4]
                let mut eye = vec![0.0f32; 12];
                eye[0] = 1.0;
                eye[5] = 1.0;
                eye[10] = 1.0;
                let eye = Tensor::<3>::from_data(TensorData::new(eye, [1, 3, 4]), &inner.device());
                let fixed = inner - (mean - eye).expand([n, 3, 4]);
                Tensor::from_inner(fixed).require_grad()
            });
        }

        crate::prof::mark(&device, "exposure");

        // The optimizer strips autodiff before stepping, so optimizer state
        // (scaling, momentum) lives on the inner device.
        let opt_device = device.clone().inner();
        let sh_scale = self.config.lr_coeffs_sh_scale;
        let optimizer = self
            .optim
            .get_or_insert_with(|| new_optim(splats.sh_degree(), sh_scale, &opt_device));

        optimizer.transforms.scaling = Some(lr_scaling);

        // HS_ADAM_AB=1: alternate the Adam paths step by step.
        let mut opt_label = "optimizer";
        if crate::prof::active() && std::env::var("HS_ADAM_AB").is_ok() {
            let legacy = !self.step_count.is_multiple_of(2);
            crate::adam_scaled::set_legacy_adam(legacy);
            if legacy {
                opt_label = "optimizer_old";
            }
        }

        splats = trace_span!("Optimizer step").in_scope(|| {
            splats.transforms = trace_span!("Transforms step").in_scope(|| {
                step_param(
                    &optimizer.adam,
                    1.0,
                    splats.transforms,
                    &mut optimizer.transforms,
                    &mut grads,
                    None,
                )
            });
            splats.sh_coeffs = trace_span!("SH Coeffs step").in_scope(|| {
                step_param(
                    &optimizer.adam,
                    self.config.lr_coeffs_dc,
                    splats.sh_coeffs,
                    &mut optimizer.sh_coeffs,
                    &mut grads,
                    coeffs_grad_sq,
                )
            });
            splats.raw_opacities = trace_span!("Opacity step").in_scope(|| {
                step_param(
                    &optimizer.adam,
                    self.config.lr_opac,
                    splats.raw_opacities,
                    &mut optimizer.opacities,
                    &mut grads,
                    None,
                )
            });
            splats
        });
        crate::prof::mark(&device, opt_label);

        trace_span!("Housekeeping").in_scope(|| {
            // Refine state accumulates on the inner (non-autodiff) device.
            // Kept after the optimizer so it doesn't sit between the
            // backward's gradient gathers and the step that consumes them.
            let device = splats.device().inner();
            let record = self
                .refine_record
                .get_or_insert_with(|| RefineRecord::new(splats.num_splats(), &device));
            record.gather_stats(refine_weight, visible.clone(), max_radius);
        });
        crate::prof::mark(&device, "stats");

        // Noise uses the forward's floored opacities, without building an autodiff graph.
        let samples = Tensor::random(
            [splats.num_splats() as usize, 3],
            Distribution::Normal(0.0, 1.0),
            &splats.device().inner(),
        );

        splats.transforms = splats.transforms.map(|t| {
            let inner = t.inner();
            // Resolve random generation and views before the arithmetic so the
            // gate through means addition can fuse as one rank-2 expression.
            let means = inner.clone().slice(s![.., 0..3]);
            let opacities = opacities.unsqueeze_dim::<2>(1);
            let visible = visible.unsqueeze_dim::<2>(1);
            let inv_opac: Tensor<2> = 1.0 - opacities;
            let noise_weight = inv_opac.powi_scalar(150.0).clamp(0.0, 1.0) * visible;
            let noise_weight_means =
                noise_weight * (lr_mean as f32 * self.config.mean_noise_weight);
            let noise_m = (samples * noise_weight_means).clamp(-median_scale, median_scale);
            let noised_means = means + noise_m;
            let out = inner.slice_assign(s![.., 0..3], noised_means);
            Tensor::from_inner(out).require_grad()
        });
        crate::prof::mark(&device, "noise");

        let stats = TrainStepStats {
            num_visible,
            lr_mean,
            lr_rotation: self.config.lr_rotation,
            lr_scale: self.config.lr_scale,
            lr_coeffs: self.config.lr_coeffs_dc,
            lr_opac: self.config.lr_opac,
            loss: loss_inner,
        };

        (splats, stats)
    }

    pub async fn refine(&mut self, iter: u32, splats: Splats) -> (Splats, RefineStats) {
        let progress = iter as f32 / self.config.total_train_iters.max(1) as f32;
        // Refine manipulates the canonical (un-floored) params, so bake the
        // current 3D-filter floor into them first — split/clone/prune then see
        // the splat's true scales with no double-apply. A freshly recomputed
        // floor is attached at the end (below), once positions/count are known.
        //
        // H-Spatial: baking here and attaching a new floor below applied the
        // floor once more at every refine (s² + f² + f² + …) and cut opacity by
        // the same factor each time, so small splats kept growing and fading.
        // Until the freeze, drop the old floor instead (the raw params never held
        // it) and attach the fresh one below; at the freeze, bake it exactly once.
        let mut splats = splats;
        let splats = if progress >= MIN_SCALE_FREEZE_FRAC {
            splats.bake_min_scale()
        } else {
            splats.min_scale = None;
            splats
        };
        let device = splats.device();

        let refiner = self
            .refine_record
            .take()
            .expect("Can only refine if refine stats are initialized");

        let max_allowed_bounds = self.bounds.extent.max_element() * 100.0;

        // If not refining, update splat to step with gradients applied.
        // Prune dead splats. This ALWAYS happen even if we're not "refining" anymore.
        let mut optim = self
            .optim
            .take()
            .expect("Can only refine after optimizer is initialized");
        let alpha_mask = splats.opacities().lower_elem(MIN_OPACITY);
        let scales = splats.scales();

        // Note: we do NOT cull on a minimum scale. A genuinely flat splat
        // (a thin "pancake" representing a surface) legitimately has a tiny
        // smallest axis, so there's no correct min-scale threshold — the
        // non-finite check below still removes actually-degenerate splats.
        let scale_big = scales
            .clone()
            .greater_elem(max_allowed_bounds)
            .any_dim(1)
            .squeeze_dim(1);

        // Remove splats that are way out of bounds.
        let center = self.bounds.center;
        let bound_center =
            Tensor::<1>::from_floats([center.x, center.y, center.z], &device).reshape([1, 3]);
        let splat_dists = (splats.means() - bound_center).abs();
        let bound_mask = splat_dists
            .greater_elem(max_allowed_bounds)
            .any_dim(1)
            .squeeze_dim(1);

        // GPU memory guard: freeze the splat count once the device holds more
        // than GPU_MEM_FREEZE_FRAC of the budget. Measured before pruning, when
        // the pool still holds the training steps' peak.
        if self.config.gpu_mem_budget > 0.0 && self.mem_cap.is_none() {
            let budget = self.config.gpu_mem_budget as f64 * 1e9;
            if let Some(report) = self.device.measure_memory() {
                let reserved = report.usage.bytes_reserved as f64;
                if reserved > budget * GPU_MEM_FREEZE_FRAC {
                    let n = splats.num_splats();
                    self.mem_cap = Some(n);
                    log::warn!(
                        "HS_MEM growth_stopped iter={iter} splats={n} reserved_gb={:.2} budget_gb={:.2}",
                        reserved / 1e9,
                        budget / 1e9
                    );
                }
            }
        }
        let max_splats = self
            .config
            .max_splats
            .min(self.mem_cap.unwrap_or(u32::MAX));

        // Prune parameter that's NaN.
        fn row_non_finite(t: &Tensor<2>) -> Tensor<1, Bool> {
            t.clone().is_finite().bool_not().any_dim(1).squeeze_dim(1)
        }
        let transforms_bad = row_non_finite(&splats.transforms.val());
        let sh_bad = row_non_finite(&splats.sh_coeffs.val().flatten(1, 2));
        let opac_bad = row_non_finite(&splats.raw_opacities.val().unsqueeze_dim(1));
        let non_finite_mask = transforms_bad.bool_or(sh_bad).bool_or(opac_bad);
        let num_pruned_non_finite = non_finite_mask
            .clone()
            .int()
            .sum()
            .into_scalar_async::<i32>()
            .await
            .expect("Failed to count non-finite splats") as u32;

        let prune_mask = alpha_mask
            .bool_or(scale_big)
            .bool_or(bound_mask)
            .bool_or(non_finite_mask);

        let (mut splats, refiner, pruned_count) =
            prune_points(splats, &mut optim, refiner, prune_mask).await;
        let mut split_inds = HashSet::new();

        // Always replace dead gaussians, so that the pruned budget is reused.
        if pruned_count > 0 {
            // Replacement weighting: opacity × visibility.
            let vis_f = refiner.vis_mask().float();
            let resampled_weights = splats.opacities() * vis_f.clone();
            let resampled_weights = resampled_weights
                .into_data_async()
                .await
                .expect("Failed to get weights")
                .try_into_vec::<f32>()
                .expect("Failed to read weights");
            let resampled_inds =
                multinomial_sample(&mut self.rng, &resampled_weights, pruned_count);
            split_inds.extend(resampled_inds);
        }

        // Force-split splats that are too big on screen (every refine). Rather
        // than killing them (the old `kill_at_screen_size`), we split them and
        // shrink the children down to `split_at_screen_size` on screen — see
        // `refine_splats`. Capped by the remaining `max_splats` budget.
        let pre_oversized = split_inds.len();
        if self.config.split_at_screen_size > 0.0 {
            let oversized = refiner.above_screen_size(self.config.split_at_screen_size);
            let oversized_inds = oversized.argwhere_async().await;
            if oversized_inds.dims()[0] > 0 {
                let oversized_inds = oversized_inds
                    .squeeze_dim::<1>(1)
                    .into_data_async()
                    .await
                    .expect("Failed to get oversized indices")
                    .try_into_vec::<i32>()
                    .expect("Failed to read oversized indices");
                let mut budget = max_splats
                    .saturating_sub(splats.num_splats() + split_inds.len() as u32);
                for ind in oversized_inds {
                    if budget == 0 {
                        break;
                    }
                    if split_inds.insert(ind) {
                        budget -= 1;
                    }
                }
            }
        }
        let num_split_oversized = (split_inds.len() - pre_oversized) as u32;

        let pre_high_grad = split_inds.len();
        if iter >= self.config.growth_start_iter && iter < self.config.growth_stop_iter {
            let above_threshold = refiner.above_threshold(self.config.growth_grad_threshold);

            let threshold_count = above_threshold
                .clone()
                .int()
                .sum()
                .into_scalar_async::<i32>()
                .await
                .expect("Failed to get threshold") as u32;

            let grow_count =
                (threshold_count as f32 * self.config.growth_select_fraction).round() as u32;

            let sample_high_grad = grow_count.saturating_sub(pruned_count);

            // Saturating — cur_splats can exceed max_splats if the scene
            // was loaded above cap, and the u32 underflow would request
            // ~4B new splats.
            let cur_splats = splats.num_splats() + split_inds.len() as u32;
            let headroom = max_splats.saturating_sub(cur_splats);
            let grow_count = sample_high_grad.min(headroom);

            // If still growing, sample from indices which are over the threshold.
            if grow_count > 0 {
                let weights = above_threshold.float() * refiner.refine_weight_norm.clone();
                let weights = weights
                    .into_data_async()
                    .await
                    .expect("Failed to get weights")
                    .try_into_vec::<f32>()
                    .expect("Failed to read weights");
                let growth_inds = multinomial_sample(&mut self.rng, &weights, grow_count);
                split_inds.extend(growth_inds);
            }
        }

        if self.config.growth_budget
            && iter >= self.config.growth_start_iter
            && iter < self.config.growth_stop_iter
        {
            let cap = max_splats;
            let cur = splats.num_splats() + split_inds.len() as u32;
            let base = *self.growth_budget_base.get_or_insert(cur.min(cap));
            let span = (self.config.growth_stop_iter - self.config.growth_start_iter).max(1);
            let t = ((iter - self.config.growth_start_iter) as f32
                / (span as f32 * GROWTH_BUDGET_FULL_FRAC))
                .clamp(0.0, 1.0);
            let target = base as f64 + cap.saturating_sub(base) as f64 * t as f64;
            // At most double per refine, so a tiny start cannot jump to the cap
            // in one go before the new splats have been optimized at all.
            let deficit = (target as u32).saturating_sub(cur).min(cur.max(1));
            if deficit > 0 {
                let mut weights = (refiner.refine_weight_norm.clone() * refiner.vis_mask().float())
                    .into_data_async()
                    .await
                    .expect("Failed to get weights")
                    .try_into_vec::<f32>()
                    .expect("Failed to read weights");
                for &i in &split_inds {
                    weights[i as usize] = 0.0;
                }
                let positive = weights
                    .iter()
                    .filter(|w| w.is_finite() && **w > 0.0)
                    .count() as u32;
                let n = deficit.min(positive);
                if n > 0 {
                    split_inds.extend(multinomial_sample(&mut self.rng, &weights, n));
                }
            }
        }

        let num_split_high_grad = (split_inds.len() - pre_high_grad) as u32;
        let refine_count = split_inds.len();
        // Per-splat max on-screen extent, used by `refine_splats` to cap the
        // split shrink so oversized splats' children land at `split_at_screen_size`.
        let screen_sizes = refiner.max_screen_size.clone();
        splats = self.refine_splats(&device, optim, splats, split_inds, screen_sizes, iter);

        // Update current bounds based on the splats.
        self.bounds = get_splat_bounds(splats.clone(), BOUND_PERCENTILE).await;
        device.memory_cleanup();

        // Recompute the per-splat 3D-filter floor against the new positions/
        // count and attach it — the floor is part of the splat from here until
        // the next refine. Past the freeze fraction we stop refreshing and leave
        // it baked in, so the tail settles against fixed params.
        if progress < MIN_SCALE_FREEZE_FRAC {
            // `splats` is already on the inner backend here, so `means()` is too.
            // No-op when there are no view cameras (e.g. unit tests).
            let means = splats.means();
            if let Some(f) =
                compute_min_scale(&means, &self.view_cams, self.config.min_scale_factor)
            {
                splats = splats.with_min_scale(f);
            }
        }

        let splat_count = splats.num_splats();

        (
            splats,
            RefineStats {
                num_added: refine_count as u32,
                num_split_oversized,
                num_split_high_grad,
                num_pruned: pruned_count,
                num_pruned_non_finite,
                total_splats: splat_count,
            },
        )
    }

    fn refine_splats(
        &mut self,
        device: &Device,
        mut optim: SplatOptim,
        mut splats: Splats,
        split_inds: HashSet<i32>,
        screen_sizes: Tensor<1>,
        iter: u32,
    ) -> Splats {
        let refine_count = split_inds.len();

        if refine_count > 0 {
            let refine_inds = Tensor::from_data(
                TensorData::new(split_inds.into_iter().collect::<Vec<_>>(), [refine_count]),
                device,
            );

            let cur_transforms = splats.transforms.val().select(0, refine_inds.clone());
            let cur_means = cur_transforms.clone().slice(s![.., 0..3]);
            let cur_rots_raw = cur_transforms.clone().slice(s![.., 3..7]);
            let magnitudes = Tensor::clamp_min(
                Tensor::sum_dim(cur_rots_raw.clone().powi_scalar(2), 1).sqrt(),
                1e-32,
            );
            let cur_rots = cur_rots_raw.clone() / magnitudes;
            let cur_log_scale = cur_transforms.slice(s![.., 7..10]);
            let cur_sh_coeffs = splats.sh_coeffs.val().select(0, refine_inds.clone());
            let cur_raw_opac = splats.raw_opacities.val().select(0, refine_inds.clone());

            let cur_scales = cur_log_scale.clone().exp();

            let cur_opac = sigmoid(cur_raw_opac);
            let inv_opac: Tensor<1> = 1.0 - cur_opac;
            // Post-split child opacity as a power law in transmittance,
            // p = 0.5 would keep the transmittance for cloning splats but as we offset them
            // choose a higher p.
            let new_opac: Tensor<1> = 1.0 - inv_opac.powf_scalar(FRAC_1_SQRT_2);
            let new_raw_opac = inv_sigmoid(new_opac.clamp(MIN_OPACITY, 1.0 - MIN_OPACITY));

            // Smooth covariance-aware split. Per-axis shrink + mass-conserving
            // deterministic offset (one child at +offset, the other at -offset).
            // Children inherit the
            // parent's rotation; the split is the scale shrink + ±offset.
            let cur_scales_sq = cur_scales.clone().powi_scalar(2);
            let max_scale_sq = cur_scales_sq.clone().max_dim(1).clamp_min(1e-30);
            let ratio = cur_scales_sq / max_scale_sq;
            // Max-axis shrink factor `k` (per splat). The standard split uses
            // 1/√2 (mass-conserving). When `split_at_screen_size` is set, splats
            // that are too big on screen shrink harder so their children land at
            // (at most) the cap: `k = min(1/√2, split_at_screen_size / screen)`.
            // Splats already within √2× of the cap are unaffected (min → 1/√2).
            let k_per_axis: Tensor<2> = if self.config.split_at_screen_size > 0.0 {
                let k_max = screen_sizes
                    .select(0, refine_inds.clone())
                    .unsqueeze_dim(1)
                    .clamp_min(1e-6)
                    .recip()
                    .mul_scalar(self.config.split_at_screen_size)
                    .clamp_max(FRAC_1_SQRT_2);
                -(ratio * (-k_max + 1.0)) + 1.0
            } else {
                -(ratio * (1.0_f32 - FRAC_1_SQRT_2)) + 1.0
            };
            let offset_factor = (-k_per_axis.clone().powi_scalar(2) + 1.0)
                .clamp_min(0.0)
                .sqrt();
            let offset_local = offset_factor * cur_scales;
            let samples = quaternion_vec_multiply(cur_rots.clone(), offset_local);
            let new_log_scales = cur_log_scale + k_per_axis.log();
            let child_rots = cur_rots;

            let parent_transforms = Tensor::cat(
                vec![
                    cur_means.clone() - samples.clone(),
                    cur_rots_raw,
                    new_log_scales.clone(),
                ],
                1,
            );
            splats.transforms = splats
                .transforms
                .map(|t| t.select_assign(0, refine_inds.clone(), parent_transforms, Assign));
            splats.raw_opacities = splats
                .raw_opacities
                .map(|m| m.select_assign(0, refine_inds.clone(), new_raw_opac.clone(), Assign));

            // Child sits at parent_mean + samples (parent moves to
            // parent_mean - samples) — anti-correlated, centroid-preserving.
            // Build new transforms row: means(3) + rotations(4) + log_scales(3)
            let new_transforms =
                Tensor::cat(vec![cur_means + samples, child_rots, new_log_scales], 1);

            // Optimizer state lives on the inner (non-autodiff) device.
            let opt_device = device.clone().inner();
            let opt_inds = refine_inds.to_device(&opt_device);

            splats = map_splats_and_opt(
                splats,
                &mut optim,
                |x| Tensor::cat(vec![x, new_transforms], 0),
                |x| Tensor::cat(vec![x, cur_sh_coeffs], 0),
                |x| Tensor::cat(vec![x, new_raw_opac], 0),
                |x: Tensor<2>| {
                    let d1 = x.dims()[1];
                    let zeros = Tensor::zeros([refine_count, d1], &opt_device);
                    let x = x.select_assign(0, opt_inds.clone(), zeros.clone(), Assign);
                    Tensor::cat(vec![x, zeros], 0)
                },
                |x: Tensor<3>| {
                    let [_, d1, d2] = x.dims();
                    let zeros = Tensor::zeros([refine_count, d1, d2], &opt_device);
                    let x = x.select_assign(0, opt_inds.clone(), zeros.clone(), Assign);
                    Tensor::cat(vec![x, zeros], 0)
                },
                |x: Tensor<1>| {
                    let zeros = Tensor::zeros([refine_count], &opt_device);
                    let x = x.select_assign(0, opt_inds.clone(), zeros.clone(), Assign);
                    Tensor::cat(vec![x, zeros], 0)
                },
            );
        }

        let train_t = (iter as f32 / self.config.total_train_iters.max(1) as f32).clamp(0.0, 1.0);
        let t_shrink_strength = 1.0 - train_t;
        let minus_opac = self.config.opac_decay * t_shrink_strength;

        // Lower opacity slowly over time.
        splats.raw_opacities = splats.raw_opacities.map(|f| {
            let new_opac = sigmoid(f) - minus_opac;
            inv_sigmoid(new_opac.clamp(1e-12, 1.0 - 1e-12))
        });

        self.optim = Some(optim);
        splats
    }

    /// Snapshot the trainer and `splats` so training can carry on from step
    /// `next_iter`. Take it right after a refine: the per-refine statistics
    /// are not kept (they start empty after every refine anyway).
    pub async fn capture_checkpoint(
        &self,
        next_iter: u32,
        splats: &Splats,
        elapsed_secs: f64,
    ) -> TrainCheckpoint {
        // Read back in row chunks: one whole-tensor read needs a staging
        // buffer as large as the tensor (over 1 GB for SH at millions of
        // splats), which can run the GPU out of memory when it is nearly full.
        const CHUNK_BYTES: usize = 64 << 20;
        async fn bytes<const D: usize>(t: Tensor<D>) -> (Vec<usize>, Vec<u8>) {
            let shape = t.dims().to_vec();
            let rows = shape.first().copied().unwrap_or(0);
            let row_bytes = shape.iter().skip(1).product::<usize>() * 4;
            let chunk_rows = (CHUNK_BYTES / row_bytes.max(1)).max(1);
            let mut out = Vec::with_capacity(rows * row_bytes);
            let mut start = 0;
            while start < rows || (rows == 0 && start == 0) {
                let len = chunk_rows.min(rows - start);
                let part = if start == 0 && len == rows {
                    t.clone()
                } else {
                    t.clone().narrow(0, start, len)
                };
                let data = part
                    .into_data_async()
                    .await
                    .expect("Failed to read checkpoint tensor");
                assert_eq!(data.dtype().size(), 4, "checkpoint tensors are 32-bit");
                out.extend_from_slice(data.as_bytes());
                if rows == 0 {
                    break;
                }
                start += len;
            }
            (shape, out)
        }
        let mut blobs = Vec::new();
        let mut data = Vec::new();
        let mut push = |name: &str, (shape, b): (Vec<usize>, Vec<u8>)| {
            blobs.push(BlobInfo { name: name.to_owned(), shape, elem: 4 });
            data.push(b);
        };
        push("transforms", bytes(splats.transforms.val()).await);
        push("sh_coeffs", bytes(splats.sh_coeffs.val()).await);
        push("opacity", bytes(splats.raw_opacities.val()).await);

        let mut moments = [None, None, None];
        if let Some(optim) = &self.optim {
            if let Some(m) = &optim.transforms.momentum {
                push("transforms.m1", bytes(m.moment_1.clone()).await);
                push("transforms.m2", bytes(m.moment_2.clone()).await);
                moments[0] = Some(MomentInfo { time: m.time, packed: m.packed });
            }
            if let Some(m) = &optim.sh_coeffs.momentum {
                push("sh_coeffs.m1", bytes(m.moment_1.clone()).await);
                push("sh_coeffs.m2", bytes(m.moment_2.clone()).await);
                moments[1] = Some(MomentInfo { time: m.time, packed: m.packed });
            }
            if let Some(m) = &optim.opacities.momentum {
                push("opacity.m1", bytes(m.moment_1.clone()).await);
                push("opacity.m2", bytes(m.moment_2.clone()).await);
                moments[2] = Some(MomentInfo { time: m.time, packed: m.packed });
            }
        }

        TrainCheckpoint {
            header: CkHeader {
                iter: next_iter,
                step_count: self.step_count,
                num_splats: splats.num_splats(),
                sh_degree: splats.sh_degree(),
                max_sh_degree: self.max_sh_degree,
                render_mip: splats.render_mip,
                growth_budget_base: self.growth_budget_base,
                mem_cap: self.mem_cap,
                bounds_center: self.bounds.center.to_array(),
                bounds_extent: self.bounds.extent.to_array(),
                elapsed_secs,
                moments,
                blobs,
            },
            data,
        }
    }

    /// Restore a checkpoint into this (freshly made) trainer and return its
    /// splats on `device`. Call after [`Self::set_view_cams`]. When the
    /// checkpoint holds more splats than `max_splats` allows, the least opaque
    /// ones are dropped (with their optimizer state) — the way to carry on
    /// with a lower cap after running out of memory.
    pub fn restore_checkpoint(
        &mut self,
        mut ck: TrainCheckpoint,
        device: &Device,
    ) -> anyhow::Result<Splats> {
        let cap = self.config.max_splats as usize;
        if ck.num_splats() as usize > cap {
            let (_, opac) = ck.blob("opacity").context("checkpoint has no opacity")?;
            let opac: Vec<f32> = opac
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let rows = most_opaque(&opac, cap);
            log::warn!(
                "HS_RESUME trimmed splats={} to max_splats={cap} (least opaque dropped)",
                ck.num_splats()
            );
            ck.keep_rows(&rows);
        }
        let h = ck.header.clone();

        fn tensor<const D: usize>(
            ck: &TrainCheckpoint,
            name: &str,
            device: &Device,
        ) -> anyhow::Result<Tensor<D>> {
            let (info, b) = ck
                .blob(name)
                .with_context(|| format!("checkpoint has no {name}"))?;
            anyhow::ensure!(info.shape.len() == D, "checkpoint {name} has the wrong rank");
            Ok(Tensor::from_data(
                TensorData::from_bytes_vec(b.to_vec(), info.shape.clone(), DType::F32),
                device,
            ))
        }

        let transforms: Tensor<2> = tensor(&ck, "transforms", device)?;
        let mode = if h.render_mip {
            brush_render::gaussian_splats::SplatRenderMode::Mip
        } else {
            brush_render::gaussian_splats::SplatRenderMode::Default
        };
        let mut splats = Splats::from_tensor_data(
            transforms.clone().slice(s![.., 0..3]),
            transforms.clone().slice(s![.., 3..7]),
            transforms.slice(s![.., 7..10]),
            tensor(&ck, "sh_coeffs", device)?,
            tensor(&ck, "opacity", device)?,
            mode,
        );

        let opt_device = device.clone().inner();
        let mut optim = new_optim(h.sh_degree, self.config.lr_coeffs_sh_scale, &opt_device);
        if let Some(m) = &h.moments[0] {
            optim.transforms.momentum = Some(MomentumState {
                moment_1: tensor(&ck, "transforms.m1", &opt_device)?,
                moment_2: tensor(&ck, "transforms.m2", &opt_device)?,
                time: m.time,
                packed: m.packed,
            });
        }
        if let Some(m) = &h.moments[1] {
            optim.sh_coeffs.momentum = Some(MomentumState {
                moment_1: tensor(&ck, "sh_coeffs.m1", &opt_device)?,
                moment_2: tensor(&ck, "sh_coeffs.m2", &opt_device)?,
                time: m.time,
                packed: m.packed,
            });
        }
        if let Some(m) = &h.moments[2] {
            optim.opacities.momentum = Some(MomentumState {
                moment_1: tensor(&ck, "opacity.m1", &opt_device)?,
                moment_2: tensor(&ck, "opacity.m2", &opt_device)?,
                time: m.time,
                packed: m.packed,
            });
        }
        self.optim = Some(optim);
        self.step_count = h.step_count;
        self.max_sh_degree = h.max_sh_degree;
        self.growth_budget_base = h.growth_budget_base;
        // A memory freeze from the run that stopped still holds, unless the
        // new cap is already lower.
        self.mem_cap = h.mem_cap.map(|c| c.min(self.config.max_splats));
        self.bounds = BoundingBox {
            center: glam::Vec3::from_array(h.bounds_center),
            extent: glam::Vec3::from_array(h.bounds_extent),
        };
        self.refine_record = None;
        if self.exposure.is_some() {
            log::warn!("HS_RESUME exposure correction restarts from identity");
        }

        // The 3D-filter floor is not saved: before the freeze it is recomputed
        // at every refine, after it the floor is baked into the parameters.
        let progress = h.iter as f32 / self.config.total_train_iters.max(1) as f32;
        if progress < MIN_SCALE_FREEZE_FRAC
            && let Some(f) =
                compute_min_scale(&splats.means(), &self.view_cams, self.config.min_scale_factor)
        {
            splats = splats.with_min_scale(f);
        }
        Ok(splats)
    }
}

fn new_optim(sh_degree: u32, lr_coeffs_sh_scale: f32, opt_device: &Device) -> SplatOptim {
    let num_coeffs = sh_coeffs_for_degree(sh_degree) as usize;

    // DC (band 0) uses full LR; bands 1+ are scaled down.
    let mut scales = vec![1.0f32; num_coeffs];
    let rest_scale = 1.0 / lr_coeffs_sh_scale;
    for s in &mut scales[1..] {
        *s = rest_scale;
    }
    let sh_lr_scales =
        Tensor::<1>::from_floats(scales.as_slice(), opt_device).reshape([1, num_coeffs as i32, 1]);

    SplatOptim {
        adam: AdamScaled::new(1e-15),
        transforms: AdamState::new(None, false),
        sh_coeffs: AdamState::new(Some(sh_lr_scales), true),
        opacities: AdamState::new(None, false),
    }
}

fn map_splats_and_opt(
    mut splats: Splats,
    optim: &mut SplatOptim,
    map_transforms: impl FnOnce(Tensor<2>) -> Tensor<2>,
    map_sh_coeffs: impl FnOnce(Tensor<3>) -> Tensor<3>,
    map_opac: impl FnOnce(Tensor<1>) -> Tensor<1>,

    map_opt_transforms: impl Fn(Tensor<2>) -> Tensor<2>,
    map_opt_sh_coeffs: impl Fn(Tensor<3>) -> Tensor<3>,
    map_opt_opac: impl Fn(Tensor<1>) -> Tensor<1>,
) -> Splats {
    splats.transforms = splats.transforms.map(map_transforms);
    optim.transforms.map_momentum(map_opt_transforms);
    splats.sh_coeffs = splats.sh_coeffs.map(map_sh_coeffs);
    optim.sh_coeffs.map_momentum(map_opt_sh_coeffs);
    splats.raw_opacities = splats.raw_opacities.map(map_opac);
    optim.opacities.map_momentum(map_opt_opac);
    splats
}

// Prunes points based on the given mask.
//
// Args:
//   mask: bool[n]. If True, prune this Gaussian.
async fn prune_points(
    mut splats: Splats,
    optim: &mut SplatOptim,
    mut refiner: RefineRecord,
    prune: Tensor<1, Bool>,
) -> (Splats, RefineRecord, u32) {
    assert_eq!(
        prune.dims()[0] as u32,
        splats.num_splats(),
        "Prune mask must have same number of elements as splats"
    );

    let prune_count = prune.dims()[0];
    if prune_count == 0 {
        return (splats, refiner, 0);
    }

    let valid_inds = prune.bool_not().argwhere_async().await;

    if valid_inds.dims()[0] == 0 {
        log::warn!("Trying to create empty splat!");
        return (splats, refiner, 0);
    }

    let start_splats = splats.num_splats();
    let new_points = valid_inds.dims()[0] as u32;
    if new_points < start_splats {
        let valid_inds = valid_inds.squeeze_dim(1);
        let inner_valid_inds = valid_inds.clone().without_autodiff();
        splats = map_splats_and_opt(
            splats,
            optim,
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
            |x| x.select(0, valid_inds.clone()),
        );
        refiner = refiner.keep(inner_valid_inds);
    }
    (splats, refiner, start_splats - new_points)
}

/// Sample a background color: base + uniform noise in [-strength, +strength], clamped to [0, 1].
fn sample_background_color<R: rand::Rng + ?Sized>(
    base: glam::Vec3,
    strength: f32,
    rng: &mut R,
) -> glam::Vec3 {
    if strength <= 0.0 {
        return base.clamp(glam::Vec3::ZERO, glam::Vec3::ONE);
    }
    use rand::RngExt as _;
    let noise = glam::Vec3::new(
        rng.random_range(-strength..strength),
        rng.random_range(-strength..strength),
        rng.random_range(-strength..strength),
    );
    (base + noise).clamp(glam::Vec3::ZERO, glam::Vec3::ONE)
}
