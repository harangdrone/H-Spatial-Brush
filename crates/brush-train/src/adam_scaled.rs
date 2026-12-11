use burn::tensor::{ElementConversion, Tensor};

use crate::adam_kernel::{AdamOps, AdamScalars};

static LEGACY_ADAM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Use the burn-op Adam path instead of the one-launch kernel (also
/// `HS_ADAM=legacy`). For A/B timing.
#[doc(hidden)]
pub fn set_legacy_adam(on: bool) {
    LEGACY_ADAM.store(on, std::sync::atomic::Ordering::Relaxed);
}

// 0 = follow `HS_ADAM_MOMENTS` (default bf16), 1 = bf16, 2 = f32.
static BF16_MOMENTS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Keep Adam moments as bf16 pairs packed into f32 slots (stochastic
/// rounding). On by default: it cuts peak training memory (6-15% in our
/// benches) with the same speed and PSNR. `HS_ADAM_MOMENTS=f32` or
/// `set_bf16_moments(false)` keeps full f32 moments.
pub fn set_bf16_moments(on: bool) {
    BF16_MOMENTS.store(if on { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
}

fn bf16_moments() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match BF16_MOMENTS.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => *ENV.get_or_init(|| std::env::var("HS_ADAM_MOMENTS").map_or(true, |v| v != "f32")),
    }
}

fn legacy_adam() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    LEGACY_ADAM.load(std::sync::atomic::Ordering::Relaxed)
        || *ENV.get_or_init(|| std::env::var("HS_ADAM").is_ok_and(|v| v == "legacy"))
}

/// Adam with per-parameter second-moment reduction (via [`AdamState::reduce_moment_2`])
/// and per-component learning-rate scaling (via [`AdamState::scaling`]).
///
/// Hand-rolled rather than built on burn's `Adam`, which has neither the
/// per-component LR scaling nor the second-moment reduction below. The
/// trainer also edits momentum tensors in place during refine (split/prune)
/// and swaps the transforms LR scaling every step; burn's low-level
/// `Optimizer` trait does now hand back live `Tensor` state rather than only
/// serialized records, so that part is no longer a blocker — the two missing
/// behaviours are what keep this separate.
#[derive(Clone)]
pub(crate) struct AdamScaled {
    beta_1: f32,
    beta_2: f32,
    epsilon: f32,
}

/// Per-parameter momentum state. When `reduce_moment_2` is set on the owning
/// [`AdamState`], `moment_2` has size 1 in trailing dims; [`AdamState::map_momentum`]
/// callers must stay shape-agnostic along those.
#[derive(Clone)]
pub(crate) struct MomentumState<const D: usize> {
    pub moment_1: Tensor<D>,
    pub moment_2: Tensor<D>,
    pub time: usize,
    /// Moments are bf16 pairs packed in f32 slots (see `adam_step_bf16`);
    /// the reduced `moment_2` stays f32. Only the kernel path reads them.
    pub packed: bool,
}

/// Per-parameter optimizer state.
#[derive(Clone)]
pub(crate) struct AdamState<const D: usize> {
    pub momentum: Option<MomentumState<D>>,
    /// Per-component learning rate scaling (e.g. different LR for means vs
    /// rotations vs scales within the transforms tensor).
    pub scaling: Option<Tensor<D>>,
    /// When true, the second moment is reduced to a scalar per row. Set by the
    /// caller when initializing state for parameters where per-element variance
    /// is not needed.
    pub reduce_moment_2: bool,
}

impl<const D: usize> AdamState<D> {
    pub fn new(scaling: Option<Tensor<D>>, reduce_moment_2: bool) -> Self {
        Self {
            momentum: None,
            scaling,
            reduce_moment_2,
        }
    }

    /// Apply `map_fn` to both momentum tensors (no-op before the first step).
    /// `map_fn` must be shape-agnostic along trailing dims since `moment_2`
    /// may have size-1 trailing dims under `reduce_moment_2`.
    pub fn map_momentum(&mut self, map_fn: impl Fn(Tensor<D>) -> Tensor<D>) {
        self.momentum = self.momentum.take().map(|mut moment| {
            moment.moment_1 = map_fn(moment.moment_1);
            moment.moment_2 = map_fn(moment.moment_2);
            moment
        });
    }
}

impl AdamScaled {
    pub fn new(epsilon: f32) -> Self {
        Self {
            beta_1: 0.9,
            beta_2: 0.999,
            epsilon,
        }
    }

    /// One Adam step for a single parameter. `tensor` and `grad` live on the
    /// inner (non-autodiff) backend; `state` is updated in place.
    ///
    /// `grad_sq_mean` supplies the reduced second moment when the caller can
    /// produce it more cheaply than squaring `grad`. It must equal what
    /// `mean_trailing_dims(grad * grad)` would give, and is only read when
    /// [`AdamState::reduce_moment_2`] is set.
    pub fn step<const D: usize>(
        &self,
        lr: f64,
        tensor: Tensor<D>,
        grad: &Tensor<D>,
        grad_sq_mean: Option<Tensor<D>>,
        state: &mut AdamState<D>,
    ) -> Tensor<D> {
        let packed = state.momentum.as_ref().is_some_and(|m| m.packed);
        if packed || (state.momentum.is_some() && !legacy_adam()) {
            return self.step_kernel(lr, tensor, grad, grad_sq_mean, state);
        }
        self.step_burn(lr, tensor, grad, grad_sq_mean, state)
    }

    /// The burn-op path (always used for the first step, which creates the
    /// momentum).
    fn step_burn<const D: usize>(
        &self,
        lr: f64,
        tensor: Tensor<D>,
        grad: &Tensor<D>,
        grad_sq_mean: Option<Tensor<D>>,
        state: &mut AdamState<D>,
    ) -> Tensor<D> {
        let (grad, momentum) = self.transform(
            grad,
            grad_sq_mean,
            state.momentum.take(),
            state.reduce_moment_2,
        );
        state.momentum = Some(momentum);

        let delta = if let Some(scale) = &state.scaling {
            grad * (scale.clone() * lr).unsqueeze()
        } else {
            grad * lr
        };
        tensor - delta
    }

    /// Same update as `step` for a parameter that already has momentum,
    /// in one kernel launch (see `adam_kernel.rs`).
    fn step_kernel<const D: usize>(
        &self,
        lr: f64,
        tensor: Tensor<D>,
        grad: &Tensor<D>,
        grad_sq_mean: Option<Tensor<D>>,
        state: &mut AdamState<D>,
    ) -> Tensor<D> {
        self.step_kernel_with(lr, tensor, grad, grad_sq_mean, state, bf16_moments())
    }

    fn step_kernel_with<const D: usize>(
        &self,
        lr: f64,
        tensor: Tensor<D>,
        grad: &Tensor<D>,
        grad_sq_mean: Option<Tensor<D>>,
        state: &mut AdamState<D>,
        want_bf16: bool,
    ) -> Tensor<D> {
        let momentum = state.momentum.take().expect("momentum");
        let dims = tensor.dims();
        let cols: usize = dims[1..].iter().product();
        let reduced = state.reduce_moment_2 && D > 1;
        let grad_sq = if reduced {
            grad_sq_mean.unwrap_or_else(|| mean_trailing_dims(grad.clone().powi_scalar(2)))
        } else {
            grad.clone()
        };
        let time = momentum.time + 1;
        let t: i32 = (time as i32).elem();
        let (scale, scaled) = match &state.scaling {
            Some(scale) => {
                let mut shape = dims;
                shape[0] = 1;
                (scale.clone().expand(shape), true)
            }
            None => (grad.clone(), false),
        };
        // Packing needs an even element count per row; 1-D params (opacity)
        // stay f32 — they are a small share of the state.
        let pack = momentum.packed || (want_bf16 && D > 1 && cols.is_multiple_of(2));
        let op = if pack {
            <burn::backend::Dispatch as AdamOps>::adam_step_bf16
        } else {
            <burn::backend::Dispatch as AdamOps>::adam_step
        };
        let out = op(
            tensor.into_dispatch(),
            grad.clone().into_dispatch(),
            momentum.moment_1.into_dispatch(),
            momentum.moment_2.into_dispatch(),
            grad_sq.into_dispatch(),
            scale.into_dispatch(),
            AdamScalars {
                seed: (time as u32).wrapping_mul(0x9E37_79B9) ^ (cols as u32),
                in_full: !momentum.packed,
                beta_1: self.beta_1,
                beta_2: self.beta_2,
                epsilon: self.epsilon,
                corr_1: 1f32 / (1f32 - self.beta_1.powi(t)),
                corr_2: 1f32 / (1f32 - self.beta_2.powi(t)),
                lr: lr as f32,
                cols: cols as u32,
                reduced,
                scaled,
            },
        );
        state.momentum = Some(MomentumState {
            moment_1: Tensor::from_dispatch(out.moment_1),
            moment_2: Tensor::from_dispatch(out.moment_2),
            time,
            packed: pack,
        });
        Tensor::from_dispatch(out.param)
    }

    fn transform<const D: usize>(
        &self,
        grad: &Tensor<D>,
        grad_sq_mean: Option<Tensor<D>>,
        momentum_state: Option<MomentumState<D>>,
        reduce_moment_2: bool,
    ) -> (Tensor<D>, MomentumState<D>) {
        let grad_sq_for_moment = if reduce_moment_2 && D > 1 {
            grad_sq_mean.unwrap_or_else(|| mean_trailing_dims(grad.clone().powi_scalar(2)))
        } else {
            grad.clone().powi_scalar(2)
        };

        let state = if let Some(mut state) = momentum_state {
            let factor = 1.0 - self.beta_1;
            state.moment_1 = state
                .moment_1
                .mul_scalar(self.beta_1)
                .add(grad.clone().mul_scalar(factor));

            let factor = 1.0 - self.beta_2;
            state.moment_2 = state
                .moment_2
                .mul_scalar(self.beta_2)
                .add(grad_sq_for_moment.mul_scalar(factor));

            state.time += 1;
            state
        } else {
            let factor = 1.0 - self.beta_1;
            let moment_1 = grad.clone().mul_scalar(factor);

            let factor = 1.0 - self.beta_2;
            let moment_2 = grad_sq_for_moment.mul_scalar(factor);

            MomentumState {
                moment_1,
                moment_2,
                time: 1,
                packed: false,
            }
        };

        let time = (state.time as i32).elem();
        let moment_1_corrected = state
            .moment_1
            .clone()
            .mul_scalar(1f32 / (1f32 - self.beta_1.powi(time)));
        let moment_2_corrected = state
            .moment_2
            .clone()
            .mul_scalar(1f32 / (1f32 - self.beta_2.powi(time)));
        // moment_2_corrected broadcasts when it has reduced trailing dims
        let grad = moment_1_corrected.div(moment_2_corrected.sqrt().add_scalar(self.epsilon));
        (grad, state)
    }
}

/// Reduce to a single mean per row by averaging across all trailing dims (1..D).
/// Result has size 1 in each trailing dim so it broadcasts back to the full shape.
fn mean_trailing_dims<const D: usize>(t: Tensor<D>) -> Tensor<D> {
    debug_assert!(D > 1, "mean_trailing_dims requires D > 1");
    let shape = t.dims();
    let trailing_count: usize = shape[1..].iter().product();

    // Reduce over the trailing dims directly; a flatten + reshape would end
    // burn's fusion block.
    let dims: Vec<usize> = (1..D).collect();
    t.sum_dims(&dims) / trailing_count as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Distribution, TensorData};

    async fn max_rel_diff<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> f32 {
        let a = a
            .into_data_async()
            .await
            .expect("a")
            .try_to_vec::<f32>()
            .expect("a");
        let b = b
            .into_data_async()
            .await
            .expect("b")
            .try_to_vec::<f32>()
            .expect("b");
        let scale = a.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-30);
        a.iter()
            .zip(&b)
            .fold(0f32, |m, (x, y)| m.max((x - y).abs()))
            / scale
    }

    async fn compare<const D: usize>(
        shape: [usize; D],
        scaling: Option<Tensor<D>>,
        reduce: bool,
        device: &burn::tensor::Device,
    ) {
        let adam = AdamScaled::new(1e-15);
        let mut sa = AdamState::new(scaling.clone(), reduce);
        let mut sb = AdamState::new(scaling, reduce);
        let mut pa = Tensor::<D>::random(shape, Distribution::Normal(0.0, 1.0), device);
        let mut pb = pa.clone();
        for step in 0..4 {
            let g = Tensor::<D>::random(shape, Distribution::Normal(0.0, 0.01), device);
            let gsq = (reduce && D > 1).then(|| mean_trailing_dims(g.clone().powi_scalar(2)));
            pa = adam.step_burn(0.3, pa, &g, gsq.clone(), &mut sa);
            pb = if step == 0 {
                adam.step_burn(0.3, pb, &g, gsq, &mut sb)
            } else {
                adam.step_kernel_with(0.3, pb, &g, gsq, &mut sb, false)
            };
        }
        let d = max_rel_diff(pa, pb).await;
        let ma = sa.momentum.expect("a");
        let mb = sb.momentum.expect("b");
        let d1 = max_rel_diff(ma.moment_1, mb.moment_1).await;
        let d2 = max_rel_diff(ma.moment_2, mb.moment_2).await;
        assert!(
            d < 1e-6 && d1 < 1e-6 && d2 < 1e-6,
            "{shape:?}: {d:e} {d1:e} {d2:e}"
        );
    }

    async fn unpack(t: Tensor<2>) -> Vec<f32> {
        let v = t
            .into_data_async()
            .await
            .expect("t")
            .try_to_vec::<f32>()
            .expect("t");
        v.iter()
            .flat_map(|w| {
                let b = w.to_bits();
                [f32::from_bits(b << 16), f32::from_bits(b & 0xFFFF_0000)]
            })
            .collect()
    }

    #[tokio::test]
    async fn bf16_moments_track_f32() {
        let device = burn::tensor::Device::from(brush_cube::test_helpers::test_device().await);
        let shape = [4001, 10];
        let adam = AdamScaled::new(1e-15);
        let mut sa = AdamState::<2>::new(None, false);
        let mut sb = AdamState::<2>::new(None, false);
        let mut pa = Tensor::<2>::random(shape, Distribution::Normal(0.0, 1.0), &device);
        let mut pb = pa.clone();
        for step in 0..20 {
            let g = Tensor::<2>::random(shape, Distribution::Normal(0.0, 0.01), &device);
            pa = if step == 0 {
                adam.step_burn(0.01, pa, &g, None, &mut sa)
            } else {
                adam.step_kernel_with(0.01, pa, &g, None, &mut sa, false)
            };
            pb = if step == 0 {
                adam.step_burn(0.01, pb, &g, None, &mut sb)
            } else {
                adam.step_kernel_with(0.01, pb, &g, None, &mut sb, true)
            };
        }
        let mb = sb.momentum.expect("b");
        assert!(mb.packed);
        assert_eq!(mb.moment_1.dims(), [4001, 5]);
        let ma = sa.momentum.expect("a");
        let m1a = ma
            .moment_1
            .into_data_async()
            .await
            .expect("m")
            .try_to_vec::<f32>()
            .expect("m");
        let m1b = unpack(mb.moment_1).await;
        let m2a = ma
            .moment_2
            .into_data_async()
            .await
            .expect("m")
            .try_to_vec::<f32>()
            .expect("m");
        let m2b = unpack(mb.moment_2).await;
        for (a, b, name) in [(&m1a, &m1b, "m1"), (&m2a, &m2b, "m2")] {
            let scale = a.iter().map(|x| x.abs()).sum::<f32>() / a.len() as f32;
            let bias = a.iter().zip(b.iter()).map(|(x, y)| y - x).sum::<f32>() / a.len() as f32;
            let worst = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
                / scale;
            assert!(
                bias.abs() < 2e-3 * scale,
                "{name} bias {bias:e} vs {scale:e}"
            );
            assert!(worst < 0.15, "{name} worst {worst:e}");
        }
        let d = max_rel_diff(pa, pb).await;
        assert!(d < 1e-3, "param rel diff {d:e}");
    }

    #[tokio::test]
    async fn kernel_step_matches_burn_ops() {
        let device = burn::tensor::Device::from(brush_cube::test_helpers::test_device().await);
        let n = 3001;
        let scale10 = Tensor::<2>::from_data(
            TensorData::new(
                (1..=10).map(|i| i as f32 * 0.1).collect::<Vec<_>>(),
                [1, 10],
            ),
            &device,
        );
        compare([n, 10], Some(scale10), false, &device).await;
        let scale16 = Tensor::<3>::from_data(
            TensorData::new(
                (0..16).map(|i| 1.0 / (1.0 + i as f32)).collect::<Vec<_>>(),
                [1, 16, 1],
            ),
            &device,
        );
        compare([n, 16, 3], Some(scale16), true, &device).await;
        compare([n], None, false, &device).await;
        compare([n, 4, 3], None, true, &device).await;
    }
}
