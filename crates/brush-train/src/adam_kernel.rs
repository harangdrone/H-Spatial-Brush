//! One-launch Adam step for a `[rows, cols]` parameter.
//!
//! burn fuses the Adam ops of `adam_scaled.rs` into one elementwise kernel,
//! but with a per-row second moment (`reduce_moment_2`) and a per-column LR
//! scale the fused kernel reads broadcast inputs through generic index
//! math, which made the SH-coefficient step ~4x slower than its memory
//! traffic needs (std113 step 3000 on M1 Pro: 18.7 ms for ~0.9 GB). This
//! kernel runs one thread per element with the same arithmetic order.
#![allow(clippy::match_wildcard_for_single_variants)]

use burn::backend::{Backend, ExtensionType, fusion::custom::TensorSpec, tensor::FloatTensor};
use burn::tensor::DType;

#[derive(Debug, Clone, ExtensionType)]
#[extension_type(fusion)]
pub(crate) struct AdamOut<B: Backend> {
    pub param: FloatTensor<B>,
    pub moment_1: FloatTensor<B>,
    pub moment_2: FloatTensor<B>,
}

/// Host-side scalars for one step.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AdamScalars {
    pub beta_1: f32,
    pub beta_2: f32,
    pub epsilon: f32,
    /// `1 / (1 - beta_1^t)`, `1 / (1 - beta_2^t)` as `adam_scaled.rs` computes them.
    pub corr_1: f32,
    pub corr_2: f32,
    pub lr: f32,
    /// Trailing element count per row (product of dims 1..).
    pub cols: u32,
    /// Second moment holds one value per row, fed by `grad_sq` (`[rows]`).
    pub reduced: bool,
    /// `scale` holds a per-column LR scale (`[cols]`); otherwise it is unused.
    pub scaled: bool,
    /// Per-step seed for stochastic rounding (packed bf16 moments only).
    pub seed: u32,
    /// Moments come in as plain f32 (first packed step); output is packed.
    pub in_full: bool,
}

/// Shape of a packed bf16 moment: the last even trailing dim halved, so
/// dim 0 (what refine selects and concatenates on) is unchanged.
pub(crate) fn packed_shape(dims: &[usize]) -> Vec<usize> {
    let mut out = dims.to_vec();
    let k = (1..out.len())
        .rev()
        .find(|&k| out[k].is_multiple_of(2))
        .expect("packed moments need an even trailing dim");
    out[k] /= 2;
    out
}

mod ops {
    #![allow(unused_variables)]
    use super::{AdamOut, AdamScalars, adam_bf16_meta, adam_meta};
    use burn::backend::{Backend, tensor::FloatTensor};

    #[burn::backend::backend_extension(Cube, Fusion)]
    pub(crate) trait AdamOps: Backend {
        #[fusion(meta = adam_meta)]
        fn adam_step(
            param: FloatTensor<Self>,
            grad: FloatTensor<Self>,
            moment_1: FloatTensor<Self>,
            moment_2: FloatTensor<Self>,
            grad_sq: FloatTensor<Self>,
            scale: FloatTensor<Self>,
            s: AdamScalars,
        ) -> AdamOut<Self>;

        /// Same update with moments stored as bf16 pairs packed into f32
        /// slots (two adjacent columns per slot; `cols` must be even). The
        /// reduced second moment (`s.reduced`) stays plain f32.
        #[fusion(meta = adam_bf16_meta)]
        fn adam_step_bf16(
            param: FloatTensor<Self>,
            grad: FloatTensor<Self>,
            moment_1: FloatTensor<Self>,
            moment_2: FloatTensor<Self>,
            grad_sq: FloatTensor<Self>,
            scale: FloatTensor<Self>,
            s: AdamScalars,
        ) -> AdamOut<Self>;
    }
}
pub(crate) use ops::AdamOps;

fn adam_meta(
    param: &TensorSpec,
    _grad: &TensorSpec,
    moment_1: &TensorSpec,
    moment_2: &TensorSpec,
    _grad_sq: &TensorSpec,
    _scale: &TensorSpec,
    _s: &AdamScalars,
) -> AdamOutMetadata {
    let spec = |t: &TensorSpec| TensorSpec::new(t.shape.clone(), DType::F32);
    AdamOutMetadata {
        param: spec(param),
        moment_1: spec(moment_1),
        moment_2: spec(moment_2),
    }
}

fn adam_bf16_meta(
    param: &TensorSpec,
    _grad: &TensorSpec,
    _moment_1: &TensorSpec,
    moment_2: &TensorSpec,
    _grad_sq: &TensorSpec,
    _scale: &TensorSpec,
    s: &AdamScalars,
) -> AdamOutMetadata {
    let dims: Vec<usize> = param.shape.as_slice().to_vec();
    let packed = TensorSpec::new(burn::tensor::Shape::from(packed_shape(&dims)), DType::F32);
    AdamOutMetadata {
        param: TensorSpec::new(param.shape.clone(), DType::F32),
        moment_1: packed.clone(),
        moment_2: if s.reduced {
            TensorSpec::new(moment_2.shape.clone(), DType::F32)
        } else {
            packed
        },
    }
}

mod kernel {
    use burn::cubecl;
    use burn::cubecl::cube;
    use burn::cubecl::prelude::*;

    #[derive(CubeLaunch, CubeType, Clone, Copy)]
    #[expand(derive(Clone, Copy))]
    pub struct AdamUniforms {
        pub n: u32,
        pub beta_1: f32,
        pub beta_2: f32,
        pub factor_1: f32,
        pub factor_2: f32,
        pub corr_1: f32,
        pub corr_2: f32,
        pub epsilon: f32,
        pub lr: f32,
    }

    #[cube(launch)]
    #[allow(clippy::too_many_arguments, clippy::manual_is_multiple_of)]
    pub fn adam_kernel(
        param: &Tensor<f32>,
        grad: &Tensor<f32>,
        moment_1: &Tensor<f32>,
        moment_2: &Tensor<f32>,
        grad_sq: &Tensor<f32>,
        scale: &Tensor<f32>,
        out_param: &mut Tensor<f32>,
        out_m1: &mut Tensor<f32>,
        out_m2: &mut Tensor<f32>,
        u: AdamUniforms,
        #[comptime] cols: u32,
        #[comptime] reduced: bool,
        #[comptime] scaled: bool,
    ) {
        let idx = ABSOLUTE_POS as u32;
        if idx < u.n {
            let i = idx as usize;
            let g = grad[i];
            let m1 = moment_1[i] * u.beta_1 + g * u.factor_1;
            out_m1[i] = m1;
            let m2 = if comptime![reduced] {
                let row = idx / cols;
                let m2 = moment_2[row as usize] * u.beta_2 + grad_sq[row as usize] * u.factor_2;
                if (idx % cols) == 0u32 {
                    out_m2[row as usize] = m2;
                }
                m2
            } else {
                let m2 = moment_2[i] * u.beta_2 + (g * g) * u.factor_2;
                out_m2[i] = m2;
                m2
            };
            let upd = (m1 * u.corr_1) / (f32::sqrt(m2 * u.corr_2) + u.epsilon);
            let mut step_lr = u.lr;
            if comptime![scaled] {
                step_lr = scale[(idx % cols) as usize] * u.lr;
            }
            out_param[i] = param[i] - upd * step_lr;
        }
    }
}

mod kernel_bf16 {
    use super::kernel::AdamUniforms;
    use burn::cubecl;
    use burn::cubecl::cube;
    use burn::cubecl::prelude::*;

    /// bf16 bits (top half of the f32) with stochastic rounding: add 16
    /// random bits below the cut so the expected stored value is `x`.
    #[cube]
    fn pack_sr(x: f32, rnd: u32) -> u32 {
        (u32::reinterpret(x) + (rnd & 0xFFFFu32)) >> 16u32
    }

    #[cube]
    fn unpack_lo(w: u32) -> f32 {
        f32::reinterpret(w << 16u32)
    }

    #[cube]
    fn unpack_hi(w: u32) -> f32 {
        f32::reinterpret(w & 0xFFFF0000u32)
    }

    #[cube]
    fn hash(x: u32) -> u32 {
        let mut h = x * 747_796_405u32 + 2_891_336_453u32;
        h = ((h >> ((h >> 28u32) + 4u32)) ^ h) * 277_803_737u32;
        (h >> 22u32) ^ h
    }

    #[cube]
    #[allow(clippy::too_many_arguments)]
    fn one(
        p: f32,
        g: f32,
        m1_old: f32,
        m2_old: f32,
        scale_c: f32,
        u: AdamUniforms,
        #[comptime] scaled: bool,
    ) -> (f32, f32, f32) {
        let m1 = m1_old * u.beta_1 + g * u.factor_1;
        let m2 = m2_old;
        let upd = (m1 * u.corr_1) / (f32::sqrt(m2 * u.corr_2) + u.epsilon);
        let mut step_lr = u.lr;
        if comptime![scaled] {
            step_lr = scale_c * u.lr;
        }
        (p - upd * step_lr, m1, m2)
    }

    /// One thread per column pair.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments, clippy::manual_is_multiple_of)]
    pub fn adam_bf16_kernel(
        param: &Tensor<f32>,
        grad: &Tensor<f32>,
        moment_1: &Tensor<f32>,
        moment_2: &Tensor<f32>,
        grad_sq: &Tensor<f32>,
        scale: &Tensor<f32>,
        out_param: &mut Tensor<f32>,
        out_m1: &mut Tensor<f32>,
        out_m2: &mut Tensor<f32>,
        u: AdamUniforms,
        seed: u32,
        #[comptime] cols: u32,
        #[comptime] reduced: bool,
        #[comptime] scaled: bool,
        #[comptime] in_full: bool,
    ) {
        let pair = ABSOLUTE_POS as u32;
        if pair * 2u32 < u.n {
            let i0 = pair * 2u32;
            let i1 = i0 + 1u32;
            let g0 = grad[i0 as usize];
            let g1 = grad[i1 as usize];
            let w1 = u32::reinterpret(moment_1[pair as usize]);
            let mut m1a = unpack_lo(w1);
            let mut m1b = unpack_hi(w1);
            if comptime![in_full] {
                m1a = moment_1[i0 as usize];
                m1b = moment_1[i1 as usize];
            }

            let row = i0 / cols;
            let mut m2a = moment_2[row as usize] * u.beta_2 + grad_sq[row as usize] * u.factor_2;
            let mut m2b = m2a;
            if comptime![reduced] {
                if (i0 % cols) == 0u32 {
                    out_m2[row as usize] = m2a;
                }
            } else {
                let w2 = u32::reinterpret(moment_2[pair as usize]);
                let mut o2a = unpack_lo(w2);
                let mut o2b = unpack_hi(w2);
                if comptime![in_full] {
                    o2a = moment_2[i0 as usize];
                    o2b = moment_2[i1 as usize];
                }
                m2a = o2a * u.beta_2 + (g0 * g0) * u.factor_2;
                m2b = o2b * u.beta_2 + (g1 * g1) * u.factor_2;
            }
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            if comptime![scaled] {
                s0 = scale[(i0 % cols) as usize];
                s1 = scale[(i1 % cols) as usize];
            }
            let (p0, m1n0, _a) = one(param[i0 as usize], g0, m1a, m2a, s0, u, scaled);
            let (p1, m1n1, _b) = one(param[i1 as usize], g1, m1b, m2b, s1, u, scaled);
            out_param[i0 as usize] = p0;
            out_param[i1 as usize] = p1;

            let r = hash(pair ^ hash(seed));
            let r2 = hash(r);
            let packed_m1 = pack_sr(m1n0, r) | (pack_sr(m1n1, r >> 16u32) << 16u32);
            out_m1[pair as usize] = f32::reinterpret(packed_m1);
            if comptime![!reduced] {
                let packed_m2 = pack_sr(m2a, r2) | (pack_sr(m2b, r2 >> 16u32) << 16u32);
                out_m2[pair as usize] = f32::reinterpret(packed_m2);
            }
        }
    }
}

impl AdamOps for burn_cubecl::CubeBackend {
    fn adam_step(
        param: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        moment_1: FloatTensor<Self>,
        moment_2: FloatTensor<Self>,
        grad_sq: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        s: AdamScalars,
    ) -> AdamOut<Self> {
        use burn::backend::TensorMetadata;
        use burn::cubecl::{CubeDim, calculate_cube_count_elemwise};
        use burn_cubecl::kernel::into_contiguous;

        let param = into_contiguous(param);
        let grad = into_contiguous(grad);
        let moment_1 = into_contiguous(moment_1);
        let moment_2 = into_contiguous(moment_2);
        let grad_sq = into_contiguous(grad_sq);
        let scale = into_contiguous(scale);
        let n = param.shape().num_elements();
        let device = param.device.clone();
        let client = param.client.clone();
        let p_shape: Vec<usize> = param.shape().as_slice().to_vec();
        let m2_shape: Vec<usize> = moment_2.shape().as_slice().to_vec();
        let out_param = create_any(&p_shape, &device, DType::F32);
        let out_m1 = create_any(&p_shape, &device, DType::F32);
        let out_m2 = create_any(&m2_shape, &device, DType::F32);

        let cube_dim = CubeDim::new_1d(256);
        let uniforms = kernel::AdamUniformsLaunch::new(
            n as u32,
            s.beta_1,
            s.beta_2,
            1.0 - s.beta_1,
            1.0 - s.beta_2,
            s.corr_1,
            s.corr_2,
            s.epsilon,
            s.lr,
        );
        if n > 0 {
            kernel::adam_kernel::launch(
                &client,
                calculate_cube_count_elemwise(&client, n, cube_dim),
                cube_dim,
                param.into_tensor_arg(),
                grad.into_tensor_arg(),
                moment_1.into_tensor_arg(),
                moment_2.into_tensor_arg(),
                grad_sq.into_tensor_arg(),
                scale.into_tensor_arg(),
                out_param.clone().into_tensor_arg(),
                out_m1.clone().into_tensor_arg(),
                out_m2.clone().into_tensor_arg(),
                uniforms,
                s.cols,
                s.reduced,
                s.scaled,
            );
        }
        AdamOut {
            param: out_param,
            moment_1: out_m1,
            moment_2: out_m2,
        }
    }

    fn adam_step_bf16(
        param: FloatTensor<Self>,
        grad: FloatTensor<Self>,
        moment_1: FloatTensor<Self>,
        moment_2: FloatTensor<Self>,
        grad_sq: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        s: AdamScalars,
    ) -> AdamOut<Self> {
        use burn::backend::TensorMetadata;
        use burn::cubecl::{CubeDim, calculate_cube_count_elemwise};
        use burn_cubecl::kernel::into_contiguous;

        let param = into_contiguous(param);
        let grad = into_contiguous(grad);
        let moment_1 = into_contiguous(moment_1);
        let moment_2 = into_contiguous(moment_2);
        let grad_sq = into_contiguous(grad_sq);
        let scale = into_contiguous(scale);
        let n = param.shape().num_elements();
        assert!(
            s.cols.is_multiple_of(2),
            "adam_step_bf16 needs an even column count"
        );
        let device = param.device.clone();
        let client = param.client.clone();
        let p_shape: Vec<usize> = param.shape().as_slice().to_vec();
        let m1_shape: Vec<usize> = packed_shape(&p_shape);
        let m2_shape: Vec<usize> = if s.reduced {
            moment_2.shape().as_slice().to_vec()
        } else {
            packed_shape(&p_shape)
        };
        let out_param = create_any(&p_shape, &device, DType::F32);
        let out_m1 = create_any(&m1_shape, &device, DType::F32);
        let out_m2 = create_any(&m2_shape, &device, DType::F32);

        let cube_dim = CubeDim::new_1d(256);
        let uniforms = kernel::AdamUniformsLaunch::new(
            n as u32,
            s.beta_1,
            s.beta_2,
            1.0 - s.beta_1,
            1.0 - s.beta_2,
            s.corr_1,
            s.corr_2,
            s.epsilon,
            s.lr,
        );
        if n > 0 {
            kernel_bf16::adam_bf16_kernel::launch(
                &client,
                calculate_cube_count_elemwise(&client, n / 2, cube_dim),
                cube_dim,
                param.into_tensor_arg(),
                grad.into_tensor_arg(),
                moment_1.into_tensor_arg(),
                moment_2.into_tensor_arg(),
                grad_sq.into_tensor_arg(),
                scale.into_tensor_arg(),
                out_param.clone().into_tensor_arg(),
                out_m1.clone().into_tensor_arg(),
                out_m2.clone().into_tensor_arg(),
                uniforms,
                s.seed,
                s.cols,
                s.reduced,
                s.scaled,
                s.in_full,
            );
        }
        AdamOut {
            param: out_param,
            moment_1: out_m1,
            moment_2: out_m2,
        }
    }
}

fn create_any(
    shape: &[usize],
    device: &brush_cube::CubeDevice,
    dtype: DType,
) -> brush_cube::CubeTensor {
    match *shape {
        [a] => brush_cube::create_tensor([a], device, dtype),
        [a, b] => brush_cube::create_tensor([a, b], device, dtype),
        [a, b, c] => brush_cube::create_tensor([a, b, c], device, dtype),
        _ => panic!("adam_step: unsupported rank {}", shape.len()),
    }
}
