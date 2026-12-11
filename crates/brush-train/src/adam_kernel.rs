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
}

mod ops {
    #![allow(unused_variables)]
    use super::{AdamOut, AdamScalars, adam_meta};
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
