//! The strip-parallel rasterize backward must give the same gradients as
//! the legacy single-group kernel (up to float summation order).

use brush_render::bwd::{render_splats_with_pass, set_legacy_rasterize_backward};
use brush_render::gaussian_splats::{RasterPass, SplatRenderMode, Splats};
use brush_render::{camera::Camera, kernels::camera_model::CameraModel};
use burn::tensor::Tensor;
use glam::Vec3;

struct Rng(u64);
impl Rng {
    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        lo + (hi - lo) * ((self.0 >> 40) as f32 / (1u64 << 24) as f32)
    }
}

fn scene(n: usize, device: &burn::tensor::Device) -> Splats {
    let mut r = Rng(7);
    let (mut m, mut q, mut s, mut c, mut o) = (vec![], vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        m.extend([r.f(-1.2, 1.2), r.f(-1.0, 1.0), r.f(-1.0, 1.5)]);
        q.extend([
            r.f(-1.0, 1.0),
            r.f(-1.0, 1.0),
            r.f(-1.0, 1.0),
            r.f(-1.0, 1.0),
        ]);
        s.extend([r.f(-4.5, -1.8), r.f(-4.5, -1.8), r.f(-4.5, -1.8)]);
        c.extend([r.f(-0.3, 1.0), r.f(-0.3, 1.0), r.f(-0.3, 1.0)]);
        o.push(r.f(-2.0, 4.0));
    }
    Splats::from_raw(m, q, s, c, o, SplatRenderMode::Default, device)
}

async fn grads(
    legacy: bool,
    pass: RasterPass,
    img: glam::UVec2,
    bg: Vec3,
    device: &burn::tensor::Device,
) -> Vec<Vec<f32>> {
    set_legacy_rasterize_backward(legacy);
    let splats = scene(6000, device);
    let cam = Camera::new(
        glam::vec3(0.0, 0.0, -3.0),
        glam::Quat::IDENTITY,
        0.7,
        0.6,
        glam::vec2(0.5, 0.5),
        CameraModel::Pinhole,
    );
    let diff = render_splats_with_pass(splats.clone(), &cam, img, bg, pass).await;
    let out: Tensor<3> = diff.img;
    let loss = (out.clone() * out.clone()).sum() + out.mean();
    let g = loss.backward();
    set_legacy_rasterize_backward(false);
    let mut res = vec![];
    for t in [
        splats
            .transforms
            .grad(&g)
            .expect("transforms")
            .into_data_async()
            .await,
        splats
            .sh_coeffs
            .grad(&g)
            .expect("sh")
            .into_data_async()
            .await,
        splats
            .raw_opacities
            .grad(&g)
            .expect("opac")
            .into_data_async()
            .await,
    ] {
        res.push(t.expect("readback").try_into_vec::<f32>().expect("f32"));
    }
    res
}

#[tokio::test]
async fn strip_backward_matches_single_group() {
    let device =
        burn::tensor::Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    for (pass, img, bg) in [
        (RasterPass::Backward, glam::uvec2(157, 131), Vec3::ZERO),
        (
            RasterPass::Backward,
            glam::uvec2(96, 64),
            Vec3::new(0.2, 0.5, 0.9),
        ),
        (
            RasterPass::BackwardSmoothCutoff,
            glam::uvec2(121, 77),
            Vec3::new(0.1, 0.1, 0.1),
        ),
    ] {
        let base = grads(true, pass, img, bg, &device).await;
        {
            let other = grads(false, pass, img, bg, &device).await;
            for (k, (a, b)) in base.iter().zip(&other).enumerate() {
                let scale = a.iter().fold(0f32, |m, x| m.max(x.abs()));
                let diff = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
                assert!(scale > 0.0, "zero grads in part {k}");
                assert!(
                    diff <= 1e-4 * scale,
                    "part {k} {img}: max diff {diff:e} vs scale {scale:e}"
                );
            }
        }
    }
}

async fn coeffs_sq(legacy: bool, device: &burn::tensor::Device) -> Vec<f32> {
    brush_render::bwd::set_legacy_coeffs_sq(legacy);
    let cam = Camera::new(
        glam::vec3(0.0, 0.0, -3.0),
        glam::Quat::IDENTITY,
        0.7,
        0.6,
        glam::vec2(0.5, 0.5),
        CameraModel::Pinhole,
    );
    let diff = brush_render::bwd::render_splats(
        scene(6000, device),
        &cam,
        glam::uvec2(157, 131),
        Vec3::new(0.1, 0.2, 0.3),
    )
    .await;
    let out: Tensor<3> = diff.img;
    let g = ((out.clone() * out.clone()).sum() + out.mean()).backward();
    brush_render::bwd::set_legacy_coeffs_sq(false);
    let sq = diff.coeffs_grad_sq_holder.grad(&g).expect("coeffs sq grad");
    assert_eq!(sq.dims()[0], 6000);
    sq.into_data_async()
        .await
        .expect("sq")
        .try_into_vec::<f32>()
        .expect("f32")
}

#[tokio::test]
async fn coeffs_sq_from_kernel_matches_reduce() {
    let device =
        burn::tensor::Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let a = coeffs_sq(true, &device).await;
    let b = coeffs_sq(false, &device).await;
    let scale = a.iter().fold(0f32, |m, x| m.max(x.abs()));
    let diff = a
        .iter()
        .zip(&b)
        .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    assert!(scale > 0.0);
    assert!(diff <= 1e-5 * scale, "max diff {diff:e} vs scale {scale:e}");
}
