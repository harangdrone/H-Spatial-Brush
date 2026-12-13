use brush_render::gaussian_splats::SplatRenderMode;
use clap::Parser;
use serde::{Deserialize, Serialize};

#[derive(Clone, Parser, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct TrainConfig {
    /// Total number of steps to train for.
    #[arg(long, help_heading = "Training options", default_value = "30000")]
    pub total_train_iters: u32,

    #[arg(long, help_heading = "Training options")]
    pub render_mode: Option<SplatRenderMode>,

    /// Start learning rate for the mean parameters.
    #[arg(long, help_heading = "Training options", default_value = "2e-5")]
    pub lr_mean: f64,

    /// Start learning rate for the mean parameters.
    #[arg(long, help_heading = "Training options", default_value = "2e-7")]
    pub lr_mean_end: f64,

    /// How much noise to add to the mean parameters of low opacity gaussians.
    #[arg(long, help_heading = "Training options", default_value = "50.0")]
    pub mean_noise_weight: f32,

    /// Learning rate for the base SH (RGB) coefficients.
    #[arg(long, help_heading = "Training options", default_value = "2e-3")]
    pub lr_coeffs_dc: f64,

    /// How much to divide the learning rate by for higher SH orders.
    #[arg(long, help_heading = "Training options", default_value = "10.0")]
    pub lr_coeffs_sh_scale: f32,

    /// Learning rate for the opacity parameter.
    #[arg(long, help_heading = "Training options", default_value = "0.012")]
    pub lr_opac: f64,

    /// Learning rate for the scale parameters.
    #[arg(long, help_heading = "Training options", default_value = "5e-3")]
    pub lr_scale: f64,

    /// Learning rate for the rotation parameters.
    #[arg(long, help_heading = "Training options", default_value = "2e-3")]
    pub lr_rotation: f64,

    /// Max nr. of splats. This is only an upper bound, the actual final number of splats is NOT determined by this.
    #[arg(long, help_heading = "Refine options", default_value = "10000000")]
    pub max_splats: u32,

    /// Frequency of 'refinement' where gaussians are replaced and densified. This should
    /// roughly be the number of images it takes to properly "cover" your scene.
    #[arg(
        long,
        help_heading = "Refine options",
        default_value = "200",
        value_parser = clap::value_parser!(u32).range(1..)
    )]
    pub refine_every: u32,

    /// Threshold to control splat growth. Lower means faster growth.
    #[arg(long, help_heading = "Refine options", default_value = "0.0025")]
    pub growth_grad_threshold: f32,

    /// What fraction of splats that are deemed as needing to grow do actually grow.
    /// Increase this to make splats grow more aggressively.
    #[arg(long, help_heading = "Refine options", default_value = "0.25")]
    pub growth_select_fraction: f32,

    /// Iteration at which splat growth starts. Clamped to `growth_stop_iter`.
    #[arg(long, help_heading = "Refine options", default_value = "0")]
    pub growth_start_iter: u32,

    /// Period after which splat growth stops.
    #[arg(long, help_heading = "Refine options", default_value = "15000")]
    pub growth_stop_iter: u32,

    /// GPU memory the trainer may use, in GB (0 = no limit). At each refine the
    /// memory reserved on the device is checked; once it passes 75% of this
    /// budget, the splat count is frozen where it is (growth stops, training
    /// continues), leaving room for per-frame buffers that swing with splat
    /// size. Pass the card's total memory.
    #[arg(long, help_heading = "Refine options", default_value = "0")]
    #[serde(default)]
    pub gpu_mem_budget: f32,

    /// Grow on a splat-count budget: at every refine inside the growth window
    /// the count is raised towards a target that rises linearly from the count
    /// at the first refine to `max_splats` (reached at 90% of the window).
    /// When the gradient threshold alone selects too few splats, the shortfall
    /// is sampled from all visible splats weighted by their gradient, so the
    /// budget is used even when the initial point cloud is sparse (budgeted
    /// densification as in Taming 3DGS, Mallick et al. 2024, and 3DGS-MCMC,
    /// Kheradmand et al. 2024). Set `max_splats` to the budget you want. Off
    /// by default.
    #[arg(long, help_heading = "Refine options", default_value = "false")]
    #[serde(default)]
    pub growth_budget: bool,

    /// Split any splat whose max screen-space extent exceeds this fraction of
    /// the image dimension, shrinking the children so they land at (at most)
    /// this size on screen. 0 disables. Lower values stop large faint splats
    /// that look fine from the photos but read as haze from new viewpoints.
    #[arg(long, help_heading = "Refine options", default_value = "0.3")]
    pub split_at_screen_size: f32,

    /// Weight of SSIM loss (compared to l1 loss)
    #[clap(long, help_heading = "Training options", default_value = "0.2")]
    pub ssim_weight: f32,

    /// Factor of the opacity decay.
    #[arg(long, help_heading = "Training options", default_value = "0.004")]
    pub opac_decay: f32,

    /// Weight of an L1 penalty on the opacity of the splats seen in each
    /// step. Pushes splats that are not needed towards zero opacity (they are
    /// then pruned and their budget reused), so a surface ends up as a few
    /// opaque splats instead of many faint, overlapping ones that turn into
    /// haze from new viewpoints. 0 disables.
    #[arg(long, help_heading = "Training options", default_value = "0.0")]
    #[serde(default)]
    pub opacity_reg: f32,

    /// Weight of an L1 penalty on the size of the splats seen in each step,
    /// measured relative to the scene scale. Keeps splats from growing large to
    /// cover detail they can't resolve. 0 disables.
    #[arg(long, help_heading = "Training options", default_value = "0.0")]
    #[serde(default)]
    pub scale_reg: f32,

    /// Mip-Splatting 3D-filter strength (the paper's `s`): each splat gets a
    /// per-splat world-space scale floor `sqrt(min_scale_factor) · pixel size
    /// at the nearest observing camera`, i.e. a ~0.32px std-dev floor at the
    /// default. Folded into scales/opacity at render (and baked at export),
    /// never optimized. 0 disables the filter.
    #[arg(long, help_heading = "Training options", default_value = "0.1")]
    pub min_scale_factor: f32,

    /// Weight of l1 loss on alpha if input view has transparency.
    #[arg(long, help_heading = "Refine options", default_value = "0.1")]
    pub match_alpha_weight: f32,

    #[arg(long, help_heading = "Refine options", default_value = "0.0")]
    pub lpips_loss_weight: f32,

    /// Base background color (R,G,B) used during training.
    #[arg(
        long,
        help_heading = "Training options",
        default_value = "0,0,0",
        value_delimiter = ',',
        num_args = 3
    )]
    pub background_color: Vec<f32>,

    /// Strength of random noise added to the background color each step.
    /// Noise is uniform in [-strength, +strength], clamped to [0, 1].
    #[arg(long, help_heading = "Training options", default_value = "0.1")]
    pub background_noise_strength: f32,

    /// Learn a per-image colour/exposure correction (3x4 affine on RGB)
    /// during training. Absorbs auto-exposure and white-balance differences
    /// between photos (common with drone captures) so they don't get baked
    /// into the splats as floaters or blotches. Only used for training; the
    /// exported splats are unaffected.
    #[arg(long, help_heading = "Training options", default_value = "false")]
    #[serde(default)]
    pub exposure_compensation: bool,

    /// Start learning rate for the per-image exposure correction.
    #[arg(long, help_heading = "Training options", default_value = "0.01")]
    #[serde(default = "default_lr_exposure")]
    pub lr_exposure: f64,

    /// End learning rate for the per-image exposure correction.
    #[arg(long, help_heading = "Training options", default_value = "0.001")]
    #[serde(default = "default_lr_exposure_end")]
    pub lr_exposure_end: f64,

    /// Number of LOD levels to generate after initial training (0 = disabled).
    #[arg(long, help_heading = "LOD options", default_value = "0")]
    pub lod_levels: u32,

    /// Number of refinement training steps per LOD level.
    #[arg(long, help_heading = "LOD options", default_value = "5000")]
    pub lod_refine_steps: u32,

    /// Percentage of gaussians to keep at each LOD level (1-100).
    #[arg(long, help_heading = "LOD options", default_value = "50")]
    pub lod_decimation_keep: u32,

    /// Percentage to scale source images at each LOD level (1-100).
    #[arg(long, help_heading = "LOD options", default_value = "50")]
    pub lod_image_scale: u32,

    /// Scene scale used for random splat initialization.
    /// When no init is provided, splats are randomly placed
    /// inside camera frustums up to this depth. By default this is
    /// estimated from the camera spacing (with a 1m minimum).
    #[arg(long, help_heading = "Training options")]
    pub random_init_scene_scale: Option<f32>,
}

fn default_lr_exposure() -> f64 {
    0.01
}

fn default_lr_exposure_end() -> f64 {
    0.001
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self::parse_from([""])
    }
}

impl TrainConfig {
    pub fn total_iters(&self) -> u32 {
        self.total_train_iters + self.lod_levels * self.lod_refine_steps
    }
}
