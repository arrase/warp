use crate::ImageDspError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaPolicy {
    CompositeWhite,
    DiscardRgb8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizePolicy {
    Gemma4AspectRatio {
        patch_size: u32,
        pooling_kernel_size: u32,
        max_soft_tokens: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetGeometry {
    pub width: u32,
    pub height: u32,
    pub soft_tokens: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageProfile {
    pub alpha_policy: AlphaPolicy,
    pub resize_policy: ResizePolicy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gemma4Profile;

impl Gemma4Profile {
    pub const PATCH_SIZE: u32 = 16;
    pub const POOLING_KERNEL_SIZE: u32 = 3;
    pub const MAX_SOFT_TOKENS: u32 = 280;

    pub fn profile() -> ImageProfile {
        ImageProfile {
            alpha_policy: AlphaPolicy::CompositeWhite,
            resize_policy: ResizePolicy::Gemma4AspectRatio {
                patch_size: Self::PATCH_SIZE,
                pooling_kernel_size: Self::POOLING_KERNEL_SIZE,
                max_soft_tokens: Self::MAX_SOFT_TOKENS,
            },
        }
    }
}

impl Default for ImageProfile {
    fn default() -> Self {
        Gemma4Profile::profile()
    }
}

impl ImageProfile {
    pub fn gemma4_default() -> Self {
        Gemma4Profile::profile()
    }

    pub fn compute_target_size(
        &self,
        width: u32,
        height: u32,
    ) -> Result<TargetGeometry, ImageDspError> {
        if width == 0 || height == 0 {
            return Err(ImageDspError::InvalidProfile(format!(
                "source image dimensions must be positive, got {width}x{height}"
            )));
        }

        match self.resize_policy {
            ResizePolicy::Gemma4AspectRatio {
                patch_size,
                pooling_kernel_size,
                max_soft_tokens,
            } => compute_gemma4_target_size(
                width,
                height,
                patch_size,
                pooling_kernel_size,
                max_soft_tokens,
            ),
        }
    }
}

fn compute_gemma4_target_size(
    width: u32,
    height: u32,
    patch_size: u32,
    pooling_kernel_size: u32,
    max_soft_tokens: u32,
) -> Result<TargetGeometry, ImageDspError> {
    if patch_size == 0 || pooling_kernel_size == 0 || max_soft_tokens == 0 {
        return Err(ImageDspError::InvalidProfile(
            "patch_size, pooling_kernel_size, and max_soft_tokens must be positive".to_owned(),
        ));
    }

    let side_mult = patch_size
        .checked_mul(pooling_kernel_size)
        .ok_or_else(|| ImageDspError::InvalidProfile("side_mult overflow".to_owned()))?;
    let pool_sq = u64::from(pooling_kernel_size) * u64::from(pooling_kernel_size);
    let max_patches = u64::from(max_soft_tokens)
        .checked_mul(pool_sq)
        .ok_or_else(|| ImageDspError::InvalidProfile("max_patches overflow".to_owned()))?;
    let patch_area = u64::from(patch_size) * u64::from(patch_size);
    let target_px_u64 = max_patches
        .checked_mul(patch_area)
        .ok_or_else(|| ImageDspError::InvalidProfile("target_px overflow".to_owned()))?;

    let total_px = (u64::from(height) * u64::from(width)) as f64;
    let target_px = target_px_u64 as f64;
    let factor = (target_px / total_px).sqrt();
    let side_mult_f = f64::from(side_mult);

    let mut target_h = ((factor * f64::from(height)) / side_mult_f).floor() as u32 * side_mult;
    let mut target_w = ((factor * f64::from(width)) / side_mult_f).floor() as u32 * side_mult;

    if target_h == 0 && target_w == 0 {
        return Err(ImageDspError::InvalidProfile(format!(
            "cannot resize {width}x{height} to non-zero multiple of {side_mult}"
        )));
    }

    let max_side = max_soft_tokens
        .checked_mul(side_mult)
        .ok_or_else(|| ImageDspError::InvalidProfile("max_side overflow".to_owned()))?;

    if target_h == 0 {
        target_h = side_mult;
        let ratio_floor = width / height;
        target_w = ratio_floor
            .saturating_mul(side_mult)
            .min(max_side)
            .max(side_mult);
    } else if target_w == 0 {
        target_w = side_mult;
        let ratio_floor = height / width;
        target_h = ratio_floor
            .saturating_mul(side_mult)
            .min(max_side)
            .max(side_mult);
    }

    let out_px = u64::from(target_h) * u64::from(target_w);
    if out_px > target_px_u64 {
        return Err(ImageDspError::InvalidProfile(format!(
            "computed target {target_w}x{target_h} exceeds pixel budget {target_px_u64}"
        )));
    }

    let soft_tokens = (target_h / side_mult) * (target_w / side_mult);
    Ok(TargetGeometry {
        width: target_w,
        height: target_h,
        soft_tokens,
    })
}
