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
    Qwen4SmartResize {
        factor: u32,
        min_pixels: u64,
        max_pixels: u64,
        max_aspect_ratio: u32,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4Profile;

impl Qwen4Profile {
    pub const FACTOR: u32 = 32;
    pub const MIN_PIXELS: u64 = 65_536;
    pub const MAX_PIXELS: u64 = 16_777_216;
    pub const MAX_ASPECT_RATIO: u32 = 200;

    pub fn profile() -> ImageProfile {
        ImageProfile {
            alpha_policy: AlphaPolicy::DiscardRgb8,
            resize_policy: ResizePolicy::Qwen4SmartResize {
                factor: Self::FACTOR,
                min_pixels: Self::MIN_PIXELS,
                max_pixels: Self::MAX_PIXELS,
                max_aspect_ratio: Self::MAX_ASPECT_RATIO,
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

    pub fn qwen4_default() -> Self {
        Qwen4Profile::profile()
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
            ResizePolicy::Qwen4SmartResize {
                factor,
                min_pixels,
                max_pixels,
                max_aspect_ratio,
            } => compute_qwen4_target_size(
                width,
                height,
                factor,
                min_pixels,
                max_pixels,
                max_aspect_ratio,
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

fn compute_qwen4_target_size(
    width: u32,
    height: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
    max_aspect_ratio: u32,
) -> Result<TargetGeometry, ImageDspError> {
    if factor == 0 || min_pixels == 0 || max_pixels < min_pixels || max_aspect_ratio == 0 {
        return Err(ImageDspError::InvalidProfile(format!(
            "invalid smart_resize bounds: factor={factor}, min_pixels={min_pixels}, \
             max_pixels={max_pixels}, max_aspect_ratio={max_aspect_ratio}"
        )));
    }

    let min_side = u64::from(width.min(height));
    let max_side = u64::from(width.max(height));
    if max_side > min_side.saturating_mul(u64::from(max_aspect_ratio)) {
        return Err(ImageDspError::InvalidProfile(format!(
            "aspect ratio {:.4} for {width}x{height} exceeds max_aspect_ratio={max_aspect_ratio}",
            max_side as f64 / min_side as f64
        )));
    }

    let factor_u64 = u64::from(factor);
    let factor_f = f64::from(factor);
    let h_f = f64::from(height);
    let w_f = f64::from(width);
    let area_f = (u64::from(height) * u64::from(width)) as f64;

    let mut h_bar = ((h_f / factor_f).round_ties_even() as u64)
        .checked_mul(factor_u64)
        .ok_or_else(|| ImageDspError::InvalidProfile("target height overflow".to_owned()))?;
    let mut w_bar = ((w_f / factor_f).round_ties_even() as u64)
        .checked_mul(factor_u64)
        .ok_or_else(|| ImageDspError::InvalidProfile("target width overflow".to_owned()))?;

    let bar_pixels = h_bar
        .checked_mul(w_bar)
        .ok_or_else(|| ImageDspError::InvalidProfile("target pixel count overflow".to_owned()))?;
    if bar_pixels > max_pixels {
        let beta = (area_f / max_pixels as f64).sqrt();
        h_bar = (((h_f / beta) / factor_f).floor() as u64)
            .checked_mul(factor_u64)
            .ok_or_else(|| ImageDspError::InvalidProfile("target height overflow".to_owned()))?
            .max(factor_u64);
        w_bar = (((w_f / beta) / factor_f).floor() as u64)
            .checked_mul(factor_u64)
            .ok_or_else(|| ImageDspError::InvalidProfile("target width overflow".to_owned()))?
            .max(factor_u64);
    } else if bar_pixels < min_pixels {
        let beta = (min_pixels as f64 / area_f).sqrt();
        h_bar = (((h_f * beta) / factor_f).ceil() as u64)
            .checked_mul(factor_u64)
            .ok_or_else(|| ImageDspError::InvalidProfile("target height overflow".to_owned()))?
            .max(factor_u64);
        w_bar = (((w_f * beta) / factor_f).ceil() as u64)
            .checked_mul(factor_u64)
            .ok_or_else(|| ImageDspError::InvalidProfile("target width overflow".to_owned()))?
            .max(factor_u64);
    }
    h_bar = h_bar.max(factor_u64);
    w_bar = w_bar.max(factor_u64);

    let target_w = u32::try_from(w_bar).map_err(|_| {
        ImageDspError::InvalidProfile(format!("computed target width {w_bar} exceeds u32::MAX"))
    })?;
    let target_h = u32::try_from(h_bar).map_err(|_| {
        ImageDspError::InvalidProfile(format!("computed target height {h_bar} exceeds u32::MAX"))
    })?;
    let soft_tokens_u64 = (h_bar / factor_u64)
        .checked_mul(w_bar / factor_u64)
        .ok_or_else(|| ImageDspError::InvalidProfile("soft_tokens overflow".to_owned()))?;
    let soft_tokens = u32::try_from(soft_tokens_u64).map_err(|_| {
        ImageDspError::InvalidProfile(format!(
            "computed soft_tokens {soft_tokens_u64} exceeds u32::MAX"
        ))
    })?;

    Ok(TargetGeometry {
        width: target_w,
        height: target_h,
        soft_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn custom_profile(
        patch_size: u32,
        pooling_kernel_size: u32,
        max_soft_tokens: u32,
    ) -> ImageProfile {
        ImageProfile {
            alpha_policy: AlphaPolicy::CompositeWhite,
            resize_policy: ResizePolicy::Gemma4AspectRatio {
                patch_size,
                pooling_kernel_size,
                max_soft_tokens,
            },
        }
    }

    fn custom_qwen4_profile(
        factor: u32,
        min_pixels: u64,
        max_pixels: u64,
        max_aspect_ratio: u32,
    ) -> ImageProfile {
        ImageProfile {
            alpha_policy: AlphaPolicy::DiscardRgb8,
            resize_policy: ResizePolicy::Qwen4SmartResize {
                factor,
                min_pixels,
                max_pixels,
                max_aspect_ratio,
            },
        }
    }

    #[test]
    fn defaults_and_standard_aspect_ratios() {
        let p = ImageProfile::default();
        assert_eq!(p, ImageProfile::gemma4_default());
        assert_eq!(p, Gemma4Profile::profile());

        for (w, h) in [(1, 1), (768, 768), (1920, 1080), (1080, 1920), (3840, 2160)] {
            let geom = p.compute_target_size(w, h).unwrap();
            assert_eq!(geom.width % 48, 0);
            assert_eq!(geom.height % 48, 0);
            assert!((1..=Gemma4Profile::MAX_SOFT_TOKENS).contains(&geom.soft_tokens));
        }
    }

    #[test]
    fn rejects_zero_dimensions_and_invalid_or_overflowing_profile_params() {
        let default = Gemma4Profile::profile();
        assert!(matches!(
            default.compute_target_size(0, 100),
            Err(ImageDspError::InvalidProfile(_))
        ));
        assert!(matches!(
            default.compute_target_size(100, 0),
            Err(ImageDspError::InvalidProfile(_))
        ));

        for bad in [
            custom_profile(0, 3, 280),
            custom_profile(16, 0, 280),
            custom_profile(16, 3, 0),
            custom_profile(u32::MAX, 2, 1), // side_mult overflow
            custom_profile(1, u32::MAX, u32::MAX), // max_patches overflow
            custom_profile(65_536, 65_535, 2), // target_px overflow
            custom_profile(16, 3, u32::MAX), // max_side overflow
        ] {
            assert!(matches!(
                bad.compute_target_size(100, 100),
                Err(ImageDspError::InvalidProfile(_))
            ));
        }
    }

    #[test]
    fn extreme_aspect_ratios_clamp_thin_side_to_side_mult_and_long_side_to_max_side() {
        let p = Gemma4Profile::profile();
        let max_side = Gemma4Profile::MAX_SOFT_TOKENS * 48;

        // Extreme wide: target_h initially rounds to 0 -> clamped to 48, width clamped to max_side.
        let wide_clamped = p.compute_target_size(50_000, 10).unwrap();
        assert_eq!(wide_clamped.height, 48);
        assert_eq!(wide_clamped.width, max_side);
        assert_eq!(wide_clamped.soft_tokens, Gemma4Profile::MAX_SOFT_TOKENS);

        // Wide ratio where target_h == 0 but ratio_floor < max_soft_tokens.
        let wide_unclamped = custom_profile(16, 3, 4)
            .compute_target_size(100, 20)
            .unwrap();
        assert_eq!(wide_unclamped.height, 48);
        assert_eq!(wide_unclamped.width, 4 * 48);
        assert_eq!(wide_unclamped.soft_tokens, 4);

        // Extreme tall: target_w initially rounds to 0 -> clamped to 48, height clamped to max_side.
        let tall_clamped = p.compute_target_size(10, 50_000).unwrap();
        assert_eq!(tall_clamped.width, 48);
        assert_eq!(tall_clamped.height, max_side);
        assert_eq!(tall_clamped.soft_tokens, Gemma4Profile::MAX_SOFT_TOKENS);

        // Tall ratio where target_w == 0 and ratio_floor < max_soft_tokens.
        let tall_unclamped = custom_profile(16, 3, 10)
            .compute_target_size(10, 150)
            .unwrap();
        assert_eq!(tall_unclamped.width, 48);
        assert_eq!(tall_unclamped.height, 10 * 48);
        assert_eq!(tall_unclamped.soft_tokens, 10);
    }

    #[test]
    fn qwen4_profile_defaults_and_bankers_rounding_parity() {
        let p = ImageProfile::qwen4_default();
        assert_eq!(p, Qwen4Profile::profile());
        assert_eq!(p.alpha_policy, AlphaPolicy::DiscardRgb8);

        // Banker's rounding at 32k + 16 midpoints (round_ties_even parity with Python round()):
        // 48/32 = 1.5 -> 2 (64), 80/32 = 2.5 -> 2 (64), 112/32 = 3.5 -> 4 (128), 144/32 = 4.5 -> 4 (128).
        for (h_in, h_exp) in [(48, 64), (80, 64), (112, 128), (144, 128)] {
            let geom = p.compute_target_size(1024, h_in).unwrap();
            assert_eq!(
                (geom.width, geom.height),
                (1024, h_exp),
                "banker's rounding mismatch for height={h_in}"
            );
            assert_eq!(geom.soft_tokens, (1024 / 32) * (h_exp / 32));
        }

        // Midpoints in default pixel band without wide partner edge.
        let g1 = p.compute_target_size(304, 272).unwrap();
        assert_eq!((g1.width, g1.height, g1.soft_tokens), (320, 256, 80));
        let g2 = p.compute_target_size(368, 336).unwrap();
        assert_eq!((g2.width, g2.height, g2.soft_tokens), (384, 320, 120));
    }

    #[test]
    fn qwen4_sub16_floor_guard_max_ratio_and_4096_ceiling() {
        let p = Qwen4Profile::profile();

        // Sub-16px inputs upscale cleanly to min_pixels = 65_536.
        let tiny = p.compute_target_size(8, 8).unwrap();
        assert_eq!((tiny.width, tiny.height, tiny.soft_tokens), (256, 256, 64));

        // Sub-16px single edge with wide partner (15 x 2500 -> 32 x 3328 matching golden).
        let strip = p.compute_target_size(2500, 15).unwrap();
        assert_eq!(
            (strip.width, strip.height, strip.soft_tokens),
            (3328, 32, 104)
        );

        // Downscale floor guard: max(factor, floor(...)) prevents thin edge from collapsing to 0.
        let floor_profile = custom_qwen4_profile(32, 1024, 65_536, 200);
        let floored = floor_profile.compute_target_size(16_000, 100).unwrap();
        assert_eq!(floored.height, 32);
        assert!(floored.width >= 32 && floored.width.is_multiple_of(32));

        // MAX_ASPECT_RATIO = 200 exact boundary: 2000x10 passes, 2010x10 & 2001x10 fail.
        let boundary_ok = p.compute_target_size(2000, 10).unwrap();
        assert_eq!(
            (
                boundary_ok.width,
                boundary_ok.height,
                boundary_ok.soft_tokens
            ),
            (3648, 32, 114)
        );
        for (w, h) in [(2010, 10), (10, 2010), (2001, 10), (0, 64), (64, 0)] {
            assert!(
                matches!(
                    p.compute_target_size(w, h),
                    Err(ImageDspError::InvalidProfile(_))
                ),
                "expected InvalidProfile for {w}x{h}"
            );
        }

        // Max resolution 4096x4096 = 16,777,216 px = 16,384 tokens = 48 MiB RGB8.
        let max_res = p.compute_target_size(4096, 4096).unwrap();
        assert_eq!(
            (max_res.width, max_res.height, max_res.soft_tokens),
            (4096, 4096, 16_384)
        );
        assert_eq!(
            (max_res.width as usize) * (max_res.height as usize) * 3,
            48 * 1024 * 1024
        );

        // Oversized 5000x5000 downscales cleanly to 4096x4096.
        let down = p.compute_target_size(5000, 5000).unwrap();
        assert_eq!(down, max_res);

        // Invalid profile parameter bounds are rejected.
        for bad in [
            custom_qwen4_profile(0, 65_536, 16_777_216, 200),
            custom_qwen4_profile(32, 0, 16_777_216, 200),
            custom_qwen4_profile(32, 100_000, 65_536, 200),
            custom_qwen4_profile(32, 65_536, 16_777_216, 0),
        ] {
            assert!(matches!(
                bad.compute_target_size(512, 512),
                Err(ImageDspError::InvalidProfile(_))
            ));
        }
    }
}
