use rayon::prelude::*;

use crate::{ImageDspError, MAX_ALLOC_BYTES};

const PRECISION_BITS: u32 = 22;
const ROUNDING_BIAS: i32 = 1 << (PRECISION_BITS - 1);
const VERT_TILE_BYTES: usize = 192; // 64 RGB pixels per cache-friendly L1 tile.

struct AxisCoeffs {
    bounds: Vec<(usize, usize)>,
    coeffs: Vec<i32>,
    ksize: usize,
}

#[inline]
fn catmull_rom(mut x: f64) -> f64 {
    const A: f64 = -0.5;
    if x < 0.0 {
        x = -x;
    }
    if x < 1.0 {
        return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    }
    if x < 2.0 {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * A;
    }
    0.0
}

// Pure safe Rust port of Pillow <= 12.3 src/libImaging/Resample.c (precompute_coeffs + normalize_coeffs_8bpc).
fn precompute_bicubic_coeffs(in_size: usize, out_size: usize) -> Result<AxisCoeffs, ImageDspError> {
    let scale = (in_size as f64) / (out_size as f64);
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = (support.ceil() as usize)
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| {
            ImageDspError::Decode(format!(
                "bicubic filter kernel size overflow for {in_size} -> {out_size}"
            ))
        })?;
    let coeff_len = out_size.checked_mul(ksize).ok_or_else(|| {
        ImageDspError::Decode(format!(
            "bicubic coefficient count overflow for {in_size} -> {out_size}"
        ))
    })?;
    let coeff_bytes = coeff_len
        .checked_mul(std::mem::size_of::<i32>())
        .ok_or_else(|| {
            ImageDspError::Decode(format!(
                "bicubic coefficient byte size overflow for {in_size} -> {out_size}"
            ))
        })?;
    if (coeff_bytes as u64) > MAX_ALLOC_BYTES {
        return Err(ImageDspError::Decode(format!(
            "bicubic coefficient allocation {coeff_bytes} bytes exceeds maximum {MAX_ALLOC_BYTES} bytes"
        )));
    }
    let inv_filterscale = 1.0 / filterscale;
    let quant_scale = (1u32 << PRECISION_BITS) as f64;

    let mut bounds = Vec::with_capacity(out_size);
    let mut coeffs = vec![0i32; coeff_len];
    let mut tmp = vec![0.0_f64; ksize];

    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let xmin_raw = (center - support + 0.5) as isize;
        let xmin = xmin_raw.max(0) as usize;
        let xmax_raw = (center + support + 0.5) as isize;
        let xmax_clamped = (xmax_raw.max(0) as usize).min(in_size);
        let xsize = xmax_clamped.saturating_sub(xmin);

        let mut ww = 0.0_f64;
        for (x, slot) in tmp.iter_mut().enumerate().take(xsize) {
            let w = catmull_rom(((x + xmin) as f64 - center + 0.5) * inv_filterscale);
            *slot = w;
            ww += w;
        }

        let dst_row = &mut coeffs[xx * ksize..(xx + 1) * ksize];
        if ww != 0.0 {
            for x in 0..xsize {
                let c = tmp[x] / ww;
                dst_row[x] = if c < 0.0 {
                    (-0.5 + c * quant_scale) as i32
                } else {
                    (0.5 + c * quant_scale) as i32
                };
            }
        }
        bounds.push((xmin, xsize));
    }

    Ok(AxisCoeffs {
        bounds,
        coeffs,
        ksize,
    })
}

#[inline]
fn clamp_shifted_u8(acc: i32) -> u8 {
    (acc >> PRECISION_BITS).clamp(0, 255) as u8
}

fn horizontal_row(src_row: &[u8], dst_row: &mut [u8], axis: &AxisCoeffs) {
    let ksize = axis.ksize;
    for (xx, (&(xmin, xsize), dst_px)) in axis
        .bounds
        .iter()
        .zip(dst_row.chunks_exact_mut(3))
        .enumerate()
    {
        let k_slice = &axis.coeffs[xx * ksize..xx * ksize + xsize];
        let src_slice = &src_row[xmin * 3..(xmin + xsize) * 3];
        let mut sr = ROUNDING_BIAS;
        let mut sg = ROUNDING_BIAS;
        let mut sb = ROUNDING_BIAS;
        for (&coeff, src_px) in k_slice.iter().zip(src_slice.chunks_exact(3)) {
            sr += i32::from(src_px[0]) * coeff;
            sg += i32::from(src_px[1]) * coeff;
            sb += i32::from(src_px[2]) * coeff;
        }
        dst_px[0] = clamp_shifted_u8(sr);
        dst_px[1] = clamp_shifted_u8(sg);
        dst_px[2] = clamp_shifted_u8(sb);
    }
}

fn vertical_row(src: &[u8], src_stride: usize, dst_row: &mut [u8], ymin: usize, k_slice: &[i32]) {
    let mut tile_acc = [0i32; VERT_TILE_BYTES];
    let mut col = 0usize;
    while col < src_stride {
        let len = VERT_TILE_BYTES.min(src_stride - col);
        let acc = &mut tile_acc[..len];
        acc.fill(ROUNDING_BIAS);

        for (y_rel, &coeff) in k_slice.iter().enumerate() {
            let row_start = (ymin + y_rel) * src_stride + col;
            let src_chunk = &src[row_start..row_start + len];
            for (sum, &px) in acc.iter_mut().zip(src_chunk.iter()) {
                *sum += i32::from(px) * coeff;
            }
        }

        let dst_chunk = &mut dst_row[col..col + len];
        for (out, &sum) in dst_chunk.iter_mut().zip(acc.iter()) {
            *out = clamp_shifted_u8(sum);
        }
        col += len;
    }
}

fn run_horizontal(src: &[u8], in_w: usize, out_w: usize, dst: &mut [u8], axis: &AxisCoeffs) {
    let in_stride = in_w * 3;
    let out_stride = out_w * 3;
    dst.par_chunks_exact_mut(out_stride)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &src[y * in_stride..(y + 1) * in_stride];
            horizontal_row(src_row, dst_row, axis);
        });
}

fn run_vertical(src: &[u8], out_w: usize, dst: &mut [u8], axis: &AxisCoeffs) {
    let stride = out_w * 3;
    let ksize = axis.ksize;
    dst.par_chunks_exact_mut(stride)
        .enumerate()
        .for_each(|(yy, dst_row)| {
            let (ymin, ysize) = axis.bounds[yy];
            let k_slice = &axis.coeffs[yy * ksize..yy * ksize + ysize];
            vertical_row(src, stride, dst_row, ymin, k_slice);
        });
}

pub fn resize_rgb8_bicubic_into(
    src: &[u8],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
    dst: &mut [u8],
) -> Result<(), ImageDspError> {
    if in_w == 0 || in_h == 0 || out_w == 0 || out_h == 0 {
        return Err(ImageDspError::InvalidProfile(format!(
            "bicubic resize dimensions must be non-zero: {in_w}x{in_h} -> {out_w}x{out_h}"
        )));
    }
    let expected_src = in_w
        .checked_mul(in_h)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| ImageDspError::Internal("source RGB8 size overflow".to_owned()))?;
    if src.len() != expected_src {
        return Err(ImageDspError::Decode(format!(
            "source RGB8 buffer size mismatch: expected {expected_src}, got {}",
            src.len()
        )));
    }
    let expected_dst = out_w
        .checked_mul(out_h)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| ImageDspError::Internal("destination RGB8 size overflow".to_owned()))?;
    if dst.len() != expected_dst {
        return Err(ImageDspError::OutputBufferMismatch {
            expected: expected_dst,
            actual: dst.len(),
        });
    }

    // Exact-match bypass: zero bicubic work when dimensions already match.
    if in_w == out_w && in_h == out_h {
        dst.copy_from_slice(src);
        return Ok(());
    }

    if in_h == out_h {
        let x_axis = precompute_bicubic_coeffs(in_w, out_w)?;
        run_horizontal(src, in_w, out_w, dst, &x_axis);
        return Ok(());
    }

    if in_w == out_w {
        let y_axis = precompute_bicubic_coeffs(in_h, out_h)?;
        run_vertical(src, out_w, dst, &y_axis);
        return Ok(());
    }

    // Strict horizontal -> vertical separable order with intermediate 8-bit clamped buffer.
    let intermediate_bytes = in_h
        .checked_mul(out_w)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| {
            ImageDspError::Decode(format!(
                "bicubic intermediate buffer size overflow for {in_w}x{in_h} -> {out_w}x{out_h}"
            ))
        })?;
    if (intermediate_bytes as u64) > MAX_ALLOC_BYTES {
        return Err(ImageDspError::Decode(format!(
            "bicubic intermediate allocation {intermediate_bytes} bytes exceeds maximum {MAX_ALLOC_BYTES} bytes"
        )));
    }
    let x_axis = precompute_bicubic_coeffs(in_w, out_w)?;
    let y_axis = precompute_bicubic_coeffs(in_h, out_h)?;
    let mut intermediate = vec![0u8; intermediate_bytes];
    run_horizontal(src, in_w, out_w, &mut intermediate, &x_axis);
    run_vertical(&intermediate, out_w, dst, &y_axis);
    Ok(())
}
