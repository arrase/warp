use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use crate::AudioDspError;
use crate::profile::{TARGET_SAMPLE_RATE, gcd_u32, resampled_len, validate_sample_rate};

const LOWPASS_FILTER_WIDTH: usize = 6;
const ROLLOFF: f64 = 0.99;
const PAR_TARGET_CHUNK_SAMPLES: usize = 16_384;
// Empirical Gate B crossover: >= 32,768 output samples (~2 s @ 16 kHz) gains 1.75x-3.66x on MediaPool.
const PAR_MIN_SAMPLES: usize = 32_768;
const MAX_POLYPHASE_TAPS: usize = 2_000_000;

const COMMON_SOURCE_RATES: [u32; 8] = [
    8_000, 11_025, 22_050, 24_000, 32_000, 44_100, 48_000, 96_000,
];

trait SampleSlot: Send + Sized {
    fn write_f32(&mut self, value: f32);

    #[inline]
    fn write_slice(src: &[f32], dst: &mut [Self]) {
        for (&s, slot) in src.iter().zip(dst.iter_mut()) {
            slot.write_f32(s);
        }
    }
}

impl SampleSlot for f32 {
    #[inline]
    fn write_f32(&mut self, value: f32) {
        *self = value;
    }

    #[inline]
    fn write_slice(src: &[f32], dst: &mut [Self]) {
        dst.copy_from_slice(src);
    }
}

impl SampleSlot for [u8; 4] {
    #[inline]
    fn write_f32(&mut self, value: f32) {
        *self = value.to_le_bytes();
    }
}

#[derive(Clone, Copy)]
struct SincParams {
    of: usize,
    nf: usize,
    of_f: f64,
    nf_f: f64,
    base_freq: f64,
    scale: f64,
    denom_f: f64,
    half_span: f64,
    window_freq: f64,
}

impl SincParams {
    fn new(orig_sr: u32, new_sr: u32) -> Self {
        let g = gcd_u32(orig_sr, new_sr);
        let of = (orig_sr / g) as usize;
        let nf = (new_sr / g) as usize;
        let of_f = of as f64;
        let nf_f = nf as f64;
        let base_freq = (of.min(nf) as f64) * ROLLOFF;
        let scale = base_freq / of_f;
        let lfw_f = LOWPASS_FILTER_WIDTH as f64;
        let denom_f = of_f * nf_f;
        let half_span = lfw_f * of_f / base_freq;
        let window_freq = PI / (2.0 * lfw_f);

        Self {
            of,
            nf,
            of_f,
            nf_f,
            base_freq,
            scale,
            denom_f,
            half_span,
            window_freq,
        }
    }

    #[inline]
    fn tap_weight(&self, num: i128) -> Option<f64> {
        let lfw_f = LOWPASS_FILTER_WIDTH as f64;
        let t = ((num as f64) / self.denom_f) * self.base_freq;
        if t.abs() >= lfw_f {
            return None;
        }
        let c = (t * self.window_freq).cos();
        let window = c * c;
        let sinc = if num == 0 {
            1.0
        } else {
            let t_pi = t * PI;
            t_pi.sin() / t_pi
        };
        Some(sinc * window * self.scale)
    }

    fn fits_polyphase_table(&self) -> bool {
        let est_taps_per_phase = (2.0 * self.half_span).ceil() as usize + 1;
        self.nf
            .checked_mul(est_taps_per_phase)
            .is_some_and(|total| total <= MAX_POLYPHASE_TAPS)
    }

    #[inline]
    fn eval_sample(&self, src: &[f32], k: usize) -> f32 {
        if src.is_empty() {
            return 0.0;
        }
        let center = (k as f64) * self.of_f / self.nf_f;
        let i_lo = ((center - self.half_span).floor() as isize - 1).max(0) as usize;
        let i_hi = ((center + self.half_span).ceil() as isize + 1).min(src.len() as isize - 1);
        if i_hi < i_lo as isize {
            return 0.0;
        }
        let nf_i = self.nf as i128;
        let k_of = (k as i128) * (self.of as i128);
        let mut acc = 0.0_f64;
        for (offset, &x) in src[i_lo..=i_hi as usize].iter().enumerate() {
            let num = ((i_lo + offset) as i128) * nf_i - k_of;
            if let Some(w) = self.tap_weight(num) {
                acc += f64::from(x) * w;
            }
        }
        acc as f32
    }
}

/// Sparse phase-major polyphase FIR kernel matching `torchaudio.functional.resample`
/// (`sinc_interp_hann`, `lowpass_filter_width = 6`, `rolloff = 0.99`) with exact active support `|t| < 6`.
/// Locked Gate B winner: f64 taps/accumulation + MediaPool Rayon chunk parallelism.
struct PolyphaseKernel {
    of: usize,
    nf: usize,
    phase_start: Vec<isize>,
    phase_tap_offset: Vec<usize>,
    phase_tap_len: Vec<usize>,
    min_offset: isize,
    max_end_offset: isize,
    taps_f64: Vec<f64>,
}

impl PolyphaseKernel {
    fn try_build(params: &SincParams) -> Option<Self> {
        if !params.fits_polyphase_table() {
            return None;
        }

        let of = params.of;
        let nf = params.nf;
        let width = params.half_span.ceil() as isize;
        let s_lo_bound = -width;
        let s_hi_bound = width + of as isize - 1;

        let mut phase_start = Vec::with_capacity(nf);
        let mut phase_tap_offset = Vec::with_capacity(nf);
        let mut phase_tap_len = Vec::with_capacity(nf);
        let mut taps_f64 = Vec::new();
        let mut min_offset = isize::MAX;
        let mut max_end_offset = isize::MIN;

        for r in 0..nf {
            let center = (r as f64) * params.of_f / params.nf_f;
            let scan_lo = ((center - params.half_span).floor() as isize).max(s_lo_bound);
            let scan_hi = ((center + params.half_span).ceil() as isize).min(s_hi_bound);

            let tap_offset = taps_f64.len();
            let mut first_s = None;
            let mut count = 0usize;

            for s in scan_lo..=scan_hi {
                // Exact rational numerator `s * nf - r * of` eliminates subtraction cancellation.
                let num = (s as i128) * (nf as i128) - (r as i128) * (of as i128);
                let Some(w) = params.tap_weight(num) else {
                    continue;
                };
                if first_s.is_none() {
                    first_s = Some(s);
                }
                taps_f64.push(w);
                count += 1;
            }

            let start_s = first_s.unwrap_or(0);
            if count > 0 {
                min_offset = min_offset.min(start_s);
                max_end_offset = max_end_offset.max(start_s + count as isize);
            }
            phase_start.push(start_s);
            phase_tap_offset.push(tap_offset);
            phase_tap_len.push(count);
        }

        if min_offset == isize::MAX {
            min_offset = 0;
            max_end_offset = 0;
        }

        Some(Self {
            of,
            nf,
            phase_start,
            phase_tap_offset,
            phase_tap_len,
            min_offset,
            max_end_offset,
            taps_f64,
        })
    }

    #[inline]
    fn block_base_src(&self, q: usize) -> Result<isize, AudioDspError> {
        q.checked_mul(self.of)
            .and_then(|v| isize::try_from(v).ok())
            .ok_or_else(|| AudioDspError::Internal("resampler source index overflow".to_owned()))
    }

    #[inline]
    fn interior_block_bounds(&self, src_len: usize, out_len: usize) -> (usize, usize, usize) {
        let total_blocks = out_len.div_ceil(self.nf);
        let left_margin = (-self.min_offset).max(0) as usize;
        let q_start = left_margin.div_ceil(self.of).min(total_blocks);

        let q_max_src = if self.max_end_offset <= 0 {
            total_blocks
        } else {
            let right_margin = self.max_end_offset as usize;
            if src_len >= right_margin {
                (src_len - right_margin) / self.of + 1
            } else {
                0
            }
        };
        let q_end = q_max_src
            .min(out_len / self.nf)
            .clamp(q_start, total_blocks);
        (q_start, q_end, total_blocks)
    }

    #[inline]
    fn eval_interior_sample(&self, src: &[f32], base: isize, r: usize) -> f32 {
        let src_start = (base + self.phase_start[r]) as usize;
        let tap_off = self.phase_tap_offset[r];
        let tap_len = self.phase_tap_len[r];
        let src_slice = &src[src_start..src_start + tap_len];
        let tap_slice = &self.taps_f64[tap_off..tap_off + tap_len];
        let mut acc = 0.0_f64;
        for (&x, &w) in src_slice.iter().zip(tap_slice.iter()) {
            acc += f64::from(x) * w;
        }
        acc as f32
    }

    #[inline]
    fn eval_boundary_sample(&self, src: &[f32], src_len: isize, base: isize, r: usize) -> f32 {
        let i_start = base + self.phase_start[r];
        let tap_off = self.phase_tap_offset[r];
        let tap_len = self.phase_tap_len[r];
        let i_end = i_start + tap_len as isize;
        let lo = i_start.max(0);
        let hi = i_end.min(src_len);
        if lo < hi {
            let skip = (lo - i_start) as usize;
            let count = (hi - lo) as usize;
            let src_slice = &src[lo as usize..hi as usize];
            let tap_slice = &self.taps_f64[tap_off + skip..tap_off + skip + count];
            let mut acc = 0.0_f64;
            for (&x, &w) in src_slice.iter().zip(tap_slice.iter()) {
                acc += f64::from(x) * w;
            }
            acc as f32
        } else {
            0.0_f32
        }
    }

    #[inline]
    fn eval_interior_block<T: SampleSlot>(
        &self,
        src: &[f32],
        q: usize,
        out_block: &mut [T],
    ) -> Result<(), AudioDspError> {
        let base = self.block_base_src(q)?;
        for (r, slot) in out_block.iter_mut().enumerate() {
            slot.write_f32(self.eval_interior_sample(src, base, r));
        }
        Ok(())
    }

    #[inline]
    fn eval_boundary_block<T: SampleSlot>(
        &self,
        src: &[f32],
        q: usize,
        out_block: &mut [T],
    ) -> Result<(), AudioDspError> {
        let base = self.block_base_src(q)?;
        let src_len = isize::try_from(src.len())
            .map_err(|_| AudioDspError::Internal("resampler input length overflow".to_owned()))?;
        for (r, slot) in out_block.iter_mut().enumerate() {
            slot.write_f32(self.eval_boundary_sample(src, src_len, base, r));
        }
        Ok(())
    }
}

enum ResamplePlan {
    Polyphase(Arc<PolyphaseKernel>),
    OnTheFly(SincParams),
}

fn plan_for_16k(orig_sr: u32) -> ResamplePlan {
    static CACHE: [OnceLock<Arc<PolyphaseKernel>>; COMMON_SOURCE_RATES.len()] =
        [const { OnceLock::new() }; COMMON_SOURCE_RATES.len()];

    if let Some(idx) = COMMON_SOURCE_RATES.iter().position(|&sr| sr == orig_sr) {
        let kernel = Arc::clone(CACHE[idx].get_or_init(|| {
            let params = SincParams::new(orig_sr, TARGET_SAMPLE_RATE);
            Arc::new(
                PolyphaseKernel::try_build(&params)
                    .expect("common source rate fits polyphase table"),
            )
        }));
        ResamplePlan::Polyphase(kernel)
    } else {
        let params = SincParams::new(orig_sr, TARGET_SAMPLE_RATE);
        match PolyphaseKernel::try_build(&params) {
            Some(kernel) => ResamplePlan::Polyphase(Arc::new(kernel)),
            None => ResamplePlan::OnTheFly(params),
        }
    }
}

fn resample_to_16k_slots<T: SampleSlot>(
    src: &[f32],
    orig_sr: u32,
    dst: &mut [T],
) -> Result<(), AudioDspError> {
    let out_len = dst.len();
    if out_len == 0 {
        return Ok(());
    }
    if orig_sr == TARGET_SAMPLE_RATE {
        T::write_slice(src, dst);
        return Ok(());
    }

    match plan_for_16k(orig_sr) {
        ResamplePlan::Polyphase(kernel) => {
            let (q_start, q_end, total_blocks) = kernel.interior_block_bounds(src.len(), out_len);
            let nf = kernel.nf;

            for q in 0..q_start {
                let start = q * nf;
                let end = (start + nf).min(out_len);
                kernel.eval_boundary_block(src, q, &mut dst[start..end])?;
            }

            let interior_samples = q_end.saturating_sub(q_start) * nf;
            if interior_samples >= PAR_MIN_SAMPLES {
                let blocks_per_chunk = (PAR_TARGET_CHUNK_SAMPLES / nf).max(1);
                let chunk_elems = blocks_per_chunk * nf;
                dst[q_start * nf..q_end * nf]
                    .par_chunks_mut(chunk_elems)
                    .enumerate()
                    .try_for_each(|(chunk_idx, chunk)| {
                        let q0 = q_start + chunk_idx * blocks_per_chunk;
                        for (offset_q, out_block) in chunk.chunks_exact_mut(nf).enumerate() {
                            kernel.eval_interior_block(src, q0 + offset_q, out_block)?;
                        }
                        Ok::<(), AudioDspError>(())
                    })?;
            } else {
                for q in q_start..q_end {
                    let start = q * nf;
                    kernel.eval_interior_block(src, q, &mut dst[start..start + nf])?;
                }
            }

            for q in q_end..total_blocks {
                let start = q * nf;
                let end = (start + nf).min(out_len);
                kernel.eval_boundary_block(src, q, &mut dst[start..end])?;
            }
        }
        ResamplePlan::OnTheFly(params) => {
            if out_len >= PAR_MIN_SAMPLES {
                dst.par_chunks_mut(PAR_TARGET_CHUNK_SAMPLES)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base_k = chunk_idx * PAR_TARGET_CHUNK_SAMPLES;
                        for (offset, slot) in chunk.iter_mut().enumerate() {
                            slot.write_f32(params.eval_sample(src, base_k + offset));
                        }
                    });
            } else {
                for (k, slot) in dst.iter_mut().enumerate() {
                    slot.write_f32(params.eval_sample(src, k));
                }
            }
        }
    }
    Ok(())
}

pub fn resample_to_16k_into(
    src: &[f32],
    orig_sr: u32,
    dst: &mut [f32],
) -> Result<(), AudioDspError> {
    validate_sample_rate(orig_sr)?;
    let out_len = resampled_len(src.len(), orig_sr, TARGET_SAMPLE_RATE);
    if dst.len() != out_len {
        return Err(AudioDspError::OutputBufferMismatch {
            expected: out_len * 4,
            actual: dst.len() * 4,
        });
    }
    resample_to_16k_slots(src, orig_sr, dst)
}

pub fn resample_to_16k_vec(src: &[f32], orig_sr: u32) -> Result<Vec<f32>, AudioDspError> {
    validate_sample_rate(orig_sr)?;
    let out_len = resampled_len(src.len(), orig_sr, TARGET_SAMPLE_RATE);
    let mut out = vec![0.0_f32; out_len];
    resample_to_16k_into(src, orig_sr, &mut out)?;
    Ok(out)
}

pub(crate) fn resample_to_16k_le_bytes_into(
    src: &[f32],
    orig_sr: u32,
    dst_bytes: &mut [u8],
) -> Result<(), AudioDspError> {
    validate_sample_rate(orig_sr)?;
    let expected_bytes = resampled_len(src.len(), orig_sr, TARGET_SAMPLE_RATE) * 4;
    if dst_bytes.len() != expected_bytes {
        return Err(AudioDspError::OutputBufferMismatch {
            expected: expected_bytes,
            actual: dst_bytes.len(),
        });
    }
    let (dst_chunks, _) = dst_bytes.as_chunks_mut::<4>();
    resample_to_16k_slots(src, orig_sr, dst_chunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coprime_high_rate_uses_on_the_fly_and_matches_polyphase_exactness() {
        let coprime = SincParams::new(191_999, TARGET_SAMPLE_RATE);
        assert!(
            !coprime.fits_polyphase_table(),
            "191_999 Hz -> 16 kHz must exceed MAX_POLYPHASE_TAPS and fall back on-the-fly"
        );
        assert!(PolyphaseKernel::try_build(&coprime).is_none());

        // Verify on-the-fly evaluation matches PolyphaseKernel bit-for-bit on 44.1 kHz and 12 kHz.
        for sr in [44_100u32, 12_000] {
            let params = SincParams::new(sr, TARGET_SAMPLE_RATE);
            assert!(params.fits_polyphase_table());
            let sig: Vec<f32> = (0..1_200)
                .map(|i| (2.0 * PI * 440.0 * (i as f64) / f64::from(sr)).sin() as f32)
                .collect();
            let poly = resample_to_16k_vec(&sig, sr).unwrap();
            let on_the_fly: Vec<f32> = (0..poly.len())
                .map(|k| params.eval_sample(&sig, k))
                .collect();
            assert_eq!(
                poly, on_the_fly,
                "on-the-fly fallback must match polyphase kernel bit-for-bit at {sr} Hz"
            );
        }

        // Verify block_base_src catches multiplication and isize overflow cleanly.
        let k = PolyphaseKernel::try_build(&SincParams::new(48_000, TARGET_SAMPLE_RATE)).unwrap();
        assert!(matches!(
            k.block_base_src(usize::MAX),
            Err(AudioDspError::Internal(_))
        ));
    }
}
