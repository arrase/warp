use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

use rayon::prelude::*;
use realfft::{RealFftPlanner, RealToComplex};

use crate::AudioDspError;
use crate::profile::{
    MEL_BINS, MEL_FFT_LENGTH, MEL_FLOOR, MEL_FRAME_LENGTH, MEL_HOP_LENGTH, MEL_PAD_LEFT,
    TARGET_SAMPLE_RATE, mel128_frame_count,
};

const FFT_BINS: usize = MEL_FFT_LENGTH / 2 + 1; // 257
// Empirical Gate C crossover: >= 64 frames (~0.65 s @ 16 kHz) gains 1.48x-3.84x on MediaPool.
const PAR_CHUNK_FRAMES: usize = 64;

struct SparseMelBin {
    start_bin: usize,
    weights: Vec<f64>,
}

/// Locked Gate C winner: `realfft` f64 R2C (SSE+AVX) + sparse linear-Hz HTK Mel bank
/// + MediaPool Rayon frame-striping (bit-exact, 4.768e-7 worst error vs Gemma4AudioFeatureExtractor).
struct MelAssets {
    hann_f32: [f32; MEL_FRAME_LENGTH],
    sparse_bank: Vec<SparseMelBin>,
    r2c_f64: Arc<dyn RealToComplex<f64>>,
}

fn mel_assets() -> &'static MelAssets {
    static ASSETS: OnceLock<MelAssets> = OnceLock::new();
    ASSETS.get_or_init(|| {
        // Periodic Hann window matching transformers.audio_utils.window_function(320, "hann", periodic=True) as f32.
        let mut hann_f32 = [0.0_f32; MEL_FRAME_LENGTH];
        for (n, slot) in hann_f32.iter_mut().enumerate() {
            *slot = (0.5_f64 - 0.5_f64 * (2.0 * PI * (n as f64) / (MEL_FRAME_LENGTH as f64)).cos())
                as f32;
        }

        // Linear-Hz HTK Mel filterbank (128 bins in 0..8000 Hz, norm=None, triangularize_in_mel_space=False).
        let max_freq = f64::from(TARGET_SAMPLE_RATE) * 0.5;
        let mel_min = hertz_to_mel_htk(0.0);
        let mel_max = hertz_to_mel_htk(max_freq);

        let mut filter_freqs = [0.0_f64; MEL_BINS + 2];
        for (i, slot) in filter_freqs.iter_mut().enumerate() {
            let mel = mel_min + (mel_max - mel_min) * (i as f64) / ((MEL_BINS + 1) as f64);
            *slot = mel_to_hertz_htk(mel);
        }

        let mut fft_freqs = [0.0_f64; FFT_BINS];
        for (k, slot) in fft_freqs.iter_mut().enumerate() {
            *slot = (k as f64) * max_freq / ((FFT_BINS - 1) as f64);
        }

        let mut sparse_bank = Vec::with_capacity(MEL_BINS);
        for m in 0..MEL_BINS {
            let f_left = filter_freqs[m];
            let f_center = filter_freqs[m + 1];
            let f_right = filter_freqs[m + 2];
            let d_left = f_center - f_left;
            let d_right = f_right - f_center;

            let mut first_nz = None;
            let mut weights = Vec::new();
            for (k, &freq) in fft_freqs.iter().enumerate() {
                let down = (freq - f_left) / d_left;
                let up = (f_right - freq) / d_right;
                let w = down.min(up).max(0.0);
                if w > 0.0 {
                    if first_nz.is_none() {
                        first_nz = Some(k);
                    }
                    weights.push(w);
                }
            }

            sparse_bank.push(SparseMelBin {
                start_bin: first_nz.unwrap_or(0),
                weights,
            });
        }

        let mut r2c_planner_f64 = RealFftPlanner::<f64>::new();
        let r2c_f64 = r2c_planner_f64.plan_fft_forward(MEL_FFT_LENGTH);

        MelAssets {
            hann_f32,
            sparse_bank,
            r2c_f64,
        }
    })
}

#[inline]
fn hertz_to_mel_htk(freq: f64) -> f64 {
    2595.0 * (1.0 + freq / 700.0).log10()
}

#[inline]
fn mel_to_hertz_htk(mel: f64) -> f64 {
    700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
}

#[inline]
fn fill_windowed_frame_f64(
    samples_16k: &[f32],
    frame_idx: usize,
    hann_f32: &[f32; MEL_FRAME_LENGTH],
    fft_in: &mut [f64],
) {
    if frame_idx == 0 {
        fft_in[..MEL_PAD_LEFT].fill(0.0);
        let src = &samples_16k[..MEL_FRAME_LENGTH - MEL_PAD_LEFT];
        for ((dst, &x), &w) in fft_in[MEL_PAD_LEFT..MEL_FRAME_LENGTH]
            .iter_mut()
            .zip(src.iter())
            .zip(hann_f32[MEL_PAD_LEFT..].iter())
        {
            *dst = f64::from(x * w);
        }
    } else {
        let src_start = (frame_idx - 1) * MEL_HOP_LENGTH;
        let src = &samples_16k[src_start..src_start + MEL_FRAME_LENGTH];
        for ((dst, &x), &w) in fft_in[..MEL_FRAME_LENGTH]
            .iter_mut()
            .zip(src.iter())
            .zip(hann_f32.iter())
        {
            *dst = f64::from(x * w);
        }
    }
    fft_in[MEL_FRAME_LENGTH..MEL_FFT_LENGTH].fill(0.0);
}

struct FrameScratch {
    fft_in: Vec<f64>,
    spectrum: Vec<realfft::num_complex::Complex<f64>>,
    scratch: Vec<realfft::num_complex::Complex<f64>>,
    magnitudes: [f64; FFT_BINS],
}

impl FrameScratch {
    fn new(assets: &MelAssets) -> Self {
        Self {
            fft_in: assets.r2c_f64.make_input_vec(),
            spectrum: assets.r2c_f64.make_output_vec(),
            scratch: assets.r2c_f64.make_scratch_vec(),
            magnitudes: [0.0_f64; FFT_BINS],
        }
    }

    #[inline]
    fn compute_magnitudes(
        &mut self,
        assets: &MelAssets,
        samples_16k: &[f32],
        frame_idx: usize,
    ) -> Result<(), AudioDspError> {
        fill_windowed_frame_f64(samples_16k, frame_idx, &assets.hann_f32, &mut self.fft_in);
        assets
            .r2c_f64
            .process_with_scratch(&mut self.fft_in, &mut self.spectrum, &mut self.scratch)
            .map_err(|err| AudioDspError::Internal(format!("realfft f64 failed: {err}")))?;
        for (mag, c) in self.magnitudes.iter_mut().zip(self.spectrum.iter()) {
            *mag = (c.re * c.re + c.im * c.im).sqrt();
        }
        Ok(())
    }
}

trait SampleSlot: Send {
    fn write_f32(&mut self, value: f32);
}

impl SampleSlot for f32 {
    #[inline]
    fn write_f32(&mut self, value: f32) {
        *self = value;
    }
}

impl SampleSlot for [u8; 4] {
    #[inline]
    fn write_f32(&mut self, value: f32) {
        *self = value.to_le_bytes();
    }
}

#[inline]
fn project_sparse_mel<T: SampleSlot>(
    magnitudes: &[f64; FFT_BINS],
    sparse_bank: &[SparseMelBin],
    dst_row: &mut [T],
) {
    for (bin, slot) in sparse_bank.iter().zip(dst_row.iter_mut()) {
        let mut energy = 0.0_f64;
        if !bin.weights.is_empty() {
            let mag_slice = &magnitudes[bin.start_bin..bin.start_bin + bin.weights.len()];
            for (&m, &w) in mag_slice.iter().zip(bin.weights.iter()) {
                energy += m * w;
            }
        }
        slot.write_f32((energy + MEL_FLOOR).ln() as f32);
    }
}

fn require_mel128_frames(samples_16k: &[f32]) -> Result<usize, AudioDspError> {
    let num_frames = mel128_frame_count(samples_16k.len());
    if num_frames == 0 {
        return Err(AudioDspError::AudioTooShort {
            samples_16k: samples_16k.len(),
            min_samples_16k: MEL_PAD_LEFT + 1,
        });
    }
    Ok(num_frames)
}

fn extract_mel128_slots<T: SampleSlot>(
    samples_16k: &[f32],
    num_frames: usize,
    dst: &mut [T],
) -> Result<(), AudioDspError> {
    let assets = mel_assets();
    if num_frames >= PAR_CHUNK_FRAMES {
        dst.par_chunks_mut(PAR_CHUNK_FRAMES * MEL_BINS)
            .enumerate()
            .try_for_each_init(
                || FrameScratch::new(assets),
                |st, (chunk_idx, chunk)| {
                    let base_frame = chunk_idx * PAR_CHUNK_FRAMES;
                    for (local_idx, dst_row) in chunk.chunks_exact_mut(MEL_BINS).enumerate() {
                        st.compute_magnitudes(assets, samples_16k, base_frame + local_idx)?;
                        project_sparse_mel(&st.magnitudes, &assets.sparse_bank, dst_row);
                    }
                    Ok::<(), AudioDspError>(())
                },
            )?;
    } else {
        let mut st = FrameScratch::new(assets);
        for (frame_idx, dst_row) in dst.chunks_exact_mut(MEL_BINS).enumerate() {
            st.compute_magnitudes(assets, samples_16k, frame_idx)?;
            project_sparse_mel(&st.magnitudes, &assets.sparse_bank, dst_row);
        }
    }
    Ok(())
}

pub fn extract_mel128_into(
    samples_16k: &[f32],
    dst_f32: &mut [f32],
) -> Result<usize, AudioDspError> {
    let num_frames = require_mel128_frames(samples_16k)?;
    let expected = num_frames * MEL_BINS;
    if dst_f32.len() != expected {
        return Err(AudioDspError::OutputBufferMismatch {
            expected: expected * 4,
            actual: dst_f32.len() * 4,
        });
    }
    extract_mel128_slots(samples_16k, num_frames, dst_f32)?;
    Ok(num_frames)
}

pub fn extract_mel128_vec(samples_16k: &[f32]) -> Result<(usize, Vec<f32>), AudioDspError> {
    let num_frames = require_mel128_frames(samples_16k)?;
    let mut out = vec![0.0_f32; num_frames * MEL_BINS];
    extract_mel128_into(samples_16k, &mut out)?;
    Ok((num_frames, out))
}

pub(crate) fn extract_mel128_le_bytes_into(
    samples_16k: &[f32],
    dst_bytes: &mut [u8],
) -> Result<usize, AudioDspError> {
    let num_frames = require_mel128_frames(samples_16k)?;
    let expected_bytes = num_frames * MEL_BINS * 4;
    if dst_bytes.len() != expected_bytes {
        return Err(AudioDspError::OutputBufferMismatch {
            expected: expected_bytes,
            actual: dst_bytes.len(),
        });
    }
    let (dst_chunks, _) = dst_bytes.as_chunks_mut::<4>();
    extract_mel128_slots(samples_16k, num_frames, dst_chunks)?;
    Ok(num_frames)
}
