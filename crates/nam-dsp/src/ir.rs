//! Zero-latency hybrid direct-FIR + uniform partitioned overlap-add (UPOLA) FFT cabinet IR convolver.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use hound::SampleFormat;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Partition block size (`B = 128` samples -> `2.67 ms` @ 48 kHz; first partition is direct FIR for 0 latency).
pub const IR_PARTITION_SIZE: usize = 128;

/// FFT length (`2 * B`).
pub const IR_FFT_SIZE: usize = IR_PARTITION_SIZE * 2;

/// Complex spectrum bin count (`B + 1`).
pub const IR_SPEC_LEN: usize = IR_PARTITION_SIZE + 1;

/// Maximum IR duration capped at 1.0 second @ 48 kHz (`48,000` samples = 375 partitions).
pub const MAX_IR_SAMPLES: usize = 48_000;

#[derive(Debug, Error)]
pub enum IrError {
    #[error("failed to read WAV IR {path}: {source}")]
    WavOpen {
        path: PathBuf,
        #[source]
        source: hound::Error,
    },
    #[error("invalid or empty WAV IR {0}")]
    EmptyIr(PathBuf),
    #[error("invalid FFT plan: {0}")]
    Fft(String),
}

/// Immutable summary metadata for a loaded cabinet IR.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IrSummary {
    pub path: PathBuf,
    pub sample_rate: u32,
    pub host_sample_rate: u32,
    pub sample_rate_mismatch: bool,
    pub channels: u16,
    pub len_samples: usize,
    pub duration_ms: f32,
    pub energy_gain_db: f32,
}

/// Pre-allocated zero-latency cabinet IR convolver.
///
/// Splits the impulse response `h[0..L]` into:
/// - Direct-FIR head `h[0..B]` (`B = 128` samples) evaluated sample-by-sample at 0 samples latency.
/// - Uniform partitioned FFT tail (`p = 1..P-1`, length `FFT_SIZE = 2*B`) evaluated once every `B`
///   input samples with all scratch, delay-line, and overlap buffers pre-allocated upfront.
pub struct CabinetIr {
    summary: IrSummary,
    head_ir: [f32; IR_PARTITION_SIZE],
    head_history: [f32; IR_PARTITION_SIZE],
    head_pos: usize,

    num_tail_partitions: usize,
    /// Pre-scaled (`1 / FFT_SIZE`) tail IR spectra packed contiguously: `num_tail_partitions * IR_SPEC_LEN`.
    tail_ir_spectra: Vec<Complex<f32>>,
    /// Circular Frequency-Domain Delay Line (FDL): `num_tail_partitions * IR_SPEC_LEN`.
    fdl: Vec<Complex<f32>>,
    fdl_head: usize,

    input_block: [f32; IR_PARTITION_SIZE],
    block_pos: usize,
    tail_out: [f32; IR_PARTITION_SIZE],
    tail_overlap: [f32; IR_PARTITION_SIZE],

    fft_time: Vec<f32>,
    accum_spec: Vec<Complex<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
}

impl std::fmt::Debug for CabinetIr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CabinetIr")
            .field("summary", &self.summary)
            .field("num_tail_partitions", &self.num_tail_partitions)
            .finish()
    }
}

impl CabinetIr {
    /// Loads a `.wav` impulse response from disk off the audio thread.
    pub fn from_wav_file(path: &Path, host_sample_rate: u32) -> Result<Self, IrError> {
        let mut reader = hound::WavReader::open(path).map_err(|source| IrError::WavOpen {
            path: path.to_path_buf(),
            source,
        })?;
        let spec = reader.spec();
        let channels = spec.channels.max(1);
        let raw_samples: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
            (SampleFormat::Float, _) => {
                let mut out = Vec::new();
                for s in reader.samples::<f32>() {
                    let v = s.map_err(|source| IrError::WavOpen {
                        path: path.to_path_buf(),
                        source,
                    })?;
                    out.push(if v.is_finite() { v } else { 0.0 });
                }
                out
            }
            (SampleFormat::Int, bits) => {
                let scale = integer_norm_scale(bits);
                let mut out = Vec::new();
                for s in reader.samples::<i32>() {
                    let v = s.map_err(|source| IrError::WavOpen {
                        path: path.to_path_buf(),
                        source,
                    })?;
                    out.push((v as f32) * scale);
                }
                out
            }
        };

        let ch_usize = usize::from(channels);
        let mut mono = Vec::with_capacity((raw_samples.len() / ch_usize).min(MAX_IR_SAMPLES));
        for frame in raw_samples.chunks_exact(ch_usize) {
            let sum: f32 = frame.iter().copied().sum();
            mono.push(sum / (channels as f32));
            if mono.len() >= MAX_IR_SAMPLES {
                break;
            }
        }

        if mono.is_empty() {
            return Err(IrError::EmptyIr(path.to_path_buf()));
        }

        // Cap peak-normalized commercial WAV IRs to 0.5 L2 energy (-6 dB cab headroom)
        // so resonant V30/G12 mid-peaks stay unclipped under -18 dB NAM loudness matching.
        const TARGET_WAV_IR_L2_CEILING: f64 = 0.5;
        let energy: f64 = mono.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        let l2 = libm::sqrt(energy);
        let scale = if l2 > 1.0e-6 {
            (TARGET_WAV_IR_L2_CEILING / l2).min(1.0) as f32
        } else {
            1.0
        };
        if scale < 1.0 {
            for s in &mut mono {
                *s *= scale;
            }
        }
        let energy_gain_db = (20.0 * libm::log10(f64::from(scale.max(1.0e-12)))) as f32;

        let summary = IrSummary {
            path: path.to_path_buf(),
            sample_rate: spec.sample_rate,
            host_sample_rate,
            sample_rate_mismatch: spec.sample_rate != host_sample_rate,
            channels,
            len_samples: mono.len(),
            duration_ms: (mono.len() as f32) * 1000.0 / (spec.sample_rate.max(1) as f32),
            energy_gain_db,
        };
        Self::from_samples(&mono, summary)
    }

    /// Constructs a pre-allocated zero-latency convolver from mono IR samples.
    pub fn from_samples(samples: &[f32], summary: IrSummary) -> Result<Self, IrError> {
        let len = samples.len().min(MAX_IR_SAMPLES);
        let ir = &samples[..len];

        let mut head_ir = [0.0_f32; IR_PARTITION_SIZE];
        let head_copy = len.min(IR_PARTITION_SIZE);
        for (dst, &src) in head_ir[..head_copy].iter_mut().zip(&ir[..head_copy]) {
            *dst = if src.is_finite() { src } else { 0.0 };
        }

        let total_partitions = len.div_ceil(IR_PARTITION_SIZE).max(1);
        let num_tail_partitions = total_partitions.saturating_sub(1);

        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(IR_FFT_SIZE);
        let c2r = planner.plan_fft_inverse(IR_FFT_SIZE);

        let inv_scale = 1.0 / (IR_FFT_SIZE as f32);
        let mut tail_ir_spectra =
            vec![Complex::new(0.0_f32, 0.0_f32); num_tail_partitions * IR_SPEC_LEN];
        let mut fft_time = vec![0.0_f32; IR_FFT_SIZE];
        let mut fft_freq = vec![Complex::new(0.0_f32, 0.0_f32); IR_SPEC_LEN];
        let scratch_len = r2c.get_scratch_len().max(c2r.get_scratch_len());
        let mut fft_scratch = vec![Complex::new(0.0_f32, 0.0_f32); scratch_len];

        for j in 0..num_tail_partitions {
            let start = (j + 1) * IR_PARTITION_SIZE;
            let end = (start + IR_PARTITION_SIZE).min(len);
            fft_time.fill(0.0);
            for (dst, &src) in fft_time[..(end - start)].iter_mut().zip(&ir[start..end]) {
                *dst = if src.is_finite() { src } else { 0.0 };
            }
            r2c.process_with_scratch(&mut fft_time, &mut fft_freq, &mut fft_scratch)
                .map_err(|e| IrError::Fft(e.to_string()))?;

            let dst_slice = &mut tail_ir_spectra[j * IR_SPEC_LEN..(j + 1) * IR_SPEC_LEN];
            for (dst, &val) in dst_slice.iter_mut().zip(&fft_freq) {
                *dst = val * inv_scale;
            }
        }

        fft_time.fill(0.0);
        fft_freq.fill(Complex::new(0.0, 0.0));
        fft_scratch.fill(Complex::new(0.0, 0.0));

        Ok(Self {
            summary,
            head_ir,
            head_history: [0.0; IR_PARTITION_SIZE],
            head_pos: 0,
            num_tail_partitions,
            tail_ir_spectra,
            fdl: vec![Complex::new(0.0_f32, 0.0_f32); num_tail_partitions * IR_SPEC_LEN],
            fdl_head: 0,
            input_block: [0.0; IR_PARTITION_SIZE],
            block_pos: 0,
            tail_out: [0.0; IR_PARTITION_SIZE],
            tail_overlap: [0.0; IR_PARTITION_SIZE],
            fft_time,
            accum_spec: vec![Complex::new(0.0_f32, 0.0_f32); IR_SPEC_LEN],
            fft_scratch,
            r2c,
            c2r,
        })
    }

    #[must_use]
    pub const fn summary(&self) -> &IrSummary {
        &self.summary
    }

    pub fn reset(&mut self) {
        self.head_history.fill(0.0);
        self.head_pos = 0;
        self.fdl.fill(Complex::new(0.0, 0.0));
        self.fdl_head = 0;
        self.input_block.fill(0.0);
        self.block_pos = 0;
        self.tail_out.fill(0.0);
        self.tail_overlap.fill(0.0);
    }

    /// Convolves `samples` in place with zero algorithmic latency and zero allocations.
    #[inline]
    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        for s in samples.iter_mut() {
            let x = if s.is_finite() { *s } else { 0.0 };

            // 1. Direct FIR over first B = 128 samples (0-latency causal head).
            self.head_history[self.head_pos] = x;
            let mut y = 0.0_f32;
            let split = self.head_pos + 1;
            // Newest part: head_history[0..=head_pos] reversed -> delays 0..=head_pos
            let mut idx = self.head_pos;
            for &h in &self.head_ir[..split] {
                y += h * self.head_history[idx];
                idx = idx.saturating_sub(1);
            }
            // Wrapped part: head_history[head_pos+1..B] reversed -> delays head_pos+1..B
            if split < IR_PARTITION_SIZE {
                let mut rev = IR_PARTITION_SIZE - 1;
                for &h in &self.head_ir[split..IR_PARTITION_SIZE] {
                    y += h * self.head_history[rev];
                    rev = rev.saturating_sub(1);
                }
            }
            self.head_pos = (self.head_pos + 1) % IR_PARTITION_SIZE;

            // 2. Tail partitions (delayed by >= B samples, pre-computed per B samples).
            if self.num_tail_partitions > 0 {
                y += self.tail_out[self.block_pos];
                self.input_block[self.block_pos] = x;
                self.block_pos += 1;
                if self.block_pos >= IR_PARTITION_SIZE {
                    self.flush_tail_block();
                    self.block_pos = 0;
                }
            }

            *s = if y.is_finite() { y } else { 0.0 };
        }
    }

    #[inline]
    fn flush_tail_block(&mut self) {
        let count = self.num_tail_partitions;
        if count == 0 {
            return;
        }

        self.fft_time[..IR_PARTITION_SIZE].copy_from_slice(&self.input_block);
        self.fft_time[IR_PARTITION_SIZE..].fill(0.0);

        let fdl_start = self.fdl_head * IR_SPEC_LEN;
        let fdl_slot = &mut self.fdl[fdl_start..fdl_start + IR_SPEC_LEN];
        let _ = self
            .r2c
            .process_with_scratch(&mut self.fft_time, fdl_slot, &mut self.fft_scratch);

        self.accum_spec.fill(Complex::new(0.0, 0.0));
        for j in 0..count {
            let slot_idx = fdl_ring_slot(self.fdl_head, count, j);
            let x_spec = &self.fdl[slot_idx * IR_SPEC_LEN..(slot_idx + 1) * IR_SPEC_LEN];
            let h_spec = &self.tail_ir_spectra[j * IR_SPEC_LEN..(j + 1) * IR_SPEC_LEN];
            for ((acc, &xs), &hs) in self
                .accum_spec
                .iter_mut()
                .zip(x_spec.iter())
                .zip(h_spec.iter())
            {
                *acc += xs * hs;
            }
        }

        // Enforce purely real DC & Nyquist bins so realfft C2R never trips InputValues.
        self.accum_spec[0].im = 0.0;
        self.accum_spec[IR_PARTITION_SIZE].im = 0.0;

        let _ = self.c2r.process_with_scratch(
            &mut self.accum_spec,
            &mut self.fft_time,
            &mut self.fft_scratch,
        );

        for (i, dst) in self.tail_out.iter_mut().enumerate() {
            *dst = self.fft_time[i] + self.tail_overlap[i];
        }
        self.tail_overlap
            .copy_from_slice(&self.fft_time[IR_PARTITION_SIZE..IR_FFT_SIZE]);

        self.fdl_head = (self.fdl_head + 1) % count;
    }
}

/// Computes bounded circular FDL ring slot index for partition offset `j < count`.
#[inline]
#[must_use]
pub const fn fdl_ring_slot(head: usize, count: usize, j: usize) -> usize {
    if count == 0 {
        return 0;
    }
    let h = head % count;
    let jj = j % count;
    (h + count - jj) % count
}

fn integer_norm_scale(bits_per_sample: u16) -> f32 {
    match bits_per_sample {
        8 => 1.0 / 128.0,
        16 => 1.0 / 32_768.0,
        24 => 1.0 / 8_388_608.0,
        _ => 1.0 / 2_147_483_648.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct_convolve(x: &[f32], h: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0_f32; x.len()];
        for n in 0..x.len() {
            let mut acc = 0.0_f32;
            let max_k = h.len().min(n + 1);
            for k in 0..max_k {
                acc += h[k] * x[n - k];
            }
            y[n] = acc;
        }
        y
    }

    fn dummy_summary(len_samples: usize) -> IrSummary {
        IrSummary {
            path: PathBuf::from("synthetic.wav"),
            sample_rate: 48_000,
            host_sample_rate: 48_000,
            sample_rate_mismatch: false,
            channels: 1,
            len_samples,
            duration_ms: (len_samples as f32) * 1000.0 / 48_000.0,
            energy_gain_db: 0.0,
        }
    }

    #[test]
    fn reproduces_exact_multi_partition_impulse_response_across_block_sizes() {
        let len = 600;
        let ir: Vec<f32> = (0..len)
            .map(|i| (((i as f32) * 0.13).sin()) * (-0.005 * (i as f32)).exp())
            .collect();

        for chunk_size in [1_usize, 17, 64, 128, 257] {
            let mut convolver =
                CabinetIr::from_samples(&ir, dummy_summary(len)).expect("build convolver");
            let mut out = vec![0.0_f32; len + 64];
            out[0] = 1.0;

            for chunk in out.chunks_mut(chunk_size) {
                convolver.process_in_place(chunk);
            }

            for (i, &got) in out[..len].iter().enumerate() {
                let err = (got - ir[i]).abs();
                assert!(
                    err < 1e-4,
                    "chunk_size={chunk_size} idx={i}: expected {}, got {got} (err={err})",
                    ir[i]
                );
            }
            for (i, &tail) in out[len..].iter().enumerate() {
                assert!(tail.abs() < 1e-5, "tail idx={i}: got {tail}");
            }
        }
    }

    #[test]
    fn matches_direct_convolution_on_continuous_signal() {
        let ir_len = 513;
        let ir: Vec<f32> = (0..ir_len)
            .map(|i| (((i as f32) * 0.21).cos()) * (-0.004 * (i as f32)).exp())
            .collect();
        let signal: Vec<f32> = (0..1024)
            .map(|i| 0.5 * ((i as f32) * 0.07).sin() + 0.3 * ((i as f32) * 0.31).cos())
            .collect();
        let expected = direct_convolve(&signal, &ir);

        let mut convolver =
            CabinetIr::from_samples(&ir, dummy_summary(ir_len)).expect("build convolver");
        let mut actual = signal;
        for chunk in actual.chunks_mut(73) {
            convolver.process_in_place(chunk);
        }

        for (i, (&e, &a)) in expected.iter().zip(&actual).enumerate() {
            let err = (e - a).abs();
            assert!(err < 1e-3, "sample {i}: expected {e}, got {a}");
        }
    }
}
