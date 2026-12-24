//! Model-agnostic quantized matrix storage, CPU quantizers/oracles, and
//! Apple Silicon Metal 4.1 (SIMT + NAX) linear execution primitives.
//!
//! Designed as a reusable primitive layer for any transformer or MoE model
//! (Qwen4, Qwen3.5, Mistral 5, Qwen3-Next, DFlash2, etc.).
//!
//! Supported formats:
//! - Dense 16-bit: `Fp16`, `Bf16`
//! - 8-bit: `Int8Affine` (g64), `Int8Row` (2x-rate INT32 NAX at M>=64),
//!   `MxInt8` (OCP g32 UE8M0), `MxFp8` (OCP E4M3 + g32 UE8M0), `NvFp8` (E4M3 per-row)
//! - 4-bit: `Int4Affine` (g64), `MxInt4` (OCP g32 UE8M0),
//!   `MxFp4` (OCP E2M1 + g32 UE8M0), `NvFp4` (E2M1 + g16 E4M3 + FP32 tensor scale)

use crate::linear::{Linear, all_finite};
use crate::metal_error;
use std::ffi::{c_char, c_void};
use std::ptr::NonNull;

/// Weight quantization format supported by `eMLX`'s modular Metal 4.1 linear kernels.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantFormat {
    /// IEEE 754 binary16 dense weights (16.00 bits/weight).
    Fp16 = 0,
    /// BFloat16 dense weights (16.00 bits/weight).
    Bf16 = 1,
    /// Unsigned 8-bit affine weights with BF16 scale and bias per 64 elements (8.50 bpw).
    Int8Affine = 2,
    /// Signed 8-bit symmetric weights with per-row FP32 scale (8.00 bpw; 120-TOPS INT32 NAX at M>=64).
    Int8Row = 3,
    /// OCP MXINT8: signed 8-bit weights with UE8M0 scale per 32 elements (8.25 bpw; native M5 NAX).
    MxInt8 = 4,
    /// Unsigned 4-bit affine weights with BF16 scale and bias per 64 elements (4.50 bpw).
    Int4Affine = 5,
    /// OCP MXINT4: signed 4-bit weights with UE8M0 scale per 32 elements (4.25 bpw; native M5 NAX).
    MxInt4 = 6,
    /// OCP MXFP8: FP8 E4M3 weights with UE8M0 scale per 32 elements (8.25 bpw; native M5 NAX).
    MxFp8 = 7,
    /// OCP MXFP4: FP4 E2M1 weights with UE8M0 scale per 32 elements (4.25 bpw; native M5 NAX).
    MxFp4 = 8,
    /// NVFP8: FP8 E4M3 weights with per-row FP32 scale (8.00 bpw; native M5 NAX).
    NvFp8 = 9,
/// NVFP4: FP4 E2M1 weights with FP8 E4M3 scale per 16 elements + FP32 tensor scale (4.50 bpw).
    NvFp4 = 10,
    /// Signed 4-bit symmetric weights with per-row FP32 scale (4.00 bpw; 90-TOPS W4A8 INT8xINT4->INT32 NAX).
    Int4Row = 11,
}

/// Dynamic activation quantization policy for Metal 4.1 NAX matmuls.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum ActQuantMode {
    /// Disabled: keep activations in FP16/FP32 (pure W*A16 / W*A32).
    Off = 0,
    /// Automatic (default): use dynamic INT8 activations where hardware NAX is faster (Int8Row/Int4Row at M>=64).
    #[default]
    Auto = 1,
    /// Dynamic per-row INT8 activations (W8A8 120-TOPS / W4A8 90-TOPS INT32 NAX for M>=16).
    Int8 = 2,
    /// Dynamic FP8 E4M3 / MXFP8 activations (W8A8 FP8xFP8 / MXFP8xMXFP8 NAX for M>=16).
    Fp8 = 3,
    /// Dynamic OCP MXFP4 activations (W4A4 MXFP4xMXFP4 NAX for M>=16).
    MxFp4 = 4,
}

impl ActQuantMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "fp16" | "a16" | "disabled" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            "int8" | "i8" | "w8a8" | "w4a8" | "a8" => Ok(Self::Int8),
            "fp8" | "mxfp8" | "nvfp8" => Ok(Self::Fp8),
            "mxfp4" | "fp4" | "w4a4" | "a4" => Ok(Self::MxFp4),
            other => Err(format!(
                "unknown --act-quant mode '{other}' (expected off, auto, int8, fp8, mxfp4)"
            )),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Int8 => "int8",
            Self::Fp8 => "fp8",
            Self::MxFp4 => "mxfp4",
        }
    }
}

/// Dispatch policy for quantized matmul execution.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantDispatch {
    /// Automatically pick SIMT (low-M DRAM-bound) vs Metal 4.1 NAX (medium/high-M).
    Auto = 0,
    /// Force coalesced SIMT LUT/ALU kernels.
    Simt = 1,
    /// Force Metal 4.1 NAX `matmul2d` kernels (fails if Metal 4.1 or shape alignment unavailable).
    Nax = 2,
}

/// 256-byte-aligned single-buffer plane offsets for one quantized weight matrix `[rows, cols]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantLayout {
    pub data_bytes: usize,
    pub scales_offset: usize,
    pub scales_bytes: usize,
    pub biases_offset: usize,
    pub biases_bytes: usize,
    pub total_bytes: usize,
}

impl QuantFormat {
    /// All supported formats in canonical order.
    pub const ALL: [Self; 12] = [
        Self::Fp16,
        Self::Bf16,
        Self::Int8Affine,
        Self::Int8Row,
        Self::MxInt8,
        Self::Int4Affine,
        Self::MxInt4,
        Self::MxFp8,
        Self::MxFp4,
        Self::NvFp8,
        Self::NvFp4,
        Self::Int4Row,
    ];

    /// Parse a human-readable CLI/config format name.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp16" | "f16" => Ok(Self::Fp16),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "int8" | "q8" | "int8-g64" | "int8_affine" | "int8-affine" => Ok(Self::Int8Affine),
            "int8-row" | "int8_row" | "int8-sym" | "i8row" => Ok(Self::Int8Row),
            "mxint8" | "mx-int8" => Ok(Self::MxInt8),
            "int4" | "q4" | "int4-g64" | "int4_affine" | "int4-affine" => Ok(Self::Int4Affine),
            "int4-row" | "int4_row" | "int4-sym" | "i4row" => Ok(Self::Int4Row),
            "mxint4" | "mx-int4" => Ok(Self::MxInt4),
            "mxfp8" | "mx-fp8" => Ok(Self::MxFp8),
            "mxfp4" | "mx-fp4" => Ok(Self::MxFp4),
            "nvfp8" | "nv-fp8" | "fp8" => Ok(Self::NvFp8),
            "nvfp4" | "nv-fp4" => Ok(Self::NvFp4),
            other => Err(format!(
                "unknown quant format '{other}' (expected fp16, bf16, q8/int8, int8-row, mxint8, q4/int4, int4-row, mxint4, mxfp8, mxfp4, nvfp8, nvfp4)"
            )),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Bf16 => "bf16",
            Self::Int8Affine => "int8-g64",
            Self::Int8Row => "int8-row",
            Self::MxInt8 => "mxint8",
            Self::Int4Affine => "int4-g64",
            Self::MxInt4 => "mxint4",
            Self::MxFp8 => "mxfp8",
            Self::MxFp4 => "mxfp4",
            Self::NvFp8 => "nvfp8",
            Self::NvFp4 => "nvfp4",
            Self::Int4Row => "int4-row",
        }
    }

    pub const fn bits_per_weight(self) -> f32 {
        match self {
            Self::Fp16 | Self::Bf16 => 16.0,
            Self::Int8Affine => 8.5,
            Self::Int8Row | Self::NvFp8 => 8.0,
            Self::MxInt8 | Self::MxFp8 => 8.25,
            Self::Int4Affine | Self::NvFp4 => 4.5,
            Self::MxInt4 | Self::MxFp4 => 4.25,
            Self::Int4Row => 4.0,
        }
    }

    pub const fn nominal_bits(self) -> u32 {
        match self {
            Self::Fp16 | Self::Bf16 => 16,
            Self::Int8Affine | Self::Int8Row | Self::MxInt8 | Self::MxFp8 | Self::NvFp8 => 8,
            Self::Int4Affine | Self::Int4Row | Self::MxInt4 | Self::MxFp4 | Self::NvFp4 => 4,
        }
    }

    pub const fn cols_alignment(self) -> usize {
        match self {
            Self::Fp16 | Self::Bf16 | Self::Int8Row | Self::NvFp8 => 16,
            Self::MxInt8 | Self::MxInt4 | Self::MxFp8 | Self::MxFp4 | Self::NvFp4 | Self::Int4Row => 32,
            Self::Int8Affine | Self::Int4Affine => 64,
        }
    }

    /// Whether Metal 4.1 NAX `matmul2d` supports this format directly without threadgroup dequantization.
    pub const fn has_native_nax(self) -> bool {
        !matches!(self, Self::Int8Affine | Self::Int4Affine | Self::NvFp4)
    }

    /// Compute 256-byte-aligned single-buffer layout for `[rows, cols]`.
    pub fn layout(self, rows: usize, cols: usize) -> Result<QuantLayout, String> {
        if rows == 0 || cols == 0 || rows > u32::MAX as usize || cols > u32::MAX as usize {
            return Err(format!("invalid quantized matrix shape [{rows}, {cols}]"));
        }
        let align = self.cols_alignment();
        if !cols.is_multiple_of(align) {
            return Err(format!(
                "{} requires cols ({cols}) to be a multiple of {align}",
                self.name()
            ));
        }
        let (data_bytes, scales_bytes, biases_bytes) = match self {
            Self::Fp16 | Self::Bf16 => (rows * cols * 2, 0, 0),
            Self::Int8Affine => (rows * cols, rows * (cols / 64) * 2, rows * (cols / 64) * 2),
            Self::Int8Row | Self::NvFp8 => (rows * cols, rows * 4, 0),
            Self::MxInt8 | Self::MxFp8 => (rows * cols, rows * (cols / 32), 0),
            Self::Int4Affine => (rows * (cols / 2), rows * (cols / 64) * 2, rows * (cols / 64) * 2),
            Self::MxInt4 | Self::MxFp4 => (rows * (cols / 2), rows * (cols / 32), 0),
            Self::NvFp4 => (rows * (cols / 2), rows * (cols / 16), 0),
            Self::Int4Row => (rows * (cols / 2), rows * 4, 0),
        };
        let scales_offset = align256(data_bytes);
        let biases_offset = scales_offset + if scales_bytes > 0 { align256(scales_bytes) } else { 0 };
        let total_bytes = biases_offset + if biases_bytes > 0 { align256(biases_bytes) } else { 0 };
        Ok(QuantLayout {
            data_bytes,
            scales_offset,
            scales_bytes,
            biases_offset,
            biases_bytes,
            total_bytes,
        })
    }
}

#[inline]
const fn align256(n: usize) -> usize {
    (n + 255) & !255
}

// ============================================================================
// Exact scalar format encoders & decoders (matching Apple M5 Metal 4.1 silicon)
// ============================================================================

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7bff; // clamp to finite max 65504
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x800000) >> (1 - e);
        let rounded = (m + 0x1000 + ((m >> 13) & 1)) >> 13;
        return sign | (rounded as u16);
    }
    let rounded = mant + 0x1000 + ((mant >> 13) & 1);
    if rounded >= 0x800000 {
        let e2 = e + 1;
        if e2 >= 31 {
            return sign | 0x7bff;
        }
        return sign | ((e2 as u16) << 10);
    }
    sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * (2.0_f32).powi(-24);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    let fexp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | fexp | (mant << 13))
}

#[inline]
pub fn f32_to_ue8m0_ceil(scale: f32) -> u8 {
    if scale <= 0.0 || !scale.is_finite() {
        return 1;
    }
    let bits = scale.to_bits();
    let mut e = ((bits >> 23) & 0xff) as i32;
    if (bits & 0x7fffff) != 0 {
        e += 1;
    }
    e.clamp(1, 254) as u8
}

#[inline]
pub fn ue8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        5.877_471_8e-39_f32
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

const FP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[inline]
pub fn fp4_e2m1_to_f32(code: u8) -> f32 {
    FP4_E2M1_LUT[(code & 0x0f) as usize]
}

#[inline]
pub fn f32_to_fp4_e2m1(x: f32) -> u8 {
    let sign = if x < 0.0 { 8u8 } else { 0u8 };
    let a = x.abs();
    let mag = if a < 0.25 {
        0
    } else if a <= 0.75 {
        if a == 0.25 { 0 } else if a == 0.75 { 2 } else { 1 }
    } else if a < 1.25 {
        2
    } else if a <= 1.75 {
        if a == 1.25 { 2 } else if a == 1.75 { 4 } else { 3 }
    } else if a < 2.5 {
        4
    } else if a <= 3.5 {
        if a == 2.5 { 4 } else if a == 3.5 { 6 } else { 5 }
    } else if a < 5.0 {
        6
    } else {
        7
    };
    sign | mag
}

#[inline]
pub fn fp8_e4m3_to_f32(code: u8) -> f32 {
    let s = (code >> 7) & 1;
    let e = ((code >> 3) & 0x0f) as i32;
    let m = (code & 0x07) as f32;
    if e == 15 && (code & 0x07) == 7 {
        return f32::NAN;
    }
    let v = if e == 0 {
        (m / 8.0) * (2.0_f32).powi(-6)
    } else {
        (1.0 + m / 8.0) * (2.0_f32).powi(e - 7)
    };
    if s != 0 { -v } else { v }
}

const FP8_E4M3_POS: [f32; 127] = {
    let mut table = [0.0f32; 127];
    let mut i = 0usize;
    while i < 127 {
        let e = (i >> 3) as i32;
        let m = (i & 7) as f32;
        // Compute 2^p in const context without powi
        let p = if e == 0 { -6 } else { e - 7 };
        let scale = f32::from_bits(((p + 127) as u32) << 23);
        table[i] = if e == 0 { (m * 0.125) * scale } else { (1.0 + m * 0.125) * scale };
        i += 1;
    }
    table
};

#[inline]
pub fn f32_to_fp8_e4m3(x: f32) -> u8 {
    let sign = if x < 0.0 { 0x80u8 } else { 0x00u8 };
    let a = x.abs();
    if a >= 448.0 {
        return sign | 0x7e;
    }
    if a == 0.0 {
        return sign;
    }
    let (mut lo, mut hi) = (0usize, 126usize);
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if FP8_E4M3_POS[mid] < a {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let mut best = lo;
    if lo > 0 {
        let d_lo = (a - FP8_E4M3_POS[lo]).abs();
        let d_prev = (a - FP8_E4M3_POS[lo - 1]).abs();
        if d_prev < d_lo || (d_prev == d_lo && ((lo - 1) & 1) == 0) {
            best = lo - 1;
        }
    }
    sign | (best as u8)
}

// ============================================================================
// QuantMatrix: packed single-buffer quantized weights + exact CPU oracle
// ============================================================================

/// Packed, 256-byte-aligned quantized weight matrix `[rows, cols]` ready for GPU upload.
#[derive(Clone, Debug)]
pub struct QuantMatrix {
    format: QuantFormat,
    rows: usize,
    cols: usize,
    layout: QuantLayout,
    tensor_scale: f32,
    bytes: Vec<u8>,
}

impl QuantMatrix {
    /// Quantize row-major FP32 weights `[rows, cols]` into `format`.
    pub fn from_f32(
        format: QuantFormat,
        rows: usize,
        cols: usize,
        weights: &[f32],
    ) -> Result<Self, String> {
        let layout = format.layout(rows, cols)?;
        if weights.len() != rows * cols {
            return Err(format!(
                "weight length {} != rows*cols ({})",
                weights.len(),
                rows * cols
            ));
        }
        if !all_finite(weights) {
            return Err("quantization weights must be finite".into());
        }
        let mut bytes = vec![0u8; layout.total_bytes];
        let mut tensor_scale = 1.0f32;

        match format {
            QuantFormat::Fp16 => {
                for (i, &w) in weights.iter().enumerate() {
                    bytes[i * 2..i * 2 + 2].copy_from_slice(&f32_to_f16(w).to_le_bytes());
                }
            }
            QuantFormat::Bf16 => {
                for (i, &w) in weights.iter().enumerate() {
                    bytes[i * 2..i * 2 + 2].copy_from_slice(&f32_to_bf16(w).to_le_bytes());
                }
            }
            QuantFormat::Int8Affine => {
                let groups = cols / 64;
                let (data, rest) = bytes.split_at_mut(layout.scales_offset);
                let (scales, biases) = rest.split_at_mut(layout.biases_offset - layout.scales_offset);
                for r in 0..rows {
                    for g in 0..groups {
                        let base = r * cols + g * 64;
                        let slice = &weights[base..base + 64];
                        let mut mn = slice[0];
                        let mut mx = mn;
                        for &v in &slice[1..] {
                            if v < mn { mn = v; }
                            if v > mx { mx = v; }
                        }
                        let sb = f32_to_bf16((mx - mn) / 255.0);
                        let bb = f32_to_bf16(mn);
                        let sf = bf16_to_f32(sb);
                        let bf = bf16_to_f32(bb);
                        let gi = (r * groups + g) * 2;
                        scales[gi..gi + 2].copy_from_slice(&sb.to_le_bytes());
                        biases[gi..gi + 2].copy_from_slice(&bb.to_le_bytes());
                        for j in 0..64 {
                            let q = if sf > 0.0 {
                                ((slice[j] - bf) / sf).round().clamp(0.0, 255.0) as u8
                            } else {
                                0
                            };
                            data[base + j] = q;
                        }
                    }
                }
            }
            QuantFormat::Int8Row => {
                let (data, scales) = bytes.split_at_mut(layout.scales_offset);
                for r in 0..rows {
                    let row = &weights[r * cols..(r + 1) * cols];
                    let amax = row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                    let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                    scales[r * 4..r * 4 + 4].copy_from_slice(&sc.to_le_bytes());
                    let inv = 1.0 / sc;
                    for c in 0..cols {
                        let q = (row[c] * inv).round().clamp(-127.0, 127.0) as i8;
                        data[r * cols + c] = q as u8;
                    }
                }
            }
            QuantFormat::MxInt8 => {
                let groups = cols / 32;
                let (data, scales) = bytes.split_at_mut(layout.scales_offset);
                for r in 0..rows {
                    for g in 0..groups {
                        let base = r * cols + g * 32;
                        let slice = &weights[base..base + 32];
                        let amax = slice.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                        let e = f32_to_ue8m0_ceil(amax / 127.0);
                        let inv = 1.0 / ue8m0_to_f32(e);
                        scales[r * groups + g] = e;
                        for j in 0..32 {
                            let q = (slice[j] * inv).round().clamp(-127.0, 127.0) as i8;
                            data[base + j] = q as u8;
                        }
                    }
                }
            }
            QuantFormat::Int4Affine => {
                let groups = cols / 64;
                let (data, rest) = bytes.split_at_mut(layout.scales_offset);
                let (scales, biases) = rest.split_at_mut(layout.biases_offset - layout.scales_offset);
                for r in 0..rows {
                    for g in 0..groups {
                        let base = r * cols + g * 64;
                        let slice = &weights[base..base + 64];
                        let mut mn = slice[0];
                        let mut mx = mn;
                        for &v in &slice[1..] {
                            if v < mn { mn = v; }
                            if v > mx { mx = v; }
                        }
                        let sb = f32_to_bf16((mx - mn) / 15.0);
                        let bb = f32_to_bf16(mn);
                        let sf = bf16_to_f32(sb);
                        let bf = bf16_to_f32(bb);
                        let gi = (r * groups + g) * 2;
                        scales[gi..gi + 2].copy_from_slice(&sb.to_le_bytes());
                        biases[gi..gi + 2].copy_from_slice(&bb.to_le_bytes());
                        for j in (0..64).step_by(2) {
                            let q0 = if sf > 0.0 {
                                ((slice[j] - bf) / sf).round().clamp(0.0, 15.0) as u8
                            } else {
                                0
                            };
                            let q1 = if sf > 0.0 {
                                ((slice[j + 1] - bf) / sf).round().clamp(0.0, 15.0) as u8
                            } else {
                                0
                            };
                            data[(base + j) >> 1] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
                        }
                    }
                }
            }
            QuantFormat::MxInt4 => {
                let groups = cols / 32;
                let (data, scales) = bytes.split_at_mut(layout.scales_offset);
                for r in 0..rows {
                    for g in 0..groups {
                        let base = r * cols + g * 32;
                        let slice = &weights[base..base + 32];
                        let amax = slice.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                        let e = f32_to_ue8m0_ceil(amax / 7.0);
                        let inv = 1.0 / ue8m0_to_f32(e);
                        scales[r * groups + g] = e;
                        for j in (0..32).step_by(2) {
                            let q0 = (slice[j] * inv).round().clamp(-7.0, 7.0) as i8;
                            let q1 = (slice[j + 1] * inv).round().clamp(-7.0, 7.0) as i8;
                            data[(base + j) >> 1] = ((q0 as u8) & 0x0f) | (((q1 as u8) & 0x0f) << 4);
                        }
                    }
                }
            }
            QuantFormat::MxFp8 => {
                let groups = cols / 32;
                let (data, scales) = bytes.split_at_mut(layout.scales_offset);
                for r in 0..rows {
                    for g in 0..groups {
                        let base = r * cols + g * 32;
                        let slice = &weights[base..base + 32];
                        let amax = slice.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                        let e = f32_to_ue8m0_ceil(amax / 448.0);
                        let inv = 1.0 / ue8m0_to_f32(e);
                        scales[r * groups + g] = e;
                        for j in 0..32 {
                            data[base + j] = f32_to_fp8_e4m3(slice[j] * inv);
                        }
                    }
                }
            }
            QuantFormat::MxFp4 => {
                let groups = cols / 32;
                let (data, scales) = bytes.split_at_mut(layout.scales_offset);
                for r in 0..rows {
                    for g in 0..groups {
                        let base = r * cols + g * 32;
                        let slice = &weights[base..base + 32];
                        let amax = slice.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                        let e = f32_to_ue8m0_ceil(amax / 6.0);
                        let inv = 1.0 / ue8m0_to_f32(e);
                        scales[r * groups + g] = e;
                        for j in (0..32).step_by(2) {
                            let q0 = f32_to_fp4_e2m1(slice[j] * inv);
                            let q1 = f32_to_fp4_e2m1(slice[j + 1] * inv);
                            data[(base + j) >> 1] = q0 | (q1 << 4);
                        }
                    }
                }
            }
            QuantFormat::NvFp8 => {
                let (data, scales) = bytes.split_at_mut(layout.scales_offset);
                for r in 0..rows {
                    let row = &weights[r * cols..(r + 1) * cols];
                    let amax = row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                    let sc = if amax > 0.0 { amax / 448.0 } else { 1.0 };
                    scales[r * 4..r * 4 + 4].copy_from_slice(&sc.to_le_bytes());
                    let inv = 1.0 / sc;
                    for c in 0..cols {
                        data[r * cols + c] = f32_to_fp8_e4m3(row[c] * inv);
                    }
                }
            }
            QuantFormat::NvFp4 => {
                let g_amax = weights.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                tensor_scale = if g_amax > 0.0 { g_amax / (6.0 * 448.0) } else { 1.0 };
                let groups = cols / 16;
                let (data, scales) = bytes.split_at_mut(layout.scales_offset);
                for r in 0..rows {
                    for g in 0..groups {
                        let base = r * cols + g * 16;
                        let slice = &weights[base..base + 16];
                        let amax = slice.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                        let mut sb = f32_to_fp8_e4m3(amax / (6.0 * tensor_scale));
                        if (sb & 0x7f) == 0 {
                            sb = 1; // smallest positive subnormal so 1/eff_sc stays finite
                        }
                        scales[r * groups + g] = sb;
                        let eff_inv = 1.0 / (fp8_e4m3_to_f32(sb) * tensor_scale);
                        for j in (0..16).step_by(2) {
                            let q0 = f32_to_fp4_e2m1(slice[j] * eff_inv);
                            let q1 = f32_to_fp4_e2m1(slice[j + 1] * eff_inv);
                            data[(base + j) >> 1] = q0 | (q1 << 4);
                        }
                    }
                }
            }
            QuantFormat::Int4Row => {
                let (data, scales) = bytes.split_at_mut(layout.scales_offset);
                for r in 0..rows {
                    let row = &weights[r * cols..(r + 1) * cols];
                    let amax = row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                    let sc = if amax > 0.0 { amax / 7.0 } else { 1.0 };
                    scales[r * 4..r * 4 + 4].copy_from_slice(&sc.to_le_bytes());
                    let inv = 1.0 / sc;
                    let base = r * cols;
                    for c in (0..cols).step_by(2) {
                        let q0 = (row[c] * inv).round().clamp(-7.0, 7.0) as i8;
                        let q1 = (row[c + 1] * inv).round().clamp(-7.0, 7.0) as i8;
                        data[(base + c) >> 1] = ((q0 as u8) & 0x0f) | (((q1 as u8) & 0x0f) << 4);
                    }
                }
            }
        }

        Ok(Self { format, rows, cols, layout, tensor_scale, bytes })
    }

    /// Pack native on-disk NVFP4 / MXFP4 / MXFP8 weights & scales directly into our
    /// 256-byte-aligned GPU layout with zero re-quantization.
    pub fn from_raw_planes(
        format: QuantFormat,
        rows: usize,
        cols: usize,
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        tensor_scale: f32,
    ) -> Result<Self, String> {
        let layout = format.layout(rows, cols)?;
        if weight_bytes.len() != layout.data_bytes || scale_bytes.len() != layout.scales_bytes {
            return Err(format!(
                "raw {} plane size mismatch for [{rows}, {cols}]: data={} (want {}), scales={} (want {})",
                format.name(),
                weight_bytes.len(),
                layout.data_bytes,
                scale_bytes.len(),
                layout.scales_bytes
            ));
        }
        if !tensor_scale.is_finite() || tensor_scale <= 0.0 {
            return Err(format!("invalid {} tensor_scale {tensor_scale}", format.name()));
        }
        let mut bytes = vec![0u8; layout.total_bytes];
        bytes[..layout.data_bytes].copy_from_slice(weight_bytes);
        if layout.scales_bytes > 0 {
            bytes[layout.scales_offset..layout.scales_offset + layout.scales_bytes]
                .copy_from_slice(scale_bytes);
        }
        Ok(Self { format, rows, cols, layout, tensor_scale, bytes })
    }

    /// Streaming, multi-threaded zero-spike conversion directly from an mmap'd SafeTensors
    /// projection (BF16/F16/F32 or 2/3/4/8-bit affine) into `format`.
    /// Peak extra host RAM is < 2 MiB even for 671M-parameter `lm_head` tensors!
    pub(crate) fn from_checkpoint_matrix(
        format: QuantFormat,
        rows: usize,
        cols: usize,
        dtype: safetensors::Dtype,
        data: &[u8],
        affine: Option<crate::linear::Affine<'_>>,
    ) -> Result<Self, String> {
        let layout = format.layout(rows, cols)?;
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16)
            .min(rows.max(1));
        let decode_row = |r: usize, dst: &mut [f32]| -> Result<(), String> {
            let row_data = {
                let stride = data.len() / rows;
                &data[r * stride..(r + 1) * stride]
            };
            if let Some(q) = affine {
                let s_stride = q.scales.len() / rows;
                let b_stride = q.biases.len() / rows;
                let s_bytes = &q.scales[r * s_stride..(r + 1) * s_stride];
                let b_bytes = &q.biases[r * b_stride..(r + 1) * b_stride];
                let load_param = |buf: &[u8], g: usize| -> f32 {
                    match q.dtype {
                        safetensors::Dtype::BF16 => {
                            bf16_to_f32(u16::from_le_bytes([buf[2 * g], buf[2 * g + 1]]))
                        }
                        safetensors::Dtype::F16 => {
                            f16_to_f32(u16::from_le_bytes([buf[2 * g], buf[2 * g + 1]]))
                        }
                        safetensors::Dtype::F32 => f32::from_le_bytes([
                            buf[4 * g],
                            buf[4 * g + 1],
                            buf[4 * g + 2],
                            buf[4 * g + 3],
                        ]),
                        _ => f32::NAN,
                    }
                };
                if q.bits == 8 && cols.is_multiple_of(q.group) {
                    for g in 0..(cols / q.group) {
                        let s = load_param(s_bytes, g);
                        let b = load_param(b_bytes, g);
                        let chunk = &row_data[g * q.group..(g + 1) * q.group];
                        let out = &mut dst[g * q.group..(g + 1) * q.group];
                        for (o, &byte) in out.iter_mut().zip(chunk) {
                            *o = (byte as f32) * s + b;
                        }
                    }
                } else if q.bits == 4 && cols.is_multiple_of(q.group) {
                    for g in 0..(cols / q.group) {
                        let s = load_param(s_bytes, g);
                        let b = load_param(b_bytes, g);
                        let chunk = &row_data[g * (q.group / 2)..(g + 1) * (q.group / 2)];
                        let out = &mut dst[g * q.group..(g + 1) * q.group];
                        for (pair, &byte) in out.chunks_exact_mut(2).zip(chunk) {
                            pair[0] = (byte & 0x0f) as f32 * s + b;
                            pair[1] = (byte >> 4) as f32 * s + b;
                        }
                    }
                } else {
                    let mask = (1u16 << q.bits) - 1;
                    for i in 0..cols {
                        let bit = i * q.bits;
                        let pos = bit / 8;
                        let pair = u16::from_le_bytes([
                            row_data[pos],
                            row_data.get(pos + 1).copied().unwrap_or(0),
                        ]);
                        let code = (pair >> (bit % 8)) & mask;
                        let g = i / q.group;
                        dst[i] = (code as f32) * load_param(s_bytes, g) + load_param(b_bytes, g);
                    }
                }
            } else {
                match dtype {
                    safetensors::Dtype::BF16 => {
                        for (o, ch) in dst.iter_mut().zip(row_data.chunks_exact(2)) {
                            *o = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                        }
                    }
                    safetensors::Dtype::F16 => {
                        for (o, ch) in dst.iter_mut().zip(row_data.chunks_exact(2)) {
                            *o = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                        }
                    }
                    safetensors::Dtype::F32 => {
                        for (o, ch) in dst.iter_mut().zip(row_data.chunks_exact(4)) {
                            *o = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                        }
                    }
                    other => return Err(format!("unsupported source weight dtype {other:?}")),
                }
            }
            if !all_finite(dst) {
                return Err("non-finite weight encountered during target quantization".into());
            }
            Ok(())
        };

        // Pass 1 (NVFP4 only): streaming parallel global amax without allocating whole f32 matrix.
        let tensor_scale = if format == QuantFormat::NvFp4 {
            let chunk_rows = rows.div_ceil(n_threads);
            let mut maxes = vec![0.0f32; n_threads];
            std::thread::scope(|s| -> Result<(), String> {
                let mut handles = Vec::with_capacity(n_threads);
                for (tid, slot) in maxes.iter_mut().enumerate() {
                    let r0 = tid * chunk_rows;
                    let r1 = (r0 + chunk_rows).min(rows);
                    if r0 >= r1 {
                        continue;
                    }
                    handles.push(s.spawn(move || -> Result<(), String> {
                        let mut row = vec![0.0f32; cols];
                        let mut local = 0.0f32;
                        for r in r0..r1 {
                            decode_row(r, &mut row)?;
                            for &v in &row {
                                local = local.max(v.abs());
                            }
                        }
                        *slot = local;
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| "quantizer thread panicked")??;
                }
                Ok(())
            })?;
            let g_amax = maxes.into_iter().fold(0.0f32, f32::max);
            if g_amax > 0.0 { g_amax / (6.0 * 448.0) } else { 1.0 }
        } else {
            1.0
        };

        // Pass 2: parallel row-wise quantization directly into the 256B-aligned destination planes.
        let mut bytes = vec![0u8; layout.total_bytes];
        let data_row_bytes = layout.data_bytes / rows;
        let sc_row_bytes = layout.scales_bytes / rows;
        let bi_row_bytes = layout.biases_bytes / rows;
        let chunk_rows = rows.div_ceil(n_threads);
        let (data_plane, rest) = bytes.split_at_mut(layout.scales_offset);
        let (sc_plane, bi_plane) = rest.split_at_mut(layout.biases_offset - layout.scales_offset);
        let data_active = &mut data_plane[..layout.data_bytes];
        let sc_active = &mut sc_plane[..layout.scales_bytes];
        let bi_active = &mut bi_plane[..layout.biases_bytes];

        std::thread::scope(|s| -> Result<(), String> {
            let mut handles = Vec::with_capacity(n_threads);
            let mut d_rem = data_active;
            let mut s_rem = sc_active;
            let mut b_rem = bi_active;
            let mut r0 = 0usize;
            while r0 < rows {
                let take = chunk_rows.min(rows - r0);
                let (d_chunk, d_next) = d_rem.split_at_mut(take * data_row_bytes);
                let (s_chunk, s_next) = s_rem.split_at_mut(take * sc_row_bytes);
                let (b_chunk, b_next) = b_rem.split_at_mut(take * bi_row_bytes);
                d_rem = d_next;
                s_rem = s_next;
                b_rem = b_next;
                let start_r = r0;
                r0 += take;
                handles.push(s.spawn(move || -> Result<(), String> {
                    let mut row = vec![0.0f32; cols];
                    for local_r in 0..take {
                        decode_row(start_r + local_r, &mut row)?;
                        let d_dst = &mut d_chunk[local_r * data_row_bytes..(local_r + 1) * data_row_bytes];
                        let s_dst = &mut s_chunk[local_r * sc_row_bytes..(local_r + 1) * sc_row_bytes];
                        let b_dst = &mut b_chunk[local_r * bi_row_bytes..(local_r + 1) * bi_row_bytes];
                        quantize_row_into(format, &row, tensor_scale, d_dst, s_dst, b_dst);
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().map_err(|_| "quantizer thread panicked")??;
            }
            Ok(())
        })?;

        Ok(Self { format, rows, cols, layout, tensor_scale, bytes })
    }

    /// Quantize row-major BF16 bytes `[rows, cols]` directly into `format`.
    pub fn from_bf16_bytes(
        format: QuantFormat,
        rows: usize,
        cols: usize,
        bf16_bytes: &[u8],
    ) -> Result<Self, String> {
        if bf16_bytes.len() != rows * cols * 2 {
            return Err(format!(
                "BF16 byte length {} != expected {}",
                bf16_bytes.len(),
                rows * cols * 2
            ));
        }
        if format == QuantFormat::Bf16 {
            let layout = format.layout(rows, cols)?;
            let mut bytes = vec![0u8; layout.total_bytes];
            bytes[..bf16_bytes.len()].copy_from_slice(bf16_bytes);
            return Ok(Self { format, rows, cols, layout, tensor_scale: 1.0, bytes });
        }
        let mut weights = Vec::with_capacity(rows * cols);
        for chunk in bf16_bytes.chunks_exact(2) {
            weights.push(bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
        }
        Self::from_f32(format, rows, cols, &weights)
    }

    /// Dequantize back to row-major FP32 `[rows, cols]` (exact mathematical oracle).
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        let b = &self.bytes;
        let sc = &b[self.layout.scales_offset..];
        let bi = &b[self.layout.biases_offset..];
        match self.format {
            QuantFormat::Fp16 => {
                for i in 0..out.len() {
                    out[i] = f16_to_f32(u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]));
                }
            }
            QuantFormat::Bf16 => {
                for i in 0..out.len() {
                    out[i] = bf16_to_f32(u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]));
                }
            }
            QuantFormat::Int8Affine => {
                let groups = self.cols / 64;
                for r in 0..self.rows {
                    for g in 0..groups {
                        let gi = (r * groups + g) * 2;
                        let s = bf16_to_f32(u16::from_le_bytes([sc[gi], sc[gi + 1]]));
                        let bias = bf16_to_f32(u16::from_le_bytes([bi[gi], bi[gi + 1]]));
                        let base = r * self.cols + g * 64;
                        for j in 0..64 {
                            out[base + j] = (b[base + j] as f32) * s + bias;
                        }
                    }
                }
            }
            QuantFormat::Int8Row => {
                for r in 0..self.rows {
                    let s = f32::from_le_bytes(sc[r * 4..r * 4 + 4].try_into().unwrap());
                    for c in 0..self.cols {
                        out[r * self.cols + c] = (b[r * self.cols + c] as i8 as f32) * s;
                    }
                }
            }
            QuantFormat::MxInt8 => {
                let groups = self.cols / 32;
                for r in 0..self.rows {
                    for g in 0..groups {
                        let s = ue8m0_to_f32(sc[r * groups + g]);
                        let base = r * self.cols + g * 32;
                        for j in 0..32 {
                            out[base + j] = (b[base + j] as i8 as f32) * s;
                        }
                    }
                }
            }
            QuantFormat::Int4Affine => {
                let groups = self.cols / 64;
                for r in 0..self.rows {
                    for g in 0..groups {
                        let gi = (r * groups + g) * 2;
                        let s = bf16_to_f32(u16::from_le_bytes([sc[gi], sc[gi + 1]]));
                        let bias = bf16_to_f32(u16::from_le_bytes([bi[gi], bi[gi + 1]]));
                        let base = r * self.cols + g * 64;
                        for j in (0..64).step_by(2) {
                            let pk = b[(base + j) >> 1];
                            out[base + j] = ((pk & 0x0f) as f32) * s + bias;
                            out[base + j + 1] = ((pk >> 4) as f32) * s + bias;
                        }
                    }
                }
            }
            QuantFormat::MxInt4 => {
                let groups = self.cols / 32;
                for r in 0..self.rows {
                    for g in 0..groups {
                        let s = ue8m0_to_f32(sc[r * groups + g]);
                        let base = r * self.cols + g * 32;
                        for j in (0..32).step_by(2) {
                            let pk = b[(base + j) >> 1];
                            let q0 = ((pk & 0x0f) as i8) << 4 >> 4;
                            let q1 = ((pk >> 4) as i8) << 4 >> 4;
                            out[base + j] = (q0 as f32) * s;
                            out[base + j + 1] = (q1 as f32) * s;
                        }
                    }
                }
            }
            QuantFormat::MxFp8 => {
                let groups = self.cols / 32;
                for r in 0..self.rows {
                    for g in 0..groups {
                        let s = ue8m0_to_f32(sc[r * groups + g]);
                        let base = r * self.cols + g * 32;
                        for j in 0..32 {
                            out[base + j] = fp8_e4m3_to_f32(b[base + j]) * s;
                        }
                    }
                }
            }
            QuantFormat::MxFp4 => {
                let groups = self.cols / 32;
                for r in 0..self.rows {
                    for g in 0..groups {
                        let s = ue8m0_to_f32(sc[r * groups + g]);
                        let base = r * self.cols + g * 32;
                        for j in (0..32).step_by(2) {
                            let pk = b[(base + j) >> 1];
                            out[base + j] = fp4_e2m1_to_f32(pk & 0x0f) * s;
                            out[base + j + 1] = fp4_e2m1_to_f32(pk >> 4) * s;
                        }
                    }
                }
            }
            QuantFormat::NvFp8 => {
                for r in 0..self.rows {
                    let s = f32::from_le_bytes(sc[r * 4..r * 4 + 4].try_into().unwrap());
                    for c in 0..self.cols {
                        out[r * self.cols + c] = fp8_e4m3_to_f32(b[r * self.cols + c]) * s;
                    }
                }
            }
            QuantFormat::NvFp4 => {
                let groups = self.cols / 16;
                for r in 0..self.rows {
                    for g in 0..groups {
                        let s = fp8_e4m3_to_f32(sc[r * groups + g]) * self.tensor_scale;
                        let base = r * self.cols + g * 16;
                        for j in (0..16).step_by(2) {
                            let pk = b[(base + j) >> 1];
                            out[base + j] = fp4_e2m1_to_f32(pk & 0x0f) * s;
                            out[base + j + 1] = fp4_e2m1_to_f32(pk >> 4) * s;
                        }
                    }
                }
            }
            QuantFormat::Int4Row => {
                for r in 0..self.rows {
                    let s = f32::from_le_bytes(sc[r * 4..r * 4 + 4].try_into().unwrap());
                    let base = r * self.cols;
                    for c in (0..self.cols).step_by(2) {
                        let pk = b[(base + c) >> 1];
                        let lo = ((pk & 0x0f) as i8) << 4 >> 4;
                        let hi = ((pk >> 4) as i8) << 4 >> 4;
                        out[base + c] = (lo as f32) * s;
                        out[base + c + 1] = (hi as f32) * s;
                    }
                }
            }
        }
        out
    }

    /// Signal-to-quantization-noise ratio (dB) relative to original FP32 weights.
    pub fn sqnr_db(&self, reference: &[f32]) -> f64 {
        let deq = self.dequantize_f32();
        let (mut sig, mut err) = (0.0f64, 0.0f64);
        for (&r, &d) in reference.iter().zip(&deq) {
            let rf = r as f64;
            let df = rf - d as f64;
            sig += rf * rf;
            err += df * df;
        }
        10.0 * (sig / (err + 1e-30)).log10()
    }

    pub const fn format(&self) -> QuantFormat { self.format }
    pub const fn rows(&self) -> usize { self.rows }
    pub const fn cols(&self) -> usize { self.cols }
    pub const fn layout(&self) -> QuantLayout { self.layout }
    pub const fn tensor_scale(&self) -> f32 { self.tensor_scale }
    pub fn as_bytes(&self) -> &[u8] { &self.bytes }
    pub fn into_bytes(self) -> Vec<u8> { self.bytes }
}

/// Quantize one row of FP32 weights into destination data/scale/bias slices.
fn quantize_row_into(
    format: QuantFormat,
    row: &[f32],
    tensor_scale: f32,
    data: &mut [u8],
    scales: &mut [u8],
    biases: &mut [u8],
) {
    let cols = row.len();
    match format {
        QuantFormat::Fp16 => {
            for (i, &w) in row.iter().enumerate() {
                data[i * 2..i * 2 + 2].copy_from_slice(&f32_to_f16(w).to_le_bytes());
            }
        }
        QuantFormat::Bf16 => {
            for (i, &w) in row.iter().enumerate() {
                data[i * 2..i * 2 + 2].copy_from_slice(&f32_to_bf16(w).to_le_bytes());
            }
        }
        QuantFormat::Int8Affine => {
            for g in 0..(cols / 64) {
                let slice = &row[g * 64..(g + 1) * 64];
                let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                for &v in slice {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                let sc_raw = if hi > lo { (hi - lo) / 255.0 } else { 1.0 };
                let sb = f32_to_bf16(sc_raw);
                let bb = f32_to_bf16(lo);
                scales[g * 2..g * 2 + 2].copy_from_slice(&sb.to_le_bytes());
                biases[g * 2..g * 2 + 2].copy_from_slice(&bb.to_le_bytes());
                let sc = bf16_to_f32(sb);
                let bi = bf16_to_f32(bb);
                let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                for j in 0..64 {
                    data[g * 64 + j] = ((slice[j] - bi) * inv).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        QuantFormat::Int8Row => {
            let amax = row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            scales[..4].copy_from_slice(&sc.to_le_bytes());
            let inv = 1.0 / sc;
            for c in 0..cols {
                data[c] = (row[c] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
            }
        }
        QuantFormat::Int4Row => {
            let amax = row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let sc = if amax > 0.0 { amax / 7.0 } else { 1.0 };
            scales[..4].copy_from_slice(&sc.to_le_bytes());
            let inv = 1.0 / sc;
            for c in (0..cols).step_by(2) {
                let q0 = (row[c] * inv).round().clamp(-7.0, 7.0) as i8;
                let q1 = (row[c + 1] * inv).round().clamp(-7.0, 7.0) as i8;
                data[c >> 1] = ((q0 as u8) & 0x0f) | (((q1 as u8) & 0x0f) << 4);
            }
        }
        QuantFormat::MxInt8 => {
            for g in 0..(cols / 32) {
                let slice = &row[g * 32..(g + 1) * 32];
                let amax = slice.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let e = f32_to_ue8m0_ceil(amax / 127.0);
                scales[g] = e;
                let inv = 1.0 / ue8m0_to_f32(e);
                for j in 0..32 {
                    data[g * 32 + j] = (slice[j] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                }
            }
        }
        QuantFormat::Int4Affine => {
            for g in 0..(cols / 64) {
                let slice = &row[g * 64..(g + 1) * 64];
                let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                for &v in slice {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                let sc_raw = if hi > lo { (hi - lo) / 15.0 } else { 1.0 };
                let sb = f32_to_bf16(sc_raw);
                let bb = f32_to_bf16(lo);
                scales[g * 2..g * 2 + 2].copy_from_slice(&sb.to_le_bytes());
                biases[g * 2..g * 2 + 2].copy_from_slice(&bb.to_le_bytes());
                let sc = bf16_to_f32(sb);
                let bi = bf16_to_f32(bb);
                let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                for j in (0..64).step_by(2) {
                    let q0 = ((slice[j] - bi) * inv).round().clamp(0.0, 15.0) as u8;
                    let q1 = ((slice[j + 1] - bi) * inv).round().clamp(0.0, 15.0) as u8;
                    data[(g * 64 + j) >> 1] = q0 | (q1 << 4);
                }
            }
        }
        QuantFormat::MxInt4 => {
            for g in 0..(cols / 32) {
                let slice = &row[g * 32..(g + 1) * 32];
                let amax = slice.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let e = f32_to_ue8m0_ceil(amax / 7.0);
                scales[g] = e;
                let inv = 1.0 / ue8m0_to_f32(e);
                for j in (0..32).step_by(2) {
                    let q0 = (slice[j] * inv).round().clamp(-7.0, 7.0) as i8;
                    let q1 = (slice[j + 1] * inv).round().clamp(-7.0, 7.0) as i8;
                    data[(g * 32 + j) >> 1] = ((q0 as u8) & 0x0f) | (((q1 as u8) & 0x0f) << 4);
                }
            }
        }
        QuantFormat::MxFp8 => {
            for g in 0..(cols / 32) {
                let slice = &row[g * 32..(g + 1) * 32];
                let amax = slice.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let e = f32_to_ue8m0_ceil(amax / 448.0);
                scales[g] = e;
                let inv = 1.0 / ue8m0_to_f32(e);
                for j in 0..32 {
                    data[g * 32 + j] = f32_to_fp8_e4m3(slice[j] * inv);
                }
            }
        }
        QuantFormat::MxFp4 => {
            for g in 0..(cols / 32) {
                let slice = &row[g * 32..(g + 1) * 32];
                let amax = slice.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let e = f32_to_ue8m0_ceil(amax / 6.0);
                scales[g] = e;
                let inv = 1.0 / ue8m0_to_f32(e);
                for j in (0..32).step_by(2) {
                    let q0 = f32_to_fp4_e2m1(slice[j] * inv);
                    let q1 = f32_to_fp4_e2m1(slice[j + 1] * inv);
                    data[(g * 32 + j) >> 1] = q0 | (q1 << 4);
                }
            }
        }
        QuantFormat::NvFp8 => {
            let amax = row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let sc = if amax > 0.0 { amax / 448.0 } else { 1.0 };
            scales[..4].copy_from_slice(&sc.to_le_bytes());
            let inv = 1.0 / sc;
            for c in 0..cols {
                data[c] = f32_to_fp8_e4m3(row[c] * inv);
            }
        }
        QuantFormat::NvFp4 => {
            for g in 0..(cols / 16) {
                let slice = &row[g * 16..(g + 1) * 16];
                let amax = slice.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let mut sb = f32_to_fp8_e4m3(amax / (6.0 * tensor_scale));
                if (sb & 0x7f) == 0 {
                    sb = 1;
                }
                scales[g] = sb;
                let eff_inv = 1.0 / (fp8_e4m3_to_f32(sb) * tensor_scale);
                for j in (0..16).step_by(2) {
                    let q0 = f32_to_fp4_e2m1(slice[j] * eff_inv);
                    let q1 = f32_to_fp4_e2m1(slice[j + 1] * eff_inv);
                    data[(g * 16 + j) >> 1] = q0 | (q1 << 4);
                }
            }
        }
    }
}

pub(crate) unsafe fn emlx_quant_upload_raw(
    linear: *mut c_void,
    bytes: *const u8,
    len: usize,
    error: *mut c_char,
    capacity: usize,
) -> *mut c_void {
    unsafe { emlx_quant_upload(linear, bytes, len, error, capacity) }
}

// ============================================================================
// GPU-resident quantized matrix & model-agnostic QuantEngine
// ============================================================================

unsafe extern "C" {
    fn emlx_quant_has_metal41(linear: *mut c_void) -> bool;
    fn emlx_quant_upload(
        linear: *mut c_void,
        bytes: *const u8,
        len: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn emlx_quant_drop(buf: *mut c_void);
    fn emlx_quant_matmul(
        linear: *mut c_void,
        fmt: u32,
        rows: u32,
        cols: u32,
        inputs: u32,
        tensor_scale: f32,
        x_f32: *const f32,
        w_handle: *mut c_void,
        out_f32: *mut f32,
        force_mode: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_quant_swiglu(
        linear: *mut c_void,
        fmt: u32,
        rows: u32,
        cols: u32,
        inputs: u32,
        ts_g: f32,
        ts_u: f32,
        x_f32: *const f32,
        wg_handle: *mut c_void,
        wu_handle: *mut c_void,
        out_f32: *mut f32,
        io_f16: bool,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_quant_bench_ring(
        linear: *mut c_void,
        fmt: u32,
        rows: u32,
        cols: u32,
        inputs: u32,
        tensor_scale: f32,
        x_f16: u32,
        w_handles: *const *mut c_void,
        ring: u32,
        iters: u32,
        force_mode: u32,
        out_us_per_iter: *mut f64,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
}

/// GPU-resident quantized weight matrix stored in private Metal memory.
pub struct GpuQuantMatrix {
    handle: NonNull<c_void>,
    format: QuantFormat,
    rows: usize,
    cols: usize,
    bytes: usize,
    tensor_scale: f32,
}

impl Drop for GpuQuantMatrix {
    fn drop(&mut self) {
        // SAFETY: unique owner of the retained private MTLBuffer.
        unsafe { emlx_quant_drop(self.handle.as_ptr()) };
    }
}

impl GpuQuantMatrix {
    pub const fn format(&self) -> QuantFormat { self.format }
    pub const fn rows(&self) -> usize { self.rows }
    pub const fn cols(&self) -> usize { self.cols }
    pub const fn gpu_bytes(&self) -> usize { self.bytes }
    pub const fn tensor_scale(&self) -> f32 { self.tensor_scale }
}

/// Standalone, model-agnostic Metal 4.1 quantized linear execution engine.
pub struct QuantEngine {
    linear: Linear,
}

impl QuantEngine {
    pub fn new() -> Result<Self, String> {
        Ok(Self { linear: Linear::new()? })
    }

    /// Configure dynamic activation quantization policy for subsequent matmuls.
    pub fn set_act_quant(&self, mode: ActQuantMode) {
        self.linear.set_act_quant(mode);
    }

    /// True when Metal 4.1 NAX multi-plane `tensor_blockwise` hardware kernels are active.
    pub fn has_metal41(&self) -> bool {
        // SAFETY: `self.linear` owns a valid `EmlxLinear` handle.
        unsafe { emlx_quant_has_metal41(self.linear.handle_ptr()) }
    }

    /// Upload a packed `QuantMatrix` into private GPU memory.
    pub fn upload(&self, matrix: &QuantMatrix) -> Result<GpuQuantMatrix, String> {
        let mut error = [0u8; 4096];
        // SAFETY: `matrix.as_bytes()` stays alive across the synchronous blit upload.
        let handle = unsafe {
            emlx_quant_upload(
                self.linear.handle_ptr(),
                matrix.as_bytes().as_ptr(),
                matrix.as_bytes().len(),
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        let handle = NonNull::new(handle).ok_or_else(|| metal_error(&error))?;
        Ok(GpuQuantMatrix {
            handle,
            format: matrix.format(),
            rows: matrix.rows(),
            cols: matrix.cols(),
            bytes: matrix.as_bytes().len(),
            tensor_scale: matrix.tensor_scale(),
        })
    }

    /// Compute `Y[M, rows] = X[M, cols] @ W[rows, cols]^T` using automatic M-regime SIMT/NAX dispatch.
    pub fn matmul(&self, w: &GpuQuantMatrix, x: &[f32], m: usize) -> Result<Vec<f32>, String> {
        self.matmul_with_dispatch(w, x, m, QuantDispatch::Auto)
    }

    /// Compute `Y[M, rows] = X[M, cols] @ W[rows, cols]^T` with an explicit SIMT/NAX dispatch policy.
    pub fn matmul_with_dispatch(
        &self,
        w: &GpuQuantMatrix,
        x: &[f32],
        m: usize,
        dispatch: QuantDispatch,
    ) -> Result<Vec<f32>, String> {
        if m == 0 || m > u32::MAX as usize {
            return Err(format!("invalid batch size M={m}"));
        }
        if x.len() != m * w.cols {
            return Err(format!("input length {} != M*cols ({})", x.len(), m * w.cols));
        }
        if !all_finite(x) {
            return Err("quantized matmul input must be finite".into());
        }
        let mut out = vec![0.0f32; m * w.rows];
        let mut error = [0u8; 4096];
        // SAFETY: buffer sizes are validated above and stay alive through synchronous completion.
        let ok = unsafe {
            emlx_quant_matmul(
                self.linear.handle_ptr(),
                w.format as u32,
                w.rows as u32,
                w.cols as u32,
                m as u32,
                w.tensor_scale,
                x.as_ptr(),
                w.handle.as_ptr(),
                out.as_mut_ptr(),
                dispatch as u32,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if !ok {
            return Err(metal_error(&error));
        }
        if !all_finite(&out) {
            return Err("quantized matmul produced non-finite output".into());
        }
        Ok(out)
    }

    /// Compute fused SwiGLU `Y[M, rows] = silu(X @ Wg^T) * (X @ Wu^T)` for MX/NV/Int8Row formats.
    pub fn swiglu(
        &self,
        wg: &GpuQuantMatrix,
        wu: &GpuQuantMatrix,
        x: &[f32],
        m: usize,
        io_f16: bool,
    ) -> Result<Vec<f32>, String> {
        if wg.format != wu.format || wg.rows != wu.rows || wg.cols != wu.cols {
            return Err("SwiGLU gate and up matrices must share format and shape".into());
        }
        if m == 0 || m > u32::MAX as usize || x.len() != m * wg.cols || !all_finite(x) {
            return Err("invalid SwiGLU input dimensions or non-finite values".into());
        }
        let mut out = vec![0.0f32; m * wg.rows];
        let mut error = [0u8; 4096];
        let ok = unsafe {
            emlx_quant_swiglu(
                self.linear.handle_ptr(),
                wg.format as u32,
                wg.rows as u32,
                wg.cols as u32,
                m as u32,
                wg.tensor_scale,
                wu.tensor_scale,
                x.as_ptr(),
                wg.handle.as_ptr(),
                wu.handle.as_ptr(),
                out.as_mut_ptr(),
                io_f16,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if !ok {
            return Err(metal_error(&error));
        }
        if !all_finite(&out) {
            return Err("quantized SwiGLU produced non-finite output".into());
        }
        Ok(out)
    }

    /// Benchmark pure GPU matmul latency (µs/iter) cycling over `ring` distinct resident matrices.
    pub fn bench_ring(
        &self,
        matrices: &[GpuQuantMatrix],
        m: usize,
        x_f16: bool,
        iters: usize,
        dispatch: QuantDispatch,
    ) -> Result<f64, String> {
        let first = matrices.first().ok_or("bench_ring requires at least one matrix")?;
        if matrices.iter().any(|w| w.format != first.format || w.rows != first.rows || w.cols != first.cols) {
            return Err("bench_ring matrices must share format and shape".into());
        }
        let ptrs: Vec<*mut c_void> = matrices.iter().map(|w| w.handle.as_ptr()).collect();
        let mut us = 0.0f64;
        let mut error = [0u8; 4096];
        // SAFETY: `ptrs` holds valid retained MTLBuffer handles for the duration of the synchronous call.
        let ok = unsafe {
            emlx_quant_bench_ring(
                self.linear.handle_ptr(),
                first.format as u32,
                first.rows as u32,
                first.cols as u32,
                m as u32,
                first.tensor_scale,
                u32::from(x_f16),
                ptrs.as_ptr(),
                ptrs.len() as u32,
                iters as u32,
                dispatch as u32,
                &mut us,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if !ok {
            return Err(metal_error(&error));
        }
        Ok(us)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic_data(len: usize, seed: u64, scale: f32, outliers: bool) -> Vec<f32> {
        let mut state = seed;
        let mut next_u32 = || -> u32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            // Irwin-Hall approximate Gaussian in [-3, 3]
            let mut sum = 0.0f32;
            for _ in 0..6 {
                sum += (next_u32() as f32) / (u32::MAX as f32) - 0.5;
            }
            let mut v = sum * scale;
            if outliers && (i % 257 == 0) {
                v *= 5.0;
            }
            out.push(v);
        }
        out
    }

    fn cpu_matmul(x: &[f32], w_deq: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for i in 0..k {
                    acc += (x[r * k + i] as f64) * (w_deq[c * k + i] as f64);
                }
                out[r * n + c] = acc as f32;
            }
        }
        out
    }

    fn rel_rmse(a: &[f32], b: &[f32]) -> f64 {
        let (mut se, mut sr) = (0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            let d = (x as f64) - (y as f64);
            se += d * d;
            sr += (y as f64) * (y as f64);
        }
        (se / (sr + 1e-30)).sqrt()
    }

    #[test]
    fn all_formats_match_cpu_oracle_across_simt_and_metal41_nax() {
        let engine = QuantEngine::new().unwrap();
        let (rows, cols) = (96, 256); // non-multiple-of-64 N + 256-aligned K (tests edge tiles too!)
        let w_f32 = deterministic_data(rows * cols, 0x11223344, 0.04, true);
        let x64 = deterministic_data(64 * cols, 0x55667788, 0.5, false);

        for fmt in QuantFormat::ALL {
            let qm = QuantMatrix::from_f32(fmt, rows, cols, &w_f32).unwrap();
            let w_deq = qm.dequantize_f32();
            let gpu = engine.upload(&qm).unwrap();

            // 1. SIMT M=1 and M=4
            for &m in &[1usize, 4] {
                let x = &x64[..m * cols];
                let ref_y = cpu_matmul(x, &w_deq, m, rows, cols);
                let got_y = engine.matmul_with_dispatch(&gpu, x, m, QuantDispatch::Simt).unwrap();
                let err = rel_rmse(&got_y, &ref_y);
                assert!(err < 0.005, "{fmt:?} SIMT M={m} rel_rmse={err:.5}");
            }

            // 2. Auto dispatch at M=16 and M=64 (exercises Metal 4.1 NAX on macOS 27+ / M5+!)
            for &m in &[16usize, 64] {
                let x = &x64[..m * cols];
                let ref_y = cpu_matmul(x, &w_deq, m, rows, cols);
                let got_y = engine.matmul(&gpu, x, m).unwrap();
                let err = rel_rmse(&got_y, &ref_y);
                // Int8Row & Int4Row at M=64 use 120-TOPS INT8xINT8 / 90-TOPS INT8xINT4 -> INT32 NAX
                let tol = if matches!(fmt, QuantFormat::Int8Row | QuantFormat::Int4Row)
                    && m >= 64
                    && engine.has_metal41()
                {
                    0.04
                } else {
                    0.005
                };
                assert!(err < tol, "{fmt:?} Auto M={m} rel_rmse={err:.5} (tol={tol})");
            }
        }
    }

    #[test]
    fn multiplane_nax_verified_on_llm_k2048_and_k4096_shapes() {
        let engine = QuantEngine::new().unwrap();
        if !engine.has_metal41() {
            return;
        }
        // Explicitly test both K=2048 (DFlash2/Qwen4 hidden) and K=4096 with forced Metal 4.1 NAX!
        for &cols in &[2048usize, 4096usize] {
            let rows = 128;
            let m = 16;
            let w_f32 = deterministic_data(rows * cols, 0x99887766 + cols as u64, 0.04, true);
            let x = deterministic_data(m * cols, 0x44332211 + cols as u64, 0.5, false);
            for fmt in [
                QuantFormat::MxFp4,
                QuantFormat::MxFp8,
                QuantFormat::MxInt4,
                QuantFormat::MxInt8,
                QuantFormat::NvFp8,
                QuantFormat::NvFp4,
                QuantFormat::Int4Affine,
                QuantFormat::Int8Row,
            ] {
                let qm = QuantMatrix::from_f32(fmt, rows, cols, &w_f32).unwrap();
                let w_deq = qm.dequantize_f32();
                let gpu = engine.upload(&qm).unwrap();
                let ref_y = cpu_matmul(&x, &w_deq, m, rows, cols);
                let got_y = engine.matmul_with_dispatch(&gpu, &x, m, QuantDispatch::Nax).unwrap();
                let err = rel_rmse(&got_y, &ref_y);
                assert!(err < 0.005, "{fmt:?} NAX K={cols} rel_rmse={err:.5}");
            }
        }
        // Explicitly verify Split-K NAX (small N, wide K, M=8) across ALL 11 formats!
        let (rows_sk, cols_sk, m_sk) = (512, 2048, 8);
        let w_sk = deterministic_data(rows_sk * cols_sk, 0xaaaa1111, 0.04, true);
        let x_sk = deterministic_data(m_sk * cols_sk, 0xbbbb2222, 0.5, false);
        for fmt in QuantFormat::ALL {
            let qm = QuantMatrix::from_f32(fmt, rows_sk, cols_sk, &w_sk).unwrap();
            let gpu = engine.upload(&qm).unwrap();
            let ref_y = cpu_matmul(&x_sk, &qm.dequantize_f32(), m_sk, rows_sk, cols_sk);
            let got_y = engine.matmul_with_dispatch(&gpu, &x_sk, m_sk, QuantDispatch::Nax).unwrap();
            let err = rel_rmse(&got_y, &ref_y);
            assert!(err < 0.005, "{fmt:?} Split-K NAX M=8 rel_rmse={err:.5}");
        }

        // Explicitly verify Metal 4.1 Hardware NAX Fused SwiGLU (rows=1024, cols=2048, M=8).
        let (sw_n, sw_k, sw_m) = (1024, 2048, 8);
        let wg_f32 = deterministic_data(sw_n * sw_k, 0xcccc3333, 0.04, true);
        let wu_f32 = deterministic_data(sw_n * sw_k, 0xdddd4444, 0.04, true);
        let x_sw = deterministic_data(sw_m * sw_k, 0xeeee5555, 0.4, false);
        for fmt in [
            QuantFormat::Fp16,
            QuantFormat::MxFp4,
            QuantFormat::MxInt4,
            QuantFormat::MxFp8,
            QuantFormat::MxInt8,
            QuantFormat::NvFp8,
            QuantFormat::Int8Row,
        ] {
            let qg = QuantMatrix::from_f32(fmt, sw_n, sw_k, &wg_f32).unwrap();
            let qu = QuantMatrix::from_f32(fmt, sw_n, sw_k, &wu_f32).unwrap();
            let gg = engine.upload(&qg).unwrap();
            let gu = engine.upload(&qu).unwrap();
            let ref_g = cpu_matmul(&x_sw, &qg.dequantize_f32(), sw_m, sw_n, sw_k);
            let ref_u = cpu_matmul(&x_sw, &qu.dequantize_f32(), sw_m, sw_n, sw_k);
            let ref_y: Vec<f32> = ref_g
                .iter()
                .zip(&ref_u)
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let got_y = engine.swiglu(&gg, &gu, &x_sw, sw_m, true).unwrap();
            let err = rel_rmse(&got_y, &ref_y);
            assert!(err < 0.006, "{fmt:?} NAX Fused SwiGLU M=8 rel_rmse={err:.5}");
        }

        // Also explicitly verify 120-TOPS INT8xINT8->INT32, 90-TOPS INT8xINT4->INT32 (W4A8),
        // FP8xFP8 / MXFP8xMXFP8 (W8A8), and MXFP4xMXFP4 (W4A4) activation-quantized NAX kernels!
        let (rows, cols, m) = (128, 2048, 64);
        let w_f32 = deterministic_data(rows * cols, 0x77778888, 0.04, true);
        let x = deterministic_data(m * cols, 0x33334444, 0.5, false);

        engine.set_act_quant(ActQuantMode::Int8);
        for (fmt, tol) in [(QuantFormat::Int8Row, 0.04), (QuantFormat::Int4Row, 0.04)] {
            let qm = QuantMatrix::from_f32(fmt, rows, cols, &w_f32).unwrap();
            let gpu = engine.upload(&qm).unwrap();
            let ref_y = cpu_matmul(&x, &qm.dequantize_f32(), m, rows, cols);
            let got_y = engine.matmul_with_dispatch(&gpu, &x, m, QuantDispatch::Nax).unwrap();
            let err = rel_rmse(&got_y, &ref_y);
            assert!(err < tol, "{fmt:?} W*A8 INT32 NAX M=64 rel_rmse={err:.5}");
        }

        engine.set_act_quant(ActQuantMode::Fp8);
        for fmt in [QuantFormat::NvFp8, QuantFormat::MxFp8] {
            let qm = QuantMatrix::from_f32(fmt, rows, cols, &w_f32).unwrap();
            let gpu = engine.upload(&qm).unwrap();
            let ref_y = cpu_matmul(&x, &qm.dequantize_f32(), m, rows, cols);
            let got_y = engine.matmul_with_dispatch(&gpu, &x, m, QuantDispatch::Nax).unwrap();
            let err = rel_rmse(&got_y, &ref_y);
            assert!(err < 0.06, "{fmt:?} W8A8 FP8 NAX M=64 rel_rmse={err:.5}");
        }

        engine.set_act_quant(ActQuantMode::MxFp4);
        {
            let qm = QuantMatrix::from_f32(QuantFormat::MxFp4, rows, cols, &w_f32).unwrap();
            let gpu = engine.upload(&qm).unwrap();
            let ref_y = cpu_matmul(&x, &qm.dequantize_f32(), m, rows, cols);
            let got_y = engine.matmul_with_dispatch(&gpu, &x, m, QuantDispatch::Nax).unwrap();
            let err = rel_rmse(&got_y, &ref_y);
            assert!(err < 0.28, "MxFp4 W4A4 NAX M=64 rel_rmse={err:.5}");
        }
        engine.set_act_quant(ActQuantMode::Auto);

        // Explicitly verify 4-row/SIMD 16-elem/lane quant_simt_q512 across ALL 12 formats (M=1 and M=4)!
        let (q_rows, q_cols) = (1024, 512);
        let w_q = deterministic_data(q_rows * q_cols, 0x55667788, 0.04, true);
        let x_q4 = deterministic_data(4 * q_cols, 0x11223344, 0.5, false);
        for fmt in QuantFormat::ALL {
            let qm = QuantMatrix::from_f32(fmt, q_rows, q_cols, &w_q).unwrap();
            let w_deq = qm.dequantize_f32();
            let gpu = engine.upload(&qm).unwrap();
            for m_test in [1usize, 4usize] {
                let ref_y = cpu_matmul(&x_q4[..m_test * q_cols], &w_deq, m_test, q_rows, q_cols);
                let got_y = engine
                    .matmul_with_dispatch(&gpu, &x_q4[..m_test * q_cols], m_test, QuantDispatch::Simt)
                    .unwrap();
                let err = rel_rmse(&got_y, &ref_y);
                assert!(err < 0.005, "{fmt:?} quant_simt_q512 M={m_test} rel_rmse={err:.5}");
            }
        }

        // Explicitly verify BM=128, BN=64, BK=32 hybrid NAX (NVFP4, Int4Affine, Int8Affine) at M=128!
        let (h_rows, h_cols, h_m) = (128, 512, 128);
        let w_h = deterministic_data(h_rows * h_cols, 0xdeadbeef, 0.04, true);
        let x_h = deterministic_data(h_m * h_cols, 0xcafebabe, 0.5, false);
        for fmt in [QuantFormat::NvFp4, QuantFormat::Int4Affine, QuantFormat::Int8Affine] {
            let qm = QuantMatrix::from_f32(fmt, h_rows, h_cols, &w_h).unwrap();
            let gpu = engine.upload(&qm).unwrap();
            let ref_y = cpu_matmul(&x_h, &qm.dequantize_f32(), h_m, h_rows, h_cols);
            let got_y = engine.matmul_with_dispatch(&gpu, &x_h, h_m, QuantDispatch::Nax).unwrap();
            let err = rel_rmse(&got_y, &ref_y);
            assert!(err < 0.005, "{fmt:?} hybrid NAX 128x64 M=128 rel_rmse={err:.5}");
        }
    }

    #[test]
    fn sqnr_ordering_matches_quantization_theory() {
        let w = deterministic_data(128 * 512, 0xabcdef01, 0.04, true);
        let sqnr = |fmt| QuantMatrix::from_f32(fmt, 128, 512, &w).unwrap().sqnr_db(&w);
        assert!(sqnr(QuantFormat::Fp16) > 65.0);
        assert!(sqnr(QuantFormat::Bf16) > 50.0);
        assert!(sqnr(QuantFormat::Int8Affine) > sqnr(QuantFormat::MxInt8));
        assert!(sqnr(QuantFormat::MxInt8) > sqnr(QuantFormat::MxFp8));
        assert!(sqnr(QuantFormat::NvFp4) > sqnr(QuantFormat::MxFp4));
        assert!(sqnr(QuantFormat::Int4Affine) > sqnr(QuantFormat::MxFp4));
        assert!(sqnr(QuantFormat::MxFp4) > sqnr(QuantFormat::MxInt4));
    }

    #[test]
    fn swiglu_all_formats_match_cpu_oracle() {
        let engine = QuantEngine::new().unwrap();
        let (rows, cols, m) = (256, 256, 5);
        let wg_f32 = deterministic_data(rows * cols, 0x10101010, 0.1, true);
        let wu_f32 = deterministic_data(rows * cols, 0x20202020, 0.1, true);
        let x = deterministic_data(m * cols, 0x30303030, 0.5, false);
        for fmt in [
            QuantFormat::Fp16,
            QuantFormat::Bf16,
            QuantFormat::MxInt4,
            QuantFormat::MxFp4,
            QuantFormat::NvFp4,
            QuantFormat::MxInt8,
            QuantFormat::MxFp8,
            QuantFormat::NvFp8,
            QuantFormat::Int8Row,
        ] {
            let qg = QuantMatrix::from_f32(fmt, rows, cols, &wg_f32).unwrap();
            let qu = QuantMatrix::from_f32(fmt, rows, cols, &wu_f32).unwrap();
            let gg = engine.upload(&qg).unwrap();
            let gu = engine.upload(&qu).unwrap();
            let ref_g = cpu_matmul(&x, &qg.dequantize_f32(), m, rows, cols);
            let ref_u = cpu_matmul(&x, &qu.dequantize_f32(), m, rows, cols);
            let ref_y: Vec<f32> = ref_g
                .iter()
                .zip(&ref_u)
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            for io_f16 in [false, true] {
                let got_y = engine.swiglu(&gg, &gu, &x, m, io_f16).unwrap();
                let err = rel_rmse(&got_y, &ref_y);
                assert!(err < 0.005, "{fmt:?} swiglu io_f16={io_f16} rel_rmse={err:.5}");
            }
        }
    }

    #[test]
    fn bf16_large_q512_and_k4_match_cpu_oracle() {
        let engine = QuantEngine::new().unwrap();
        for &(rows, cols, m) in &[(2048usize, 4096usize, 1usize), (512, 4096, 1), (1024, 2048, 4)] {
            let w_f32 = deterministic_data(rows * cols, 0x77665544 + rows as u64, 0.04, true);
            let x = deterministic_data(m * cols, 0x33221100 + rows as u64, 0.5, false);
            let qm = QuantMatrix::from_f32(QuantFormat::Bf16, rows, cols, &w_f32).unwrap();
            let w_deq = qm.dequantize_f32();
            let gpu = engine.upload(&qm).unwrap();
            let ref_y = cpu_matmul(&x, &w_deq, m, rows, cols);
            let got_y = engine.matmul(&gpu, &x, m).unwrap();
            let err = rel_rmse(&got_y, &ref_y);
            assert!(err < 0.005, "Bf16 ({rows}x{cols}, M={m}) rel_rmse={err:.5}");
        }
    }

    #[test]
    fn quant_simt_q512_handles_large_outlier_activations_without_nan() {
        let engine = QuantEngine::new().unwrap();
        let (rows, cols) = (1024usize, 1024usize);
        let w = deterministic_data(rows * cols, 0x11223344, 0.25, true);
        let mut x4 = deterministic_data(4 * cols, 0x55667788, 1.0, false);
        // Inject realistic transformer activation outliers (>65504 / 6) that previously
        // overflowed half4 dot(wa, xa) to +-Inf -> NaN in quant_simt_quads512_impl.
        for m in 0..4 {
            x4[m * cols] = 15_000.0;
            x4[m * cols + 1] = -15_000.0;
            x4[m * cols + 2] = 12_000.0;
            x4[m * cols + 3] = -12_000.0;
        }
        for fmt in [
            QuantFormat::MxFp4,
            QuantFormat::NvFp4,
            QuantFormat::MxInt4,
            QuantFormat::Int4Row,
            QuantFormat::Int4Affine,
        ] {
            let qm = QuantMatrix::from_f32(fmt, rows, cols, &w).unwrap();
            let w_deq = qm.dequantize_f32();
            let gpu = engine.upload(&qm).unwrap();
            for m_test in [1usize, 4usize] {
                let ref_y = cpu_matmul(&x4[..m_test * cols], &w_deq, m_test, rows, cols);
                let got_y = engine
                    .matmul_with_dispatch(&gpu, &x4[..m_test * cols], m_test, QuantDispatch::Simt)
                    .unwrap();
                assert!(
                    got_y.iter().all(|v| v.is_finite()),
                    "{fmt:?} M={m_test} produced non-finite output on outlier activations"
                );
                let err = rel_rmse(&got_y, &ref_y);
                assert!(err < 1e-3, "{fmt:?} M={m_test} outlier rel_rmse={err:.6}");
            }
        }
    }

    #[test]
    fn sgmm_32x64_and_q512_k2304_match_cpu_oracle() {
        let engine = QuantEngine::new().unwrap();
        // K=2304 (K % 512 == 256) exercises q512 256-col tail at M=1,4 and SGMM 32x64 at M=16,45.
        let (rows, cols) = (1024usize, 2304usize);
        let w = deterministic_data(rows * cols, 0x31415926, 0.04, true);
        let x45 = deterministic_data(45 * cols, 0x27182818, 0.5, false);
        for fmt in QuantFormat::ALL {
            let qm = QuantMatrix::from_f32(fmt, rows, cols, &w).unwrap();
            let w_deq = qm.dequantize_f32();
            let gpu = engine.upload(&qm).unwrap();
            for &(m, mode) in &[(1, QuantDispatch::Simt), (4, QuantDispatch::Simt), (16, QuantDispatch::Auto), (45, QuantDispatch::Auto)] {
                let x = &x45[..m * cols];
                let ref_y = cpu_matmul(x, &w_deq, m, rows, cols);
                let got_y = engine.matmul_with_dispatch(&gpu, x, m, mode).unwrap();
                let err = rel_rmse(&got_y, &ref_y);
                assert!(err < 0.005, "{fmt:?} {mode:?} M={m} K={cols} rel_rmse={err:.5}");
            }
        }
        // Non-multiple-of-64 N (rows=540) + partial M-tile (M=45) verifies SGMM edge guards.
        let (erows, ecols) = (540usize, 512usize);
        let ew = deterministic_data(erows * ecols, 0x77778888, 0.04, false);
        let ex = deterministic_data(45 * ecols, 0x9999aaaa, 0.5, false);
        for fmt in [QuantFormat::MxFp4, QuantFormat::NvFp4, QuantFormat::MxFp8, QuantFormat::Bf16] {
            let qm = QuantMatrix::from_f32(fmt, erows, ecols, &ew).unwrap();
            let gpu = engine.upload(&qm).unwrap();
            let ref_y = cpu_matmul(&ex, &qm.dequantize_f32(), 45, erows, ecols);
            let got_y = engine.matmul(&gpu, &ex, 45).unwrap();
            let err = rel_rmse(&got_y, &ref_y);
            assert!(err < 0.005, "{fmt:?} SGMM edge N={erows} M=45 rel_rmse={err:.5}");
        }
    }

    #[test]
    fn rejects_invalid_shapes_and_nonfinite_inputs() {
        let engine = QuantEngine::new().unwrap();
        assert!(QuantFormat::parse("bogus").is_err());
        assert!(QuantMatrix::from_f32(QuantFormat::MxFp4, 4, 24, &vec![0.0; 96]).is_err());
        assert!(QuantMatrix::from_f32(QuantFormat::Fp16, 4, 16, &vec![f32::NAN; 64]).is_err());
        let qm = QuantMatrix::from_f32(QuantFormat::MxFp4, 4, 64, &vec![0.1; 256]).unwrap();
        let gpu = engine.upload(&qm).unwrap();
        assert!(engine.matmul(&gpu, &vec![f32::INFINITY; 64], 1).is_err());
        assert!(engine.matmul(&gpu, &vec![0.0; 32], 1).is_err());
    }
}
