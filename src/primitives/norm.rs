//! Normalization, L2 clipping, log length scaling, RoPE, dot/axpy, and softcapped activations.

use half::{bf16, f16};

#[inline]
#[must_use]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 4];
    let (ac, bc) = (a.chunks_exact(4), b.chunks_exact(4));
    for (x, y) in ac.clone().zip(bc.clone()) {
        for i in 0..4 { acc[i] += x[i] * y[i]; }
    }
    let tail: f32 = ac.remainder().iter().zip(bc.remainder()).map(|(&x, &y)| x * y).sum();
    (acc[0] + acc[2]) + (acc[1] + acc[3]) + tail
}

#[inline]
#[must_use]
pub(crate) fn dot_f32_f16(a: &[f32], b: &[f16]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| x * y.to_f32()).sum()
}

#[inline]
pub(crate) fn axpy_f32(dst: &mut [f32], src: &[f32], weight: f32) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src) { *d += weight * s; }
}

#[inline]
pub(crate) fn axpy_f32_f16(dst: &mut [f32], src: &[f16], weight: f32) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src) { *d += weight * s.to_f32(); }
}

#[inline]
#[must_use]
pub(crate) fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) }
}

#[inline] #[must_use] pub(crate) fn silu(x: f32) -> f32 { x * sigmoid(x) }
#[inline] #[must_use] pub(crate) fn softcap(x: f32, beta: f32) -> f32 { beta * (x / beta).tanh() }
#[inline] #[must_use] pub(crate) fn situ(x: f32, beta: f32) -> f32 { softcap(x, beta) * sigmoid(x) }
#[inline] #[must_use] pub(crate) fn bf16_round(x: f32) -> f32 { bf16::from_f32(x).to_f32() }

#[inline]
pub(crate) fn bf16_round_in_place(x: &mut [f32]) {
    for v in x { *v = bf16_round(*v); }
}

#[inline]
pub(crate) fn rms_norm_unweighted_in_place(x: &mut [f32], eps: f32) {
    if x.is_empty() { return; }
    let inv = (dot_f32(x, x) / x.len() as f32 + eps).sqrt().recip();
    for v in x.iter_mut() { *v *= inv; }
}

fn rms_norm_scaled(x: &[f32], weight: &[f32], eps: f32, offset: f32, out: &mut [f32]) -> Result<(), String> {
    if x.len() != weight.len() || x.len() != out.len() {
        return Err(format!("rms_norm length mismatch: x={}, w={}, out={}", x.len(), weight.len(), out.len()));
    }
    if x.is_empty() { return Ok(()); }
    let inv = (dot_f32(x, x) / x.len() as f32 + eps).sqrt().recip();
    for ((dst, &v), &w) in out.iter_mut().zip(x).zip(weight) {
        *dst = (v * inv) * (offset + w);
    }
    Ok(())
}

#[inline]
pub(crate) fn rms_norm_weighted(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), String> {
    rms_norm_scaled(x, weight, eps, 0.0, out)
}

#[inline]
pub(crate) fn rms_norm_unit_offset(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), String> {
    rms_norm_scaled(x, weight, eps, 1.0, out)
}

#[inline]
pub(crate) fn apply_rope_neox_in_place(head: &mut [f32], pos: usize, theta: f32) {
    if theta <= 0.0 || head.len() < 2 { return; }
    let (half, p, inv_dim) = (head.len() / 2, pos as f32, 1.0 / head.len() as f32);
    for i in 0..half {
        let (sin, cos) = (p * theta.powf(-((2 * i) as f32) * inv_dim)).sin_cos();
        let (x0, x1) = (head[i], head[i + half]);
        head[i] = x0 * cos - x1 * sin;
        head[i + half] = x1 * cos + x0 * sin;
    }
}

#[inline]
pub(crate) fn l2_clip_in_place(x: &mut [f32], threshold: f32) {
    let factor = (threshold / (dot_f32(x, x).sqrt() + 1e-6)).min(1.0);
    if factor < 1.0 { for v in x.iter_mut() { *v *= factor; } }
}

#[inline]
pub(crate) fn scaled_l2_clip_in_place(x: &mut [f32], scale: &[f32], threshold: f32) -> Result<(), String> {
    if x.len() != scale.len() {
        return Err(format!("scaled_l2_clip length mismatch: x={}, scale={}", x.len(), scale.len()));
    }
    for (v, &s) in x.iter_mut().zip(scale) { *v *= s; }
    l2_clip_in_place(x, threshold);
    Ok(())
}

#[inline]
#[must_use]
pub(crate) fn log_scale_factor(pos: usize, n_floor: f32, alpha: f32) -> f32 {
    1.0 + alpha * (((pos + 1) as f32 / n_floor).max(1.0)).ln()
}

#[inline]
pub(crate) fn softmax_in_place(x: &mut [f32]) {
    if x.is_empty() { return; }
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() { *v = (*v - max).exp(); sum += *v; }
    let inv = sum.recip();
    for v in x.iter_mut() { *v *= inv; }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_l2_clip_situ_rope_and_log_scale_match_spec() {
        let mut v = [3.0f32, 4.0];
        l2_clip_in_place(&mut v, 2.5);
        assert!((v[0] - 1.5).abs() < 1e-4 && (v[1] - 2.0).abs() < 1e-4);
        let mut short = [0.3f32, 0.4];
        l2_clip_in_place(&mut short, 2.5);
        assert_eq!(short, [0.3, 0.4]);

        let mut out = [0.0f32; 2];
        rms_norm_weighted(&[3.0, 4.0], &[2.0, 0.5], 0.0, &mut out).unwrap();
        let rms = 12.5f32.sqrt();
        assert!((out[0] - 6.0 / rms).abs() < 1e-6 && (out[1] - 2.0 / rms).abs() < 1e-6);

        assert!((softcap(100.0, 4.0) - 4.0).abs() < 1e-6 && (softcap(-1000.0, 25.0) + 25.0).abs() < 1e-6);
        assert!(situ(0.0, 4.0).abs() < 1e-7 && (situ(50.0, 4.0) - 4.0).abs() < 1e-6);
        assert!((log_scale_factor(8191, 8192.0, 0.1) - 1.0).abs() < 1e-7);
        assert!((log_scale_factor(16383, 8192.0, 0.1) - (1.0 + 0.1 * 2.0f32.ln())).abs() < 1e-6);

        let mut h = [1.0f32, 2.0, 3.0, 4.0];
        let norm0 = dot_f32(&h, &h);
        apply_rope_neox_in_place(&mut h, 0, 500_000.0);
        assert_eq!(h, [1.0, 2.0, 3.0, 4.0]);
        apply_rope_neox_in_place(&mut h, 7, 500_000.0);
        assert!((dot_f32(&h, &h) - norm0).abs() < 1e-5);
    }
}
