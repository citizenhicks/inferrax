//! Block Attention Residuals (AttnRes) and low-rank cross-pass message gates.

use crate::primitives::norm::{axpy_f32, dot_f32, rms_norm_unweighted_in_place, softmax_in_place};

#[derive(Default)]
pub(crate) struct AttnResScratch { normed: Vec<f32>, scores: Vec<f32> }

pub(crate) fn block_attn_res_into(
    blocks: &[Vec<f32>], partial: &[f32], queries: &[f32],
    num_queries: usize, eps: f32, scratch: &mut AttnResScratch, out: &mut [f32],
) -> Result<(), String> {
    let d = partial.len();
    if d == 0 || num_queries == 0 || queries.len() != num_queries * d || out.len() != num_queries * d {
        return Err(format!("block_attn_res mismatch: d={d}, nq={num_queries}, q={}, out={}", queries.len(), out.len()));
    }
    let n_src = blocks.len() + 1;
    scratch.normed.resize(n_src * d, 0.0);
    for (s, src) in blocks.iter().map(Vec::as_slice).chain(std::iter::once(partial)).enumerate() {
        if src.len() != d { return Err(format!("block_attn_res width {} != {d}", src.len())); }
        let dst = &mut scratch.normed[s * d..(s + 1) * d];
        dst.copy_from_slice(src);
        rms_norm_unweighted_in_place(dst, eps);
    }
    let inv_sqrt_d = (d as f32).sqrt().recip();
    scratch.scores.resize(n_src, 0.0);
    out.fill(0.0);
    for q_idx in 0..num_queries {
        let q = &queries[q_idx * d..(q_idx + 1) * d];
        for s in 0..n_src { scratch.scores[s] = dot_f32(q, &scratch.normed[s * d..(s + 1) * d]) * inv_sqrt_d; }
        softmax_in_place(&mut scratch.scores[..n_src]);
        let dst = &mut out[q_idx * d..(q_idx + 1) * d];
        for s in 0..n_src { axpy_f32(dst, &scratch.normed[s * d..(s + 1) * d], scratch.scores[s]); }
    }
    Ok(())
}

#[inline]
pub(crate) fn build_message_gate_input(hidden: &[f32], message: &[f32], eps: f32, dst: &mut Vec<f32>) -> Result<(), String> {
    let d = hidden.len();
    if message.len() != d { return Err(format!("message gate width mismatch: hidden={d}, message={}", message.len())); }
    dst.resize(2 * d, 0.0);
    dst[..d].copy_from_slice(hidden);
    rms_norm_unweighted_in_place(&mut dst[..d], eps);
    dst[d..].copy_from_slice(message);
    rms_norm_unweighted_in_place(&mut dst[d..], eps);
    Ok(())
}

#[inline]
pub(crate) fn mix_message_gate_into(hidden: &[f32], message: &[f32], forget: &[f32], gain: &[f32], out: &mut [f32]) -> Result<(), String> {
    let d = hidden.len();
    if message.len() != d || forget.len() != d || gain.len() != d || out.len() != d {
        return Err(format!("message gate mix length mismatch (expected {d})"));
    }
    for i in 0..d { out[i] = (1.0 - forget[i].tanh()) * hidden[i] + gain[i].tanh() * message[i]; }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_attn_res_and_message_gate_match_spec() {
        let (b0, p) = (vec![1.0f32, 0.0, 0.0, 0.0], vec![0.0f32, 1.0, 0.0, 0.0]);
        let queries = [10.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (mut sc, mut out) = (AttnResScratch::default(), vec![0.0; 12]);
        block_attn_res_into(&[b0], &p, &queries, 3, 1e-6, &mut sc, &mut out).unwrap();
        assert!(out[0] > 1.99 && out[1] < 0.01 && out[5] > 1.99 && out[4] < 0.01 && (out[8] - out[9]).abs() < 1e-6);

        let (h, m) = ([1.5f32, -2.0, 0.25, 4.0], [-3.0f32, 1.0, 5.0, -0.5]);
        let (mut cat, mut mixed) = (Vec::new(), [0.0f32; 4]);
        build_message_gate_input(&h, &m, 1e-6, &mut cat).unwrap();
        assert_eq!(cat.len(), 8);
        mix_message_gate_into(&h, &m, &[0.0; 4], &[0.0; 4], &mut mixed).unwrap();
        assert_eq!(mixed, h);
    }
}
