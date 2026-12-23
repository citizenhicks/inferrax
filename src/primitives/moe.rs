//! Biased top-k MoE routing and softcapped interleaved GLU activations.

use crate::primitives::norm::{sigmoid, situ, softcap};

pub(crate) fn route_biased_sigmoid(logits: &[f32], bias: &[f32], top_k: usize, route_scale: f32) -> Result<Vec<(usize, f32)>, String> {
    let n = logits.len();
    if n == 0 || bias.len() != n || top_k == 0 || top_k > n {
        return Err(format!("invalid router params: logits={n}, bias={}, top_k={top_k}", bias.len()));
    }
    let mut ranked = Vec::with_capacity(n);
    for (i, (&l, &b)) in logits.iter().zip(bias).enumerate() {
        if !l.is_finite() || !b.is_finite() { return Err("non-finite MoE router logit or bias".into()); }
        let sc = sigmoid(l);
        ranked.push((i, sc + b, sc));
    }
    let ord = |a: &(usize, f32, f32), b: &(usize, f32, f32)| if a.1 == b.1 { a.0.cmp(&b.0) } else { b.1.total_cmp(&a.1) };
    if top_k < n { ranked.select_nth_unstable_by(top_k, ord); }
    ranked.truncate(top_k);
    ranked.sort_unstable_by(ord);
    let inv = route_scale / (ranked.iter().map(|&(_, _, s)| s).sum::<f32>() + 1e-20);
    Ok(ranked.into_iter().map(|(id, _, s)| (id, s * inv)).collect())
}

#[inline]
pub(crate) fn apply_situ_glu_interleaved(gate_up: &[f32], beta_gate: f32, beta_up: f32, out: &mut [f32]) -> Result<(), String> {
    if gate_up.len() != out.len() * 2 {
        return Err(format!("interleaved SiTU-GLU mismatch: gate_up={}, out={}", gate_up.len(), out.len()));
    }
    for (dst, pair) in out.iter_mut().zip(gate_up.chunks_exact(2)) {
        *dst = situ(pair[0], beta_gate) * softcap(pair[1], beta_up);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn biased_sigmoid_router_and_situ_glu_match_spec() {
        let picked = route_biased_sigmoid(&[0.0, 0.0, 2.0, -2.0], &[10.0, 0.0, 0.0, 10.0], 2, 8.0).unwrap();
        let (s0, s3) = (sigmoid(0.0), sigmoid(-2.0));
        assert_eq!((picked[0].0, picked[1].0), (0, 3));
        assert!((picked[0].1 - 8.0 * s0 / (s0 + s3 + 1e-20)).abs() < 1e-6);

        let mut out = [0.0f32; 2];
        apply_situ_glu_interleaved(&[2.0, 3.0, -1.0, 50.0], 4.0, 25.0, &mut out).unwrap();
        assert!((out[0] - situ(2.0, 4.0) * softcap(3.0, 25.0)).abs() < 1e-6);
        assert!((out[1] - situ(-1.0, 4.0) * softcap(50.0, 25.0)).abs() < 1e-6);
    }
}
