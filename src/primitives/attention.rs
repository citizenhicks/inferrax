//! Grouped-Query Attention (GQA) with RoPE/NoPE/relative bias, optional SWA,
//! optional per-head sinks, FP16/FP32 KV storage, and prompt-boundary snapshots.

use crate::primitives::norm::{axpy_f32, axpy_f32_f16, dot_f32, dot_f32_f16, softmax_in_place};
use half::f16;

#[derive(Clone, Copy, Debug)]
pub(crate) struct GqaConfig {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window: Option<usize>,
    pub attn_scale: f32,
    pub kv_fp16: bool,
}

impl GqaConfig {
    #[inline] #[must_use]
    pub(crate) fn with_rel_bias(
        num_heads: usize, num_kv_heads: usize, head_dim: usize,
        d_rel: usize, rel_extent: usize, sliding_window: Option<usize>, kv_fp16: bool,
    ) -> Self {
        Self { num_heads, num_kv_heads, head_dim, d_rel, rel_extent, sliding_window, attn_scale: (head_dim as f32).sqrt().recip(), kv_fp16 }
    }

    #[inline] #[must_use]
    pub(crate) fn standard(
        num_heads: usize, num_kv_heads: usize, head_dim: usize,
        sliding_window: Option<usize>, attn_scale: f32, kv_fp16: bool,
    ) -> Self {
        Self { num_heads, num_kv_heads, head_dim, d_rel: 0, rel_extent: 0, sliding_window, attn_scale, kv_fp16 }
    }
}

pub(crate) struct RelBiasInput<'a> { pub states: &'a [f32], pub proj: &'a [f32] }

#[derive(Clone, Debug)]
enum KvStorage { F32 { k: Vec<f32>, v: Vec<f32> }, F16 { k: Vec<f16>, v: Vec<f16> } }

#[derive(Clone, Debug)]
pub(crate) struct KvSnapshot { pub pos: usize, storage: KvStorage }

#[derive(Clone, Debug)]
pub(crate) struct GqaCache { cfg: GqaConfig, len: usize, storage: KvStorage }

impl GqaCache {
    pub(crate) fn new(cfg: GqaConfig) -> Result<Self, String> {
        if cfg.num_heads == 0 || cfg.num_kv_heads == 0
            || !cfg.num_heads.is_multiple_of(cfg.num_kv_heads) || cfg.head_dim == 0
        {
            return Err(format!("invalid GqaConfig: {cfg:?}"));
        }
        let cap = cfg.sliding_window.unwrap_or(64).min(256) * cfg.num_kv_heads * cfg.head_dim;
        let storage = if cfg.kv_fp16 {
            KvStorage::F16 { k: Vec::with_capacity(cap), v: Vec::with_capacity(cap) }
        } else {
            KvStorage::F32 { k: Vec::with_capacity(cap), v: Vec::with_capacity(cap) }
        };
        Ok(Self { cfg, len: 0, storage })
    }

    #[must_use]
    pub(crate) fn snapshot(&self) -> KvSnapshot { KvSnapshot { pos: self.len, storage: self.storage.clone() } }

    pub(crate) fn restore(&mut self, snap: &KvSnapshot) -> bool {
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let ok = match (&mut self.storage, &snap.storage) {
            (KvStorage::F32 { k, v }, KvStorage::F32 { k: sk, v: sv }) if sk.len() == sv.len() && sk.len().is_multiple_of(kv_dim) => {
                k.clone_from(sk); v.clone_from(sv); true
            }
            (KvStorage::F16 { k, v }, KvStorage::F16 { k: sk, v: sv }) if sk.len() == sv.len() && sk.len().is_multiple_of(kv_dim) => {
                k.clone_from(sk); v.clone_from(sv); true
            }
            _ => false,
        };
        if ok { self.len = snap.pos; }
        ok
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_into(
        &mut self, pos: usize, q: &[f32], k_cur: &[f32], v_cur: &[f32],
        rel: Option<RelBiasInput<'_>>, sinks: Option<&[f32]>,
        scores_scratch: &mut Vec<f32>, rel_logits_scratch: &mut Vec<f32>, out: &mut [f32],
    ) -> Result<(), String> {
        let c = self.cfg;
        let (q_dim, kv_dim) = (c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim);
        if pos != self.len { return Err(format!("KV position mismatch: got {pos}, expected {}", self.len)); }
        if q.len() != q_dim || k_cur.len() != kv_dim || v_cur.len() != kv_dim || out.len() != q_dim {
            return Err("attention step buffer dimension mismatch".into());
        }
        if let Some(r) = &rel {
            if r.states.len() != c.num_heads * c.d_rel || r.proj.len() != c.d_rel * c.rel_extent {
                return Err("relative bias buffer dimension mismatch".into());
            }
        }
        if sinks.is_some_and(|s| s.len() != c.num_heads) {
            return Err("attention sink length mismatch".into());
        }

        match &mut self.storage {
            KvStorage::F32 { k, v } => write_kv_slot(k, v, c.sliding_window, pos, kv_dim, k_cur, v_cur, |x| x, 0.0),
            KvStorage::F16 { k, v } => write_kv_slot(k, v, c.sliding_window, pos, kv_dim, k_cur, v_cur, f16::from_f32, f16::ZERO),
        }
        self.len = pos + 1;

        let win_start = c.sliding_window.map_or(0, |w| (pos + 1).saturating_sub(w));
        let (n_kv, groups, has_sink) = ((pos + 1) - win_start, c.num_heads / c.num_kv_heads, sinks.is_some());
        scores_scratch.resize(n_kv + usize::from(has_sink), 0.0);
        out.fill(0.0);
        let max_rel_d = n_kv.min(c.rel_extent);
        if rel.is_some() { rel_logits_scratch.resize(max_rel_d, 0.0); }

        for h in 0..c.num_heads {
            let (kh, qh) = (h / groups, &q[h * c.head_dim..(h + 1) * c.head_dim]);
            if let Some(r) = &rel {
                let rh = &r.states[h * c.d_rel..(h + 1) * c.d_rel];
                rel_logits_scratch[..max_rel_d].fill(0.0);
                for (ri, &w) in rh.iter().enumerate() {
                    axpy_f32(&mut rel_logits_scratch[..max_rel_d], &r.proj[ri * c.rel_extent..ri * c.rel_extent + max_rel_d], w);
                }
            }
            for (idx, dst) in scores_scratch.iter_mut().take(n_kv).enumerate() {
                let t = win_start + idx;
                let off = c.sliding_window.map_or(t, |w| t % w) * kv_dim + kh * c.head_dim;
                let dot = match &self.storage {
                    KvStorage::F32 { k, .. } => dot_f32(qh, &k[off..off + c.head_dim]),
                    KvStorage::F16 { k, .. } => dot_f32_f16(qh, &k[off..off + c.head_dim]),
                };
                let mut sc = dot * c.attn_scale;
                if rel.is_some() && (pos - t) < max_rel_d { sc += rel_logits_scratch[pos - t]; }
                *dst = sc;
            }
            if let Some(s) = sinks { scores_scratch[n_kv] = s[h]; }
            softmax_in_place(&mut scores_scratch[..n_kv + usize::from(has_sink)]);

            let oh = &mut out[h * c.head_dim..(h + 1) * c.head_dim];
            for (idx, &p) in scores_scratch.iter().take(n_kv).enumerate() {
                let t = win_start + idx;
                let off = c.sliding_window.map_or(t, |w| t % w) * kv_dim + kh * c.head_dim;
                match &self.storage {
                    KvStorage::F32 { v, .. } => axpy_f32(oh, &v[off..off + c.head_dim], p),
                    KvStorage::F16 { v, .. } => axpy_f32_f16(oh, &v[off..off + c.head_dim], p),
                }
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn write_kv_slot<T: Copy>(
    k: &mut Vec<T>, v: &mut Vec<T>, swa: Option<usize>, pos: usize, kv_dim: usize,
    k_cur: &[f32], v_cur: &[f32], conv: impl Fn(f32) -> T, zero: T,
) {
    if let Some(w) = swa {
        let needed = (pos + 1).min(w) * kv_dim;
        if k.len() < needed { k.resize(needed, zero); v.resize(needed, zero); }
        let off = (pos % w) * kv_dim;
        for i in 0..kv_dim { k[off + i] = conv(k_cur[i]); v[off + i] = conv(v_cur[i]); }
    } else {
        k.extend(k_cur.iter().copied().map(&conv));
        v.extend(v_cur.iter().copied().map(conv));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_sink_absorbs_mass_and_swa_drops_expired_tokens_fp32_and_fp16() {
        for kv_fp16 in [false, true] {
            let mut cache = GqaCache::new(GqaConfig::with_rel_bias(2, 1, 2, 1, 2, Some(2), kv_fp16)).unwrap();
            let (mut sc, mut rl, mut out, rp) = (Vec::new(), Vec::new(), vec![0.0; 4], [1.0f32, -1.0]);
            let rb = || Some(RelBiasInput { states: &[0.0, 0.0], proj: &rp });
            cache.step_into(0, &[1.0, 0.0, 1.0, 0.0], &[1.0, 0.0], &[10.0, 20.0], rb(), Some(&[100.0, -100.0]), &mut sc, &mut rl, &mut out).unwrap();
            assert!(out[0].abs() < 1e-3 && out[1].abs() < 1e-3 && (out[2] - 10.0).abs() < 1e-2 && (out[3] - 20.0).abs() < 1e-2);
            let snap1 = cache.snapshot();
            cache.step_into(1, &[0.0; 4], &[0.0, 1.0], &[1.0, 2.0], rb(), Some(&[-100.0; 2]), &mut sc, &mut rl, &mut out).unwrap();
            cache.step_into(2, &[0.0; 4], &[0.0, 1.0], &[3.0, 4.0], rb(), Some(&[-100.0; 2]), &mut sc, &mut rl, &mut out).unwrap();
            assert!((out[0] - 2.0).abs() < 1e-2 && (out[1] - 3.0).abs() < 1e-2);
            assert!(cache.restore(&snap1));
            cache.step_into(1, &[0.0; 4], &[0.0, 1.0], &[1.0, 2.0], rb(), Some(&[-100.0; 2]), &mut sc, &mut rl, &mut out).unwrap();
            assert!((out[0] - 5.5).abs() < 1e-2 && (out[1] - 11.0).abs() < 1e-2);
        }
    }
}
