//! Synthetic end-to-end tests for Muse-Glimmer (`muse_glimmer_text`) built on `OpsTape`.

use half::bf16;
use inferrax::scheduler::{Scheduler, SchedulerOptions};
use inferrax::{Checkpoint, KvCacheMode, QuantFormat, greedy_token};
use safetensors::{Dtype, serialize, tensor::TensorView};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "inferrax_mg_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Default)]
struct Fixture {
    tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    exact_f32: BTreeMap<String, Vec<f32>>,
}

impl Fixture {
    fn bf16(&mut self, k: impl Into<String>, sh: &[usize], seed: usize, scale: f32) {
        let k = k.into();
        let len: usize = sh.iter().product();
        let mut raw = Vec::with_capacity(len * 2);
        let mut exact = Vec::with_capacity(len);
        for i in 0..len {
            let v = (((seed * 131 + i * 17) as f32) * 0.13).sin() * scale;
            let b = bf16::from_f32(v);
            raw.extend_from_slice(&b.to_le_bytes());
            exact.push(b.to_f32());
        }
        self.exact_f32.insert(k.clone(), exact);
        self.tensors.insert(k, (Dtype::BF16, sh.to_vec(), raw));
    }

    fn f32(&mut self, k: impl Into<String>, sh: &[usize], f: impl Fn(usize) -> f32) {
        let k = k.into();
        let len: usize = sh.iter().product();
        let vals: Vec<f32> = (0..len).map(f).collect();
        let data: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.exact_f32.insert(k.clone(), vals);
        self.tensors.insert(k, (Dtype::F32, sh.to_vec(), data));
    }

    fn write(&self, dir: &TempDir, cfg: &Value) {
        fs::write(dir.0.join("config.json"), cfg.to_string()).unwrap();
        let views: Vec<(&str, TensorView<'_>)> = self
            .tensors
            .iter()
            .map(|(k, (dt, sh, d))| (k.as_str(), TensorView::new(*dt, sh.clone(), d).unwrap()))
            .collect();
        fs::write(dir.0.join("model.safetensors"), serialize(views, None).unwrap()).unwrap();
    }
}

struct MgSpec {
    h: usize,
    inter: usize,
    vocab: usize,
    nl: usize,
    nq: usize,
    nk: usize,
    hd: usize,
    sliding: usize,
    rms_eps: f32,
    post_norm_eps: f32,
    qk_scale: f32,
    out_mult: f32,
    softcap: f32,
}

fn build_muse_glimmer_fixture(tag: &str, s: &MgSpec) -> (TempDir, Fixture) {
    let dir = TempDir::new(tag);
    let layer_types: Vec<&str> = (0..s.nl)
        .map(|i| if (i + 1).is_multiple_of(4) { "full_attention" } else { "sliding_attention" })
        .collect();
    let layer_rope_theta: Vec<f32> = layer_types
        .iter()
        .map(|&t| if t == "sliding_attention" { 500_000.0 } else { 0.0 })
        .collect();
    let cfg = json!({
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": s.h,
            "num_hidden_layers": s.nl,
            "vocab_size": s.vocab,
            "num_attention_heads": s.nq,
            "num_key_value_heads": s.nk,
            "head_dim": s.hd,
            "intermediate_size": s.inter,
            "sliding_window": s.sliding,
            "layer_types": layer_types,
            "layer_rope_theta": layer_rope_theta,
            "rms_norm_eps": s.rms_eps,
            "post_norm_eps": s.post_norm_eps,
            "qk_scale_factor": s.qk_scale,
            "output_multiplier": s.out_mult,
            "final_logit_softcapping": s.softcap,
            "max_position_embeddings": 256,
            "eos_token_id": 1
        }
    });
    let mut fx = Fixture::default();
    let p = "model.language_model";
    let (qd, kvd) = (s.nq * s.hd, s.nk * s.hd);
    fx.bf16(format!("{p}.embed_tokens.weight"), &[s.vocab, s.h], 1, 0.35);
    fx.bf16("lm_head.weight", &[s.vocab, s.h], 2, 0.35);
    fx.f32(format!("{p}.norm.weight"), &[s.h], |j| 0.9 + 0.1 * ((j as f32) * 0.17).sin());
    for i in 0..s.nl {
        let lp = format!("{p}.layers.{i}");
        for (ni, k) in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ]
        .into_iter()
        .enumerate()
        {
            fx.f32(format!("{lp}.{k}.weight"), &[s.h], |j| {
                0.08 * (((i * 13 + ni * 7 + j) as f32) * 0.23).cos()
            });
        }
        for (name, sh, sd) in [
            ("self_attn.q_proj", [qd, s.h], 10),
            ("self_attn.k_proj", [kvd, s.h], 20),
            ("self_attn.v_proj", [kvd, s.h], 30),
            ("self_attn.gate_proj", [qd, s.h], 40),
            ("self_attn.o_proj", [s.h, qd], 50),
            ("mlp.gate_proj", [s.inter, s.h], 60),
            ("mlp.up_proj", [s.inter, s.h], 70),
            ("mlp.down_proj", [s.h, s.inter], 80),
        ] {
            fx.bf16(format!("{lp}.{name}.weight"), &sh, sd + i * 3, 0.2);
        }
    }
    fx.write(&dir, &cfg);
    (dir, fx)
}

fn rms_norm_ref(x: &[f32], w: Option<&[f32]>, eps: f32, offset: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = (mean_sq + eps).sqrt().recip();
    match w {
        Some(g) => x.iter().zip(g).map(|(&v, &gw)| v * inv * (gw + offset)).collect(),
        None => x.iter().map(|&v| v * inv).collect(),
    }
}

fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..rows)
        .map(|r| {
            let row = &w[r * cols..(r + 1) * cols];
            row.iter().zip(x).map(|(&a, &b)| a * b).sum()
        })
        .collect()
}

fn rope_neox(v: &mut [f32], pos: usize, theta: f32) {
    let half = v.len() / 2;
    for d in 0..half {
        let freq = theta.powf(-2.0 * (d as f32) / (v.len() as f32));
        let ang = (pos as f32) * freq;
        let (s, c) = ang.sin_cos();
        let a = v[d];
        let b = v[half + d];
        v[d] = a * c - b * s;
        v[half + d] = b * c + a * s;
    }
}

/// Independent pure-Rust mathematical CPU oracle for Muse-Glimmer.
fn cpu_reference_logits(fx: &Fixture, s: &MgSpec, tokens: &[u32]) -> Vec<f32> {
    let p = "model.language_model";
    let embed = &fx.exact_f32[&format!("{p}.embed_tokens.weight")];
    let mut xs: Vec<Vec<f32>> = tokens
        .iter()
        .map(|&tok| {
            let row = &embed[tok as usize * s.h..(tok as usize + 1) * s.h];
            rms_norm_ref(row, None, s.rms_eps, 0.0)
        })
        .collect();

    let (qd, kvd) = (s.nq * s.hd, s.nk * s.hd);
    let gqa = s.nq / s.nk;
    let attn_scale = (s.hd as f32).sqrt().recip();

    for l in 0..s.nl {
        let lp = format!("{p}.layers.{l}");
        let is_sliding = !(l + 1).is_multiple_of(4);
        let theta = if is_sliding { 500_000.0 } else { 0.0 };

        let in_norm = &fx.exact_f32[&format!("{lp}.input_layernorm.weight")];
        let post_attn = &fx.exact_f32[&format!("{lp}.post_attention_layernorm.weight")];
        let pre_ff = &fx.exact_f32[&format!("{lp}.pre_feedforward_layernorm.weight")];
        let post_ff = &fx.exact_f32[&format!("{lp}.post_feedforward_layernorm.weight")];
        let wq = &fx.exact_f32[&format!("{lp}.self_attn.q_proj.weight")];
        let wk = &fx.exact_f32[&format!("{lp}.self_attn.k_proj.weight")];
        let wv = &fx.exact_f32[&format!("{lp}.self_attn.v_proj.weight")];
        let wg = &fx.exact_f32[&format!("{lp}.self_attn.gate_proj.weight")];
        let wo = &fx.exact_f32[&format!("{lp}.self_attn.o_proj.weight")];
        let mg = &fx.exact_f32[&format!("{lp}.mlp.gate_proj.weight")];
        let mu = &fx.exact_f32[&format!("{lp}.mlp.up_proj.weight")];
        let md = &fx.exact_f32[&format!("{lp}.mlp.down_proj.weight")];

        let mut ks = Vec::with_capacity(tokens.len());
        let mut vs = Vec::with_capacity(tokens.len());
        let mut qs = Vec::with_capacity(tokens.len());
        let mut gates = Vec::with_capacity(tokens.len());

        for (pos, x) in xs.iter().enumerate() {
            let xn = rms_norm_ref(x, Some(in_norm), s.rms_eps, 1.0);
            let mut q = matvec(wq, &xn, qd, s.h);
            let mut k = matvec(wk, &xn, kvd, s.h);
            let v = matvec(wv, &xn, kvd, s.h);
            let g = matvec(wg, &xn, qd, s.h);
            for head in 0..s.nq {
                let sl = &mut q[head * s.hd..(head + 1) * s.hd];
                let n = rms_norm_ref(sl, None, s.rms_eps, 0.0);
                for (dst, &val) in sl.iter_mut().zip(&n) {
                    *dst = val * s.qk_scale;
                }
                if theta > 0.0 {
                    rope_neox(sl, pos, theta);
                }
            }
            for head in 0..s.nk {
                let sl = &mut k[head * s.hd..(head + 1) * s.hd];
                let n = rms_norm_ref(sl, None, s.rms_eps, 0.0);
                sl.copy_from_slice(&n);
                if theta > 0.0 {
                    rope_neox(sl, pos, theta);
                }
            }
            qs.push(q);
            ks.push(k);
            vs.push(v);
            gates.push(g);
        }

        for t in 0..tokens.len() {
            let k_start = if is_sliding { (t + 1).saturating_sub(s.sliding) } else { 0 };
            let mut aout = vec![0.0f32; qd];
            for h_idx in 0..s.nq {
                let kh = h_idx / gqa;
                let qh = &qs[t][h_idx * s.hd..(h_idx + 1) * s.hd];
                let mut scores = Vec::with_capacity(t + 1 - k_start);
                let mut max_s = f32::NEG_INFINITY;
                for kp in k_start..=t {
                    let kh_v = &ks[kp][kh * s.hd..(kh + 1) * s.hd];
                    let sc = qh.iter().zip(kh_v).map(|(&a, &b)| a * b).sum::<f32>() * attn_scale;
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }
                let exps: Vec<f32> = scores.iter().map(|&sc| (sc - max_s).exp()).collect();
                let denom: f32 = exps.iter().sum();
                for (di, &w) in exps.iter().enumerate() {
                    let prob = w / denom;
                    let vh = &vs[k_start + di][kh * s.hd..(kh + 1) * s.hd];
                    for d in 0..s.hd {
                        aout[h_idx * s.hd + d] += prob * vh[d];
                    }
                }
            }
            for (a, &gl) in aout.iter_mut().zip(&gates[t]) {
                *a /= 1.0 + (-gl).exp();
            }
            let o = matvec(wo, &aout, s.h, qd);
            let pa = rms_norm_ref(&o, Some(post_attn), s.post_norm_eps, 1.0);
            for (dst, &val) in xs[t].iter_mut().zip(&pa) {
                *dst += val;
            }
            let ffn_in = rms_norm_ref(&xs[t], Some(pre_ff), s.rms_eps, 1.0);
            let fg = matvec(mg, &ffn_in, s.inter, s.h);
            let fu = matvec(mu, &ffn_in, s.inter, s.h);
            let act: Vec<f32> = fg
                .iter()
                .zip(&fu)
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let fd = matvec(md, &act, s.h, s.inter);
            let pf = rms_norm_ref(&fd, Some(post_ff), s.post_norm_eps, 1.0);
            for (dst, &val) in xs[t].iter_mut().zip(&pf) {
                *dst += val;
            }
        }
    }

    let final_norm = &fx.exact_f32[&format!("{p}.norm.weight")];
    let lm_head = &fx.exact_f32["lm_head.weight"];
    let fh = rms_norm_ref(xs.last().unwrap(), Some(final_norm), s.rms_eps, 0.0);
    let mut logits = matvec(lm_head, &fh, s.vocab, s.h);
    for v in &mut logits {
        *v *= s.out_mult;
        if s.softcap > 0.0 {
            *v = (*v / s.softcap).tanh() * s.softcap;
        }
    }
    logits
}

#[test]
fn muse_glimmer_gpu_matches_cpu_reference_fp16_and_int8_kv() {
    let spec = MgSpec {
        h: 32,
        inter: 64,
        vocab: 48,
        nl: 4,
        nq: 4,
        nk: 1,
        hd: 16,
        sliding: 4,
        rms_eps: 1e-5,
        post_norm_eps: 1e-8,
        qk_scale: 2.5,
        out_mult: 0.2,
        softcap: 20.0,
    };
    let (dir, fx) = build_muse_glimmer_fixture("parity", &spec);
    let prompt = [3u32, 11, 7, 19, 5, 2, 13];
    let ref_logits = cpu_reference_logits(&fx, &spec, &prompt);
    let ref_tok = greedy_token(&ref_logits).unwrap();
    let mut seq2 = prompt.to_vec();
    seq2.push(ref_tok);
    let ref_logits2 = cpu_reference_logits(&fx, &spec, &seq2);
    let ref_tok2 = greedy_token(&ref_logits2).unwrap();

    for (kv_mode, tol) in [(KvCacheMode::Fp16, 2e-3f32), (KvCacheMode::Int8, 3e-2f32)] {
        // SAFETY: synthetic fixture directory is immutable for this test.
        let mut ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();
        ckpt.set_shared_cache_bytes(32 << 20);
        ckpt.set_kv_cache(kv_mode);

        let mut dec = ckpt.decoder().unwrap();
        let logits = dec.prefill(&prompt).unwrap();
        assert_eq!(logits.len(), spec.vocab);
        assert!(logits.iter().all(|v| v.is_finite() && v.abs() <= spec.softcap));
        let max_err = logits
            .iter()
            .zip(&ref_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < tol,
            "muse_glimmer kv={kv_mode:?} prefill max_err={max_err} >= {tol}"
        );
        assert_eq!(greedy_token(&logits).unwrap(), ref_tok);

        // Single-command-buffer warm decode wait check.
        let w0 = ckpt.metal_waits();
        let got_tok2 = dec.greedy(&[ref_tok]).unwrap();
        assert_eq!(got_tok2, ref_tok2, "kv={kv_mode:?} step2 greedy mismatch");
        assert_eq!(ckpt.metal_waits() - w0, 1, "decode step must use 1 Metal wait");
    }
}

#[test]
fn muse_glimmer_prefill_matches_step_and_verifies_linear_and_tree() {
    let spec = MgSpec {
        h: 32,
        inter: 64,
        vocab: 48,
        nl: 4,
        nq: 4,
        nk: 1,
        hd: 16,
        sliding: 4,
        rms_eps: 1e-5,
        post_norm_eps: 1e-8,
        qk_scale: 3.1,
        out_mult: 0.25,
        softcap: 20.0,
    };
    let (dir, _) = build_muse_glimmer_fixture("verify", &spec);
    let prompt = [4u32, 9, 15, 2, 21, 6, 11];

    // SAFETY: synthetic fixture directory is immutable for this test.
    let mut ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();
    ckpt.set_shared_cache_bytes(32 << 20);

    // 1) Batched prefill matches token-by-token stepping across sliding window boundary.
    let mut d_batch = ckpt.decoder().unwrap();
    let l_batch = d_batch.prefill(&prompt).unwrap();

    let mut d_step = ckpt.decoder().unwrap();
    let mut l_step = Vec::new();
    for &tok in &prompt {
        l_step = d_step.step(tok).unwrap();
    }
    let diff = l_batch
        .iter()
        .zip(&l_step)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff < 1e-3, "prefill vs step max_diff={diff}");

    // Roll out 5 greedy reference tokens after the prompt.
    let t0 = greedy_token(&l_batch).unwrap();
    let mut ref_gen = vec![t0];
    for _ in 0..4 {
        let next = d_step.greedy(&[*ref_gen.last().unwrap()]).unwrap();
        ref_gen.push(next);
    }

    // 2) Linear verify_greedy (partial acceptance + correction).
    let mut d_lin = ckpt.decoder().unwrap();
    d_lin.advance(&prompt).unwrap();
    let bad = (ref_gen[2] + 1) % (spec.vocab as u32);
    let got_lin = d_lin.verify_greedy(t0, &[ref_gen[1], bad, 0]).unwrap();
    assert_eq!(got_lin, vec![ref_gen[1], ref_gen[2]]);
    assert_eq!(d_lin.position(), Some(prompt.len() + 2));
    assert_eq!(d_lin.greedy(&[ref_gen[2]]).unwrap(), ref_gen[3]);
    assert_eq!(d_lin.greedy(&[ref_gen[3]]).unwrap(), ref_gen[4]);

    // 3) Branching-tree verify_tree_greedy (accepted path is non-contiguous: 0 -> 2 -> 4).
    let mut d_tree = ckpt.decoder().unwrap();
    d_tree.advance(&prompt).unwrap();
    let wrong1 = (ref_gen[1] + 2) % (spec.vocab as u32);
    let wrong2 = (ref_gen[2] + 3) % (spec.vocab as u32);
    let tree_tokens = [t0, wrong1, ref_gen[1], wrong2, ref_gen[2]];
    let tree_parents = [-1i8, 0, 0, 2, 2];
    let got_tree = d_tree.verify_tree_greedy(&tree_tokens, &tree_parents).unwrap();
    assert_eq!(got_tree, vec![ref_gen[1], ref_gen[2], ref_gen[3]]);
    assert_eq!(d_tree.position(), Some(prompt.len() + 3));
    assert_eq!(d_tree.greedy(&[ref_gen[3]]).unwrap(), ref_gen[4]);
}

#[test]
fn muse_glimmer_scheduler_prefix_cache_and_mxfp4_quant() {
    let spec = MgSpec {
        h: 256,
        inter: 512,
        vocab: 64,
        nl: 4,
        nq: 8,
        nk: 2,
        hd: 32,
        sliding: 8,
        rms_eps: 1e-5,
        post_norm_eps: 1e-8,
        qk_scale: 3.87,
        out_mult: 0.196,
        softcap: 20.0,
    };
    let (dir, _) = build_muse_glimmer_fixture("sched_quant", &spec);

    // SAFETY: synthetic fixture directory is immutable for this test.
    let mut ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();
    ckpt.set_shared_cache_bytes(64 << 20);
    ckpt.set_target_quant(Some(QuantFormat::MxFp4));

    let prompt_a = [2u32, 5, 8, 11, 14, 17, 20, 23, 26, 29];
    let prompt_b = [2u32, 5, 8, 11, 14, 17, 31, 33];

    let mut sched = Scheduler::with_options(
        &ckpt,
        None,
        SchedulerOptions {
            max_sequences: 4,
            token_budget: 64,
            lookahead: 0,
            max_model_len: Some(128),
            prefix_cache_entries: 4,
        },
    )
    .unwrap();

    // 1) Run r1 first so the warm prefix cache stores checkpoints at positions 6 and 10.
    sched
        .submit_with_checkpoints("r1", prompt_a.to_vec(), 4, &[6, prompt_a.len()])
        .unwrap();
    let mut events = Vec::new();
    while !sched.is_empty() {
        events.extend(sched.tick().unwrap());
    }
    assert!(events.iter().all(|e| e.error.is_none()));
    let out1: Vec<u32> = events.iter().filter_map(|e| e.token).collect();
    assert!(!out1.is_empty());

    // Direct single-decoder parity with scheduler output.
    let mut dec = ckpt.decoder().unwrap();
    let mut tok = greedy_token(&dec.prefill(&prompt_a).unwrap()).unwrap();
    let mut expected = vec![tok];
    while expected.len() < out1.len() {
        tok = dec.greedy(&[tok]).unwrap();
        expected.push(tok);
    }
    assert_eq!(out1, expected);

    // 2) Submit r2 and r3 concurrently sharing the 6-token prefix: both hit the warm
    // prefix cache via `clone_live` + `restore_prompt_snapshot`!
    let mut prompt_c = prompt_a[..6].to_vec();
    prompt_c.extend_from_slice(&[40, 41, 42]);
    let mut dec_b = ckpt.decoder().unwrap();
    let mut tb = greedy_token(&dec_b.prefill(&prompt_b).unwrap()).unwrap();
    let mut expected_b = vec![tb];
    for _ in 1..4 {
        tb = dec_b.greedy(&[tb]).unwrap();
        expected_b.push(tb);
    }
    let mut dec_c = ckpt.decoder().unwrap();
    let mut tc = greedy_token(&dec_c.prefill(&prompt_c).unwrap()).unwrap();
    let mut expected_c = vec![tc];
    for _ in 1..4 {
        tc = dec_c.greedy(&[tc]).unwrap();
        expected_c.push(tc);
    }

    let hit_b = sched.submit_with_cache("r2", prompt_b.to_vec(), 4).unwrap();
    let hit_c = sched.submit_with_cache("r3", prompt_c, 4).unwrap();
    assert_eq!(hit_b, 6, "r2 should reuse 6-token checkpoint via clone_live");
    assert_eq!(hit_c, 6, "r3 should reuse 6-token checkpoint via clone_live");
    let mut ev23 = Vec::new();
    while !sched.is_empty() {
        ev23.extend(sched.tick().unwrap());
    }
    assert!(ev23.iter().all(|e| e.error.is_none()));
    let out2: Vec<u32> = ev23
        .iter()
        .filter(|e| e.id == "r2")
        .filter_map(|e| e.token)
        .collect();
    let out3: Vec<u32> = ev23
        .iter()
        .filter(|e| e.id == "r3")
        .filter_map(|e| e.token)
        .collect();
    assert_eq!(out2, expected_b);
    assert_eq!(out3, expected_c);
    assert!(
        sched.prefix_cache_stats().hits >= 2,
        "expected >= 2 prefix cache hits on shared 6-token boundary"
    );
}
