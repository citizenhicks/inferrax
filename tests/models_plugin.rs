//! Synthetic tiny-fixture integration tests for pluggable `ModelBackend`
//! architectures (`Inkling-2` looped & non-looped, `Muse-Glimmer`).

use half::bf16;
use inferrax::{Checkpoint, greedy_token};
use safetensors::{Dtype, serialize, tensor::TensorView};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let id = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("inferrax_plugin_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for TempDir { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); } }

#[derive(Default)]
struct Fixture(BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>);
impl Fixture {
    fn bf16(&mut self, k: impl Into<String>, sh: &[usize], seed: usize, scale: f32) {
        let len: usize = sh.iter().product();
        let data = (0..len).flat_map(|i| {
            let x = ((seed.wrapping_mul(131).wrapping_add(i) as f32) * 0.37).sin() * scale;
            bf16::from_f32(x).to_le_bytes()
        }).collect();
        self.0.insert(k.into(), (Dtype::BF16, sh.to_vec(), data));
    }
    fn f32(&mut self, k: impl Into<String>, sh: &[usize], f: impl Fn(usize) -> f32) {
        let len: usize = sh.iter().product();
        let data = (0..len).flat_map(|i| f(i).to_le_bytes()).collect();
        self.0.insert(k.into(), (Dtype::F32, sh.to_vec(), data));
    }
    fn write(&self, dir: &TempDir, cfg: &serde_json::Value) {
        fs::write(dir.0.join("config.json"), cfg.to_string()).unwrap();
        let views: Vec<(&str, TensorView<'_>)> = self.0.iter()
            .map(|(k, (dt, sh, d))| (k.as_str(), TensorView::new(*dt, sh.clone(), d).unwrap())).collect();
        fs::write(dir.0.join("model.safetensors"), serialize(views, None).unwrap()).unwrap();
    }
}

fn build_inkling2_fixture(looped: bool) -> TempDir {
    let dir = TempDir::new(if looped { "inkling2_loop" } else { "inkling2_plain" });
    let (h, inter, vp, vu, nl, nh, nkv, hd, dr, re, ck, ne, tk, cr) = (32, 16, 48, 40, 6, 2, 1, 16, 4, 8, 4, 4, 2, 8);
    let mut cfg = json!({
        "model_type": if looped { "inkling2_loop_text" } else { "inkling2_text" },
        "hidden_size": h, "num_hidden_layers": nl, "vocab_size": vp, "unpadded_vocab_size": vu,
        "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd,
        "swa_num_attention_heads": nh, "swa_num_key_value_heads": nkv, "swa_head_dim": hd,
        "sliding_window_size": 8, "d_rel": dr, "rel_extent": re, "sconv_kernel_size": ck,
        "n_layers_per_attn_res_block": 2, "local_layer_ids": [0, 2, 4],
        "n_routed_experts": ne, "num_experts_per_tok": tk, "intermediate_size": inter,
        "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 4.0,
        "final_logit_softcapping": 30.0, "rms_norm_eps": 1e-6, "max_position_embeddings": 128, "eos_token_id": 1
    });
    if looped { cfg["loop_config"] = json!({ "core_start": 2, "core_end": 4, "num_passes": 2 }); }

    let (mut fx, p, qd, kvd) = (Fixture::default(), "model.llm", nh * hd, nkv * hd);
    fx.bf16(format!("{p}.embed.weight"), &[vp, h], 1, 0.3);
    fx.bf16(format!("{p}.unembed.weight"), &[vp, h], 2, 0.3);
    fx.f32(format!("{p}.embed_norm.weight"), &[h], |_| 1.0);
    fx.f32(format!("{p}.attn_res.output_query"), &[h], |i| (i as f32 * 0.05).sin());
    fx.f32(format!("{p}.norm.weight"), &[h], |_| 1.0);
    if looped {
        fx.f32(format!("{p}.middle_cycle_cross_pass_queries"), &[4, h], |i| (i as f32 * 0.07).cos() * 0.1);
        fx.f32(format!("{p}.middle_cycle_cross_pass_kv_queries"), &[4, h], |i| (i as f32 * 0.11).sin() * 0.1);
    }
    for i in 0..nl {
        let (lp, swa) = (format!("{p}.layers.{i}"), i % 2 == 0);
        if i > 0 {
            let nq = if swa { 1 } else { 3 };
            fx.f32(format!("{p}.attn_res.attn_queries.{}", i - 1), &[nq, h], |j| ((i * 7 + j) as f32 * 0.05).sin() * 0.1);
        }
        fx.f32(format!("{p}.attn_res.mlp_queries.{i}"), &[h], |j| ((i * 11 + j) as f32 * 0.03).cos() * 0.1);
        if swa { fx.f32(format!("{lp}.attn_norm.weight"), &[h], |_| 1.0); }
        else { for k in ["q_input_norm", "k_input_norm", "v_input_norm"] { fx.f32(format!("{lp}.{k}.weight"), &[h], |_| 1.0); } }
        fx.f32(format!("{lp}.mlp_norm.weight"), &[h], |_| 1.0);
        for (name, sh, sd) in [
            ("attn.wq_du.weight", [qd, h], 10), ("attn.wk_dv.weight", [kvd, h], 20), ("attn.wv_dv.weight", [kvd, h], 30),
            ("attn.wr_du.weight", [nh * dr, h], 40), ("attn.gate_attn.weight", [qd, h], 50),
            ("attn.attn_sink_proj.weight", [nh, h], 60), ("attn.wo_ud.weight", [h, qd], 70),
            ("mlp.gate.weight", [ne, h], 300),
        ] { fx.bf16(format!("{lp}.{name}"), &sh, sd + i, 0.2); }
        fx.f32(format!("{lp}.attn.q_l2_clip.scale"), &[qd], |_| 1.0);
        fx.f32(format!("{lp}.attn.rel_l2_clip.scale"), &[nh * dr], |_| 1.0);
        fx.f32(format!("{lp}.attn.rel_logits_proj.proj"), &[dr, re], |j| (j as f32 * 0.2).sin() * 0.1);
        if swa {
            for k in ["k_sconv", "v_sconv"] { fx.f32(format!("{lp}.attn.{k}.weight"), &[kvd, ck], |_| 0.25); }
        } else {
            for (k, sd) in [("k_sconv", 80), ("v_sconv", 90)] {
                fx.f32(format!("{lp}.attn.{k}.static_w"), &[ck, kvd], |_| 0.25);
                fx.bf16(format!("{lp}.attn.{k}.weight_proj"), &[nkv * ck, h], sd + i, 0.1);
            }
        }
        for k in ["attn_sconv", "mlp_sconv"] { fx.f32(format!("{lp}.{k}.weight"), &[h, ck], |_| 0.2); }
        if looped && (2..4).contains(&i) {
            for (gi, g) in ["attn", "k", "v", "mlp"].iter().enumerate() {
                fx.bf16(format!("{lp}.controllers.{g}.down_weight"), &[cr, 2 * h], 100 + i * 10 + gi, 0.1);
                fx.bf16(format!("{lp}.controllers.{g}.forget_weight"), &[h, cr], 150 + i * 10 + gi, 0.1);
                fx.bf16(format!("{lp}.controllers.{g}.gain_weight"), &[h, cr], 200 + i * 10 + gi, 0.1);
            }
        }
        fx.f32(format!("{lp}.mlp.gate.bias"), &[ne], |e| e as f32 * 0.05);
        fx.bf16(format!("{lp}.mlp.experts.w13_weight"), &[ne, 2 * inter, h], 400 + i, 0.15);
        fx.bf16(format!("{lp}.mlp.experts.w2_weight"), &[ne, h, inter], 500 + i, 0.15);
    }
    fx.write(&dir, &cfg);
    dir
}

fn build_muse_glimmer_fixture() -> TempDir {
    let dir = TempDir::new("muse_glimmer");
    let (h, inter, vocab, nl, nh, nkv, hd) = (32, 64, 48, 4, 2, 1, 16);
    let cfg = json!({
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text", "hidden_size": h, "num_hidden_layers": nl,
            "vocab_size": vocab, "num_attention_heads": nh, "num_key_value_heads": nkv,
            "head_dim": hd, "intermediate_size": inter, "sliding_window": 4,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
            "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 2.5,
            "output_multiplier": 0.2, "final_logit_softcapping": 20.0,
            "max_position_embeddings": 128, "eos_token_id": 1
        }
    });
    let (mut fx, p, qd, kvd) = (Fixture::default(), "model.language_model", nh * hd, nkv * hd);
    fx.bf16(format!("{p}.embed_tokens.weight"), &[vocab, h], 1, 0.3);
    fx.bf16("lm_head.weight", &[vocab, h], 2, 0.3);
    fx.f32(format!("{p}.norm.weight"), &[h], |_| 1.0);
    for i in 0..nl {
        let lp = format!("{p}.layers.{i}");
        for k in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
            fx.f32(format!("{lp}.{k}.weight"), &[h], |_| 0.0);
        }
        for (name, sh, sd) in [
            ("self_attn.q_proj", [qd, h], 10), ("self_attn.k_proj", [kvd, h], 20),
            ("self_attn.v_proj", [kvd, h], 30), ("self_attn.gate_proj", [qd, h], 40),
            ("self_attn.o_proj", [h, qd], 50), ("mlp.gate_proj", [inter, h], 60),
            ("mlp.up_proj", [inter, h], 70), ("mlp.down_proj", [h, inter], 80),
        ] { fx.bf16(format!("{lp}.{name}.weight"), &sh, sd + i, 0.2); }
    }
    fx.write(&dir, &cfg);
    dir
}

#[test]
fn inkling2_looped_and_non_looped_synthetic_batched_matches_single_step() {
    for looped in [true, false] {
        let dir = build_inkling2_fixture(looped);
        // SAFETY: synthetic fixture directory is immutable for this test.
        let ckpt = unsafe { Checkpoint::open(&dir.0) }.unwrap();
        let prompt = [2u32, 5, 9, 13, 3, 7];
        let (mut d_batch, mut d_step) = (ckpt.decoder().unwrap(), ckpt.decoder().unwrap());
        assert_eq!(d_batch.vocab_size(), 40);
        let lb = d_batch.prefill(&prompt).unwrap();
        assert!(lb.len() == 40 && lb.iter().all(|v| v.is_finite() && v.abs() <= 30.0));
        let mut ls = Vec::new();
        for &tok in &prompt { ls = d_step.step(tok).unwrap(); }
        for (i, (&a, &b)) in lb.iter().zip(&ls).enumerate() {
            assert!((a - b).abs() < 1e-4, "looped={looped} logit[{i}]: {a} vs {b}");
        }
        let g1 = greedy_token(&lb).unwrap();
        assert_eq!(d_batch.greedy(&[g1]).unwrap(), d_step.greedy(&[g1]).unwrap());
    }
}

#[test]
fn muse_glimmer_synthetic_device_backend_matches_cpu_reference() {
    let dir = build_muse_glimmer_fixture();
    let prompt = [3u32, 11, 7, 19, 5, 2];
    // SAFETY: synthetic fixture directory is immutable for this test.
    let ckpt_cpu = unsafe { Checkpoint::open(&dir.0) }.unwrap();
    let mut d_cpu = ckpt_cpu.decoder().unwrap();
    let l_cpu = d_cpu.prefill(&prompt).unwrap();
    assert!(l_cpu.len() == 48 && l_cpu.iter().all(|v| v.is_finite() && v.abs() <= 20.0));
    let t_cpu = greedy_token(&l_cpu).unwrap();
    let t_cpu2 = d_cpu.greedy(&[t_cpu]).unwrap();

    // SAFETY: synthetic fixture directory is immutable for this test.
    let mut ckpt_gpu = unsafe { Checkpoint::open(&dir.0) }.unwrap();
    ckpt_gpu.set_shared_cache_bytes(16 << 20);
    let mut d_gpu = ckpt_gpu.decoder().unwrap();
    let l_gpu = d_gpu.prefill(&prompt).unwrap();
    for (i, (&a, &b)) in l_cpu.iter().zip(&l_gpu).enumerate() {
        assert!((a - b).abs() < 5e-4, "muse_glimmer logit[{i}]: cpu={a} gpu={b}");
    }
    assert_eq!(t_cpu, greedy_token(&l_gpu).unwrap());
    let w0 = ckpt_gpu.metal_waits();
    assert_eq!(t_cpu2, d_gpu.greedy(&[t_cpu]).unwrap());
    assert_eq!(ckpt_gpu.metal_waits() - w0, 1);
}
