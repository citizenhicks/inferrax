//! Modular Muse-Glimmer (`muse_glimmer` / `muse_glimmer_text`) dense decoder built
//! on the shared `crate::ops` Metal primitives (`OpsTape`).
//!
//! Architecture:
//! - Unweighted RMSNorm on input token embeddings
//! - 3:1 hybrid sliding-window RoPE / full-attention NoPE GQA with sigmoid output gate
//! - 4x unit-offset sandwich RMSNorms per layer (`input`, `post_attention`, `pre_feedforward`, `post_feedforward`)
//! - SwiGLU dense MLP
//! - Weighted final RMSNorm, `output_multiplier` logit scaling, and `final_logit_softcapping`
//! - Single-command-buffer (`1 wait/tok`) decode, FP16 & INT8 KV caches, prefix-cache
//!   snapshots & live cloning, and DFlash2 target-layer capture + linear/tree verification.

use crate::checkpoint::{Checkpoint, KvCacheMode};
use crate::linear::{Linear, NativeProjection};
use crate::ops::{
    OpsAttnParams, OpsBuf, OpsBuffer, OpsTape, OpsTreeKvLayerItem, OpsTreeKvParams, OpsTreeMeta,
};
use serde_json::Value;
use std::ffi::c_void;

const PREFILL_CHUNK: usize = 512;
const SPLIT_K_PARTS: u32 = 32;

#[derive(Clone, Debug)]
struct MuseGlimmerConfig {
    hidden: usize,
    num_layers: usize,
    vocab: usize,
    unpadded_vocab: usize,
    nq: usize,
    nk: usize,
    hd: usize,
    inter: usize,
    sliding_window: usize,
    rms_eps: f32,
    post_norm_eps: f32,
    qk_scale_factor: f32,
    output_multiplier: f32,
    final_logit_softcapping: f32,
    max_pos: usize,
    is_sliding: Vec<bool>,
    layer_rope_theta: Vec<f32>,
}

impl MuseGlimmerConfig {
    fn from_checkpoint(c: &Checkpoint) -> Result<Self, String> {
        let t = c.text();
        let req_usize = |k: &str| -> Result<usize, String> {
            t.get(k)
                .and_then(Value::as_u64)
                .filter(|&v| v > 0)
                .map(|v| v as usize)
                .ok_or_else(|| format!("muse_glimmer config missing or invalid {k}"))
        };
        let opt_usize = |k: &str, d: usize| -> usize {
            t.get(k)
                .and_then(Value::as_u64)
                .map_or(d, |v| v as usize)
        };
        let opt_f32 = |k: &str, d: f32| -> f32 {
            t.get(k)
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite())
                .map_or(d, |v| v as f32)
        };

        let hidden = req_usize("hidden_size")?;
        let num_layers = req_usize("num_hidden_layers")?;
        let vocab = req_usize("vocab_size")?;
        let unpadded_vocab = opt_usize("unpadded_vocab_size", vocab).min(vocab);
        let nq = req_usize("num_attention_heads")?;
        let nk = req_usize("num_key_value_heads")?;
        let hd = opt_usize("head_dim", hidden / nq);
        let inter = req_usize("intermediate_size")?;
        let sliding_window = opt_usize("sliding_window", 2048);
        let max_pos = opt_usize("max_position_embeddings", 131_072);

        if !hidden.is_multiple_of(4) || !inter.is_multiple_of(4) {
            return Err(format!(
                "muse_glimmer requires hidden ({hidden}) and intermediate ({inter}) divisible by 4"
            ));
        }
        if !nq.is_multiple_of(nk) || hd == 0 || hd > 256 || !hd.is_multiple_of(2) {
            return Err(format!(
                "muse_glimmer unsupported head geometry nq={nq} nk={nk} hd={hd}"
            ));
        }

        let is_sliding: Vec<bool> = match t.get("layer_types").and_then(Value::as_array) {
            Some(arr) if arr.len() == num_layers => arr
                .iter()
                .map(|v| v.as_str() == Some("sliding_attention"))
                .collect(),
            Some(_) => return Err("muse_glimmer config: layer_types length mismatch".into()),
            None => (0..num_layers).map(|i| !(i + 1).is_multiple_of(4)).collect(),
        };
        let default_theta = t
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| t.get("rope_theta"))
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .map_or(500_000.0, |v| v as f32);
        let layer_rope_theta: Vec<f32> = match t.get("layer_rope_theta").and_then(Value::as_array) {
            Some(arr) if arr.len() == num_layers => arr
                .iter()
                .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                .collect(),
            Some(_) => return Err("muse_glimmer config: layer_rope_theta length mismatch".into()),
            None => is_sliding
                .iter()
                .map(|&s| if s { default_theta } else { 0.0 })
                .collect(),
        };

        Ok(Self {
            hidden,
            num_layers,
            vocab,
            unpadded_vocab,
            nq,
            nk,
            hd,
            inter,
            sliding_window,
            rms_eps: opt_f32("rms_norm_eps", 1e-5),
            post_norm_eps: opt_f32("post_norm_eps", 1e-8),
            qk_scale_factor: opt_f32("qk_scale_factor", 1.0),
            output_multiplier: opt_f32("output_multiplier", 1.0),
            final_logit_softcapping: opt_f32("final_logit_softcapping", 0.0),
            max_pos,
            is_sliding,
            layer_rope_theta,
        })
    }
}

fn upload_f32_slice(gpu: &Linear, data: &[f32]) -> Result<OpsBuffer, String> {
    let mut buf = OpsBuffer::new(gpu, data.len() * 4, true)?;
    buf.as_mut_slice::<f32>(data.len()).copy_from_slice(data);
    Ok(buf)
}

fn upload_f32_tensor(c: &Checkpoint, gpu: &Linear, name: &str, expected: usize) -> Result<OpsBuffer, String> {
    let vals = c.values(name)?;
    if vals.len() != expected {
        return Err(format!(
            "muse_glimmer: {name} len {} != expected {expected}",
            vals.len()
        ));
    }
    upload_f32_slice(gpu, &vals)
}

fn load_packed_proj(c: &Checkpoint, base: &str) -> Result<NativeProjection, String> {
    let proj = c.native_projection(base)?;
    if !proj.is_packed() {
        return Err(format!(
            "muse_glimmer: {base} requires GPU shared cache budget"
        ));
    }
    Ok(proj)
}

fn resolve_prefixes(c: &Checkpoint) -> Result<(&'static str, String), String> {
    let prefix = ["model.language_model", "language_model.model", "model"]
        .into_iter()
        .find(|p| c.has(&format!("{p}.embed_tokens.weight")))
        .ok_or("muse_glimmer: missing embed_tokens.weight")?;
    let head = ["lm_head", "language_model.lm_head"]
        .into_iter()
        .find(|p| c.has(&format!("{p}.weight")))
        .map(ToOwned::to_owned)
        .or_else(|| {
            let tied = c
                .text()
                .get("tie_word_embeddings")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            tied.then(|| format!("{prefix}.embed_tokens"))
        })
        .ok_or("muse_glimmer: missing lm_head.weight")?;
    Ok((prefix, head))
}

struct LayerWeights {
    sliding: usize,
    rope_theta: f32,
    input_norm: OpsBuffer,
    post_attn_norm: OpsBuffer,
    pre_ff_norm: OpsBuffer,
    post_ff_norm: OpsBuffer,
    q_proj: NativeProjection,
    k_proj: NativeProjection,
    v_proj: NativeProjection,
    gate_proj: NativeProjection,
    o_proj: NativeProjection,
    mlp_gate_proj: NativeProjection,
    mlp_up_proj: NativeProjection,
    mlp_down_proj: NativeProjection,
}

struct LayerCache {
    is_sliding: bool,
    nk: usize,
    hd: usize,
    kv_int8: bool,
    kv_cap: usize,
    k_cache: OpsBuffer,
    v_cache: OpsBuffer,
    k_scales: Option<OpsBuffer>,
    v_scales: Option<OpsBuffer>,
}

impl LayerCache {
    fn new(gpu: &Linear, nk: usize, hd: usize, sliding: usize, kv_int8: bool) -> Result<Self, String> {
        let is_sliding = sliding > 0;
        let kv_cap = if is_sliding {
            (sliding + PREFILL_CHUNK).next_power_of_two()
        } else {
            256
        };
        let elem_bytes = if kv_int8 { 1 } else { 2 };
        let kv_bytes = kv_cap * nk * hd * elem_bytes;
        let k_cache = OpsBuffer::new(gpu, kv_bytes, false)?;
        let v_cache = OpsBuffer::new(gpu, kv_bytes, false)?;
        let (k_scales, v_scales) = if kv_int8 {
            (
                Some(OpsBuffer::new(gpu, kv_cap * nk * 2, false)?),
                Some(OpsBuffer::new(gpu, kv_cap * nk * 2, false)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            is_sliding,
            nk,
            hd,
            kv_int8,
            kv_cap,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
        })
    }

    fn ensure_cap(&mut self, gpu: &Linear, need_pos: usize, used_pos: usize) -> Result<(), String> {
        if self.is_sliding || need_pos <= self.kv_cap {
            return Ok(());
        }
        let mut new_cap = self.kv_cap.max(256);
        while new_cap < need_pos {
            new_cap *= 2;
        }
        let elem_bytes = if self.kv_int8 { 1 } else { 2 };
        let new_k = OpsBuffer::new(gpu, new_cap * self.nk * self.hd * elem_bytes, false)?;
        let new_v = OpsBuffer::new(gpu, new_cap * self.nk * self.hd * elem_bytes, false)?;
        let mut tape = OpsTape::default();
        let copy_kv = used_pos * self.nk * self.hd * elem_bytes;
        if copy_kv > 0 {
            tape.copy_buf(self.k_cache.as_buf(), new_k.as_buf(), copy_kv);
            tape.copy_buf(self.v_cache.as_buf(), new_v.as_buf(), copy_kv);
        }
        let (new_ks, new_vs) = if self.kv_int8 {
            let ks = OpsBuffer::new(gpu, new_cap * self.nk * 2, false)?;
            let vs = OpsBuffer::new(gpu, new_cap * self.nk * 2, false)?;
            let copy_sc = used_pos * self.nk * 2;
            if copy_sc > 0 {
                tape.copy_buf(self.k_scales.as_ref().unwrap().as_buf(), ks.as_buf(), copy_sc);
                tape.copy_buf(self.v_scales.as_ref().unwrap().as_buf(), vs.as_buf(), copy_sc);
            }
            (Some(ks), Some(vs))
        } else {
            (None, None)
        };
        if !tape.is_empty() {
            tape.execute(gpu, &[])?;
        }
        self.k_cache = new_k;
        self.v_cache = new_v;
        self.k_scales = new_ks;
        self.v_scales = new_vs;
        self.kv_cap = new_cap;
        Ok(())
    }

    fn raw_ptrs(&self, out: &mut Vec<*mut c_void>) {
        out.push(self.k_cache.raw());
        out.push(self.v_cache.raw());
        if let (Some(ks), Some(vs)) = (&self.k_scales, &self.v_scales) {
            out.push(ks.raw());
            out.push(vs.raw());
        }
    }
}

struct MgScratch {
    cap: usize,
    part_splits_cap: usize,
    x_in: OpsBuffer,
    x_cur: OpsBuffer,
    x_norm: OpsBuffer,
    x_h: OpsBuffer,
    x_sum: OpsBuffer,
    attn_q: OpsBuffer,
    attn_k: OpsBuffer,
    attn_v: OpsBuffer,
    attn_gate: OpsBuffer,
    attn_out: OpsBuffer,
    o_out: OpsBuffer,
    post_buf: OpsBuffer,
    mlp_gate: OpsBuffer,
    mlp_up: OpsBuffer,
    mlp_act: OpsBuffer,
    mlp_down: OpsBuffer,
    part_ml: OpsBuffer,
    part_o: OpsBuffer,
    final_h: OpsBuffer,
    logits: OpsBuffer,
    win_ids: OpsBuffer,
    win_vals: OpsBuffer,
    tree_meta: OpsBuffer,
    tree_kv_table: OpsBuffer,
}

impl MgScratch {
    fn new(gpu: &Linear, cfg: &MuseGlimmerConfig, cap: usize) -> Result<Self, String> {
        let h = cfg.hidden;
        let q_dim = cfg.nq * cfg.hd;
        let kv_dim = cfg.nk * cfg.hd;
        let inter = cfg.inter;
        let max_k = h.max(q_dim).max(inter);
        let n_tiles = cfg.unpadded_vocab.div_ceil(512);
        let part_splits_cap = 64usize;

        Ok(Self {
            cap,
            part_splits_cap,
            x_in: OpsBuffer::new(gpu, cap * h * 4, true)?,
            x_cur: OpsBuffer::new(gpu, cap * h * 4, false)?,
            x_norm: OpsBuffer::new(gpu, cap * h * 4, false)?,
            x_h: OpsBuffer::new(gpu, cap * max_k * 2, false)?,
            x_sum: OpsBuffer::new(gpu, cap * (max_k / 64).max(1) * 4, false)?,
            attn_q: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            attn_k: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            attn_v: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            attn_gate: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            attn_out: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            o_out: OpsBuffer::new(gpu, cap * h * 4, false)?,
            post_buf: OpsBuffer::new(gpu, cap * h * 4, false)?,
            mlp_gate: OpsBuffer::new(gpu, cap * inter * 4, false)?,
            mlp_up: OpsBuffer::new(gpu, cap * inter * 4, false)?,
            mlp_act: OpsBuffer::new(gpu, cap * inter * 4, false)?,
            mlp_down: OpsBuffer::new(gpu, cap * h * 4, false)?,
            part_ml: OpsBuffer::new(gpu, 16 * cfg.nq * part_splits_cap * 8, false)?,
            part_o: OpsBuffer::new(gpu, 16 * cfg.nq * part_splits_cap * cfg.hd * 4, false)?,
            final_h: OpsBuffer::new(gpu, 16 * h * 4, false)?,
            logits: OpsBuffer::new(gpu, cfg.vocab * 4, true)?,
            win_ids: OpsBuffer::new(gpu, 16 * n_tiles * 4, true)?,
            win_vals: OpsBuffer::new(gpu, 16 * n_tiles * 4, true)?,
            tree_meta: OpsBuffer::new(gpu, std::mem::size_of::<OpsTreeMeta>(), true)?,
            tree_kv_table: OpsBuffer::new(
                gpu,
                cfg.num_layers * std::mem::size_of::<OpsTreeKvLayerItem>(),
                true,
            )?,
        })
    }

    fn ensure_cap(&mut self, gpu: &Linear, cfg: &MuseGlimmerConfig, need: usize) -> Result<(), String> {
        if need <= self.cap {
            return Ok(());
        }
        let next = need.next_power_of_two().min(PREFILL_CHUNK).max(need);
        let h = cfg.hidden;
        let q_dim = cfg.nq * cfg.hd;
        let kv_dim = cfg.nk * cfg.hd;
        let inter = cfg.inter;
        let max_k = h.max(q_dim).max(inter);
        self.x_in = OpsBuffer::new(gpu, next * h * 4, true)?;
        self.x_cur = OpsBuffer::new(gpu, next * h * 4, false)?;
        self.x_norm = OpsBuffer::new(gpu, next * h * 4, false)?;
        self.x_h = OpsBuffer::new(gpu, next * max_k * 2, false)?;
        self.x_sum = OpsBuffer::new(gpu, next * (max_k / 64).max(1) * 4, false)?;
        self.attn_q = OpsBuffer::new(gpu, next * q_dim * 4, false)?;
        self.attn_k = OpsBuffer::new(gpu, next * kv_dim * 4, false)?;
        self.attn_v = OpsBuffer::new(gpu, next * kv_dim * 4, false)?;
        self.attn_gate = OpsBuffer::new(gpu, next * q_dim * 4, false)?;
        self.attn_out = OpsBuffer::new(gpu, next * q_dim * 4, false)?;
        self.o_out = OpsBuffer::new(gpu, next * h * 4, false)?;
        self.post_buf = OpsBuffer::new(gpu, next * h * 4, false)?;
        self.mlp_gate = OpsBuffer::new(gpu, next * inter * 4, false)?;
        self.mlp_up = OpsBuffer::new(gpu, next * inter * 4, false)?;
        self.mlp_act = OpsBuffer::new(gpu, next * inter * 4, false)?;
        self.mlp_down = OpsBuffer::new(gpu, next * h * 4, false)?;
        self.cap = next;
        Ok(())
    }

    fn ensure_part_splits(&mut self, gpu: &Linear, cfg: &MuseGlimmerConfig, need_splits: usize) -> Result<(), String> {
        let clamped = need_splits.min(128);
        if clamped <= self.part_splits_cap {
            return Ok(());
        }
        let next = clamped.next_power_of_two().min(128);
        self.part_ml = OpsBuffer::new(gpu, 16 * cfg.nq * next * 8, false)?;
        self.part_o = OpsBuffer::new(gpu, 16 * cfg.nq * next * cfg.hd * 4, false)?;
        self.part_splits_cap = next;
        Ok(())
    }
}

type ForwardOut = (Vec<f32>, Option<u32>, Vec<Vec<f32>>);
type VerifyOut = (Vec<u32>, usize, Vec<Vec<f32>>);
type ChunkOut = (Vec<f32>, Vec<u32>, Vec<Vec<f32>>);

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChunkMode {
    Advance,
    EmitLast { need_logits: bool },
    VerifyAll,
}

struct PendingTreeAccept {
    base_pos: usize,
    path: Vec<u8>,
}

pub(crate) struct MuseGlimmerPromptSnap {
    pub(crate) pos: usize,
    kv_caps: Vec<usize>,
    bufs: crate::linear::BufferSnapshot,
}

pub(crate) struct MuseGlimmer {
    cfg: MuseGlimmerConfig,
    embed_name: String,
    embed_id: Option<usize>,
    head_name: String,
    final_norm: OpsBuffer,
    lm_head: NativeProjection,
    layers: Vec<LayerWeights>,
    caches: Vec<LayerCache>,
    scratch: MgScratch,
    taps: Option<OpsBuffer>,
    taps_n: usize,
    kv_int8: bool,
    limit: usize,
    pending_tree_accept: Option<PendingTreeAccept>,
    tree_kv_dirty: bool,
    embed_row_buf: Vec<f32>,
    tape: OpsTape,
}

impl MuseGlimmer {
    pub(crate) fn new(c: &Checkpoint) -> Result<Self, String> {
        let cfg = MuseGlimmerConfig::from_checkpoint(c)?;
        let gpu = c.gpu()?;
        let (prefix, head_name) = resolve_prefixes(c)?;
        let embed_name = format!("{prefix}.embed_tokens");
        let embed_id = c.entry_id(&format!("{embed_name}.weight"));
        let final_norm = upload_f32_tensor(c, gpu, &format!("{prefix}.norm.weight"), cfg.hidden)?;
        let lm_head = load_packed_proj(c, &head_name)?;

        let kv_int8 = c.kv_cache() == KvCacheMode::Int8;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        let mut caches = Vec::with_capacity(cfg.num_layers);

        for i in 0..cfg.num_layers {
            let lp = format!("{prefix}.layers.{i}");
            let ap = format!("{lp}.self_attn");
            let mp = format!("{lp}.mlp");
            let sliding = if cfg.is_sliding[i] { cfg.sliding_window } else { 0 };
            layers.push(LayerWeights {
                sliding,
                rope_theta: cfg.layer_rope_theta[i],
                input_norm: upload_f32_tensor(c, gpu, &format!("{lp}.input_layernorm.weight"), cfg.hidden)?,
                post_attn_norm: upload_f32_tensor(c, gpu, &format!("{lp}.post_attention_layernorm.weight"), cfg.hidden)?,
                pre_ff_norm: upload_f32_tensor(c, gpu, &format!("{lp}.pre_feedforward_layernorm.weight"), cfg.hidden)?,
                post_ff_norm: upload_f32_tensor(c, gpu, &format!("{lp}.post_feedforward_layernorm.weight"), cfg.hidden)?,
                q_proj: load_packed_proj(c, &format!("{ap}.q_proj"))?,
                k_proj: load_packed_proj(c, &format!("{ap}.k_proj"))?,
                v_proj: load_packed_proj(c, &format!("{ap}.v_proj"))?,
                gate_proj: load_packed_proj(c, &format!("{ap}.gate_proj"))?,
                o_proj: load_packed_proj(c, &format!("{ap}.o_proj"))?,
                mlp_gate_proj: load_packed_proj(c, &format!("{mp}.gate_proj"))?,
                mlp_up_proj: load_packed_proj(c, &format!("{mp}.up_proj"))?,
                mlp_down_proj: load_packed_proj(c, &format!("{mp}.down_proj"))?,
            });
            caches.push(LayerCache::new(gpu, cfg.nk, cfg.hd, sliding, kv_int8)?);
        }

        let scratch = MgScratch::new(gpu, &cfg, 16)?;
        let limit = cfg.max_pos;
        let h = cfg.hidden;
        Ok(Self {
            cfg,
            embed_name,
            embed_id,
            head_name,
            final_norm,
            lm_head,
            layers,
            caches,
            scratch,
            taps: None,
            taps_n: 0,
            kv_int8,
            limit,
            pending_tree_accept: None,
            tree_kv_dirty: true,
            embed_row_buf: Vec::with_capacity(h),
            tape: OpsTape::default(),
        })
    }

    pub(crate) fn head_name(&self) -> &str {
        &self.head_name
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.cfg.unpadded_vocab
    }

    pub(crate) fn context_limit(&self) -> usize {
        self.limit
    }

    pub(crate) fn set_context_limit(&mut self, max_len: usize) {
        self.limit = max_len.min(self.cfg.max_pos);
    }

    pub(crate) fn can_verify(&self) -> bool {
        true
    }

    fn refresh_tree_kv_table(&mut self) {
        if !self.tree_kv_dirty {
            return;
        }
        let n = self.layers.len();
        let items = self.scratch.tree_kv_table.as_mut_slice::<OpsTreeKvLayerItem>(n);
        for (i, (lc, lw)) in self.caches.iter().zip(&self.layers).enumerate() {
            items[i] = OpsTreeKvLayerItem {
                k_addr: lc.k_cache.gpu_address(),
                v_addr: lc.v_cache.gpu_address(),
                ks_addr: lc.k_scales.as_ref().map_or(0, OpsBuffer::gpu_address),
                vs_addr: lc.v_scales.as_ref().map_or(0, OpsBuffer::gpu_address),
                nk: lc.nk as u32,
                head_dim: lc.hd as u32,
                kv_cap: lc.kv_cap as u32,
                sliding: lw.sliding as u32,
            };
        }
        self.tree_kv_dirty = false;
    }

    fn encode_pending_tree_accept(&mut self) {
        let Some(p) = self.pending_tree_accept.take() else {
            return;
        };
        let keep = p.path.len();
        if !p.path.iter().enumerate().any(|(j, &idx)| idx as usize != j) {
            return;
        }
        self.refresh_tree_kv_table();
        let mut path_arr = [0u8; 16];
        for (j, &idx) in p.path.iter().enumerate().take(16) {
            path_arr[j] = idx;
        }
        let mut extra = Vec::with_capacity(self.caches.len() * 4);
        for lc in &self.caches {
            extra.push(lc.k_cache.as_buf());
            extra.push(lc.v_cache.as_buf());
            if let (Some(ks), Some(vs)) = (&lc.k_scales, &lc.v_scales) {
                extra.push(ks.as_buf());
                extra.push(vs.as_buf());
            }
        }
        self.tape.tree_accept_kv_batch(
            self.scratch.tree_kv_table.as_buf(),
            self.caches.len(),
            self.cfg.nk,
            OpsTreeKvParams {
                base_pos: p.base_pos as u32,
                keep: keep as u32,
                nk: self.cfg.nk as u32,
                head_dim: self.cfg.hd as u32,
                kv_cap: 0,
                sliding: 0,
                kv_int8: u32::from(self.kv_int8),
                pad0: self.caches.len() as u32,
                path: path_arr,
            },
            &extra,
        );
    }

    fn flush_pending_tree_accept(&mut self, gpu: &Linear) -> Result<(), String> {
        if self.pending_tree_accept.is_none() {
            return Ok(());
        }
        self.tape.clear();
        self.encode_pending_tree_accept();
        if !self.tape.is_empty() {
            self.tape.execute(gpu, &[])?;
            self.tape.clear();
        }
        Ok(())
    }

    pub(crate) fn advance_tokens(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(), String> {
        let mut pos = start_pos;
        for chunk in tokens.chunks(PREFILL_CHUNK) {
            if crate::interrupted() {
                return Err("interrupted".into());
            }
            let _ = self.forward_chunk(c, chunk, pos, ChunkMode::Advance, None, None, 0)?;
            pos += chunk.len();
        }
        Ok(())
    }

    pub(crate) fn forward_tokens(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
    ) -> Result<(Vec<f32>, u32), String> {
        let (logits, tok, _) =
            self.forward_tokens_capturing(c, tokens, start_pos, need_logits, true, None)?;
        Ok((logits, tok.unwrap_or(0)))
    }

    pub(crate) fn forward_tokens_capturing(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        emit_last: bool,
        capture_layers: Option<&[usize]>,
    ) -> Result<ForwardOut, String> {
        let total = tokens.len();
        let cap_tail_start = total.saturating_sub(2048);
        let mut captured_all = Vec::new();
        let mut pos = start_pos;
        let mut offset = 0usize;
        let mut last_logits = Vec::new();
        let mut last_tok = None;

        for chunk in tokens.chunks(PREFILL_CHUNK) {
            if crate::interrupted() {
                return Err("interrupted".into());
            }
            let is_last = offset + chunk.len() == total;
            let mode = if is_last && (emit_last || need_logits) {
                ChunkMode::EmitLast { need_logits }
            } else {
                ChunkMode::Advance
            };
            let (chunk_caps, skip) = match capture_layers {
                Some(layers) if offset + chunk.len() > cap_tail_start => {
                    (Some(layers), cap_tail_start.saturating_sub(offset))
                }
                _ => (None, 0),
            };
            let (logits, winners, cap) =
                self.forward_chunk(c, chunk, pos, mode, chunk_caps, None, skip)?;
            captured_all.extend(cap);
            if is_last {
                last_logits = logits;
                last_tok = winners.into_iter().next();
            }
            pos += chunk.len();
            offset += chunk.len();
        }
        Ok((last_logits, last_tok, captured_all))
    }

    pub(crate) fn verify_greedy_capturing(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start: usize,
        capture_layers: Option<&[usize]>,
    ) -> Result<VerifyOut, String> {
        if tokens.is_empty() || tokens.len() > 16 {
            return Err(format!("muse_glimmer verify window {} out of 1..=16", tokens.len()));
        }
        if tokens.len() == 1 {
            let (_, ids, captured) = self.forward_chunk(
                c,
                tokens,
                start,
                ChunkMode::EmitLast { need_logits: false },
                capture_layers,
                None,
                0,
            )?;
            return Ok((ids, 0, captured));
        }
        let (_, target_ids, mut captured) =
            self.forward_chunk(c, tokens, start, ChunkMode::VerifyAll, capture_layers, None, 0)?;
        let accepted = target_ids
            .iter()
            .zip(&tokens[1..])
            .take_while(|(a, b)| a == b)
            .count();
        let keep = accepted + 1;
        if capture_layers.is_some() {
            captured.truncate(keep);
        }
        Ok((target_ids[..keep].to_vec(), 0, captured))
    }

    pub(crate) fn verify_tree_capturing(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        parents: &[i8],
        start: usize,
        capture_layers: Option<&[usize]>,
    ) -> Result<VerifyOut, String> {
        let n = tokens.len();
        if n != parents.len() || !(2..=16).contains(&n) || parents[0] != -1 {
            return Err(format!("muse_glimmer invalid tree verify window len={n}"));
        }
        let mut meta = OpsTreeMeta {
            tree_mode: 1,
            parents: [-1i8; 16],
            depths: [0u8; 16],
            anc_mask: [0u16; 16],
        };
        meta.anc_mask[0] = 1u16;
        for i in 1..n {
            let p = parents[i];
            if p < 0 || (p as usize) >= i {
                return Err(format!("muse_glimmer invalid tree parent {p} at node {i}"));
            }
            meta.parents[i] = p;
            meta.depths[i] = meta.depths[p as usize] + 1;
            meta.anc_mask[i] = meta.anc_mask[p as usize] | (1u16 << i);
        }
        self.scratch.tree_meta.as_mut_slice::<OpsTreeMeta>(1)[0] = meta;
        let tree_buf = self.scratch.tree_meta.as_buf();
        let (_, target_ids, mut captured) = self.forward_chunk(
            c,
            tokens,
            start,
            ChunkMode::VerifyAll,
            capture_layers,
            Some(tree_buf),
            0,
        )?;

        let mut path: Vec<u8> = Vec::with_capacity(n);
        let mut emitted: Vec<u32> = Vec::with_capacity(n);
        let mut cur = 0usize;
        path.push(0);
        loop {
            let pred = target_ids[cur];
            emitted.push(pred);
            if let Some(child) =
                (cur + 1..n).find(|&j| parents[j] as usize == cur && tokens[j] == pred)
            {
                path.push(child as u8);
                cur = child;
            } else {
                break;
            }
        }
        let path_captured = if capture_layers.is_some() && captured.len() == n {
            path.iter()
                .map(|&idx| std::mem::take(&mut captured[idx as usize]))
                .collect()
        } else {
            Vec::new()
        };
        if path.iter().enumerate().any(|(j, &idx)| idx as usize != j) {
            self.pending_tree_accept = Some(PendingTreeAccept {
                base_pos: start,
                path,
            });
        }
        Ok((emitted, 0, path_captured))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        base_pos: usize,
        mode: ChunkMode,
        external_taps: Option<&[usize]>,
        tree_meta: Option<OpsBuf>,
        capture_skip: usize,
    ) -> Result<ChunkOut, String> {
        let count = tokens.len();
        if count == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let gpu = c.gpu()?;
        let h = self.cfg.hidden;
        let q_dim = self.cfg.nq * self.cfg.hd;
        let inter = self.cfg.inter;
        let need_pos = base_pos + count;

        self.scratch.ensure_cap(gpu, &self.cfg, count)?;
        for lc in &mut self.caches {
            let old_cap = lc.kv_cap;
            lc.ensure_cap(gpu, need_pos, base_pos)?;
            if lc.kv_cap != old_cap {
                self.tree_kv_dirty = true;
            }
        }
        if count <= 16 {
            let max_splits = need_pos.div_ceil(128).clamp(1, 128);
            self.scratch.ensure_part_splits(gpu, &self.cfg, max_splits)?;
        }

        // Ensure shared taps buffer when external DFlash2 capture is requested.
        let tap_ids: &[usize] = external_taps.unwrap_or(&[]);
        if !tap_ids.is_empty() {
            let need_bytes = tap_ids.len() * self.scratch.cap * h * 4;
            let realloc = self.taps.as_ref().is_none_or(|b| b.bytes() < need_bytes)
                || self.taps_n < tap_ids.len();
            if realloc {
                self.taps = Some(OpsBuffer::new(gpu, need_bytes, true)?);
                self.taps_n = tap_ids.len();
            }
        }
        let taps_buf_opt = (!tap_ids.is_empty()).then(|| self.taps.as_ref().unwrap().as_buf());

        // Populate raw token embeddings into shared `x_in`; unweighted RMSNorm runs on GPU.
        {
            let x_in = self.scratch.x_in.as_mut_slice::<f32>(count * h);
            for (t, &tok) in tokens.iter().enumerate() {
                self.embed_row_buf.clear();
                match self.embed_id {
                    Some(id) => c.row_into_by_id(id, &self.embed_name, tok as usize, &mut self.embed_row_buf)?,
                    None => c.row_into(&self.embed_name, tok as usize, &mut self.embed_row_buf)?,
                };
                if self.embed_row_buf.len() != h {
                    return Err(format!(
                        "muse_glimmer: embed row width {} != {h}",
                        self.embed_row_buf.len()
                    ));
                }
                x_in[t * h..(t + 1) * h].copy_from_slice(&self.embed_row_buf);
            }
        }

        self.tape.clear();
        self.encode_pending_tree_accept();

        let use_nax = count > 16;
        let xh = self.scratch.x_h.as_buf();
        let xs = self.scratch.x_sum.as_buf();
        let attn_scale = (self.cfg.hd as f32).sqrt().recip();

        // 1) Unweighted embedding RMSNorm (`x_in` -> `x_cur`)
        self.tape.rms_norm(
            self.scratch.x_in.as_buf(),
            None,
            None,
            self.scratch.x_cur.as_buf(),
            count,
            h,
            self.cfg.rms_eps,
            0.0,
        );

        // 2) Transformer layers
        for (l, (layer, lc)) in self.layers.iter().zip(&self.caches).enumerate() {
            // Input unit-offset RMSNorm: `(1 + gamma) * rms_norm(x_cur)`
            self.tape.rms_norm(
                self.scratch.x_cur.as_buf(),
                None,
                Some(layer.input_norm.as_buf()),
                self.scratch.x_norm.as_buf(),
                count,
                h,
                self.cfg.rms_eps,
                1.0,
            );

            if use_nax {
                self.tape.prep_half_sum(self.scratch.x_norm.as_buf(), xh, xs, count, h);
            }
            self.tape.project_multi(
                &[
                    (layer.q_proj, self.scratch.attn_q.as_buf()),
                    (layer.k_proj, self.scratch.attn_k.as_buf()),
                    (layer.v_proj, self.scratch.attn_v.as_buf()),
                    (layer.gate_proj, self.scratch.attn_gate.as_buf()),
                ],
                self.scratch.x_norm.as_buf(),
                xh,
                xs,
                count,
                use_nax,
            );

            // Unweighted QK RMSNorm + Q scale (`qk_scale_factor`) + conditional NeoX RoPE (`theta > 0`) / NoPE (`theta == 0`)
            self.tape.qk_norm_rope_ex(
                self.scratch.attn_q.as_buf(),
                None,
                tree_meta,
                count,
                self.cfg.nq,
                self.cfg.hd,
                base_pos,
                2,
                self.cfg.rms_eps,
                layer.rope_theta,
                self.cfg.qk_scale_factor,
            );
            self.tape.qk_norm_rope_ex(
                self.scratch.attn_k.as_buf(),
                None,
                tree_meta,
                count,
                self.cfg.nk,
                self.cfg.hd,
                base_pos,
                2,
                self.cfg.rms_eps,
                layer.rope_theta,
                1.0,
            );

            let attn_p = OpsAttnParams {
                count: count as u32,
                base_pos: base_pos as u32,
                nq: self.cfg.nq as u32,
                nk: self.cfg.nk as u32,
                head_dim: self.cfg.hd as u32,
                kv_cap: lc.kv_cap as u32,
                sliding: layer.sliding as u32,
                d_rel: 0,
                rel_extent: 0,
                has_sink: 0,
                has_gate: 1,
                kv_int8: u32::from(self.kv_int8),
                scale: attn_scale,
                splits: SPLIT_K_PARTS,
                k_clip_thresh: 0.0,
                v_norm_eps: 0.0,
            };

            self.tape.kv_write(
                self.scratch.attn_k.as_buf(),
                self.scratch.attn_v.as_buf(),
                lc.k_cache.as_buf(),
                lc.v_cache.as_buf(),
                lc.k_scales.as_ref().map(OpsBuffer::as_buf),
                lc.v_scales.as_ref().map(OpsBuffer::as_buf),
                attn_p,
            );

            self.tape.attn_flash_tree(
                self.scratch.attn_q.as_buf(),
                lc.k_cache.as_buf(),
                lc.v_cache.as_buf(),
                lc.k_scales.as_ref().map(OpsBuffer::as_buf),
                lc.v_scales.as_ref().map(OpsBuffer::as_buf),
                None,
                None,
                None,
                Some(self.scratch.attn_gate.as_buf()),
                self.scratch.attn_out.as_buf(),
                Some(self.scratch.part_ml.as_buf()),
                Some(self.scratch.part_o.as_buf()),
                tree_meta,
                attn_p,
            );

            if use_nax {
                self.tape.prep_half_sum(self.scratch.attn_out.as_buf(), xh, xs, count, q_dim);
            }
            self.tape.project(
                layer.o_proj,
                self.scratch.attn_out.as_buf(),
                xh,
                xs,
                self.scratch.o_out.as_buf(),
                count,
                use_nax,
            );

            // Post-attention unit-offset sandwich norm + fused residual add & pre-FF unit-offset norm
            self.tape.rms_norm(
                self.scratch.o_out.as_buf(),
                None,
                Some(layer.post_attn_norm.as_buf()),
                self.scratch.post_buf.as_buf(),
                count,
                h,
                self.cfg.post_norm_eps,
                1.0,
            );
            self.tape.rms_norm(
                self.scratch.post_buf.as_buf(),
                Some(self.scratch.x_cur.as_buf()),
                Some(layer.pre_ff_norm.as_buf()),
                self.scratch.x_norm.as_buf(),
                count,
                h,
                self.cfg.rms_eps,
                1.0,
            );

            // SwiGLU MLP
            if use_nax {
                self.tape.prep_half_sum(self.scratch.x_norm.as_buf(), xh, xs, count, h);
            }
            self.tape.project_multi(
                &[
                    (layer.mlp_gate_proj, self.scratch.mlp_gate.as_buf()),
                    (layer.mlp_up_proj, self.scratch.mlp_up.as_buf()),
                ],
                self.scratch.x_norm.as_buf(),
                xh,
                xs,
                count,
                use_nax,
            );
            self.tape.swiglu_mul(
                self.scratch.mlp_gate.as_buf(),
                self.scratch.mlp_up.as_buf(),
                self.scratch.mlp_act.as_buf(),
                count * inter,
            );
            if use_nax {
                self.tape.prep_half_sum(self.scratch.mlp_act.as_buf(), xh, xs, count, inter);
            }
            self.tape.project(
                layer.mlp_down_proj,
                self.scratch.mlp_act.as_buf(),
                xh,
                xs,
                self.scratch.mlp_down.as_buf(),
                count,
                use_nax,
            );

            // Post-FF unit-offset sandwich norm + residual add
            self.tape.rms_norm(
                self.scratch.mlp_down.as_buf(),
                None,
                Some(layer.post_ff_norm.as_buf()),
                self.scratch.post_buf.as_buf(),
                count,
                h,
                self.cfg.post_norm_eps,
                1.0,
            );
            self.tape.add_resid(
                self.scratch.x_cur.as_buf(),
                self.scratch.post_buf.as_buf(),
                count * h,
            );

            // Optional DFlash2 target-layer hidden state capture
            if let Some(taps_buf) = taps_buf_opt {
                if let Some(ti) = tap_ids.iter().position(|&id| id == l) {
                    self.tape.copy_buf(
                        self.scratch.x_cur.as_buf(),
                        taps_buf.at(ti * count * h * 4),
                        count * h * 4,
                    );
                }
            }
        }

        let n_tiles = self.cfg.unpadded_vocab.div_ceil(512);
        let final_tap = taps_buf_opt
            .and_then(|tb| tap_ids.iter().position(|&id| id == self.cfg.num_layers).map(|ti| (tb, ti)));

        if let Some((taps_buf, ti)) = final_tap {
            self.tape.rms_norm(
                self.scratch.x_cur.as_buf(),
                None,
                Some(self.final_norm.as_buf()),
                taps_buf.at(ti * count * h * 4),
                count,
                h,
                self.cfg.rms_eps,
                0.0,
            );
        }

        match mode {
            ChunkMode::Advance => {}
            ChunkMode::VerifyAll => {
                self.tape.rms_norm(
                    self.scratch.x_cur.as_buf(),
                    None,
                    Some(self.final_norm.as_buf()),
                    self.scratch.final_h.as_buf(),
                    count,
                    h,
                    self.cfg.rms_eps,
                    0.0,
                );
                if self.lm_head.is_affine4_g64() {
                    self.tape.prep_half_sum(self.scratch.final_h.as_buf(), xh, xs, count, h);
                }
                self.tape.lm_head_batch_scaled(
                    self.lm_head,
                    self.scratch.final_h.as_buf(),
                    xh,
                    xs,
                    Some(self.scratch.win_ids.as_buf()),
                    Some(self.scratch.win_vals.as_buf()),
                    None,
                    self.scratch.logits.as_buf(),
                    count,
                    h,
                    self.cfg.vocab,
                    self.cfg.unpadded_vocab,
                    false,
                    self.cfg.output_multiplier,
                    self.cfg.final_logit_softcapping,
                    n_tiles,
                );
            }
            ChunkMode::EmitLast { need_logits } => {
                self.tape.rms_norm(
                    self.scratch.x_cur.at((count - 1) * h * 4),
                    None,
                    Some(self.final_norm.as_buf()),
                    self.scratch.final_h.as_buf(),
                    1,
                    h,
                    self.cfg.rms_eps,
                    0.0,
                );
                if need_logits {
                    self.tape.project(
                        self.lm_head,
                        self.scratch.final_h.as_buf(),
                        OpsBuf::NULL,
                        OpsBuf::NULL,
                        self.scratch.logits.as_buf(),
                        1,
                        false,
                    );
                    self.tape.logit_scale_softcap_greedy(
                        self.scratch.logits.as_buf(),
                        self.scratch.win_ids.as_buf(),
                        self.scratch.win_vals.as_buf(),
                        self.cfg.vocab,
                        self.cfg.unpadded_vocab,
                        self.cfg.output_multiplier,
                        self.cfg.final_logit_softcapping,
                    );
                } else {
                    self.tape.lm_head_greedy_scaled(
                        self.lm_head,
                        self.scratch.final_h.as_buf(),
                        self.scratch.win_ids.as_buf(),
                        self.scratch.win_vals.as_buf(),
                        self.scratch.logits.as_buf(),
                        self.cfg.vocab,
                        self.cfg.unpadded_vocab,
                        self.cfg.output_multiplier,
                        self.cfg.final_logit_softcapping,
                    );
                }
            }
        }

        self.tape.execute(gpu, &[])?;
        self.tape.clear();

        let mut captured = Vec::new();
        if !tap_ids.is_empty() && capture_skip < count {
            let n_taps = tap_ids.len();
            let taps_sl = self.taps.as_ref().unwrap().as_slice::<f32>(n_taps * count * h);
            captured.reserve(count - capture_skip);
            for row in capture_skip..count {
                let mut cat = Vec::with_capacity(n_taps * h);
                for ti in 0..n_taps {
                    let off = (ti * count + row) * h;
                    cat.extend_from_slice(&taps_sl[off..off + h]);
                }
                captured.push(cat);
            }
        }

        if mode == ChunkMode::Advance {
            return Ok((Vec::new(), Vec::new(), captured));
        }

        let n_rows = if mode == ChunkMode::VerifyAll { count } else { 1 };
        let wids = self.scratch.win_ids.as_slice::<u32>(n_rows * n_tiles);
        let wvals = self.scratch.win_vals.as_slice::<f32>(n_rows * n_tiles);
        let mut winners = Vec::with_capacity(n_rows);
        for row in 0..n_rows {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0u32;
            let r_off = row * n_tiles;
            for (&id, &v) in wids[r_off..r_off + n_tiles]
                .iter()
                .zip(wvals[r_off..r_off + n_tiles].iter())
            {
                if v > best_v || (v == best_v && id < best_i) {
                    best_v = v;
                    best_i = id;
                }
            }
            winners.push(best_i);
        }

        let logits = if matches!(mode, ChunkMode::EmitLast { need_logits: true }) {
            self.scratch
                .logits
                .as_slice::<f32>(self.cfg.unpadded_vocab)
                .to_vec()
        } else {
            Vec::new()
        };
        Ok((logits, winners, captured))
    }

    pub(crate) fn snapshot_prompt(&mut self, c: &Checkpoint, pos: usize) -> Option<MuseGlimmerPromptSnap> {
        let gpu = c.gpu().ok()?;
        self.flush_pending_tree_accept(gpu).ok()?;
        let mut ptrs = Vec::with_capacity(self.caches.len() * 4);
        let mut kv_caps = Vec::with_capacity(self.caches.len());
        for lc in &self.caches {
            kv_caps.push(lc.kv_cap);
            lc.raw_ptrs(&mut ptrs);
        }
        let bufs = gpu.clone_buffers(&ptrs)?;
        Some(MuseGlimmerPromptSnap { pos, kv_caps, bufs })
    }

    pub(crate) fn restore_prompt_snapshot(
        &mut self,
        c: &Checkpoint,
        snap: &MuseGlimmerPromptSnap,
    ) -> bool {
        let Ok(gpu) = c.gpu() else { return false };
        self.pending_tree_accept = None;
        if snap.kv_caps.len() != self.caches.len() {
            return false;
        }
        for (lc, &cap) in self.caches.iter_mut().zip(&snap.kv_caps) {
            if lc.kv_cap != cap {
                let old_cap = lc.kv_cap;
                if lc.ensure_cap(gpu, cap, 0).is_err() || lc.kv_cap != cap {
                    return false;
                }
                if lc.kv_cap != old_cap {
                    self.tree_kv_dirty = true;
                }
            }
        }
        let mut ptrs = Vec::with_capacity(self.caches.len() * 4);
        for lc in &self.caches {
            lc.raw_ptrs(&mut ptrs);
        }
        gpu.restore_buffers(&snap.bufs, &ptrs)
    }

    pub(crate) fn clone_live(&mut self, c: &Checkpoint, pos: usize) -> Option<Self> {
        if pos == 0 {
            return None;
        }
        let gpu = c.gpu().ok()?;
        self.flush_pending_tree_accept(gpu).ok()?;
        let mut cloned = Self::new(c).ok()?;
        cloned.set_context_limit(self.limit);
        for (dst, src) in cloned.caches.iter_mut().zip(&self.caches) {
            if dst.kv_cap < src.kv_cap && dst.ensure_cap(gpu, src.kv_cap, 0).is_err() {
                return None;
            }
        }
        let mut src_ptrs = Vec::with_capacity(self.caches.len() * 4);
        let mut dst_ptrs = Vec::with_capacity(self.caches.len() * 4);
        for lc in &self.caches {
            lc.raw_ptrs(&mut src_ptrs);
        }
        for lc in &cloned.caches {
            lc.raw_ptrs(&mut dst_ptrs);
        }
        let snap = gpu.clone_buffers(&src_ptrs)?;
        if !gpu.restore_buffers(&snap, &dst_ptrs) {
            return None;
        }
        Some(cloned)
    }
}
