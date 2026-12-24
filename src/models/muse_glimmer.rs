//! Muse-Glimmer (`muse_glimmer_text`) plug-in decoder composed from
//! [`crate::backend::ComputeBackend`] + [`crate::primitives`].

use crate::Checkpoint;
use crate::backend::{
    ArenaLayout, BufRef, DeviceBuf, NormMode, OpStream, PRIM_FLAG_BF16_ROUND,
    PRIM_FLAG_HAS_RESIDUAL, PRIM_FLAG_RES_BF16_ROUND, VecOp, WeightRef,
};
use crate::lora::DenseLora;
use crate::models::{
    CPU_PREFILL_TILE, Cfg, DenseLoraGpu, DeviceKvPool, DeviceSnap, GPU_MAX_TILE, HeadReq,
    LoraGpuPacker, ModelBackend, PluginPromptSnap, TileOut, apply_dense_lora_batch,
    emit_dense_lora_group, emit_device_head, load_vec, read_device_head, run_device_tiles,
};
use crate::primitives::attention::{GqaCache, GqaConfig, KvSnapshot};
use crate::primitives::norm::{
    apply_rope_neox_in_place, bf16_round_in_place, rms_norm_unit_offset,
    rms_norm_unweighted_in_place, rms_norm_weighted, sigmoid, silu, softcap,
};
use serde_json::Value;
use std::rc::Rc;

#[derive(Clone, Debug)]
struct MuseGlimmerConfig {
    hidden_size: usize,
    num_layers: usize,
    vocab_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    sliding_window: usize,
    rms_eps: f32,
    post_norm_eps: f32,
    qk_scale_factor: f32,
    output_multiplier: f32,
    final_logit_softcapping: f32,
    is_sliding: Vec<bool>,
    layer_rope_theta: Vec<f32>,
}

impl MuseGlimmerConfig {
    fn parse(raw: &Value) -> Result<Self, String> {
        let c = Cfg(raw);
        let hidden_size = c.req_usize(&["hidden_size"], "muse_glimmer")?;
        let num_layers = c.req_usize(&["num_hidden_layers"], "muse_glimmer")?;
        let vocab_size = c.req_usize(&["vocab_size"], "muse_glimmer")?;
        let num_heads = c.req_usize(&["num_attention_heads"], "muse_glimmer")?;
        let num_kv_heads = c.req_usize(&["num_key_value_heads"], "muse_glimmer")?;
        let head_dim = c.opt_usize(&["head_dim"], hidden_size / num_heads);
        let intermediate_size = c.req_usize(&["intermediate_size"], "muse_glimmer")?;
        let sliding_window = c.opt_usize(&["sliding_window"], 2048);

        let is_sliding: Vec<bool> = match raw.get("layer_types").and_then(Value::as_array) {
            Some(arr) if arr.len() == num_layers => arr.iter().map(|v| v.as_str() == Some("sliding_attention")).collect(),
            Some(_) => return Err("muse_glimmer config: layer_types length mismatch".into()),
            None => (0..num_layers).map(|i| !(i + 1).is_multiple_of(4)).collect(),
        };
        let default_theta = raw.get("rope_parameters").and_then(|r| r.get("rope_theta"))
            .or_else(|| raw.get("rope_theta")).and_then(Value::as_f64).map_or(500_000.0, |v| v as f32);
        let layer_rope_theta = match raw.get("layer_rope_theta").and_then(Value::as_array) {
            Some(arr) if arr.len() == num_layers => arr.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect(),
            Some(_) => return Err("muse_glimmer config: layer_rope_theta length mismatch".into()),
            None => is_sliding.iter().map(|&s| if s { default_theta } else { 0.0 }).collect(),
        };
        Ok(Self {
            hidden_size, num_layers, vocab_size, num_heads, num_kv_heads, head_dim, intermediate_size,
            sliding_window, is_sliding, layer_rope_theta,
            rms_eps: c.opt_f32(&["rms_norm_eps"], 1e-5),
            post_norm_eps: c.opt_f32(&["post_norm_eps"], 1e-8),
            qk_scale_factor: c.opt_f32(&["qk_scale_factor"], 1.0),
            output_multiplier: c.opt_f32(&["output_multiplier"], 1.0),
            final_logit_softcapping: c.opt_f32(&["final_logit_softcapping"], 0.0),
        })
    }
}

struct MgLayer {
    rope_theta: f32,
    norms: [Vec<f32>; 4], // input, post_attn, pre_ff, post_ff
    keys: [String; 8],    // q, k, v, gate, o, mlp_gate, mlp_up, mlp_down
    loras: [Option<DenseLora>; 8],
}

#[derive(Clone, Copy)]
struct MgLayerGpu {
    norm_offs: [usize; 4],
    w: [WeightRef; 8],
    loras: [Option<DenseLoraGpu>; 8],
}

struct MgDeviceState {
    aux_buf: DeviceBuf,
    lora_buf: Option<Rc<DeviceBuf>>,
    lora_tmp_slot_bytes: usize,
    final_norm_off: usize,
    arena: DeviceBuf,
    io_buf: DeviceBuf,
    off_h: usize, off_normed: usize, off_q: usize, off_k: usize, off_v: usize, off_gate: usize,
    off_attn_out: usize, off_o_out: usize, off_post: usize, off_mlp_g: usize, off_mlp_u: usize,
    off_mlp_act: usize, off_mlp_d: usize, off_final_h: usize, off_logits: usize, off_lora_tmp: usize,
    io_x_in: usize, io_hidden_out: usize, io_greedy_tiles: usize, io_logits_out: usize,
    kv: DeviceKvPool,
    layers: Vec<MgLayerGpu>,
    lm_head: Option<WeightRef>,
    head_lora: Option<DenseLoraGpu>,
    ops: OpStream,
}

pub(crate) struct MuseGlimmer {
    cfg: MuseGlimmerConfig,
    embed_base: String,
    head_base: String,
    final_norm: Vec<f32>,
    head_lora: Option<DenseLora>,
    layers: Vec<MgLayer>,
    kv_caches: Vec<GqaCache>,
    scores_scratch: Vec<f32>,
    rel_scratch: Vec<f32>,
    device: Option<MgDeviceState>,
    device_attempted: bool,
}

impl MuseGlimmer {
    pub(crate) fn new(c: &Checkpoint) -> Result<Self, String> {
        let cfg = MuseGlimmerConfig::parse(c.text())?;
        let prefix = ["model.language_model", "language_model.model", "model"].into_iter()
            .find(|p| c.has(&format!("{p}.embed_tokens.weight")))
            .ok_or("muse_glimmer: missing embed_tokens.weight")?;
        let head_base = ["lm_head", "language_model.lm_head"].into_iter()
            .find(|p| c.has(&format!("{p}.weight")))
            .ok_or("muse_glimmer: missing lm_head.weight")?.to_owned();

        let h = cfg.hidden_size;
        let (q_dim, kv_dim, inter) = (cfg.num_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim, cfg.intermediate_size);
        let proj_dims = [(q_dim, h), (kv_dim, h), (kv_dim, h), (q_dim, h), (h, q_dim), (inter, h), (inter, h), (h, inter)];
        let final_norm = load_vec(c, &format!("{prefix}.norm.weight"), h)?;
        let (kv_fp16, attn_scale) = (c.kv_fp16(), (cfg.head_dim as f32).sqrt().recip());
        let (mut layers, mut kv_caches) = (Vec::with_capacity(cfg.num_layers), Vec::with_capacity(cfg.num_layers));
        let mut matched_loras = 0usize;

        for i in 0..cfg.num_layers {
            let lp = format!("{prefix}.layers.{i}");
            let norms = [
                load_vec(c, &format!("{lp}.input_layernorm.weight"), h)?,
                load_vec(c, &format!("{lp}.post_attention_layernorm.weight"), h)?,
                load_vec(c, &format!("{lp}.pre_feedforward_layernorm.weight"), h)?,
                load_vec(c, &format!("{lp}.post_feedforward_layernorm.weight"), h)?,
            ];
            let keys = [
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj",
                "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
            ].map(|s| format!("{lp}.{s}.weight"));
            let mut loras: [Option<DenseLora>; 8] = std::array::from_fn(|_| None);
            if let Some(adapter) = c.lora() {
                for (p, (k, &(od, id))) in keys.iter().zip(&proj_dims).enumerate() {
                    if let Some(d) = adapter.dense_for(k, od, id)? {
                        loras[p] = Some(d.clone());
                        matched_loras += 1;
                    }
                }
            }
            layers.push(MgLayer { rope_theta: cfg.layer_rope_theta[i], norms, keys, loras });
            kv_caches.push(GqaCache::new(GqaConfig::standard(
                cfg.num_heads, cfg.num_kv_heads, cfg.head_dim,
                cfg.is_sliding[i].then_some(cfg.sliding_window), attn_scale, kv_fp16,
            ))?);
        }
        let head_lora = if let Some(adapter) = c.lora() {
            let hl = adapter.dense_for(&format!("{head_base}.weight"), cfg.vocab_size, h)?.cloned();
            if hl.is_some() { matched_loras += 1; }
            if matched_loras == 0 {
                return Err("muse_glimmer: lora adapter matched 0 linear projections".into());
            }
            hl
        } else { None };

        Ok(Self {
            embed_base: format!("{prefix}.embed_tokens"), head_base, cfg, final_norm, head_lora, layers, kv_caches,
            scores_scratch: Vec::with_capacity(2048), rel_scratch: Vec::new(),
            device: None, device_attempted: false,
        })
    }

    fn try_init_device(&mut self, c: &Checkpoint) -> Result<bool, String> {
        if self.device.is_some() { return Ok(true); }
        if self.device_attempted || !c.supports_resident_projections() {
            self.device_attempted = true;
            return Ok(false);
        }
        self.device_attempted = true;

        let mut layer_w = Vec::with_capacity(self.cfg.num_layers);
        for l in &self.layers {
            let mut ws = Vec::with_capacity(8);
            for k in &l.keys {
                let Some(w) = c.packed_weight_ref(k)? else { return Ok(false); };
                ws.push(w);
            }
            layer_w.push(ws.try_into().expect("8 weights"));
        }
        let lm_head = c.packed_weight_ref(&format!("{}.weight", self.head_base))?;

        let backend = c.compute_backend()?;
        let (h, q_dim, kv_dim, inter) = (
            self.cfg.hidden_size, self.cfg.num_heads * self.cfg.head_dim,
            self.cfg.num_kv_heads * self.cfg.head_dim, self.cfg.intermediate_size,
        );
        let vocab = lm_head.map_or(self.cfg.vocab_size, |w| w.rows);

        let mut aux_l = ArenaLayout::default();
        let final_norm_off = aux_l.alloc_f32(h);
        let norm_offs: Vec<[usize; 4]> = (0..self.cfg.num_layers)
            .map(|_| [aux_l.alloc_f32(h), aux_l.alloc_f32(h), aux_l.alloc_f32(h), aux_l.alloc_f32(h)]).collect();
        let mut aux_buf = backend.alloc_shared(aux_l.total_bytes())?;
        aux_buf.write_f32(final_norm_off, &self.final_norm)?;
        let mut packer = LoraGpuPacker::new(c);
        let mut gpu_layers = Vec::with_capacity(self.cfg.num_layers);
        for ((l, no), w) in self.layers.iter().zip(norm_offs).zip(layer_w) {
            for (off, v) in no.iter().zip(&l.norms) { aux_buf.write_f32(*off, v)?; }
            let mut gloras = [None; 8];
            if let Some(adapter) = c.lora() {
                for (dst, src) in gloras.iter_mut().zip(&l.loras) {
                    if let Some(d) = src { *dst = Some(packer.add_dense(adapter, d)?); }
                }
            }
            gpu_layers.push(MgLayerGpu { norm_offs: no, w, loras: gloras });
        }
        let head_lora = match (c.lora(), &self.head_lora) {
            (Some(adapter), Some(hl)) => Some(packer.add_dense(adapter, hl)?),
            _ => None,
        };
        let lora_tmp_slot_bytes = (GPU_MAX_TILE * packer.max_dense_rank.max(1) * 4 + 255) & !255;
        let lora_buf = packer.finish(c, &*backend)?;

        let mut ar = ArenaLayout::default();
        let (off_h, off_normed) = (ar.alloc_f32(GPU_MAX_TILE * h), ar.alloc_f32(GPU_MAX_TILE * h));
        let (off_q, off_k, off_v) = (ar.alloc_f32(GPU_MAX_TILE * q_dim), ar.alloc_f32(GPU_MAX_TILE * kv_dim), ar.alloc_f32(GPU_MAX_TILE * kv_dim));
        let (off_gate, off_attn_out) = (ar.alloc_f32(GPU_MAX_TILE * q_dim), ar.alloc_f32(GPU_MAX_TILE * q_dim));
        let (off_o_out, off_post) = (ar.alloc_f32(GPU_MAX_TILE * h), ar.alloc_f32(GPU_MAX_TILE * h));
        let (off_mlp_g, off_mlp_u, off_mlp_act) = (ar.alloc_f32(GPU_MAX_TILE * inter), ar.alloc_f32(GPU_MAX_TILE * inter), ar.alloc_f32(GPU_MAX_TILE * inter));
        let (off_mlp_d, off_final_h, off_logits) = (ar.alloc_f32(GPU_MAX_TILE * h), ar.alloc_f32(h), ar.alloc_f32(vocab));
        let off_lora_tmp = ar.alloc(if lora_buf.is_some() { 4 * lora_tmp_slot_bytes } else { 256 });
        let arena = backend.alloc_private(ar.total_bytes())?;

        let mut io = ArenaLayout::default();
        let io_x_in = io.alloc_f32(GPU_MAX_TILE * h);
        let io_hidden_out = io.alloc_f32(h);
        let io_greedy_tiles = io.alloc(self.cfg.vocab_size.div_ceil(512) * 8);
        let io_logits_out = io.alloc_f32(self.cfg.vocab_size);
        let io_buf = backend.alloc_shared(io.total_bytes())?;

        let kv_specs = self.cfg.is_sliding.iter()
            .map(|&s| (kv_dim, s.then_some(self.cfg.sliding_window))).collect();
        let kv = DeviceKvPool::new(&*backend, c.kv_fp16(), kv_specs)?;

        self.device = Some(MgDeviceState {
            aux_buf, lora_buf, lora_tmp_slot_bytes, final_norm_off, arena, io_buf,
            off_h, off_normed, off_q, off_k, off_v, off_gate, off_attn_out, off_o_out, off_post,
            off_mlp_g, off_mlp_u, off_mlp_act, off_mlp_d, off_final_h, off_logits, off_lora_tmp,
            io_x_in, io_hidden_out, io_greedy_tiles, io_logits_out, kv, layers: gpu_layers,
            lm_head, head_lora,
            ops: OpStream::with_capacity(self.cfg.num_layers * 32 + 16),
        });
        Ok(true)
    }

    fn forward_tile_device(&mut self, c: &Checkpoint, tokens: &[u32], start_pos: usize, req: HeadReq) -> Result<TileOut, String> {
        let backend = c.compute_backend()?;
        let dev = self.device.as_mut().ok_or("device state not initialized")?;
        let m = tokens.len();
        dev.kv.ensure_full_capacity(&*backend, start_pos + m)?;

        let (h, inter) = (self.cfg.hidden_size, self.cfg.intermediate_size);
        let attn_scale = (self.cfg.head_dim as f32).sqrt().recip();
        for (t, &tok) in tokens.iter().enumerate() {
            let mut emb = c.row(&self.embed_base, tok as usize)?;
            rms_norm_unweighted_in_place(&mut emb, self.cfg.rms_eps);
            bf16_round_in_place(&mut emb);
            dev.io_buf.write_f32(dev.io_x_in + t * h * 4, &emb)?;
        }

        const ARENA: u16 = 0; const IO: u16 = 1; const AUX: u16 = 2; const LORA: u16 = 3; const KV0: u16 = 4;
        let a = |off| BufRef::new(ARENA, off);
        let aux = |off| BufRef::new(AUX, off);
        let lora_tmp = a(dev.off_lora_tmp);
        let tmp_slot = dev.lora_tmp_slot_bytes;
        let ops = &mut dev.ops;
        ops.clear();
        ops.vec(m * h, VecOp::Copy, 0, BufRef::new(IO, dev.io_x_in), BufRef::NONE, a(dev.off_h));
        ops.barrier();

        for l in 0..self.cfg.num_layers {
            let (gl, theta) = (dev.layers[l], self.layers[l].rope_theta);
            let ((swa, kv_cap), kv_ref) = (dev.kv.swa_and_cap(l), BufRef::new(KV0 + l as u16, 0));

            ops.rms_norm(m, h, NormMode::UnitOffset, PRIM_FLAG_BF16_ROUND, self.cfg.rms_eps, a(dev.off_h), aux(gl.norm_offs[0]), a(dev.off_normed));
            ops.barrier();
            for (dst, w) in [(dev.off_q, gl.w[0]), (dev.off_k, gl.w[1]), (dev.off_v, gl.w[2]), (dev.off_gate, gl.w[3])] {
                ops.linear(m, a(dev.off_normed), a(dst), w);
            }
            ops.barrier();
            emit_dense_lora_group(ops, m, LORA, lora_tmp, tmp_slot, &[
                (a(dev.off_normed), a(dev.off_q), gl.loras[0]),
                (a(dev.off_normed), a(dev.off_k), gl.loras[1]),
                (a(dev.off_normed), a(dev.off_v), gl.loras[2]),
                (a(dev.off_normed), a(dev.off_gate), gl.loras[3]),
            ]);

            let qk_flags = if theta > 0.0 { 0 } else { PRIM_FLAG_BF16_ROUND };
            ops.rms_norm_ex(m * self.cfg.num_heads, self.cfg.head_dim, self.cfg.num_heads, NormMode::Unweighted, qk_flags, self.cfg.rms_eps, self.cfg.qk_scale_factor, a(dev.off_q), BufRef::NONE, BufRef::NONE, a(dev.off_q), BufRef::NONE);
            ops.rms_norm_ex(m * self.cfg.num_kv_heads, self.cfg.head_dim, self.cfg.num_kv_heads, NormMode::Unweighted, qk_flags, self.cfg.rms_eps, 1.0, a(dev.off_k), BufRef::NONE, BufRef::NONE, a(dev.off_k), BufRef::NONE);
            ops.barrier();
            if theta > 0.0 {
                ops.rope(m, self.cfg.num_heads, self.cfg.head_dim, start_pos, PRIM_FLAG_BF16_ROUND, theta, a(dev.off_q));
                ops.rope(m, self.cfg.num_kv_heads, self.cfg.head_dim, start_pos, PRIM_FLAG_BF16_ROUND, theta, a(dev.off_k));
                ops.barrier();
            }

            ops.kv_write(m, self.cfg.num_kv_heads, self.cfg.head_dim, start_pos, swa, kv_cap, dev.kv.kv_fp16, a(dev.off_k), a(dev.off_v), kv_ref);
            ops.barrier();
            ops.gqa_attn(m, self.cfg.num_heads, self.cfg.num_kv_heads, self.cfg.head_dim, start_pos, swa, kv_cap, dev.kv.kv_fp16, 0, 0, PRIM_FLAG_BF16_ROUND, attn_scale, a(dev.off_q), kv_ref, BufRef::NONE, BufRef::NONE, BufRef::NONE, a(dev.off_gate), a(dev.off_attn_out));
            ops.barrier();

            ops.linear(m, a(dev.off_attn_out), a(dev.off_o_out), gl.w[4]);
            ops.barrier();
            emit_dense_lora_group(ops, m, LORA, lora_tmp, tmp_slot, &[(a(dev.off_attn_out), a(dev.off_o_out), gl.loras[4])]);
            ops.rms_norm(m, h, NormMode::UnitOffset, PRIM_FLAG_BF16_ROUND, self.cfg.post_norm_eps, a(dev.off_o_out), aux(gl.norm_offs[1]), a(dev.off_post));
            ops.barrier();
            ops.rms_norm_ex(m, h, 1, NormMode::UnitOffset, PRIM_FLAG_HAS_RESIDUAL | PRIM_FLAG_RES_BF16_ROUND | PRIM_FLAG_BF16_ROUND, self.cfg.rms_eps, 1.0, a(dev.off_h), a(dev.off_post), aux(gl.norm_offs[2]), a(dev.off_normed), a(dev.off_h));
            ops.barrier();

            ops.linear(m, a(dev.off_normed), a(dev.off_mlp_g), gl.w[5]);
            ops.linear(m, a(dev.off_normed), a(dev.off_mlp_u), gl.w[6]);
            ops.barrier();
            emit_dense_lora_group(ops, m, LORA, lora_tmp, tmp_slot, &[
                (a(dev.off_normed), a(dev.off_mlp_g), gl.loras[5]),
                (a(dev.off_normed), a(dev.off_mlp_u), gl.loras[6]),
            ]);
            ops.vec(m * inter, VecOp::SiLuMul, PRIM_FLAG_BF16_ROUND, a(dev.off_mlp_g), a(dev.off_mlp_u), a(dev.off_mlp_act));
            ops.barrier();
            ops.linear(m, a(dev.off_mlp_act), a(dev.off_mlp_d), gl.w[7]);
            ops.barrier();
            emit_dense_lora_group(ops, m, LORA, lora_tmp, tmp_slot, &[(a(dev.off_mlp_act), a(dev.off_mlp_d), gl.loras[7])]);
            ops.rms_norm(m, h, NormMode::UnitOffset, PRIM_FLAG_BF16_ROUND, self.cfg.post_norm_eps, a(dev.off_mlp_d), aux(gl.norm_offs[3]), a(dev.off_post));
            ops.barrier();
            ops.vec(m * h, VecOp::Add, PRIM_FLAG_BF16_ROUND, a(dev.off_h), a(dev.off_post), a(dev.off_h));
            ops.barrier();
        }

        let run_head = matches!(req, HeadReq::Greedy | HeadReq::Logits) && dev.lm_head.is_some();
        let final_out = if run_head { a(dev.off_final_h) } else { BufRef::new(IO, dev.io_hidden_out) };
        ops.rms_norm(1, h, NormMode::Weighted, PRIM_FLAG_BF16_ROUND, self.cfg.rms_eps, a(dev.off_h + (m - 1) * h * 4), aux(dev.final_norm_off), final_out);
        if let (true, Some(hw)) = (run_head, dev.lm_head) {
            emit_device_head(ops, req, hw, dev.head_lora.map(|hl| (hl, LORA, lora_tmp)), self.cfg.vocab_size, self.cfg.output_multiplier, self.cfg.final_logit_softcapping, a(dev.off_final_h), a(dev.off_logits), BufRef::new(IO, dev.io_logits_out), BufRef::new(IO, dev.io_greedy_tiles));
        }

        let lora_ref: &DeviceBuf = dev.lora_buf.as_deref().unwrap_or(&dev.aux_buf);
        let mut bufs: Vec<&DeviceBuf> = Vec::with_capacity(4 + dev.kv.bufs.len());
        bufs.extend([&dev.arena, &dev.io_buf, &dev.aux_buf, lora_ref]);
        bufs.extend(dev.kv.bufs.iter());
        backend.exec(&bufs, &[], BufRef::NONE, dev.ops.as_slice())?;
        read_device_head(&dev.io_buf, req, run_head, self.cfg.vocab_size, h, (dev.io_hidden_out, dev.io_logits_out, dev.io_greedy_tiles))
    }

    fn forward_tile_cpu(&mut self, c: &Checkpoint, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        let (m, h, q_dim) = (tokens.len(), self.cfg.hidden_size, self.cfg.num_heads * self.cfg.head_dim);
        let mut hiddens: Vec<Vec<f32>> = tokens.iter().map(|&tok| -> Result<Vec<f32>, String> {
            let mut e = c.row(&self.embed_base, tok as usize)?;
            rms_norm_unweighted_in_place(&mut e, self.cfg.rms_eps);
            bf16_round_in_place(&mut e);
            Ok(e)
        }).collect::<Result<_, _>>()?;
        let (mut normed, mut post_buf, mut attn_out) = (vec![vec![0.0; h]; m], vec![0.0; h], vec![0.0; q_dim]);

        for l in 0..self.cfg.num_layers {
            if crate::interrupted() { return Err("interrupted".into()); }
            let layer = &self.layers[l];
            for t in 0..m {
                rms_norm_unit_offset(&hiddens[t], &layer.norms[0], self.cfg.rms_eps, &mut normed[t])?;
                bf16_round_in_place(&mut normed[t]);
            }
            let jobs: Vec<(&str, &[f32])> = (0..4).flat_map(|p| normed.iter().map(move |x| (layer.keys[p].as_str(), x.as_slice()))).collect();
            let mut projs = c.project_exact_many(&jobs)?;
            for p in 0..4 {
                apply_dense_lora_batch(c, &layer.loras[p], &normed, &mut projs[p * m..(p + 1) * m])?;
            }
            let mut gated = Vec::with_capacity(m);
            for t in 0..m {
                let (pos, mut q, mut k, v, g) = (
                    start_pos + t, std::mem::take(&mut projs[t]), std::mem::take(&mut projs[m + t]),
                    std::mem::take(&mut projs[2 * m + t]), std::mem::take(&mut projs[3 * m + t]),
                );
                for (vec, n_h, sc) in [(&mut q, self.cfg.num_heads, self.cfg.qk_scale_factor), (&mut k, self.cfg.num_kv_heads, 1.0)] {
                    for head in 0..n_h {
                        let sl = &mut vec[head * self.cfg.head_dim..(head + 1) * self.cfg.head_dim];
                        rms_norm_unweighted_in_place(sl, self.cfg.rms_eps);
                        if sc != 1.0 { for x in sl.iter_mut() { *x *= sc; } }
                        if layer.rope_theta > 0.0 { apply_rope_neox_in_place(sl, pos, layer.rope_theta); }
                        bf16_round_in_place(sl);
                    }
                }
                self.kv_caches[l].step_into(pos, &q, &k, &v, None, None, &mut self.scores_scratch, &mut self.rel_scratch, &mut attn_out)?;
                let mut gout = attn_out.clone();
                bf16_round_in_place(&mut gout);
                for (a, &gl) in gout.iter_mut().zip(&g) { *a *= sigmoid(gl); }
                bf16_round_in_place(&mut gout);
                gated.push(gout);
            }

            let o_jobs: Vec<(&str, &[f32])> = gated.iter().map(|g| (layer.keys[4].as_str(), g.as_slice())).collect();
            let mut o_outs = c.project_exact_many(&o_jobs)?;
            apply_dense_lora_batch(c, &layer.loras[4], &gated, &mut o_outs)?;
            for (t, o_out) in o_outs.iter().enumerate() {
                rms_norm_unit_offset(o_out, &layer.norms[1], self.cfg.post_norm_eps, &mut post_buf)?;
                bf16_round_in_place(&mut post_buf);
                for (d, &a) in hiddens[t].iter_mut().zip(&post_buf) { *d += a; }
                bf16_round_in_place(&mut hiddens[t]);
                rms_norm_unit_offset(&hiddens[t], &layer.norms[2], self.cfg.rms_eps, &mut normed[t])?;
                bf16_round_in_place(&mut normed[t]);
            }
            let ff_jobs: Vec<(&str, &[f32])> = [5, 6].into_iter().flat_map(|p| normed.iter().map(move |x| (layer.keys[p].as_str(), x.as_slice()))).collect();
            let mut ff = c.project_exact_many(&ff_jobs)?;
            apply_dense_lora_batch(c, &layer.loras[5], &normed, &mut ff[..m])?;
            apply_dense_lora_batch(c, &layer.loras[6], &normed, &mut ff[m..2 * m])?;
            let acts: Vec<Vec<f32>> = (0..m).map(|t| {
                let mut act: Vec<f32> = ff[t].iter().zip(&ff[m + t]).map(|(&g, &u)| silu(g) * u).collect();
                bf16_round_in_place(&mut act);
                act
            }).collect();
            let d_jobs: Vec<(&str, &[f32])> = acts.iter().map(|a| (layer.keys[7].as_str(), a.as_slice())).collect();
            let mut d_outs = c.project_exact_many(&d_jobs)?;
            apply_dense_lora_batch(c, &layer.loras[7], &acts, &mut d_outs)?;
            for (t, d_out) in d_outs.iter().enumerate() {
                rms_norm_unit_offset(d_out, &layer.norms[3], self.cfg.post_norm_eps, &mut post_buf)?;
                bf16_round_in_place(&mut post_buf);
                for (d, &f) in hiddens[t].iter_mut().zip(&post_buf) { *d += f; }
                bf16_round_in_place(&mut hiddens[t]);
            }
        }
        let mut final_h = vec![0.0; h];
        rms_norm_weighted(&hiddens[m - 1], &self.final_norm, self.cfg.rms_eps, &mut final_h)?;
        bf16_round_in_place(&mut final_h);
        Ok(final_h)
    }
}

impl ModelBackend for MuseGlimmer {
    fn head_base(&self) -> &str { &self.head_base }

    fn forward_chunk(&mut self, c: &Checkpoint, tokens: &[u32], start_pos: usize, emit_greedy: bool) -> Result<(Vec<f32>, Option<u32>), String> {
        if self.try_init_device(c)? {
            let req = if emit_greedy { HeadReq::Greedy } else { HeadReq::HiddenOnly };
            return match run_device_tiles(tokens, start_pos, req, |t, p, r| self.forward_tile_device(c, t, p, r))? {
                TileOut::Greedy(tok) => Ok((Vec::new(), Some(tok))),
                TileOut::Hidden(h) => Ok((h, None)),
                TileOut::Logits(_) => unreachable!(),
            };
        }
        let mut last = Vec::new();
        for (i, ch) in tokens.chunks(CPU_PREFILL_TILE).enumerate() {
            last = self.forward_tile_cpu(c, ch, start_pos + i * CPU_PREFILL_TILE)?;
        }
        Ok((last, None))
    }

    fn forward_logits(&mut self, c: &Checkpoint, tokens: &[u32], start_pos: usize) -> Result<Option<Vec<f32>>, String> {
        if !self.try_init_device(c)? || self.device.as_ref().is_none_or(|d| d.lm_head.is_none()) {
            return Ok(None);
        }
        match run_device_tiles(tokens, start_pos, HeadReq::Logits, |t, p, r| self.forward_tile_device(c, t, p, r))? {
            TileOut::Logits(v) => Ok(Some(v)),
            _ => Ok(None),
        }
    }

    fn apply_head_lora(&self, c: &Checkpoint, hidden: &[f32], logits: &mut [f32]) -> Result<(), String> {
        if let (Some(lora), Some(d)) = (c.lora(), &self.head_lora) {
            let n = d.out_dim.min(logits.len());
            lora.apply_dense_cpu(d, hidden, &mut logits[..n])?;
        }
        Ok(())
    }

    fn postprocess_logits(&self, logits: &mut Vec<f32>) {
        let (m, cap) = (self.cfg.output_multiplier, self.cfg.final_logit_softcapping);
        if cap > 0.0 { for v in logits { *v = softcap(*v * m, cap); } }
        else if (m - 1.0).abs() > f32::EPSILON { for v in logits { *v *= m; } }
    }

    fn snapshot_prompt(&self, c: &Checkpoint, pos: usize) -> Option<PluginPromptSnap> {
        if let Some(dev) = &self.device {
            let refs: Vec<&DeviceBuf> = dev.kv.bufs.iter().collect();
            let snap = c.compute_backend().ok()?.capture_snapshot(&refs)?;
            return Some(PluginPromptSnap { pos, state: Box::new(DeviceSnap { full_kv_cap: dev.kv.full_cap, snap }) });
        }
        Some(PluginPromptSnap { pos, state: Box::new(self.kv_caches.iter().map(GqaCache::snapshot).collect::<Vec<_>>()) })
    }

    fn restore_prompt_snapshot(&mut self, c: &Checkpoint, snap: &PluginPromptSnap) -> bool {
        if let Some(dev) = &mut self.device {
            let Some(ds) = snap.state.downcast_ref::<DeviceSnap>() else { return false };
            if ds.full_kv_cap != dev.kv.full_cap { return false; }
            let refs: Vec<&DeviceBuf> = dev.kv.bufs.iter().collect();
            return c.compute_backend().ok().is_some_and(|b| b.restore_snapshot(&ds.snap, &refs));
        }
        let Some(snaps) = snap.state.downcast_ref::<Vec<KvSnapshot>>() else { return false };
        snaps.len() == self.kv_caches.len() && self.kv_caches.iter_mut().zip(snaps).all(|(kv, s)| kv.restore(s))
    }
}
