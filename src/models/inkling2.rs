//! Inkling-2 (`inkling2_loop_text` and non-looped `inkling2_text`) plug-in decoder
//! composed from [`crate::backend::ComputeBackend`] + [`crate::primitives`].

use crate::Checkpoint;
use crate::backend::{
    ArenaLayout, BufRef, DeviceBuf, MoeActMode, MoeW13Lora, NormMode, OpStream,
    PRIM_FLAG_BF16_ROUND, PrimExpertSlot, PrimOp, VecOp, WeightRef,
};
use crate::checkpoint::StackedExpertSpec;
use crate::lora::{DenseLora, MoeLora};
use crate::models::{
    CPU_PREFILL_TILE, Cfg, DenseLoraGpu, DeviceKvPool, DeviceSnap, GPU_MAX_TILE, HeadReq,
    LoraGpuPacker, ModelBackend, MoeLoraGpu, PluginPromptSnap, TileOut, apply_dense_lora_batch,
    emit_dense_lora_group, emit_device_head, load_vec, read_device_head, run_device_tiles,
};
use crate::primitives::attention::{GqaCache, GqaConfig, KvSnapshot, RelBiasInput};
use crate::primitives::attn_res::{
    AttnResScratch, block_attn_res_into, build_message_gate_input, mix_message_gate_into,
};
use crate::primitives::conv::CausalConv1dState;
use crate::primitives::loop_schedule::{ExecStep, LoopPhase, LoopSchedule};
use crate::primitives::moe::{apply_situ_glu_interleaved, route_biased_sigmoid};
use crate::primitives::norm::{
    axpy_f32, bf16_round_in_place, l2_clip_in_place, log_scale_factor,
    rms_norm_unweighted_in_place, rms_norm_weighted, scaled_l2_clip_in_place, sigmoid, softcap,
};
use crate::quant::QuantFormat;
use serde_json::Value;
use std::rc::Rc;

const MAX_MISSES: usize = 2048;

#[derive(Clone, Debug)]
struct Inkling2Config {
    hidden_size: usize,
    num_layers: usize,
    vocab_size: usize,
    unpadded_vocab_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    swa_num_heads: usize,
    swa_num_kv_heads: usize,
    swa_head_dim: usize,
    sliding_window: usize,
    d_rel: usize,
    rel_extent: usize,
    log_scaling_n_floor: f32,
    log_scaling_alpha: f32,
    rms_eps: f32,
    qk_l2_clip: f32,
    rel_l2_clip: f32,
    conv_kernel: usize,
    is_sliding: Vec<bool>,
    num_experts: usize,
    top_k: usize,
    intermediate_size: usize,
    mlp_gate_softcap: f32,
    mlp_up_softcap: f32,
    route_scale: f32,
    final_logit_softcapping: f32,
    schedule: LoopSchedule,
}

impl Inkling2Config {
    fn parse(raw: &Value) -> Result<Self, String> {
        let c = Cfg(raw);
        let hidden_size = c.req_usize(&["hidden_size"], "inkling2")?;
        let num_layers = c.req_usize(&["num_hidden_layers"], "inkling2")?;
        let vocab_size = c.req_usize(&["vocab_size"], "inkling2")?;
        let num_heads = c.req_usize(&["num_attention_heads"], "inkling2")?;
        let num_kv_heads = c.req_usize(&["num_key_value_heads"], "inkling2")?;
        let head_dim = c.opt_usize(&["head_dim"], hidden_size / num_heads);
        let block_size = c.opt_usize(&["n_layers_per_attn_res_block"], 6);

        let is_sliding = if let Some(arr) = raw.get("local_layer_ids").and_then(Value::as_array) {
            let mut f = vec![false; num_layers];
            for id in arr.iter().filter_map(Value::as_u64).map(|x| x as usize) {
                if id < num_layers { f[id] = true; }
            }
            f
        } else if let Some(arr) = raw.get("layer_types").and_then(Value::as_array) {
            if arr.len() != num_layers { return Err("inkling2 config: layer_types length mismatch".into()); }
            arr.iter().map(|v| v.as_str() == Some("hybrid_sliding")).collect()
        } else {
            (0..num_layers).map(|i| !(i + 1).is_multiple_of(block_size)).collect()
        };

        let (cs, ce, np) = if let Some(lc) = raw.get("loop_config") {
            let lc = Cfg(lc);
            (lc.opt_usize(&["core_start"], 0), lc.opt_usize(&["core_end"], 0), lc.opt_usize(&["num_passes"], 1))
        } else if raw.get("loop_num_passes").is_some() {
            (c.opt_usize(&["loop_layer_index_start"], 0), c.opt_usize(&["loop_layer_index_end"], 0), c.opt_usize(&["loop_num_passes"], 1))
        } else { (0, 0, 1) };

        Ok(Self {
            hidden_size, num_layers, vocab_size, num_heads, num_kv_heads, head_dim, is_sliding,
            unpadded_vocab_size: c.opt_usize(&["unpadded_vocab_size"], vocab_size).min(vocab_size),
            swa_num_heads: c.opt_usize(&["swa_num_attention_heads"], num_heads),
            swa_num_kv_heads: c.opt_usize(&["swa_num_key_value_heads"], num_kv_heads),
            swa_head_dim: c.opt_usize(&["swa_head_dim"], head_dim),
            sliding_window: c.opt_usize(&["sliding_window_size"], 1024),
            d_rel: c.opt_usize(&["d_rel"], 16),
            rel_extent: c.opt_usize(&["rel_extent"], 1024),
            log_scaling_n_floor: c.opt_f32(&["log_scaling_n_floor"], 8192.0),
            log_scaling_alpha: c.opt_f32(&["log_scaling_alpha"], 0.1),
            rms_eps: c.opt_f32(&["rms_norm_eps"], 1e-6),
            qk_l2_clip: c.opt_f32(&["qk_l2_clip_threshold"], 22.627_417),
            rel_l2_clip: c.opt_f32(&["rel_l2_clip_threshold"], 8.0),
            conv_kernel: c.opt_usize(&["sconv_kernel_size", "conv_kernel_size"], 4),
            num_experts: c.req_usize(&["n_routed_experts", "num_local_experts"], "inkling2")?,
            top_k: c.opt_usize(&["num_experts_per_tok"], 8),
            intermediate_size: c.req_usize(&["intermediate_size", "moe_intermediate_size"], "inkling2")?,
            mlp_gate_softcap: c.opt_f32(&["mlp_gate_softcap"], 4.0),
            mlp_up_softcap: c.opt_f32(&["mlp_up_softcap"], 25.0),
            route_scale: c.opt_f32(&["route_scale", "routed_scaling_factor"], 8.0),
            final_logit_softcapping: c.opt_f32(&["final_logit_softcapping"], 30.0),
            schedule: LoopSchedule::new(num_layers, block_size, cs, ce, np)?,
        })
    }

    #[inline]
    fn layer_attn_cfg(&self, layer: usize, kv_fp16: bool) -> GqaConfig {
        if self.is_sliding[layer] {
            GqaConfig::with_rel_bias(self.swa_num_heads, self.swa_num_kv_heads, self.swa_head_dim, self.d_rel, self.sliding_window, Some(self.sliding_window), kv_fp16)
        } else {
            GqaConfig::with_rel_bias(self.num_heads, self.num_kv_heads, self.head_dim, self.d_rel, self.rel_extent, None, kv_fp16)
        }
    }
}

struct PhysicalLayer {
    is_sliding: bool,
    attn_cfg: GqaConfig,
    attn_res_query: Option<Vec<f32>>,
    mlp_res_query: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Option<Vec<f32>>,
    v_norm: Option<Vec<f32>>,
    mlp_norm: Vec<f32>,
    proj_keys: [String; 8], // wq, wk, wv, wr, gate_attn, sink, wo, router
    q_clip_scale: Vec<f32>,
    rel_clip_scale: Vec<f32>,
    rel_proj: Vec<f32>,
    k_sconv_w: Vec<f32>,
    k_sconv_dyn_key: Option<String>,
    v_sconv_w: Vec<f32>,
    v_sconv_dyn_key: Option<String>,
    post_attn_sconv_w: Vec<f32>,
    post_mlp_sconv_w: Vec<f32>,
    controllers: Option<[[String; 3]; 4]>,
    router_bias: Vec<f32>,
    w13_spec: StackedExpertSpec,
    w2_spec: StackedExpertSpec,
    dense_loras: [Option<DenseLora>; 8],
    moe_loras: [Option<MoeLora>; 3], // w1, w3, w2
}

#[derive(Clone)]
struct LayerCache {
    kv: GqaCache,
    k_conv: CausalConv1dState,
    v_conv: CausalConv1dState,
    post_attn_conv: CausalConv1dState,
    post_mlp_conv: CausalConv1dState,
}

#[derive(Clone)]
struct Inkling2CpuSnap { kv: Vec<KvSnapshot>, convs: Vec<[Vec<f32>; 4]> }

#[derive(Clone, Copy)]
struct InklingLayerGpu {
    attn_res_q_off: Option<usize>,
    mlp_res_q_off: usize,
    q_norm_off: usize,
    k_norm_off: Option<usize>,
    v_norm_off: Option<usize>,
    mlp_norm_off: usize,
    q_clip_off: usize,
    rel_clip_off: usize,
    rel_proj_t_off: usize,
    k_sconv_off: usize,
    v_sconv_off: usize,
    post_attn_sconv_off: usize,
    post_mlp_sconv_off: usize,
    router_bias_off: usize,
    table_off: usize,
    w13_fmt: QuantFormat,
    w2_fmt: QuantFormat,
    w: [WeightRef; 8], // wq, wk, wv, wr, gate_attn, sink, wo, router
    dense_loras: [Option<DenseLoraGpu>; 8],
    moe_loras: [Option<MoeLoraGpu>; 3], // w1, w3, w2
    k_dyn: Option<WeightRef>,
    v_dyn: Option<WeightRef>,
    controllers: Option<[[WeightRef; 3]; 4]>,
}

#[derive(Clone, Copy, Default)]
struct ConvSlotOffsets { k_ring: usize, v_ring: usize, pa_ring: usize, pm_ring: usize }

struct InklingDeviceState {
    ring_slots: usize,
    aux_buf: DeviceBuf,
    lora_buf: Option<Rc<DeviceBuf>>,
    lora_tmp_slot_bytes: usize,
    table_buf: DeviceBuf,
    arena: DeviceBuf,
    io_buf: DeviceBuf,
    conv_buf: DeviceBuf,
    kv: DeviceKvPool,
    conv_offs: Vec<ConvSlotOffsets>,
    final_query_off: usize,
    final_norm_off: usize,
    cross_pass_q_offs: Vec<usize>,
    off_hidden: usize, off_blocks: usize, off_pre_loop_h: usize, off_pre_loop_blocks: usize,
    off_prev_pass_h: usize, off_prev_pass_blocks: usize, off_msgs: usize, off_qkv_raw: usize,
    off_q_in: usize, off_k_in: usize, off_v_in: usize, off_gate_cats: usize,
    off_ctrl_downs: usize, off_ctrl_fgs: usize, off_mixed: usize,
    off_q: usize, off_k: usize, off_v: usize, off_rel: usize, off_gate_attn: usize, off_sink: usize,
    off_k_dyn: usize, off_v_dyn: usize, off_attn_out: usize, off_wo_out: usize, off_residual: usize,
    off_mlp_in: usize, off_mlp_normed: usize, off_router_logits: usize, off_sel_slots: usize,
    off_sel_weights: usize, off_moe_act: usize, off_mlp_out: usize, off_final_in: usize,
    off_final_h: usize, off_logits: usize, off_lora_tmp: usize,
    off_moe_h1: usize, off_moe_h3: usize, off_moe_h2: usize,
    io_x_in: usize, io_stop: usize, io_misses: usize, io_sel_ids: usize,
    io_hidden_out: usize, io_greedy_tiles: usize, io_logits_out: usize,
    layers: Vec<InklingLayerGpu>,
    expert_key_pairs: Vec<[String; 2]>,
    last_gens: Vec<(u64, u64)>,
    slot_scratch: Vec<PrimExpertSlot>,
    lm_head: Option<WeightRef>,
    head_lora: Option<DenseLoraGpu>,
    ops: OpStream,
}

struct CpuScratch { attn_res: AttnResScratch, scores: Vec<f32>, rel_logits: Vec<f32>, qkv_flat: Vec<f32> }

pub(crate) struct Inkling2 {
    cfg: Inkling2Config,
    head_base: String,
    embed_base: String,
    embed_norm: Vec<f32>,
    final_query: Vec<f32>,
    final_norm: Vec<f32>,
    head_lora: Option<DenseLora>,
    cross_pass_queries: Vec<Vec<f32>>,
    layers: Vec<PhysicalLayer>,
    plan: Vec<ExecStep>,
    caches: Vec<LayerCache>,
    scratch: CpuScratch,
    device: Option<InklingDeviceState>,
    device_attempted: bool,
}

impl Inkling2 {
    pub(crate) fn new(c: &Checkpoint) -> Result<Self, String> {
        let cfg = Inkling2Config::parse(c.text())?;
        let prefix = ["model.llm", "llm"].into_iter()
            .find(|p| c.has(&format!("{p}.embed.weight")))
            .ok_or("inkling2: missing embed.weight under model.llm or llm")?;

        let (h, kv_fp16) = (cfg.hidden_size, c.kv_fp16());
        let embed_norm = load_vec(c, &format!("{prefix}.embed_norm.weight"), h)?;
        let final_query = load_vec(c, &format!("{prefix}.attn_res.output_query"), h)?;
        let final_norm = load_vec(c, &format!("{prefix}.norm.weight"), h)?;

        let core_len = cfg.schedule.core_len();
        let mut cross_pass_queries = Vec::with_capacity(core_len);
        if core_len > 0 {
            let qm = load_vec(c, &format!("{prefix}.middle_cycle_cross_pass_queries"), 2 * core_len * h)?;
            let kv = load_vec(c, &format!("{prefix}.middle_cycle_cross_pass_kv_queries"), 2 * core_len * h)?;
            for rel in 0..core_len {
                let mut m = Vec::with_capacity(4 * h);
                m.extend_from_slice(&qm[2 * rel * h..(2 * rel + 1) * h]);
                m.extend_from_slice(&kv[2 * rel * h..(2 * rel + 2) * h]);
                m.extend_from_slice(&qm[(2 * rel + 1) * h..(2 * rel + 2) * h]);
                cross_pass_queries.push(m);
            }
        }

        let mut layers = Vec::with_capacity(cfg.num_layers);
        let mut matched_loras = 0usize;
        for i in 0..cfg.num_layers {
            let lp = format!("{prefix}.layers.{i}");
            let is_sliding = cfg.is_sliding[i];
            let ac = cfg.layer_attn_cfg(i, kv_fp16);
            let kv_dim = ac.num_kv_heads * ac.head_dim;

            let attn_res_query = (i > 0).then(|| {
                load_vec(c, &format!("{prefix}.attn_res.attn_queries.{}", i - 1), if is_sliding { h } else { 3 * h })
            }).transpose()?;
            let mlp_res_query = load_vec(c, &format!("{prefix}.attn_res.mlp_queries.{i}"), h)?;
            let (q_norm, k_norm, v_norm) = if is_sliding {
                (load_vec(c, &format!("{lp}.attn_norm.weight"), h)?, None, None)
            } else {
                (
                    load_vec(c, &format!("{lp}.q_input_norm.weight"), h)?,
                    Some(load_vec(c, &format!("{lp}.k_input_norm.weight"), h)?),
                    Some(load_vec(c, &format!("{lp}.v_input_norm.weight"), h)?),
                )
            };
            let mlp_norm = load_vec(c, &format!("{lp}.mlp_norm.weight"), h)?;
            let q_clip_scale = load_vec(c, &format!("{lp}.attn.q_l2_clip.scale"), ac.num_heads * ac.head_dim)?;
            let rel_clip_scale = load_vec(c, &format!("{lp}.attn.rel_l2_clip.scale"), ac.num_heads * ac.d_rel)?;
            let rel_proj = load_vec(c, &format!("{lp}.attn.rel_logits_proj.proj"), ac.d_rel * ac.rel_extent)?;

            let (k_sconv_w, k_sconv_dyn_key, v_sconv_w, v_sconv_dyn_key) = if is_sliding {
                (load_vec(c, &format!("{lp}.attn.k_sconv.weight"), kv_dim * cfg.conv_kernel)?, None,
                 load_vec(c, &format!("{lp}.attn.v_sconv.weight"), kv_dim * cfg.conv_kernel)?, None)
            } else {
                (load_vec(c, &format!("{lp}.attn.k_sconv.static_w"), cfg.conv_kernel * kv_dim)?,
                 Some(format!("{lp}.attn.k_sconv.weight_proj")),
                 load_vec(c, &format!("{lp}.attn.v_sconv.static_w"), cfg.conv_kernel * kv_dim)?,
                 Some(format!("{lp}.attn.v_sconv.weight_proj")))
            };
            let post_attn_sconv_w = load_vec(c, &format!("{lp}.attn_sconv.weight"), h * cfg.conv_kernel)?;
            let post_mlp_sconv_w = load_vec(c, &format!("{lp}.mlp_sconv.weight"), h * cfg.conv_kernel)?;

            let in_loop = cfg.schedule.num_passes > 1 && i >= cfg.schedule.core_start && i < cfg.schedule.core_end;
            let controllers = in_loop.then(|| ["attn", "k", "v", "mlp"].map(|g| [
                format!("{lp}.controllers.{g}.down_weight"),
                format!("{lp}.controllers.{g}.forget_weight"),
                format!("{lp}.controllers.{g}.gain_weight"),
            ]));
            let router_bias = if c.has(&format!("{lp}.mlp.gate.bias")) {
                load_vec(c, &format!("{lp}.mlp.gate.bias"), cfg.num_experts)?
            } else { vec![0.0; cfg.num_experts] };

            let inspect_exp = |tag: &str| c.inspect_stacked_expert(
                &format!("{lp}.mlp.experts.{tag}_weight"),
                Some(&format!("{lp}.mlp.experts.{tag}_weight_scale")),
                Some(&format!("{lp}.mlp.experts.{tag}_weight_amax")),
                Some(&format!("{lp}.mlp.experts.{tag}_weight_outer_scale_denominator")),
            );
            let (w13_spec, w2_spec) = (inspect_exp("w13")?, inspect_exp("w2")?);
            if w13_spec.num_experts != cfg.num_experts || w13_spec.rows != 2 * cfg.intermediate_size
                || w13_spec.cols != h || w2_spec.num_experts != cfg.num_experts
                || w2_spec.rows != h || w2_spec.cols != cfg.intermediate_size
            {
                return Err(format!("{lp}: expert dimensions mismatch config"));
            }
            let proj_keys = [
                "attn.wq_du", "attn.wk_dv", "attn.wv_dv", "attn.wr_du",
                "attn.gate_attn", "attn.attn_sink_proj", "attn.wo_ud", "mlp.gate",
            ].map(|s| format!("{lp}.{s}.weight"));
            let q_dim = ac.num_heads * ac.head_dim;
            let proj_dims = [
                (q_dim, h), (kv_dim, h), (kv_dim, h), (ac.num_heads * ac.d_rel, h),
                (q_dim, h), (ac.num_heads, h), (h, q_dim), (cfg.num_experts, h),
            ];
            let mut dense_loras: [Option<DenseLora>; 8] = std::array::from_fn(|_| None);
            let mut moe_loras: [Option<MoeLora>; 3] = std::array::from_fn(|_| None);
            if let Some(adapter) = c.lora() {
                for (p, (k, &(od, id))) in proj_keys.iter().zip(&proj_dims).enumerate() {
                    if let Some(d) = adapter.dense_for(k, od, id)? {
                        dense_loras[p] = Some(d.clone());
                        matched_loras += 1;
                    }
                }
                for (mi, (tag, od, id)) in [
                    ("w1", cfg.intermediate_size, h),
                    ("w3", cfg.intermediate_size, h),
                    ("w2", h, cfg.intermediate_size),
                ].into_iter().enumerate() {
                    if let Some(m_lora) = adapter.moe_for(&format!("{lp}.mlp.experts.{tag}"), cfg.num_experts, od, id)? {
                        moe_loras[mi] = Some(m_lora.clone());
                        matched_loras += 1;
                    }
                }
            }

            layers.push(PhysicalLayer {
                is_sliding, attn_cfg: ac, attn_res_query, mlp_res_query, q_norm, k_norm, v_norm, mlp_norm,
                proj_keys, q_clip_scale, rel_clip_scale, rel_proj, k_sconv_w, k_sconv_dyn_key,
                v_sconv_w, v_sconv_dyn_key, post_attn_sconv_w, post_mlp_sconv_w, controllers,
                router_bias, w13_spec, w2_spec, dense_loras, moe_loras,
            });
        }
        let head_base = format!("{prefix}.unembed");
        let head_lora = if let Some(adapter) = c.lora() {
            let hl = match adapter.dense_for(&format!("{head_base}.weight"), cfg.vocab_size, h)? {
                Some(d) => Some(d.clone()),
                None => adapter.dense_for("lm_head.weight", cfg.vocab_size, h)?.cloned(),
            };
            if hl.is_some() { matched_loras += 1; }
            if matched_loras == 0 {
                return Err("inkling2: lora adapter matched 0 linear or MoE modules".into());
            }
            hl
        } else { None };

        let plan = cfg.schedule.plan();
        let mut caches: Vec<Option<LayerCache>> = vec![None; cfg.schedule.total_cache_layers()];
        for step in &plan {
            let ac = layers[step.physical_layer].attn_cfg;
            let kv_dim = ac.num_kv_heads * ac.head_dim;
            caches[step.cache_layer] = Some(LayerCache {
                kv: GqaCache::new(ac)?,
                k_conv: CausalConv1dState::new(kv_dim, cfg.conv_kernel)?,
                v_conv: CausalConv1dState::new(kv_dim, cfg.conv_kernel)?,
                post_attn_conv: CausalConv1dState::new(h, cfg.conv_kernel)?,
                post_mlp_conv: CausalConv1dState::new(h, cfg.conv_kernel)?,
            });
        }
        let caches = caches.into_iter().map(|s| s.ok_or_else(|| "inkling2: missing cache slot".to_owned())).collect::<Result<_, _>>()?;
        Ok(Self {
            head_base, embed_base: format!("{prefix}.embed"),
            cfg, embed_norm, final_query, final_norm, head_lora, cross_pass_queries, layers, plan, caches,
            scratch: CpuScratch {
                attn_res: AttnResScratch::default(), scores: Vec::with_capacity(1025),
                rel_logits: Vec::with_capacity(1024), qkv_flat: vec![0.0; 3 * h],
            },
            device: None, device_attempted: false,
        })
    }

    fn try_init_device(&mut self, c: &Checkpoint) -> Result<bool, String> {
        if self.device.is_some() { return Ok(true); }
        if self.device_attempted || !c.supports_resident_projections() || !c.has_slab_expert_cache() {
            self.device_attempted = true;
            return Ok(false);
        }
        self.device_attempted = true;
        let ok_fmt = |f| matches!(f, Some(QuantFormat::NvFp4 | QuantFormat::MxFp8 | QuantFormat::MxFp4 | QuantFormat::Bf16));
        if !self.layers.iter().all(|l| l.w13_spec.slab_aligned && l.w2_spec.slab_aligned && ok_fmt(l.w13_spec.quant_format) && ok_fmt(l.w2_spec.quant_format)) {
            return Ok(false);
        }

        let mut max_ctrl_rank = 1usize;
        let mut resolved = Vec::with_capacity(self.cfg.num_layers);
        for l in &self.layers {
            let mut ws = Vec::with_capacity(8);
            for k in &l.proj_keys {
                let Some(w) = c.packed_weight_ref(k)? else { return Ok(false); };
                ws.push(w);
            }
            let w: [WeightRef; 8] = ws.try_into().expect("8 weights");
            let opt_w = |ok: &Option<String>| -> Result<Option<Option<WeightRef>>, String> {
                match ok {
                    Some(k) => Ok(c.packed_weight_ref(k)?.map(Some)),
                    None => Ok(Some(None)),
                }
            };
            let (Some(k_dyn), Some(v_dyn)) = (opt_w(&l.k_sconv_dyn_key)?, opt_w(&l.v_sconv_dyn_key)?) else { return Ok(false); };
            let controllers = if let Some(ctrls) = &l.controllers {
                let mut arr = [[w[0]; 3]; 4];
                for (dst, src) in arr.iter_mut().zip(ctrls) {
                    for (d, k) in dst.iter_mut().zip(src) {
                        let Some(cw) = c.packed_weight_ref(k)? else { return Ok(false); };
                        *d = cw;
                    }
                    max_ctrl_rank = max_ctrl_rank.max(dst[0].rows);
                }
                Some(arr)
            } else { None };
            resolved.push((w, k_dyn, v_dyn, controllers));
        }
        let lm_head = c.packed_weight_ref(&format!("{}.weight", self.head_base))?;

        let (mut max_blocks, mut nb, mut pre_nb) = (1usize, 0usize, 0usize);
        for step in &self.plan {
            if step.captures_pre_loop { pre_nb = nb; }
            else if step.starts_repeat_pass { nb = pre_nb; }
            if step.is_block_boundary { nb += 1; max_blocks = max_blocks.max(nb); }
        }
        if max_blocks > 11 { return Ok(false); }

        let backend = c.compute_backend()?;
        let h = self.cfg.hidden_size;
        let max_heads = self.cfg.num_heads.max(self.cfg.swa_num_heads);
        let max_kv_heads = self.cfg.num_kv_heads.max(self.cfg.swa_num_kv_heads);
        let max_q_dim = (self.cfg.num_heads * self.cfg.head_dim).max(self.cfg.swa_num_heads * self.cfg.swa_head_dim);
        let max_kv_dim = (self.cfg.num_kv_heads * self.cfg.head_dim).max(self.cfg.swa_num_kv_heads * self.cfg.swa_head_dim);

        let mut aux_l = ArenaLayout::default();
        let (final_query_off, final_norm_off) = (aux_l.alloc_f32(h), aux_l.alloc_f32(h));
        let cross_pass_q_offs: Vec<usize> = self.cross_pass_queries.iter().map(|q| aux_l.alloc_f32(q.len())).collect();
        let lay_aux: Vec<_> = self.layers.iter().map(|l| (
            l.attn_res_query.as_ref().map(|q| aux_l.alloc_f32(q.len())),
            aux_l.alloc_f32(l.mlp_res_query.len()), aux_l.alloc_f32(l.q_norm.len()),
            l.k_norm.as_ref().map(|v| aux_l.alloc_f32(v.len())), l.v_norm.as_ref().map(|v| aux_l.alloc_f32(v.len())),
            aux_l.alloc_f32(l.mlp_norm.len()), aux_l.alloc_f32(l.q_clip_scale.len()),
            aux_l.alloc_f32(l.rel_clip_scale.len()), aux_l.alloc_f32(l.rel_proj.len()),
            aux_l.alloc_f32(l.k_sconv_w.len()), aux_l.alloc_f32(l.v_sconv_w.len()),
            aux_l.alloc_f32(l.post_attn_sconv_w.len()), aux_l.alloc_f32(l.post_mlp_sconv_w.len()),
            aux_l.alloc_f32(l.router_bias.len()),
        )).collect();
        let mut aux_buf = backend.alloc_shared(aux_l.total_bytes())?;
        aux_buf.write_f32(final_query_off, &self.final_query)?;
        aux_buf.write_f32(final_norm_off, &self.final_norm)?;
        for (&off, q) in cross_pass_q_offs.iter().zip(&self.cross_pass_queries) { aux_buf.write_f32(off, q)?; }

        let mut tbl_l = ArenaLayout::default();
        let slot_bytes = self.cfg.num_experts * std::mem::size_of::<PrimExpertSlot>();
        let table_offs: Vec<usize> = (0..self.cfg.num_layers).map(|_| tbl_l.alloc(slot_bytes)).collect();
        let table_buf = backend.alloc_shared(tbl_l.total_bytes())?;

        let mut packer = LoraGpuPacker::new(c);
        let mut gpu_layers = Vec::with_capacity(self.cfg.num_layers);
        for (i, ((l, a), (w, k_dyn, v_dyn, controllers))) in self.layers.iter().zip(lay_aux).zip(resolved).enumerate() {
            if let (Some(o), Some(v)) = (a.0, &l.attn_res_query) { aux_buf.write_f32(o, v)?; }
            if let (Some(o), Some(v)) = (a.3, &l.k_norm) { aux_buf.write_f32(o, v)?; }
            if let (Some(o), Some(v)) = (a.4, &l.v_norm) { aux_buf.write_f32(o, v)?; }
            let (dr, re) = (l.attn_cfg.d_rel, l.attn_cfg.rel_extent);
            let mut rel_t = vec![0.0f32; dr * re];
            for r in 0..dr { for d in 0..re { rel_t[d * dr + r] = l.rel_proj[r * re + d]; } }
            for (o, v) in [
                (a.1, &l.mlp_res_query), (a.2, &l.q_norm), (a.5, &l.mlp_norm), (a.6, &l.q_clip_scale),
                (a.7, &l.rel_clip_scale), (a.8, &rel_t), (a.9, &l.k_sconv_w), (a.10, &l.v_sconv_w),
                (a.11, &l.post_attn_sconv_w), (a.12, &l.post_mlp_sconv_w), (a.13, &l.router_bias),
            ] { aux_buf.write_f32(o, v)?; }
            let (mut dloras, mut mloras) = ([None; 8], [None; 3]);
            if let Some(adapter) = c.lora() {
                for (dst, src) in dloras.iter_mut().zip(&l.dense_loras) {
                    if let Some(d) = src { *dst = Some(packer.add_dense(adapter, d)?); }
                }
                for (dst, src) in mloras.iter_mut().zip(&l.moe_loras) {
                    if let Some(ml) = src { *dst = Some(packer.add_moe(adapter, ml)?); }
                }
            }
            gpu_layers.push(InklingLayerGpu {
                attn_res_q_off: a.0, mlp_res_q_off: a.1, q_norm_off: a.2, k_norm_off: a.3, v_norm_off: a.4,
                mlp_norm_off: a.5, q_clip_off: a.6, rel_clip_off: a.7, rel_proj_t_off: a.8,
                k_sconv_off: a.9, v_sconv_off: a.10, post_attn_sconv_off: a.11, post_mlp_sconv_off: a.12,
                router_bias_off: a.13, table_off: table_offs[i],
                w13_fmt: l.w13_spec.quant_format.expect("checked"), w2_fmt: l.w2_spec.quant_format.expect("checked"),
                w, dense_loras: dloras, moe_loras: mloras, k_dyn, v_dyn, controllers,
            });
        }
        let head_lora = match (c.lora(), &self.head_lora) {
            (Some(adapter), Some(hl)) => Some(packer.add_dense(adapter, hl)?),
            _ => None,
        };
        let lora_tmp_slot_bytes = (GPU_MAX_TILE * packer.max_dense_rank.max(1) * 4 + 255) & !255;
        let max_moe_r = packer.max_moe_rank;
        let lora_buf = packer.finish(c, &*backend)?;

        let head_rows = lm_head.map_or(self.cfg.unpadded_vocab_size, |w| w.rows);
        let mut ar = ArenaLayout::default();
        let (off_hidden, off_blocks) = (ar.alloc_f32(GPU_MAX_TILE * h), ar.alloc_f32(max_blocks * GPU_MAX_TILE * h));
        let (off_pre_loop_h, off_pre_loop_blocks) = (ar.alloc_f32(GPU_MAX_TILE * h), ar.alloc_f32(max_blocks * GPU_MAX_TILE * h));
        let (off_prev_pass_h, off_prev_pass_blocks) = (ar.alloc_f32(GPU_MAX_TILE * h), ar.alloc_f32(max_blocks * GPU_MAX_TILE * h));
        let (off_msgs, off_qkv_raw) = (ar.alloc_f32(4 * GPU_MAX_TILE * h), ar.alloc_f32(3 * GPU_MAX_TILE * h));
        let (off_q_in, off_k_in, off_v_in) = (ar.alloc_f32(GPU_MAX_TILE * h), ar.alloc_f32(GPU_MAX_TILE * h), ar.alloc_f32(GPU_MAX_TILE * h));
        let (off_gate_cats, off_ctrl_downs, off_ctrl_fgs, off_mixed) = (
            ar.alloc_f32(3 * GPU_MAX_TILE * 2 * h), ar.alloc_f32(3 * GPU_MAX_TILE * max_ctrl_rank),
            ar.alloc_f32(6 * GPU_MAX_TILE * h), ar.alloc_f32(GPU_MAX_TILE * h),
        );
        let (off_q, off_k, off_v) = (ar.alloc_f32(GPU_MAX_TILE * max_q_dim), ar.alloc_f32(GPU_MAX_TILE * max_kv_dim), ar.alloc_f32(GPU_MAX_TILE * max_kv_dim));
        let (off_rel, off_gate_attn, off_sink) = (ar.alloc_f32(GPU_MAX_TILE * max_heads * self.cfg.d_rel), ar.alloc_f32(GPU_MAX_TILE * max_q_dim), ar.alloc_f32(GPU_MAX_TILE * max_heads));
        let (off_k_dyn, off_v_dyn) = (ar.alloc_f32(GPU_MAX_TILE * max_kv_heads * self.cfg.conv_kernel), ar.alloc_f32(GPU_MAX_TILE * max_kv_heads * self.cfg.conv_kernel));
        let (off_attn_out, off_wo_out, off_residual) = (ar.alloc_f32(GPU_MAX_TILE * max_q_dim), ar.alloc_f32(GPU_MAX_TILE * h), ar.alloc_f32(GPU_MAX_TILE * h));
        let (off_mlp_in, off_mlp_normed, off_router_logits) = (ar.alloc_f32(GPU_MAX_TILE * h), ar.alloc_f32(GPU_MAX_TILE * h), ar.alloc_f32(GPU_MAX_TILE * self.cfg.num_experts));
        let off_sel_slots = ar.alloc(GPU_MAX_TILE * self.cfg.top_k * std::mem::size_of::<PrimExpertSlot>());
        let (off_sel_weights, off_moe_act, off_mlp_out) = (ar.alloc_f32(GPU_MAX_TILE * self.cfg.top_k), ar.alloc_f32(GPU_MAX_TILE * self.cfg.top_k * self.cfg.intermediate_size), ar.alloc_f32(GPU_MAX_TILE * h));
        let (off_final_in, off_final_h, off_logits) = (ar.alloc_f32(h), ar.alloc_f32(h), ar.alloc_f32(head_rows));
        let off_lora_tmp = ar.alloc(if lora_buf.is_some() { 6 * lora_tmp_slot_bytes } else { 256 });
        let moe_h_floats = if max_moe_r > 0 { GPU_MAX_TILE * self.cfg.top_k * max_moe_r } else { 64 };
        let (off_moe_h1, off_moe_h3, off_moe_h2) = (ar.alloc_f32(moe_h_floats), ar.alloc_f32(moe_h_floats), ar.alloc_f32(moe_h_floats));
        let arena = backend.alloc_private(ar.total_bytes())?;

        let mut io_l = ArenaLayout::default();
        let (io_x_in, io_stop, io_misses) = (io_l.alloc_f32(GPU_MAX_TILE * h), io_l.alloc(4), io_l.alloc((1 + MAX_MISSES) * 4));
        let io_sel_ids = io_l.alloc(self.plan.len() * GPU_MAX_TILE * self.cfg.top_k * 4);
        let (io_hidden_out, io_greedy_tiles, io_logits_out) = (
            io_l.alloc_f32(h), io_l.alloc(self.cfg.unpadded_vocab_size.div_ceil(512) * 8), io_l.alloc_f32(self.cfg.unpadded_vocab_size),
        );
        let io_buf = backend.alloc_shared(io_l.total_bytes())?;

        let ring_slots = self.cfg.conv_kernel + GPU_MAX_TILE;
        let total_cache = self.cfg.schedule.total_cache_layers();
        let (mut conv_l, mut conv_offs) = (ArenaLayout::default(), vec![ConvSlotOffsets::default(); total_cache]);
        let mut kv_specs = vec![(0usize, None); total_cache];
        for step in &self.plan {
            let ac = self.layers[step.physical_layer].attn_cfg;
            let kv_dim = ac.num_kv_heads * ac.head_dim;
            conv_offs[step.cache_layer] = ConvSlotOffsets {
                k_ring: conv_l.alloc_f32(ring_slots * kv_dim), v_ring: conv_l.alloc_f32(ring_slots * kv_dim),
                pa_ring: conv_l.alloc_f32(ring_slots * h), pm_ring: conv_l.alloc_f32(ring_slots * h),
            };
            kv_specs[step.cache_layer] = (kv_dim, ac.sliding_window);
        }
        let conv_buf = backend.alloc_private(conv_l.total_bytes())?;
        backend.zero_buf(&conv_buf)?;
        let kv = DeviceKvPool::new(&*backend, c.kv_fp16(), kv_specs)?;

        self.device = Some(InklingDeviceState {
            ring_slots, aux_buf, lora_buf, lora_tmp_slot_bytes, table_buf, arena, io_buf, conv_buf, kv, conv_offs,
            final_query_off, final_norm_off, cross_pass_q_offs,
            off_hidden, off_blocks, off_pre_loop_h, off_pre_loop_blocks, off_prev_pass_h, off_prev_pass_blocks,
            off_msgs, off_qkv_raw, off_q_in, off_k_in, off_v_in, off_gate_cats, off_ctrl_downs, off_ctrl_fgs,
            off_mixed, off_q, off_k, off_v, off_rel, off_gate_attn, off_sink, off_k_dyn, off_v_dyn,
            off_attn_out, off_wo_out, off_residual, off_mlp_in, off_mlp_normed, off_router_logits,
            off_sel_slots, off_sel_weights, off_moe_act, off_mlp_out, off_final_in, off_final_h, off_logits,
            off_lora_tmp, off_moe_h1, off_moe_h3, off_moe_h2,
            io_x_in, io_stop, io_misses, io_sel_ids, io_hidden_out, io_greedy_tiles, io_logits_out,
            layers: gpu_layers,
            expert_key_pairs: self.layers.iter().map(|l| [l.w13_spec.weight_key.clone(), l.w2_spec.weight_key.clone()]).collect(),
            last_gens: vec![(u64::MAX, u64::MAX); self.cfg.num_layers],
            slot_scratch: vec![PrimExpertSlot::default(); self.cfg.num_experts],
            lm_head, head_lora, ops: OpStream::with_capacity(self.plan.len() * 64 + 32),
        });
        Ok(true)
    }

    fn forward_tile_device(&mut self, c: &Checkpoint, tokens: &[u32], start_pos: usize, req: HeadReq) -> Result<TileOut, String> {
        let backend = c.compute_backend()?;
        let dev = self.device.as_mut().ok_or("inkling2 device state not initialized")?;
        let (m, h, eps) = (tokens.len(), self.cfg.hidden_size, self.cfg.rms_eps);
        dev.kv.ensure_full_capacity(&*backend, start_pos + m)?;

        let (block_stride_f, block_stride_b, mh) = (GPU_MAX_TILE * h, GPU_MAX_TILE * h * 4, m * h);
        let mut tmp_emb = vec![0.0f32; h];
        for (t, &tok) in tokens.iter().enumerate() {
            let raw = c.row(&self.embed_base, tok as usize)?;
            rms_norm_weighted(&raw, &self.embed_norm, eps, &mut tmp_emb)?;
            bf16_round_in_place(&mut tmp_emb);
            dev.io_buf.write_f32(dev.io_x_in + t * h * 4, &tmp_emb)?;
        }

        const ARENA: u16 = 0; const IO: u16 = 1; const AUX: u16 = 2;
        const TBL: u16 = 3; const CONV: u16 = 4; const LORA: u16 = 5; const KV0: u16 = 6;
        let a = |off| BufRef::new(ARENA, off);
        let aux = |off| BufRef::new(AUX, off);
        let lora_tmp = a(dev.off_lora_tmp);
        let tmp_slot = dev.lora_tmp_slot_bytes;
        let ops = &mut dev.ops;
        ops.clear();
        ops.vec(mh, VecOp::Copy, 0, BufRef::new(IO, dev.io_x_in), BufRef::NONE, a(dev.off_hidden));
        ops.barrier();

        let (mut n_blocks, mut pre_blocks, mut prev_blocks) = (0usize, 0usize, 0usize);
        let mut router_op_idx = vec![0usize; self.plan.len()];

        for (step_idx, &step) in self.plan.iter().enumerate() {
            emit_loop_transition(
                ops, step, mh, block_stride_b, &mut n_blocks, &mut pre_blocks, &mut prev_blocks,
                a(dev.off_hidden), a(dev.off_blocks), a(dev.off_pre_loop_h),
                a(dev.off_pre_loop_blocks), a(dev.off_prev_pass_h), a(dev.off_prev_pass_blocks),
            );

            let (pl, gl) = (&self.layers[step.physical_layer], dev.layers[step.physical_layer]);
            let (ac, conv_off) = (pl.attn_cfg, dev.conv_offs[step.cache_layer]);
            let kv_dim = ac.num_kv_heads * ac.head_dim;
            let ((swa, kv_cap), kv_ref) = (dev.kv.swa_and_cap(step.cache_layer), BufRef::new(KV0 + step.cache_layer as u16, 0));
            let has_msgs = step.phase == LoopPhase::LoopRepeatPass && gl.controllers.is_some();

            if has_msgs {
                let rel = step.loop_rel_idx.ok_or("missing loop_rel_idx")?;
                ops.attn_res(m, h, prev_blocks, 4, block_stride_f, mh, eps, a(dev.off_prev_pass_blocks), a(dev.off_prev_pass_h), aux(dev.cross_pass_q_offs[rel]), a(dev.off_msgs));
            }

            let q_raw = a(dev.off_qkv_raw);
            let k_raw = if pl.is_sliding { q_raw } else { a(dev.off_qkv_raw + mh * 4) };
            let v_raw = if pl.is_sliding { q_raw } else { a(dev.off_qkv_raw + 2 * mh * 4) };
            if let Some(ar_q) = gl.attn_res_q_off {
                ops.attn_res(m, h, n_blocks, if pl.is_sliding { 1 } else { 3 }, block_stride_f, mh, eps, a(dev.off_blocks), a(dev.off_hidden), aux(ar_q), q_raw);
            } else {
                ops.vec(mh, VecOp::Copy, 0, a(dev.off_hidden), BufRef::NONE, q_raw);
                if !pl.is_sliding {
                    ops.vec(mh, VecOp::Copy, 0, a(dev.off_hidden), BufRef::NONE, k_raw);
                    ops.vec(mh, VecOp::Copy, 0, a(dev.off_hidden), BufRef::NONE, v_raw);
                }
            }
            ops.barrier();

            // Optional Q/K/V cross-pass message gates + pre-norm
            let (q_in, k_in, v_in) = if let (true, Some(ctrls)) = (has_msgs, gl.controllers) {
                let dsts = [
                    (a(dev.off_q_in), gl.q_norm_off),
                    (a(dev.off_k_in), gl.k_norm_off.unwrap_or(gl.q_norm_off)),
                    (a(dev.off_v_in), gl.v_norm_off.unwrap_or(gl.q_norm_off)),
                ];
                emit_msg_gates(ops, m, h, eps, &[q_raw, k_raw, v_raw], a(dev.off_msgs), &ctrls[..3], a(dev.off_gate_cats), a(dev.off_ctrl_downs), a(dev.off_ctrl_fgs), &[dsts[0].0, dsts[1].0, dsts[2].0]);
                for &(d, no) in &dsts { ops.rms_norm(m, h, NormMode::Weighted, PRIM_FLAG_BF16_ROUND, eps, d, aux(no), d); }
                ops.barrier();
                (dsts[0].0, dsts[1].0, dsts[2].0)
            } else if pl.is_sliding {
                ops.rms_norm(m, h, NormMode::Weighted, PRIM_FLAG_BF16_ROUND, eps, q_raw, aux(gl.q_norm_off), a(dev.off_q_in));
                ops.barrier();
                (a(dev.off_q_in), a(dev.off_q_in), a(dev.off_q_in))
            } else {
                ops.rms_norm(m, h, NormMode::Weighted, PRIM_FLAG_BF16_ROUND, eps, q_raw, aux(gl.q_norm_off), a(dev.off_q_in));
                ops.rms_norm(m, h, NormMode::Weighted, PRIM_FLAG_BF16_ROUND, eps, k_raw, aux(gl.k_norm_off.ok_or("missing k_norm")?), a(dev.off_k_in));
                ops.rms_norm(m, h, NormMode::Weighted, PRIM_FLAG_BF16_ROUND, eps, v_raw, aux(gl.v_norm_off.ok_or("missing v_norm")?), a(dev.off_v_in));
                ops.barrier();
                (a(dev.off_q_in), a(dev.off_k_in), a(dev.off_v_in))
            };

            // Concurrent attention projections (6 or 8 in parallel)
            for (x_ref, y_off, w) in [
                (q_in, dev.off_q, gl.w[0]), (k_in, dev.off_k, gl.w[1]), (v_in, dev.off_v, gl.w[2]),
                (q_in, dev.off_rel, gl.w[3]), (q_in, dev.off_gate_attn, gl.w[4]), (q_in, dev.off_sink, gl.w[5]),
            ] { ops.linear(m, x_ref, a(y_off), w); }
            if let (Some(kd), Some(vd)) = (gl.k_dyn, gl.v_dyn) {
                ops.linear(m, k_in, a(dev.off_k_dyn), kd);
                ops.linear(m, v_in, a(dev.off_v_dyn), vd);
            }
            ops.barrier();
            emit_dense_lora_group(ops, m, LORA, lora_tmp, tmp_slot, &[
                (q_in, a(dev.off_q), gl.dense_loras[0]),
                (k_in, a(dev.off_k), gl.dense_loras[1]),
                (v_in, a(dev.off_v), gl.dense_loras[2]),
                (q_in, a(dev.off_rel), gl.dense_loras[3]),
                (q_in, a(dev.off_gate_attn), gl.dense_loras[4]),
                (q_in, a(dev.off_sink), gl.dense_loras[5]),
            ]);

            let (log_nf, log_al) = if pl.is_sliding { (0.0, 0.0) } else { (self.cfg.log_scaling_n_floor, self.cfg.log_scaling_alpha) };
            let is_dyn = gl.k_dyn.is_some();
            ops.conv1d(m, kv_dim, self.cfg.conv_kernel, ac.num_kv_heads, start_pos, is_dyn, PRIM_FLAG_BF16_ROUND, dev.ring_slots, a(dev.off_k), aux(gl.k_sconv_off), if is_dyn { a(dev.off_k_dyn) } else { BufRef::NONE }, BufRef::new(CONV, conv_off.k_ring));
            ops.conv1d(m, kv_dim, self.cfg.conv_kernel, ac.num_kv_heads, start_pos, is_dyn, PRIM_FLAG_BF16_ROUND, dev.ring_slots, a(dev.off_v), aux(gl.v_sconv_off), if is_dyn { a(dev.off_v_dyn) } else { BufRef::NONE }, BufRef::new(CONV, conv_off.v_ring));
            ops.l2_clip(m, ac.num_heads, ac.head_dim, start_pos, PRIM_FLAG_BF16_ROUND, self.cfg.qk_l2_clip, log_nf, log_al, a(dev.off_q), aux(gl.q_clip_off));
            ops.l2_clip(m, ac.num_heads, ac.d_rel, start_pos, PRIM_FLAG_BF16_ROUND, self.cfg.rel_l2_clip, log_nf, log_al, a(dev.off_rel), aux(gl.rel_clip_off));
            ops.barrier();

            ops.l2_clip(m, ac.num_kv_heads, ac.head_dim, start_pos, PRIM_FLAG_BF16_ROUND, self.cfg.qk_l2_clip, 0.0, 0.0, a(dev.off_k), BufRef::NONE);
            ops.rms_norm_ex(m * ac.num_kv_heads, ac.head_dim, ac.num_kv_heads, NormMode::Unweighted, PRIM_FLAG_BF16_ROUND, eps, 1.0, a(dev.off_v), BufRef::NONE, BufRef::NONE, a(dev.off_v), BufRef::NONE);
            ops.barrier();

            ops.kv_write(m, ac.num_kv_heads, ac.head_dim, start_pos, swa, kv_cap, dev.kv.kv_fp16, a(dev.off_k), a(dev.off_v), kv_ref);
            ops.barrier();
            ops.gqa_attn(m, ac.num_heads, ac.num_kv_heads, ac.head_dim, start_pos, swa, kv_cap, dev.kv.kv_fp16, ac.d_rel, ac.rel_extent, PRIM_FLAG_BF16_ROUND, ac.attn_scale, a(dev.off_q), kv_ref, a(dev.off_rel), aux(gl.rel_proj_t_off), a(dev.off_sink), a(dev.off_gate_attn), a(dev.off_attn_out));
            ops.barrier();

            ops.linear(m, a(dev.off_attn_out), a(dev.off_wo_out), gl.w[6]);
            ops.barrier();
            emit_dense_lora_group(ops, m, LORA, lora_tmp, tmp_slot, &[(a(dev.off_attn_out), a(dev.off_wo_out), gl.dense_loras[6])]);
            ops.conv1d(m, h, self.cfg.conv_kernel, 1, start_pos, false, 0, dev.ring_slots, a(dev.off_wo_out), aux(gl.post_attn_sconv_off), BufRef::NONE, BufRef::new(CONV, conv_off.pa_ring));
            ops.barrier();

            if step.is_block_boundary {
                ops.vec(mh, VecOp::Copy, 0, a(dev.off_hidden), BufRef::NONE, a(dev.off_blocks + n_blocks * block_stride_b));
                ops.vec(mh, VecOp::Copy, 0, a(dev.off_wo_out), BufRef::NONE, a(dev.off_residual));
                n_blocks += 1;
            } else {
                ops.vec(mh, VecOp::Add, 0, a(dev.off_hidden), a(dev.off_wo_out), a(dev.off_residual));
            }
            ops.barrier();

            ops.attn_res(m, h, n_blocks, 1, block_stride_f, mh, eps, a(dev.off_blocks), a(dev.off_residual), aux(gl.mlp_res_q_off), a(dev.off_mlp_in));
            ops.barrier();

            let mlp_src = if let (true, Some(ctrls)) = (has_msgs, gl.controllers) {
                emit_msg_gates(ops, m, h, eps, &[a(dev.off_mlp_in)], a(dev.off_msgs + 3 * mh * 4), &ctrls[3..4], a(dev.off_gate_cats), a(dev.off_ctrl_downs), a(dev.off_ctrl_fgs), &[a(dev.off_mixed)]);
                a(dev.off_mixed)
            } else { a(dev.off_mlp_in) };
            ops.rms_norm(m, h, NormMode::Weighted, PRIM_FLAG_BF16_ROUND, eps, mlp_src, aux(gl.mlp_norm_off), a(dev.off_mlp_normed));
            ops.barrier();

            ops.linear(m, a(dev.off_mlp_normed), a(dev.off_router_logits), gl.w[7]);
            ops.barrier();
            emit_dense_lora_group(ops, m, LORA, lora_tmp, tmp_slot, &[(a(dev.off_mlp_normed), a(dev.off_router_logits), gl.dense_loras[7])]);
            router_op_idx[step_idx] = ops.len();
            emit_moe_step(
                ops, &self.cfg, m, step_idx, gl, LORA,
                a(dev.off_router_logits), aux(gl.router_bias_off), BufRef::new(TBL, gl.table_off),
                a(dev.off_sel_slots), a(dev.off_sel_weights),
                BufRef::new(IO, dev.io_sel_ids + step_idx * m * self.cfg.top_k * 4),
                BufRef::new(IO, dev.io_misses), a(dev.off_mlp_normed),
                a(dev.off_moe_h1), a(dev.off_moe_h3), a(dev.off_moe_h2),
                a(dev.off_moe_act), a(dev.off_mlp_out),
            );
            ops.conv1d(m, h, self.cfg.conv_kernel, 1, start_pos, false, 0, dev.ring_slots, a(dev.off_mlp_out), aux(gl.post_mlp_sconv_off), BufRef::NONE, BufRef::new(CONV, conv_off.pm_ring));
            ops.barrier();
            ops.vec(mh, VecOp::Add, PRIM_FLAG_BF16_ROUND, a(dev.off_residual), a(dev.off_mlp_out), a(dev.off_hidden));
            ops.barrier();
        }

        let last_off = (m - 1) * h * 4;
        let run_head = matches!(req, HeadReq::Greedy | HeadReq::Logits) && dev.lm_head.is_some();
        ops.attn_res(1, h, n_blocks, 1, block_stride_f, h, eps, a(dev.off_blocks + last_off), a(dev.off_hidden + last_off), aux(dev.final_query_off), a(dev.off_final_in));
        ops.barrier();
        let final_out = if run_head { a(dev.off_final_h) } else { BufRef::new(IO, dev.io_hidden_out) };
        ops.rms_norm(1, h, NormMode::Weighted, PRIM_FLAG_BF16_ROUND, eps, a(dev.off_final_in), aux(dev.final_norm_off), final_out);
        if let (true, Some(hw)) = (run_head, dev.lm_head) {
            emit_device_head(ops, req, hw, dev.head_lora.map(|hl| (hl, LORA, lora_tmp)), self.cfg.unpadded_vocab_size, 1.0, self.cfg.final_logit_softcapping, a(dev.off_final_h), a(dev.off_logits), BufRef::new(IO, dev.io_logits_out), BufRef::new(IO, dev.io_greedy_tiles));
        }

        exec_device_with_miss_replay(&self.cfg, &self.layers, &self.plan, dev, c, &*backend, m, &router_op_idx, req, run_head)
    }

    fn forward_tile_cpu(&mut self, c: &Checkpoint, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>, String> {
        let (m, h, eps) = (tokens.len(), self.cfg.hidden_size, self.cfg.rms_eps);
        let mut hiddens: Vec<Vec<f32>> = tokens.iter().map(|&tok| -> Result<Vec<f32>, String> {
            let mut out = vec![0.0; h];
            rms_norm_weighted(&c.row(&self.embed_base, tok as usize)?, &self.embed_norm, eps, &mut out)?;
            bf16_round_in_place(&mut out);
            Ok(out)
        }).collect::<Result<_, _>>()?;

        let mut block_states: Vec<Vec<Vec<f32>>> = (0..m).map(|_| Vec::with_capacity(8)).collect();
        let (mut pre_h, mut pre_b, mut num_pre) = (Vec::new(), Vec::new(), 0usize);
        let (mut prev_b, mut prev_h) = (Vec::new(), Vec::new());

        for &step in &self.plan {
            if crate::interrupted() { return Err("interrupted".into()); }
            if step.captures_pre_loop {
                (pre_h, pre_b, num_pre) = (hiddens.clone(), block_states.clone(), block_states[0].len());
            } else if step.starts_repeat_pass {
                let skip = (num_pre + 1).min(block_states[0].len());
                prev_b = block_states.iter().map(|b| b[skip..].to_vec()).collect();
                prev_h = hiddens.clone();
                (hiddens, block_states) = (pre_h.clone(), pre_b.clone());
            }

            let layer = &self.layers[step.physical_layer];
            let block_res = hiddens.clone();
            let messages = (step.phase == LoopPhase::LoopRepeatPass).then(|| {
                let rel = step.loop_rel_idx.ok_or("missing loop_rel_idx")?;
                (0..m).map(|t| {
                    let mut flat = vec![0.0; 4 * h];
                    block_attn_res_into(&prev_b[t], &prev_h[t], &self.cross_pass_queries[rel], 4, eps, &mut self.scratch.attn_res, &mut flat)?;
                    Ok(flat)
                }).collect::<Result<Vec<_>, String>>()
            }).transpose()?;

            let cache = &mut self.caches[step.cache_layer];
            let mut attn_projs = cpu_attn_step(c, &self.cfg, layer, cache, &mut self.scratch, &block_states, &hiddens, messages.as_deref(), start_pos)?;
            let mut residuals = Vec::with_capacity(m);
            for t in 0..m {
                cache.post_attn_conv.step_static_residual(&mut attn_projs[t], &layer.post_attn_sconv_w)?;
                if step.is_block_boundary {
                    block_states[t].push(block_res[t].clone());
                    residuals.push(std::mem::take(&mut attn_projs[t]));
                } else {
                    let mut r = block_res[t].clone();
                    for (d, &a) in r.iter_mut().zip(&attn_projs[t]) { *d += a; }
                    residuals.push(r);
                }
            }

            let mut mlp_ins = vec![vec![0.0; h]; m];
            for t in 0..m {
                block_attn_res_into(&block_states[t], &residuals[t], &layer.mlp_res_query, 1, eps, &mut self.scratch.attn_res, &mut mlp_ins[t])?;
            }
            if let (Some(msgs), Some(ctrls)) = (&messages, &layer.controllers) {
                cpu_apply_msg_gates(c, eps, [&mut mlp_ins], msgs, 3, &ctrls[3..4])?;
            }
            let mut mlp_outs = cpu_moe_step(c, &self.cfg, layer, &mlp_ins)?;
            for t in 0..m {
                bf16_round_in_place(&mut mlp_outs[t]);
                cache.post_mlp_conv.step_static_residual(&mut mlp_outs[t], &layer.post_mlp_sconv_w)?;
                hiddens[t] = std::mem::take(&mut residuals[t]);
                for (d, &mv) in hiddens[t].iter_mut().zip(&mlp_outs[t]) { *d += mv; }
                bf16_round_in_place(&mut hiddens[t]);
            }
        }

        let (mut final_in, mut final_h) = (vec![0.0; h], vec![0.0; h]);
        block_attn_res_into(&block_states[m - 1], &hiddens[m - 1], &self.final_query, 1, eps, &mut self.scratch.attn_res, &mut final_in)?;
        rms_norm_weighted(&final_in, &self.final_norm, eps, &mut final_h)?;
        bf16_round_in_place(&mut final_h);
        Ok(final_h)
    }
}

/// Emit pre-loop capture or repeat-pass rewind copies for looped Inkling-2 layers.
#[allow(clippy::too_many_arguments)]
fn emit_loop_transition(
    ops: &mut OpStream, step: ExecStep, mh: usize, block_stride_b: usize,
    n_blocks: &mut usize, pre_blocks: &mut usize, prev_blocks: &mut usize,
    hidden: BufRef, blocks: BufRef, pre_h: BufRef, pre_b: BufRef, prev_h: BufRef, prev_b: BufRef,
) {
    if step.captures_pre_loop {
        ops.vec(mh, VecOp::Copy, 0, hidden, BufRef::NONE, pre_h);
        for b in 0..*n_blocks {
            ops.vec(mh, VecOp::Copy, 0, blocks.add_bytes(b * block_stride_b), BufRef::NONE, pre_b.add_bytes(b * block_stride_b));
        }
        *pre_blocks = *n_blocks;
        ops.barrier();
    } else if step.starts_repeat_pass {
        let skip = (*pre_blocks + 1).min(*n_blocks);
        *prev_blocks = n_blocks.saturating_sub(skip);
        for b in 0..*prev_blocks {
            ops.vec(mh, VecOp::Copy, 0, blocks.add_bytes((skip + b) * block_stride_b), BufRef::NONE, prev_b.add_bytes(b * block_stride_b));
        }
        ops.vec(mh, VecOp::Copy, 0, hidden, BufRef::NONE, prev_h);
        ops.barrier();
        ops.vec(mh, VecOp::Copy, 0, pre_h, BufRef::NONE, hidden);
        for b in 0..*pre_blocks {
            ops.vec(mh, VecOp::Copy, 0, pre_b.add_bytes(b * block_stride_b), BufRef::NONE, blocks.add_bytes(b * block_stride_b));
        }
        *n_blocks = *pre_blocks;
        ops.barrier();
    }
}

/// Emit GPU router + indirect SLRU MoE (`w13` + optional fused LoRA + `w2` + optional LoRA).
#[allow(clippy::too_many_arguments)]
fn emit_moe_step(
    ops: &mut OpStream, cfg: &Inkling2Config, m: usize, step_idx: usize, gl: InklingLayerGpu,
    lora_idx: u16, router_logits: BufRef, router_bias: BufRef, table: BufRef,
    sel_slots: BufRef, sel_weights: BufRef, sel_ids: BufRef, misses: BufRef,
    mlp_normed: BufRef, h1_buf: BufRef, h3_buf: BufRef, h2_buf: BufRef,
    moe_act: BufRef, mlp_out: BufRef,
) {
    let (h, inter, tk) = (cfg.hidden_size, cfg.intermediate_size, cfg.top_k);
    ops.push(PrimOp::RouterTopK {
        tokens: m as u32, num_experts: cfg.num_experts as u32, top_k: tk as u32,
        layer_id: step_idx as u32, max_misses: MAX_MISSES as u32, route_scale: cfg.route_scale,
        logits: router_logits, bias: router_bias, table, selected: sel_slots,
        weights: sel_weights, selected_ids: sel_ids, miss_buf: misses,
    });
    ops.barrier();
    let mut w13_lora = MoeW13Lora::NONE;
    w13_lora.selected_ids = sel_ids;
    if let Some(m1) = gl.moe_loras[0] {
        ops.moe_lora_a(m, tk, h, m1.rank, m1.shared_a, false, mlp_normed, sel_ids, BufRef::new(lora_idx, m1.a_off), h1_buf);
        w13_lora.w1_rank = m1.rank as u32;
        w13_lora.w1_scale = m1.scale;
        w13_lora.flags |= u32::from(m1.shared_a) | (u32::from(m1.shared_b) << 1);
        w13_lora.h1 = h1_buf;
        w13_lora.w1_b = BufRef::new(lora_idx, m1.b_off);
    }
    if let Some(m3) = gl.moe_loras[1] {
        ops.moe_lora_a(m, tk, h, m3.rank, m3.shared_a, false, mlp_normed, sel_ids, BufRef::new(lora_idx, m3.a_off), h3_buf);
        w13_lora.w3_rank = m3.rank as u32;
        w13_lora.w3_scale = m3.scale;
        w13_lora.flags |= (u32::from(m3.shared_a) << 2) | (u32::from(m3.shared_b) << 3);
        w13_lora.h3 = h3_buf;
        w13_lora.w3_b = BufRef::new(lora_idx, m3.b_off);
    }
    if gl.moe_loras[0].is_some() || gl.moe_loras[1].is_some() { ops.barrier(); }
    ops.push(PrimOp::MoeW13Act {
        tokens: m as u32, top_k: tk as u32, hidden: h as u32, inter: inter as u32,
        act_mode: MoeActMode::SiTuInterleaved, flags: PRIM_FLAG_BF16_ROUND, format: gl.w13_fmt,
        beta_gate: cfg.mlp_gate_softcap, beta_up: cfg.mlp_up_softcap,
        selected: sel_slots, x_in: mlp_normed, act_out: moe_act, lora: w13_lora,
    });
    ops.barrier();
    if let Some(m2) = gl.moe_loras[2] {
        ops.push(PrimOp::MoeW2Combine {
            tokens: m as u32, top_k: tk as u32, hidden: h as u32, inter: inter as u32,
            flags: 0, format: gl.w2_fmt, selected: sel_slots, weights: sel_weights, act_in: moe_act, out: mlp_out,
            selected_ids: sel_ids,
        });
        ops.moe_lora_a(m, tk, inter, m2.rank, m2.shared_a, true, moe_act, sel_ids, BufRef::new(lora_idx, m2.a_off), h2_buf);
        ops.barrier();
        ops.moe_lora_w2_add(m, tk, h, m2.rank, m2.shared_b, PRIM_FLAG_BF16_ROUND, m2.scale, sel_weights, sel_ids, h2_buf, BufRef::new(lora_idx, m2.b_off), mlp_out);
    } else {
        ops.push(PrimOp::MoeW2Combine {
            tokens: m as u32, top_k: tk as u32, hidden: h as u32, inter: inter as u32,
            flags: PRIM_FLAG_BF16_ROUND, format: gl.w2_fmt, selected: sel_slots, weights: sel_weights, act_in: moe_act, out: mlp_out,
            selected_ids: sel_ids,
        });
    }
    ops.barrier();
}

/// Execute the compiled Inkling-2 device tape, resolving SLRU MoE slab misses on demand.
#[allow(clippy::too_many_arguments)]
fn exec_device_with_miss_replay(
    cfg: &Inkling2Config, layers: &[PhysicalLayer], plan: &[ExecStep],
    dev: &mut InklingDeviceState, c: &Checkpoint, backend: &dyn crate::backend::ComputeBackend,
    m: usize, router_op_idx: &[usize], req: HeadReq, run_head: bool,
) -> Result<TileOut, String> {
    const IO: u16 = 1;
    let specs: Vec<_> = layers.iter().map(|l| (&l.w13_spec, &l.w2_spec)).collect();
    let mut resume_op = 0usize;
    for _ in 0..=plan.len() * 2 + 8 {
        if crate::interrupted() { return Err("interrupted".into()); }
        for (li, pl) in layers.iter().enumerate() {
            let gens = c.expert_key_generations(&pl.w13_spec.weight_key, &pl.w2_spec.weight_key).unwrap_or((0, 0));
            if dev.last_gens[li] != gens {
                c.fill_expert_slots(&pl.w13_spec, &pl.w2_spec, &mut dev.slot_scratch);
                dev.table_buf.write_slots(dev.layers[li].table_off, &dev.slot_scratch)?;
                dev.last_gens[li] = gens;
            }
        }
        dev.io_buf.write_u32(dev.io_stop, 0)?;
        dev.io_buf.write_u32(dev.io_misses, 0)?;

        let slabs = c.expert_slab_refs();
        let lora_ref: &DeviceBuf = dev.lora_buf.as_deref().unwrap_or(&dev.aux_buf);
        let mut bufs: Vec<&DeviceBuf> = Vec::with_capacity(6 + dev.kv.bufs.len());
        bufs.extend([&dev.arena, &dev.io_buf, &dev.aux_buf, &dev.table_buf, &dev.conv_buf, lora_ref]);
        bufs.extend(dev.kv.bufs.iter());
        backend.exec(&bufs, &slabs, BufRef::new(IO, dev.io_stop), &dev.ops.as_slice()[resume_op..])?;

        if dev.io_buf.read_u32(dev.io_stop)? == 0 {
            let stride = m * cfg.top_k;
            let all_ids = dev.io_buf.read_u32_slice(dev.io_sel_ids, plan.len() * stride)?;
            let pairs = &dev.expert_key_pairs;
            c.touch_stacked_experts_batch(plan.iter().enumerate().map(|(si, st)| {
                (&pairs[st.physical_layer], &all_ids[si * stride..(si + 1) * stride])
            }))?;
            return read_device_head(&dev.io_buf, req, run_head, cfg.unpadded_vocab_size, cfg.hidden_size, (dev.io_hidden_out, dev.io_logits_out, dev.io_greedy_tiles));
        }

        let raw_cnt = (dev.io_buf.read_u32(dev.io_misses)? as usize).min(MAX_MISSES);
        let mut min_step = plan.len();
        let mut misses = Vec::with_capacity(raw_cnt);
        for packed in dev.io_buf.read_u32_slice(dev.io_misses + 4, raw_cnt)? {
            let (st, eid) = ((packed >> 16) as usize, (packed & 0xffff) as usize);
            if st < plan.len() && eid < cfg.num_experts {
                min_step = min_step.min(st);
                misses.push((plan[st].physical_layer, eid));
            }
        }
        misses.sort_unstable();
        misses.dedup();
        if misses.is_empty() || min_step >= plan.len() {
            return Err("inkling2: GPU stop flag set without recorded expert misses".into());
        }
        c.resolve_stacked_expert_misses(&misses, &specs)?;
        resume_op = router_op_idx[min_step];
    }
    Err("inkling2: exceeded maximum MoE miss replay iterations (increase --expert-cache-mib)".into())
}

/// CPU reference attention step (AttnRes + optional msg gates + norms + projections + conv + GQA + Wo).
#[allow(clippy::too_many_arguments)]
fn cpu_attn_step(
    c: &Checkpoint, cfg: &Inkling2Config, layer: &PhysicalLayer, cache: &mut LayerCache,
    scratch: &mut CpuScratch, block_states: &[Vec<Vec<f32>>], hiddens: &[Vec<f32>],
    messages: Option<&[Vec<f32>]>, start_pos: usize,
) -> Result<Vec<Vec<f32>>, String> {
    let (m, h, eps) = (hiddens.len(), cfg.hidden_size, cfg.rms_eps);
    let (mut q_raws, mut k_raws, mut v_raws) = (vec![vec![0.0; h]; m], vec![vec![0.0; h]; m], vec![vec![0.0; h]; m]);
    for t in 0..m {
        match (&layer.attn_res_query, layer.is_sliding) {
            (Some(q), true) => {
                block_attn_res_into(&block_states[t], &hiddens[t], q, 1, eps, &mut scratch.attn_res, &mut q_raws[t])?;
                k_raws[t].copy_from_slice(&q_raws[t]);
                v_raws[t].copy_from_slice(&q_raws[t]);
            }
            (Some(q), false) => {
                block_attn_res_into(&block_states[t], &hiddens[t], q, 3, eps, &mut scratch.attn_res, &mut scratch.qkv_flat)?;
                q_raws[t].copy_from_slice(&scratch.qkv_flat[..h]);
                k_raws[t].copy_from_slice(&scratch.qkv_flat[h..2 * h]);
                v_raws[t].copy_from_slice(&scratch.qkv_flat[2 * h..3 * h]);
            }
            (None, _) => {
                q_raws[t].copy_from_slice(&hiddens[t]);
                k_raws[t].copy_from_slice(&hiddens[t]);
                v_raws[t].copy_from_slice(&hiddens[t]);
            }
        }
    }
    if let (Some(msgs), Some(ctrls)) = (messages, &layer.controllers) {
        cpu_apply_msg_gates(c, eps, [&mut q_raws, &mut k_raws, &mut v_raws], msgs, 0, &ctrls[..3])?;
    }
    let (mut q_ins, mut k_ins, mut v_ins) = (vec![vec![0.0; h]; m], vec![vec![0.0; h]; m], vec![vec![0.0; h]; m]);
    let kn = layer.k_norm.as_deref().unwrap_or(&layer.q_norm);
    let vn = layer.v_norm.as_deref().unwrap_or(&layer.q_norm);
    for t in 0..m {
        rms_norm_weighted(&q_raws[t], &layer.q_norm, eps, &mut q_ins[t])?;
        rms_norm_weighted(&k_raws[t], kn, eps, &mut k_ins[t])?;
        rms_norm_weighted(&v_raws[t], vn, eps, &mut v_ins[t])?;
        bf16_round_in_place(&mut q_ins[t]);
        bf16_round_in_place(&mut k_ins[t]);
        bf16_round_in_place(&mut v_ins[t]);
    }
    let mut jobs: Vec<(&str, &[f32])> = Vec::with_capacity(8 * m);
    for (ki, ins) in [(0, &q_ins), (1, &k_ins), (2, &v_ins), (3, &q_ins), (4, &q_ins), (5, &q_ins)] {
        for x in ins { jobs.push((&layer.proj_keys[ki], x)); }
    }
    if let (Some(kd), Some(vd)) = (&layer.k_sconv_dyn_key, &layer.v_sconv_dyn_key) {
        for x in &k_ins { jobs.push((kd, x)); }
        for x in &v_ins { jobs.push((vd, x)); }
    }
    let mut projs = c.project_exact_many(&jobs)?;
    for (ki, ins) in [(0, &q_ins), (1, &k_ins), (2, &v_ins), (3, &q_ins), (4, &q_ins), (5, &q_ins)] {
        apply_dense_lora_batch(c, &layer.dense_loras[ki], ins, &mut projs[ki * m..(ki + 1) * m])?;
    }
    let mut cur = 0;
    let mut take_m = || { let s: Vec<_> = projs[cur..cur + m].iter_mut().map(std::mem::take).collect(); cur += m; s };
    let (mut q_all, mut k_all, mut v_all, mut rel_all, gate_all, sink_all) = (take_m(), take_m(), take_m(), take_m(), take_m(), take_m());
    let (k_dyn, v_dyn) = if layer.k_sconv_dyn_key.is_some() { (Some(take_m()), Some(take_m())) } else { (None, None) };

    let ac = layer.attn_cfg;
    let mut gated = Vec::with_capacity(m);
    for t in 0..m {
        let pos = start_pos + t;
        let tau = if layer.is_sliding { 1.0 } else { log_scale_factor(pos, cfg.log_scaling_n_floor, cfg.log_scaling_alpha) };
        for (vec, sc, d, clip) in [(&mut q_all[t], &layer.q_clip_scale, ac.head_dim, cfg.qk_l2_clip), (&mut rel_all[t], &layer.rel_clip_scale, ac.d_rel, cfg.rel_l2_clip)] {
            for head in 0..ac.num_heads {
                let sl = &mut vec[head * d..(head + 1) * d];
                scaled_l2_clip_in_place(sl, &sc[head * d..(head + 1) * d], clip)?;
                bf16_round_in_place(sl);
                if tau != 1.0 { for v in sl.iter_mut() { *v *= tau; } bf16_round_in_place(sl); }
            }
        }
        if let (Some(kda), Some(vda)) = (&k_dyn, &v_dyn) {
            cache.k_conv.step_dynamic_residual(&mut k_all[t], &layer.k_sconv_w, &kda[t], ac.num_kv_heads)?;
            cache.v_conv.step_dynamic_residual(&mut v_all[t], &layer.v_sconv_w, &vda[t], ac.num_kv_heads)?;
        } else {
            cache.k_conv.step_static_residual(&mut k_all[t], &layer.k_sconv_w)?;
            cache.v_conv.step_static_residual(&mut v_all[t], &layer.v_sconv_w)?;
        }
        bf16_round_in_place(&mut k_all[t]);
        bf16_round_in_place(&mut v_all[t]);
        for kh in 0..ac.num_kv_heads {
            let (ks, vs) = (&mut k_all[t][kh * ac.head_dim..(kh + 1) * ac.head_dim], &mut v_all[t][kh * ac.head_dim..(kh + 1) * ac.head_dim]);
            l2_clip_in_place(ks, cfg.qk_l2_clip); bf16_round_in_place(ks);
            rms_norm_unweighted_in_place(vs, eps); bf16_round_in_place(vs);
        }
        let mut out_t = vec![0.0; ac.num_heads * ac.head_dim];
        cache.kv.step_into(pos, &q_all[t], &k_all[t], &v_all[t], Some(RelBiasInput { states: &rel_all[t], proj: &layer.rel_proj }), Some(&sink_all[t]), &mut scratch.scores, &mut scratch.rel_logits, &mut out_t)?;
        bf16_round_in_place(&mut out_t);
        for (a, &g) in out_t.iter_mut().zip(&gate_all[t]) { *a *= sigmoid(g); }
        bf16_round_in_place(&mut out_t);
        gated.push(out_t);
    }
    let wo_jobs: Vec<(&str, &[f32])> = gated.iter().map(|g| (layer.proj_keys[6].as_str(), g.as_slice())).collect();
    let mut attn_projs = c.project_exact_many(&wo_jobs)?;
    apply_dense_lora_batch(c, &layer.dense_loras[6], &gated, &mut attn_projs)?;
    Ok(attn_projs)
}

/// CPU reference MoE step (pre-norm + router + optional LoRAs + w13 + SiTU-GLU + w2 combine).
fn cpu_moe_step(c: &Checkpoint, cfg: &Inkling2Config, layer: &PhysicalLayer, mlp_ins: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, String> {
    let (m, h, eps) = (mlp_ins.len(), cfg.hidden_size, cfg.rms_eps);
    let mut mlp_normed = vec![vec![0.0; h]; m];
    for t in 0..m {
        rms_norm_weighted(&mlp_ins[t], &layer.mlp_norm, eps, &mut mlp_normed[t])?;
        bf16_round_in_place(&mut mlp_normed[t]);
    }
    let r_jobs: Vec<(&str, &[f32])> = mlp_normed.iter().map(|x| (layer.proj_keys[7].as_str(), x.as_slice())).collect();
    let mut r_logits = c.project_exact_many(&r_jobs)?;
    apply_dense_lora_batch(c, &layer.dense_loras[7], &mlp_normed, &mut r_logits)?;
    let mut assignments = Vec::with_capacity(m * cfg.top_k);
    for (t, logits) in r_logits.iter().enumerate() {
        for (eid, w) in route_biased_sigmoid(logits, &layer.router_bias, cfg.top_k, cfg.route_scale)? {
            assignments.push((eid, t, w));
        }
    }
    assignments.sort_unstable_by_key(|&(eid, t, _)| (eid, t));
    let mut last_eid = usize::MAX;
    for &(eid, _, _) in &assignments {
        if eid != last_eid {
            c.prefetch_stacked_quant_expert(&layer.w13_spec, eid)?;
            c.prefetch_stacked_quant_expert(&layer.w2_spec, eid)?;
            last_eid = eid;
        }
    }
    let w13_jobs: Vec<(usize, &[f32])> = assignments.iter().map(|&(eid, t, _)| (eid, mlp_normed[t].as_slice())).collect();
    let mut w13_outs = c.project_stacked_experts(&layer.w13_spec, &w13_jobs)?;
    if let Some(lora) = c.lora() {
        for (&(eid, t, _), gu) in assignments.iter().zip(&mut w13_outs) {
            if let Some(m1) = &layer.moe_loras[0] { lora.apply_moe_cpu(m1, eid, &mlp_normed[t], gu, 0, 2)?; }
            if let Some(m3) = &layer.moe_loras[1] { lora.apply_moe_cpu(m3, eid, &mlp_normed[t], gu, 1, 2)?; }
        }
    }
    let acts: Vec<Vec<f32>> = w13_outs.iter().map(|gu| {
        let mut act = vec![0.0; cfg.intermediate_size];
        apply_situ_glu_interleaved(gu, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, &mut act)?;
        bf16_round_in_place(&mut act);
        Ok(act)
    }).collect::<Result<_, String>>()?;
    let w2_jobs: Vec<(usize, &[f32])> = assignments.iter().zip(&acts).map(|(&(eid, _, _), a)| (eid, a.as_slice())).collect();
    let mut w2_outs = c.project_stacked_experts(&layer.w2_spec, &w2_jobs)?;
    if let (Some(lora), Some(m2)) = (c.lora(), &layer.moe_loras[2]) {
        for ((&(eid, _, _), act), eout) in assignments.iter().zip(&acts).zip(&mut w2_outs) {
            lora.apply_moe_cpu(m2, eid, act, eout, 0, 1)?;
        }
    }
    let mut mlp_outs = vec![vec![0.0; h]; m];
    for (&(_, t, w), eout) in assignments.iter().zip(&w2_outs) { axpy_f32(&mut mlp_outs[t], eout, w); }
    Ok(mlp_outs)
}

/// Emit GPU cross-pass message gate ops for 1 (MLP) or 3 (Q/K/V) streams concurrently.
#[allow(clippy::too_many_arguments)]
fn emit_msg_gates(
    ops: &mut OpStream, m: usize, h: usize, eps: f32,
    raws: &[BufRef], msgs_base: BufRef, ctrls: &[[WeightRef; 3]],
    cats: BufRef, downs: BufRef, fgs: BufRef, dsts: &[BufRef],
) {
    let (cat_stride, down_stride, mh_b) = (2 * m * h * 4, m * ctrls[0][0].rows * 4, m * h * 4);
    for (g, &raw) in raws.iter().enumerate() {
        let msg_g = msgs_base.add_bytes(g * mh_b);
        for t in 0..m {
            let cat_t = cats.add_bytes(g * cat_stride + t * 2 * h * 4);
            ops.rms_norm(1, h, NormMode::Unweighted, PRIM_FLAG_BF16_ROUND, eps, raw.add_bytes(t * h * 4), BufRef::NONE, cat_t);
            ops.rms_norm(1, h, NormMode::Unweighted, PRIM_FLAG_BF16_ROUND, eps, msg_g.add_bytes(t * h * 4), BufRef::NONE, cat_t.add_bytes(h * 4));
        }
    }
    ops.barrier();
    for (g, ctrl) in ctrls.iter().enumerate() {
        ops.linear(m, cats.add_bytes(g * cat_stride), downs.add_bytes(g * down_stride), ctrl[0]);
    }
    ops.barrier();
    for (g, ctrl) in ctrls.iter().enumerate() {
        let dg = downs.add_bytes(g * down_stride);
        ops.linear(m, dg, fgs.add_bytes((2 * g) * mh_b), ctrl[1]);
        ops.linear(m, dg, fgs.add_bytes((2 * g + 1) * mh_b), ctrl[2]);
    }
    ops.barrier();
    for (g, (&raw, &dst)) in raws.iter().zip(dsts).enumerate() {
        ops.msg_mix(m * h, raw, msgs_base.add_bytes(g * mh_b), fgs.add_bytes((2 * g) * mh_b), fgs.add_bytes((2 * g + 1) * mh_b), dst);
    }
    ops.barrier();
}

/// CPU-hybrid batched cross-pass message gate helper for 1 (MLP) or 3 (Q/K/V) streams.
fn cpu_apply_msg_gates<const N: usize>(
    c: &Checkpoint, eps: f32, mut streams: [&mut Vec<Vec<f32>>; N],
    msgs: &[Vec<f32>], msg_slot_base: usize, ctrls: &[[String; 3]],
) -> Result<(), String> {
    let (m, h) = (msgs.len(), msgs[0].len() / 4);
    let mut cats = Vec::with_capacity(N * m);
    for (g, st) in streams.iter().enumerate() {
        let off = (msg_slot_base + g) * h;
        for t in 0..m {
            let mut cat = Vec::with_capacity(2 * h);
            build_message_gate_input(&st[t], &msgs[t][off..off + h], eps, &mut cat)?;
            bf16_round_in_place(&mut cat);
            cats.push(cat);
        }
    }
    let mut down_jobs = Vec::with_capacity(N * m);
    for (g, ctrl) in ctrls.iter().take(N).enumerate() {
        for t in 0..m { down_jobs.push((ctrl[0].as_str(), cats[g * m + t].as_slice())); }
    }
    let downs = c.project_exact_many(&down_jobs)?;
    let mut fg_jobs = Vec::with_capacity(2 * N * m);
    for g in 0..N {
        for t in 0..m { fg_jobs.push((ctrls[g][1].as_str(), downs[g * m + t].as_slice())); }
        for t in 0..m { fg_jobs.push((ctrls[g][2].as_str(), downs[g * m + t].as_slice())); }
    }
    let fgs = c.project_exact_many(&fg_jobs)?;
    let mut mixed = vec![0.0; h];
    for (g, st) in streams.iter_mut().enumerate() {
        let off = (msg_slot_base + g) * h;
        for t in 0..m {
            mix_message_gate_into(&st[t], &msgs[t][off..off + h], &fgs[(2 * g) * m + t], &fgs[(2 * g + 1) * m + t], &mut mixed)?;
            st[t].copy_from_slice(&mixed);
        }
    }
    Ok(())
}

impl ModelBackend for Inkling2 {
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
        logits.truncate(self.cfg.unpadded_vocab_size);
        if self.cfg.final_logit_softcapping > 0.0 {
            let beta = self.cfg.final_logit_softcapping;
            for v in logits { *v = softcap(*v, beta); }
        }
    }

    fn snapshot_prompt(&self, c: &Checkpoint, pos: usize) -> Option<PluginPromptSnap> {
        if let Some(dev) = &self.device {
            let mut refs = Vec::with_capacity(1 + dev.kv.bufs.len());
            refs.push(&dev.conv_buf);
            refs.extend(dev.kv.bufs.iter());
            let snap = c.compute_backend().ok()?.capture_snapshot(&refs)?;
            return Some(PluginPromptSnap { pos, state: Box::new(DeviceSnap { full_kv_cap: dev.kv.full_cap, snap }) });
        }
        Some(PluginPromptSnap {
            pos,
            state: Box::new(Inkling2CpuSnap {
                kv: self.caches.iter().map(|lc| lc.kv.snapshot()).collect(),
                convs: self.caches.iter().map(|lc| [lc.k_conv.snapshot(), lc.v_conv.snapshot(), lc.post_attn_conv.snapshot(), lc.post_mlp_conv.snapshot()]).collect(),
            }),
        })
    }

    fn restore_prompt_snapshot(&mut self, c: &Checkpoint, snap: &PluginPromptSnap) -> bool {
        if let Some(dev) = &mut self.device {
            let Some(ds) = snap.state.downcast_ref::<DeviceSnap>() else { return false };
            if ds.full_kv_cap != dev.kv.full_cap { return false; }
            let mut refs = Vec::with_capacity(1 + dev.kv.bufs.len());
            refs.push(&dev.conv_buf);
            refs.extend(dev.kv.bufs.iter());
            return c.compute_backend().ok().is_some_and(|b| b.restore_snapshot(&ds.snap, &refs));
        }
        let Some(s) = snap.state.downcast_ref::<Inkling2CpuSnap>() else { return false };
        s.kv.len() == self.caches.len() && s.convs.len() == self.caches.len()
            && self.caches.iter_mut().zip(&s.kv).zip(&s.convs).all(|((lc, kv), cv)| {
                lc.kv.restore(kv) && lc.k_conv.restore(&cv[0]) && lc.v_conv.restore(&cv[1])
                    && lc.post_attn_conv.restore(&cv[2]) && lc.post_mlp_conv.restore(&cv[3])
            })
    }
}
