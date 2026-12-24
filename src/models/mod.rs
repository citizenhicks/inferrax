//! Pluggable model-architecture registry and shared device/config helpers.
//!
//! Adding a new architecture requires only:
//! 1. Implementing [`ModelBackend`] in a focused module under `src/models/`
//!    composed from [`crate::backend::ComputeBackend`] + [`crate::primitives`].
//! 2. Registering its `model_type` string(s) in [`open_model`] below.

pub(crate) mod inkling2;
pub(crate) mod muse_glimmer;

use crate::Checkpoint;
use crate::backend::{
    ArenaLayout, BufRef, ComputeBackend, DeviceBuf, OpStream, StateSnapshot, WeightRef,
    reduce_greedy_tiles,
};
use crate::lora::{DenseLora, LoraAdapter, MoeLora};
use serde_json::Value;
use std::any::Any;
use std::rc::Rc;

pub(crate) const CPU_PREFILL_TILE: usize = 8;
pub(crate) const GPU_MAX_TILE: usize = 64;

/// Prompt-boundary snapshot opaque to [`crate::Decoder`], downcast by its owning backend.
pub(crate) struct PluginPromptSnap {
    pub pos: usize,
    pub state: Box<dyn Any>,
}

/// Architecture-agnostic decoder interface for pluggable model backends.
pub(crate) trait ModelBackend {
    fn head_base(&self) -> &str;
    fn context_limit(&self, model_max: usize, requested: Option<usize>) -> Result<usize, String> {
        Ok(requested.unwrap_or(model_max))
    }
    fn check_position(&self, _pos: usize) -> Result<(), String> { Ok(()) }
    fn forward_chunk(
        &mut self, c: &Checkpoint, tokens: &[u32], start_pos: usize, emit_greedy: bool,
    ) -> Result<(Vec<f32>, Option<u32>), String>;
    fn forward_logits(
        &mut self, _c: &Checkpoint, _tokens: &[u32], _start_pos: usize,
    ) -> Result<Option<Vec<f32>>, String> { Ok(None) }
    fn apply_head_lora(&self, _c: &Checkpoint, _hidden: &[f32], _logits: &mut [f32]) -> Result<(), String> { Ok(()) }
    fn postprocess_logits(&self, _logits: &mut Vec<f32>) {}
    fn snapshot_prompt(&self, _c: &Checkpoint, _pos: usize) -> Option<PluginPromptSnap> { None }
    fn restore_prompt_snapshot(&mut self, _c: &Checkpoint, _snap: &PluginPromptSnap) -> bool { false }
}

pub(crate) fn open_model(kind: &str, checkpoint: &Checkpoint) -> Result<Option<Box<dyn ModelBackend>>, String> {
    match kind {
        "inkling2_loop_text" | "inkling2_loop" | "inkling2_text" | "inkling2" => {
            Ok(Some(Box::new(inkling2::Inkling2::new(checkpoint)?)))
        }
        "muse_glimmer_text" | "muse_glimmer" => {
            Ok(Some(Box::new(muse_glimmer::MuseGlimmer::new(checkpoint)?)))
        }
        _ => Ok(None),
    }
}

/// Compact JSON config reader shared across plug-in model parsers.
pub(crate) struct Cfg<'a>(pub &'a Value);

impl<'a> Cfg<'a> {
    pub(crate) fn req_usize(&self, keys: &[&str], tag: &str) -> Result<usize, String> {
        keys.iter().find_map(|k| self.0.get(*k))
            .and_then(Value::as_u64).filter(|&v| v > 0).map(|v| v as usize)
            .ok_or_else(|| format!("{tag} config: missing or invalid {}", keys[0]))
    }

    pub(crate) fn opt_usize(&self, keys: &[&str], default: usize) -> usize {
        keys.iter().find_map(|k| self.0.get(*k))
            .and_then(Value::as_u64).map_or(default, |v| v as usize)
    }

    pub(crate) fn opt_f32(&self, keys: &[&str], default: f32) -> f32 {
        keys.iter().find_map(|k| self.0.get(*k))
            .and_then(Value::as_f64).map_or(default, |v| v as f32)
    }
}

pub(crate) fn load_vec(c: &Checkpoint, name: &str, expected: usize) -> Result<Vec<f32>, String> {
    let v = c.values(name)?;
    if v.len() != expected {
        return Err(format!("{name}: expected {expected} elements, found {}", v.len()));
    }
    Ok(v)
}

#[derive(Clone, Copy)]
pub(crate) enum HeadReq { HiddenOnly, Greedy, Logits }

pub(crate) enum TileOut { Hidden(Vec<f32>), Greedy(u32), Logits(Vec<f32>) }

pub(crate) struct DeviceSnap { pub full_kv_cap: usize, pub snap: StateSnapshot }

/// Per-layer device KV cache pool shared across plug-in models.
///
/// Automatically sizes SWA rings to `sliding_window + GPU_MAX_TILE` so batched
/// prefill tiles never collide or overwrite history needed by token 0, and grows
/// full-attention caches dynamically on-device without host round-trips.
pub(crate) struct DeviceKvPool {
    pub kv_fp16: bool,
    pub full_cap: usize,
    specs: Vec<(usize, Option<usize>)>, // (kv_dim, sliding_window)
    pub bufs: Vec<DeviceBuf>,
}

impl DeviceKvPool {
    pub(crate) fn new(backend: &dyn ComputeBackend, kv_fp16: bool, specs: Vec<(usize, Option<usize>)>) -> Result<Self, String> {
        let elem = if kv_fp16 { 2usize } else { 4usize };
        let full_cap = 4096usize;
        let mut bufs = Vec::with_capacity(specs.len());
        for &(kv_dim, swa) in &specs {
            let cap = swa.map_or(full_cap, |w| w + GPU_MAX_TILE);
            let b = backend.alloc_private(2 * cap * kv_dim * elem)?;
            backend.zero_buf(&b)?;
            bufs.push(b);
        }
        Ok(Self { kv_fp16, full_cap, specs, bufs })
    }

    #[inline]
    pub(crate) fn swa_and_cap(&self, slot: usize) -> (usize, usize) {
        match self.specs[slot].1 {
            Some(w) => (w, w + GPU_MAX_TILE),
            None => (0, self.full_cap),
        }
    }

    pub(crate) fn ensure_full_capacity(&mut self, backend: &dyn ComputeBackend, needed: usize) -> Result<(), String> {
        if needed <= self.full_cap { return Ok(()); }
        let mut new_cap = self.full_cap;
        while new_cap < needed { new_cap = new_cap.saturating_mul(2); }
        let elem = if self.kv_fp16 { 2usize } else { 4usize };
        for (i, &(kv_dim, swa)) in self.specs.iter().enumerate() {
            if swa.is_some() { continue; }
            let (old_plane, new_plane) = (self.full_cap * kv_dim * elem, new_cap * kv_dim * elem);
            let nb = backend.alloc_private(2 * new_plane)?;
            backend.zero_buf(&nb)?;
            backend.copy_buf(&self.bufs[i], 0, &nb, 0, old_plane)?;
            backend.copy_buf(&self.bufs[i], old_plane, &nb, new_plane, old_plane)?;
            self.bufs[i] = nb;
        }
        self.full_cap = new_cap;
        Ok(())
    }
}

/// Device offsets for an attached 2D BF16 dense LoRA pair inside the shared LoRA buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DenseLoraGpu {
    pub a_off: usize,
    pub b_off: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub scale: f32,
}

/// Device offsets for an attached 3D BF16 MoE expert LoRA pair inside the shared LoRA buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeLoraGpu {
    pub a_off: usize,
    pub b_off: usize,
    pub rank: usize,
    pub shared_a: bool,
    pub shared_b: bool,
    pub scale: f32,
}

/// Packs all matched dense and MoE BF16 LoRA tensors into one contiguous shared [`DeviceBuf`].
/// When the checkpoint already holds a cached GPU LoRA buffer, only deterministic offsets are
/// computed with zero host conversion or device allocation.
pub(crate) struct LoraGpuPacker {
    layout: ArenaLayout,
    chunks: Vec<(usize, Vec<u8>)>,
    need_upload: bool,
    pub max_dense_rank: usize,
    pub max_moe_rank: usize,
}

impl LoraGpuPacker {
    pub(crate) fn new(c: &Checkpoint) -> Self {
        Self {
            layout: ArenaLayout::default(),
            chunks: Vec::new(),
            need_upload: !c.has_cached_lora_buf(),
            max_dense_rank: 0,
            max_moe_rank: 0,
        }
    }

    pub(crate) fn add_dense(&mut self, adapter: &LoraAdapter, d: &DenseLora) -> Result<DenseLoraGpu, String> {
        let a_len = d.rank * d.in_dim * 2;
        let b_len = d.out_dim * d.rank * 2;
        let a_off = self.layout.alloc(a_len);
        let b_off = self.layout.alloc(b_len);
        if self.need_upload {
            let (a_bytes, b_bytes) = (adapter.dense_a_bf16(d)?, adapter.dense_b_bf16(d)?);
            debug_assert_eq!(a_bytes.len(), a_len);
            debug_assert_eq!(b_bytes.len(), b_len);
            self.chunks.push((a_off, a_bytes));
            self.chunks.push((b_off, b_bytes));
        }
        self.max_dense_rank = self.max_dense_rank.max(d.rank);
        Ok(DenseLoraGpu { a_off, b_off, in_dim: d.in_dim, out_dim: d.out_dim, rank: d.rank, scale: d.scale })
    }

    pub(crate) fn add_moe(&mut self, adapter: &LoraAdapter, m: &MoeLora) -> Result<MoeLoraGpu, String> {
        let a_len = m.experts_a * m.rank * m.in_dim * 2;
        let b_len = m.experts_b * m.out_dim * m.rank * 2;
        let a_off = self.layout.alloc(a_len);
        let b_off = self.layout.alloc(b_len);
        if self.need_upload {
            let (a_bytes, b_bytes) = (adapter.moe_a_bf16(m)?, adapter.moe_b_bf16(m)?);
            debug_assert_eq!(a_bytes.len(), a_len);
            debug_assert_eq!(b_bytes.len(), b_len);
            self.chunks.push((a_off, a_bytes));
            self.chunks.push((b_off, b_bytes));
        }
        self.max_moe_rank = self.max_moe_rank.max(m.rank);
        Ok(MoeLoraGpu {
            a_off, b_off, rank: m.rank,
            shared_a: m.experts_a == 1, shared_b: m.experts_b == 1, scale: m.scale,
        })
    }

    pub(crate) fn finish(self, c: &Checkpoint, backend: &dyn ComputeBackend) -> Result<Option<Rc<DeviceBuf>>, String> {
        if self.max_dense_rank == 0 && self.max_moe_rank == 0 { return Ok(None); }
        let total = self.layout.total_bytes();
        let chunks = self.chunks;
        let buf = c.get_or_init_lora_buf(|| {
            let mut b = backend.alloc_shared(total)?;
            for (off, bytes) in chunks { b.write_bytes(off, &bytes)?; }
            Ok(b)
        })?;
        Ok(Some(buf))
    }
}

/// Apply an optional 2D dense LoRA across a batch of CPU projection outputs.
pub(crate) fn apply_dense_lora_batch(
    c: &Checkpoint, lora_desc: &Option<DenseLora>, xs: &[Vec<f32>], ys: &mut [Vec<f32>],
) -> Result<(), String> {
    if let (Some(adapter), Some(d)) = (c.lora(), lora_desc.as_ref()) {
        for (x, y) in xs.iter().zip(ys.iter_mut()) {
            adapter.apply_dense_cpu(d, x, y)?;
        }
    }
    Ok(())
}

/// Emit concurrent dense `LoraAdd` ops using disjoint scratch slices, followed by a barrier
/// iff at least one projection in `group` has a LoRA attached.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_dense_lora_group(
    ops: &mut OpStream, m: usize, lora_buf_idx: u16, tmp_base: BufRef, tmp_slot_bytes: usize,
    group: &[(BufRef, BufRef, Option<DenseLoraGpu>)],
) {
    let mut emitted = false;
    for (slot, &(x, y, opt)) in group.iter().enumerate() {
        if let Some(l) = opt {
            ops.lora_add(
                m, l.in_dim, l.out_dim, l.rank, 0, l.scale,
                x, BufRef::new(lora_buf_idx, l.a_off), BufRef::new(lora_buf_idx, l.b_off),
                tmp_base.add_bytes(slot * tmp_slot_bytes), y,
            );
            emitted = true;
        }
    }
    if emitted { ops.barrier(); }
}

/// Append LM-head projection + optional head LoRA + optional scale/softcap + optional greedy argmax ops.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_device_head(
    ops: &mut OpStream, req: HeadReq, head_w: WeightRef,
    head_lora: Option<(DenseLoraGpu, u16, BufRef)>, vocab: usize,
    scale: f32, softcap_beta: f32,
    final_h: BufRef, logits_arena: BufRef, logits_io: BufRef, greedy_io: BufRef,
) {
    ops.barrier();
    ops.linear(1, final_h, logits_arena, head_w);
    ops.barrier();
    if let Some((hl, lora_idx, tmp)) = head_lora {
        ops.lora_add(
            1, hl.in_dim, vocab.min(hl.out_dim), hl.rank, 0, hl.scale,
            final_h, BufRef::new(lora_idx, hl.a_off), BufRef::new(lora_idx, hl.b_off),
            tmp, logits_arena,
        );
        ops.barrier();
    }
    let dst = if matches!(req, HeadReq::Logits) { logits_io } else { logits_arena };
    ops.scale_softcap(vocab, scale, softcap_beta, logits_arena, dst);
    if matches!(req, HeadReq::Greedy) {
        ops.barrier();
        ops.greedy(vocab, 1, logits_arena, greedy_io);
    }
}

/// Read back the final head output (`Greedy`, `Logits`, or `Hidden`) from shared IO.
pub(crate) fn read_device_head(
    io: &DeviceBuf, req: HeadReq, ran_head: bool, vocab: usize, h: usize,
    io_offs: (usize, usize, usize),
) -> Result<TileOut, String> {
    let (io_hidden, io_logits, io_greedy) = io_offs;
    match (req, ran_head) {
        (HeadReq::Greedy, true) => Ok(TileOut::Greedy(reduce_greedy_tiles(io, io_greedy, vocab)?)),
        (HeadReq::Logits, true) => Ok(TileOut::Logits(io.read_f32(io_logits, vocab)?)),
        _ => Ok(TileOut::Hidden(io.read_f32(io_hidden, h)?)),
    }
}

/// Run a device tile function across `tokens` in `GPU_MAX_TILE` chunks, requesting `last_req` on the final tile.
pub(crate) fn run_device_tiles(
    tokens: &[u32], start_pos: usize, last_req: HeadReq,
    mut f: impl FnMut(&[u32], usize, HeadReq) -> Result<TileOut, String>,
) -> Result<TileOut, String> {
    let mut off = 0usize;
    while off < tokens.len() {
        let end = (off + GPU_MAX_TILE).min(tokens.len());
        let is_last = end == tokens.len();
        let out = f(&tokens[off..end], start_pos + off, if is_last { last_req } else { HeadReq::HiddenOnly })?;
        if is_last { return Ok(out); }
        off = end;
    }
    Err("empty token chunk".into())
}
