//! Hardware-agnostic compute backend seam (`ComputeBackend`).
//!
//! Models under [`crate::models`] compose forward passes purely in terms of
//! opaque [`DeviceBuf`], [`WeightRef`], [`SlabRef`], [`StateSnapshot`], and typed
//! [`PrimOp`] commands (built ergonomically via [`OpStream`]). Concrete accelerators
//! (Apple Silicon Metal in [`metal`]; future CUDA, ROCm, Vulkan, or CPU backends)
//! implement [`ComputeBackend`] without touching model, decoder, or server code.

#[cfg(target_os = "macos")]
pub(crate) mod metal;

use crate::quant::QuantFormat;
use std::any::Any;

/// Opaque reference to a slice inside a backend-managed buffer in the execution table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufRef {
    pub idx: u16,
    pub off: usize,
}

impl BufRef {
    pub(crate) const NONE: Self = Self { idx: u16::MAX, off: 0 };

    #[inline]
    pub(crate) const fn new(idx: u16, off: usize) -> Self { Self { idx, off } }

    #[inline]
    pub(crate) const fn add_bytes(self, delta: usize) -> Self {
        Self { idx: self.idx, off: self.off + delta }
    }
}

/// Opaque device-resident weight matrix handle passed into [`PrimOp::Linear`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct WeightRef {
    pub(crate) raw_handle: usize,
    pub(crate) offset: usize,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) format: QuantFormat,
    pub(crate) tensor_scale: f32,
}

/// Opaque device memory slab handle used by indirect MoE resident caches.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SlabRef {
    pub(crate) raw_handle: usize,
}

pub(crate) const PRIM_FLAG_BF16_ROUND: u32 = 1 << 0;
pub(crate) const PRIM_FLAG_HAS_RESIDUAL: u32 = 1 << 1;
pub(crate) const PRIM_FLAG_RES_BF16_ROUND: u32 = 1 << 2;
#[allow(dead_code)]
pub(crate) const PRIM_FLAG_WRITE_F16: u32 = 1 << 3;
#[allow(dead_code)]
pub(crate) const PRIM_FLAG_GATE_ROUND_IN: u32 = 1 << 4;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NormMode { Unweighted = 0, Weighted = 1, UnitOffset = 2 }

#[allow(dead_code)]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VecOp {
    Copy = 0, Add = 1, MulSigmoid = 2, SiLuMul = 3,
    ScaleSoftcap = 4, MsgGateMix = 5, Zero = 6, CastF32ToF16 = 7,
}

#[allow(dead_code)]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MoeActMode { SiTuInterleaved = 0, SwiGluInterleaved = 1 }

/// Tightly packed 32-byte resident expert descriptor shared between host and device.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PrimExpertSlot {
    pub w13_addr: u64,
    pub w2_addr: u64,
    pub w13_tscale: f32,
    pub w2_tscale: f32,
    pub w13_sc_off: u32,
    pub w2_sc_off: u32,
}

/// Optional fused `w1`/`w3` LoRA delta attachments evaluated before GLU activation inside [`PrimOp::MoeW13Act`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeW13Lora {
    pub w1_rank: u32,
    pub w3_rank: u32,
    pub flags: u32, // bit0=w1_shared_a, bit1=w1_shared_b, bit2=w3_shared_a, bit3=w3_shared_b
    pub w1_scale: f32,
    pub w3_scale: f32,
    pub selected_ids: BufRef,
    pub h1: BufRef,
    pub w1_b: BufRef,
    pub h3: BufRef,
    pub w3_b: BufRef,
}

impl MoeW13Lora {
    pub(crate) const NONE: Self = Self {
        w1_rank: 0, w3_rank: 0, flags: 0, w1_scale: 0.0, w3_scale: 0.0,
        selected_ids: BufRef::NONE, h1: BufRef::NONE, w1_b: BufRef::NONE,
        h3: BufRef::NONE, w3_b: BufRef::NONE,
    };
}

/// Hardware-agnostic typed compute primitive command.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PrimOp {
    Barrier,
    RmsNorm {
        rows: u32, dim: u32, w_stride: u32, n_slices: u32,
        mode: NormMode, flags: u32, eps: f32, scale_mul: f32,
        x: BufRef, res_in: BufRef, weight: BufRef, out: BufRef, res_out: BufRef, out_f16: BufRef,
    },
    Vec {
        count: u32, op: VecOp, flags: u32, p0: f32, p1: f32,
        a: BufRef, b: BufRef, c: BufRef, d: BufRef, dst: BufRef, dst_f16: BufRef,
    },
    L2Clip {
        tokens: u32, n_heads: u32, slice_dim: u32, base_pos: u32, flags: u32,
        threshold: f32, log_n_floor: f32, log_alpha: f32, x: BufRef, scale: BufRef,
    },
    RopeNeoX {
        tokens: u32, n_heads: u32, head_dim: u32, base_pos: u32, flags: u32,
        theta: f32, x: BufRef,
    },
    CausalConv1d {
        tokens: u32, channels: u32, kernel_size: u32, num_heads: u32,
        base_pos: u32, is_dynamic: bool, flags: u32, ring_slots: u32,
        x: BufRef, weight: BufRef, dyn_w: BufRef, ring: BufRef,
    },
    BlockAttnRes {
        tokens: u32, dim: u32, n_blocks: u32, n_queries: u32,
        block_stride_floats: u32, out_q_stride_floats: u32, eps: f32,
        blocks: BufRef, partial: BufRef, queries: BufRef, out: BufRef,
    },
    KvWrite {
        tokens: u32, num_kv_heads: u32, head_dim: u32, base_pos: u32,
        sliding_window: u32, kv_cap: u32, kv_fp16: bool,
        k_in: BufRef, v_in: BufRef, kv_buf: BufRef,
    },
    GqaAttn {
        tokens: u32, num_heads: u32, num_kv_heads: u32, head_dim: u32,
        base_pos: u32, sliding_window: u32, kv_cap: u32, kv_fp16: bool,
        d_rel: u32, rel_extent: u32, flags: u32, attn_scale: f32,
        q_in: BufRef, kv_buf: BufRef, rel_states: BufRef, rel_proj_t: BufRef,
        sinks: BufRef, gate: BufRef, out: BufRef,
    },
    Linear {
        inputs: u32, x_f16: bool, out_f16: bool, x: BufRef, y: BufRef, weight: WeightRef,
    },
    RouterTopK {
        tokens: u32, num_experts: u32, top_k: u32, layer_id: u32, max_misses: u32,
        route_scale: f32, logits: BufRef, bias: BufRef, table: BufRef,
        selected: BufRef, weights: BufRef, selected_ids: BufRef, miss_buf: BufRef,
    },
    MoeW13Act {
        tokens: u32, top_k: u32, hidden: u32, inter: u32, act_mode: MoeActMode,
        flags: u32, format: QuantFormat, beta_gate: f32, beta_up: f32,
        selected: BufRef, x_in: BufRef, act_out: BufRef, lora: MoeW13Lora,
    },
    MoeW2Combine {
        tokens: u32, top_k: u32, hidden: u32, inter: u32, flags: u32,
        format: QuantFormat, selected: BufRef, weights: BufRef, act_in: BufRef, out: BufRef,
        selected_ids: BufRef,
    },
    GreedyArgmax {
        vocab: u32, tokens: u32, logits: BufRef, tiles_out: BufRef,
    },
    LoraAdd {
        tokens: u32, in_dim: u32, out_dim: u32, rank: u32, flags: u32, scale: f32,
        x: BufRef, a_bf16: BufRef, b_bf16: BufRef, tmp: BufRef, y: BufRef,
    },
    MoeLoraA {
        tokens: u32, top_k: u32, in_dim: u32, rank: u32, shared_a: bool, per_slot_in: bool,
        x_in: BufRef, selected_ids: BufRef, a_bf16: BufRef, h_out: BufRef,
    },
    MoeLoraW2Add {
        tokens: u32, top_k: u32, hidden: u32, rank: u32, shared_b: bool, flags: u32, scale: f32,
        weights: BufRef, selected_ids: BufRef, h2: BufRef, w2_b: BufRef, out: BufRef,
    },
}

/// Concise reusable command-tape builder for composing hardware-agnostic model passes.
#[derive(Default)]
pub(crate) struct OpStream(Vec<PrimOp>);

#[allow(clippy::too_many_arguments)]
impl OpStream {
    pub(crate) fn with_capacity(cap: usize) -> Self { Self(Vec::with_capacity(cap)) }
    pub(crate) fn clear(&mut self) { self.0.clear(); }
    pub(crate) fn len(&self) -> usize { self.0.len() }
    pub(crate) fn as_slice(&self) -> &[PrimOp] { &self.0 }
    pub(crate) fn push(&mut self, op: PrimOp) { self.0.push(op); }
    pub(crate) fn barrier(&mut self) { self.0.push(PrimOp::Barrier); }

    pub(crate) fn rms_norm(
        &mut self, rows: usize, dim: usize, mode: NormMode, flags: u32, eps: f32,
        x: BufRef, weight: BufRef, out: BufRef,
    ) {
        self.rms_norm_ex(rows, dim, 1, mode, flags, eps, 1.0, x, BufRef::NONE, weight, out, BufRef::NONE);
    }

    pub(crate) fn rms_norm_ex(
        &mut self, rows: usize, dim: usize, n_slices: usize, mode: NormMode,
        flags: u32, eps: f32, scale_mul: f32,
        x: BufRef, res_in: BufRef, weight: BufRef, out: BufRef, res_out: BufRef,
    ) {
        self.0.push(PrimOp::RmsNorm {
            rows: rows as u32, dim: dim as u32, w_stride: 0, n_slices: n_slices as u32,
            mode, flags, eps, scale_mul, x, res_in, weight, out, res_out, out_f16: BufRef::NONE,
        });
    }

    pub(crate) fn vec(&mut self, count: usize, op: VecOp, flags: u32, a: BufRef, b: BufRef, dst: BufRef) {
        self.0.push(PrimOp::Vec {
            count: count as u32, op, flags, p0: 0.0, p1: 0.0,
            a, b, c: BufRef::NONE, d: BufRef::NONE, dst, dst_f16: BufRef::NONE,
        });
    }

    pub(crate) fn scale_softcap(&mut self, count: usize, scale: f32, beta: f32, src: BufRef, dst: BufRef) {
        self.0.push(PrimOp::Vec {
            count: count as u32, op: VecOp::ScaleSoftcap, flags: 0, p0: scale, p1: beta,
            a: src, b: BufRef::NONE, c: BufRef::NONE, d: BufRef::NONE, dst, dst_f16: BufRef::NONE,
        });
    }

    pub(crate) fn msg_mix(&mut self, count: usize, h: BufRef, msg: BufRef, forget: BufRef, gain: BufRef, dst: BufRef) {
        self.0.push(PrimOp::Vec {
            count: count as u32, op: VecOp::MsgGateMix, flags: 0, p0: 0.0, p1: 0.0,
            a: h, b: msg, c: forget, d: gain, dst, dst_f16: BufRef::NONE,
        });
    }

    pub(crate) fn linear(&mut self, inputs: usize, x: BufRef, y: BufRef, weight: WeightRef) {
        self.0.push(PrimOp::Linear { inputs: inputs as u32, x_f16: false, out_f16: false, x, y, weight });
    }

    pub(crate) fn l2_clip(
        &mut self, tokens: usize, n_heads: usize, slice_dim: usize, base_pos: usize,
        flags: u32, threshold: f32, log_n_floor: f32, log_alpha: f32, x: BufRef, scale: BufRef,
    ) {
        self.0.push(PrimOp::L2Clip {
            tokens: tokens as u32, n_heads: n_heads as u32, slice_dim: slice_dim as u32,
            base_pos: base_pos as u32, flags, threshold, log_n_floor, log_alpha, x, scale,
        });
    }

    pub(crate) fn rope(&mut self, tokens: usize, n_heads: usize, head_dim: usize, base_pos: usize, flags: u32, theta: f32, x: BufRef) {
        self.0.push(PrimOp::RopeNeoX {
            tokens: tokens as u32, n_heads: n_heads as u32, head_dim: head_dim as u32,
            base_pos: base_pos as u32, flags, theta, x,
        });
    }

    pub(crate) fn conv1d(
        &mut self, tokens: usize, channels: usize, kernel_size: usize, num_heads: usize,
        base_pos: usize, is_dynamic: bool, flags: u32, ring_slots: usize,
        x: BufRef, weight: BufRef, dyn_w: BufRef, ring: BufRef,
    ) {
        self.0.push(PrimOp::CausalConv1d {
            tokens: tokens as u32, channels: channels as u32, kernel_size: kernel_size as u32,
            num_heads: num_heads as u32, base_pos: base_pos as u32, is_dynamic, flags,
            ring_slots: ring_slots as u32, x, weight, dyn_w, ring,
        });
    }

    pub(crate) fn attn_res(
        &mut self, tokens: usize, dim: usize, n_blocks: usize, n_queries: usize,
        block_stride_floats: usize, out_q_stride_floats: usize, eps: f32,
        blocks: BufRef, partial: BufRef, queries: BufRef, out: BufRef,
    ) {
        self.0.push(PrimOp::BlockAttnRes {
            tokens: tokens as u32, dim: dim as u32, n_blocks: n_blocks as u32,
            n_queries: n_queries as u32, block_stride_floats: block_stride_floats as u32,
            out_q_stride_floats: out_q_stride_floats as u32, eps, blocks, partial, queries, out,
        });
    }

    pub(crate) fn kv_write(
        &mut self, tokens: usize, num_kv_heads: usize, head_dim: usize, base_pos: usize,
        sliding_window: usize, kv_cap: usize, kv_fp16: bool, k_in: BufRef, v_in: BufRef, kv_buf: BufRef,
    ) {
        self.0.push(PrimOp::KvWrite {
            tokens: tokens as u32, num_kv_heads: num_kv_heads as u32, head_dim: head_dim as u32,
            base_pos: base_pos as u32, sliding_window: sliding_window as u32, kv_cap: kv_cap as u32,
            kv_fp16, k_in, v_in, kv_buf,
        });
    }

    pub(crate) fn gqa_attn(
        &mut self, tokens: usize, num_heads: usize, num_kv_heads: usize, head_dim: usize,
        base_pos: usize, sliding_window: usize, kv_cap: usize, kv_fp16: bool,
        d_rel: usize, rel_extent: usize, flags: u32, attn_scale: f32,
        q_in: BufRef, kv_buf: BufRef, rel_states: BufRef, rel_proj_t: BufRef,
        sinks: BufRef, gate: BufRef, out: BufRef,
    ) {
        self.0.push(PrimOp::GqaAttn {
            tokens: tokens as u32, num_heads: num_heads as u32, num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32, base_pos: base_pos as u32, sliding_window: sliding_window as u32,
            kv_cap: kv_cap as u32, kv_fp16, d_rel: d_rel as u32, rel_extent: rel_extent as u32,
            flags, attn_scale, q_in, kv_buf, rel_states, rel_proj_t, sinks, gate, out,
        });
    }

    pub(crate) fn greedy(&mut self, vocab: usize, tokens: usize, logits: BufRef, tiles_out: BufRef) {
        self.0.push(PrimOp::GreedyArgmax { vocab: vocab as u32, tokens: tokens as u32, logits, tiles_out });
    }

    pub(crate) fn lora_add(
        &mut self, tokens: usize, in_dim: usize, out_dim: usize, rank: usize,
        flags: u32, scale: f32, x: BufRef, a_bf16: BufRef, b_bf16: BufRef, tmp: BufRef, y: BufRef,
    ) {
        self.0.push(PrimOp::LoraAdd {
            tokens: tokens as u32, in_dim: in_dim as u32, out_dim: out_dim as u32,
            rank: rank as u32, flags, scale, x, a_bf16, b_bf16, tmp, y,
        });
    }

    pub(crate) fn moe_lora_a(
        &mut self, tokens: usize, top_k: usize, in_dim: usize, rank: usize,
        shared_a: bool, per_slot_in: bool, x_in: BufRef, selected_ids: BufRef, a_bf16: BufRef, h_out: BufRef,
    ) {
        self.0.push(PrimOp::MoeLoraA {
            tokens: tokens as u32, top_k: top_k as u32, in_dim: in_dim as u32,
            rank: rank as u32, shared_a, per_slot_in, x_in, selected_ids, a_bf16, h_out,
        });
    }

    pub(crate) fn moe_lora_w2_add(
        &mut self, tokens: usize, top_k: usize, hidden: usize, rank: usize,
        shared_b: bool, flags: u32, scale: f32,
        weights: BufRef, selected_ids: BufRef, h2: BufRef, w2_b: BufRef, out: BufRef,
    ) {
        self.0.push(PrimOp::MoeLoraW2Add {
            tokens: tokens as u32, top_k: top_k as u32, hidden: hidden as u32,
            rank: rank as u32, shared_b, flags, scale, weights, selected_ids, h2, w2_b, out,
        });
    }
}

/// Backend-owned device buffer exposed to models solely through safe typed methods.
pub(crate) trait DeviceBuffer: Any {
    fn bytes(&self) -> usize;
    fn gpu_addr(&self) -> u64;
    fn as_bytes(&self) -> Option<&[u8]>;
    fn as_bytes_mut(&mut self) -> Option<&mut [u8]>;
    fn as_any(&self) -> &dyn Any;
}

/// Owned handle to a backend-allocated device buffer (private or host-visible shared).
pub(crate) struct DeviceBuf(Box<dyn DeviceBuffer>);

impl DeviceBuf {
    pub(crate) fn from_impl<T: DeviceBuffer + 'static>(inner: T) -> Self { Self(Box::new(inner)) }
    #[inline] pub(crate) fn inner(&self) -> &dyn DeviceBuffer { &*self.0 }
    #[inline] pub(crate) fn bytes(&self) -> usize { self.0.bytes() }
    #[allow(dead_code)] #[inline] pub(crate) fn gpu_addr(&self) -> u64 { self.0.gpu_addr() }
    #[inline] pub(crate) fn as_bytes(&self) -> Option<&[u8]> { self.0.as_bytes() }
    #[inline] pub(crate) fn as_bytes_mut(&mut self) -> Option<&mut [u8]> { self.0.as_bytes_mut() }

    fn slice_mut(&mut self, off: usize, len: usize) -> Result<&mut [u8], String> {
        let buf = self.as_bytes_mut().ok_or("cannot write to private device buffer")?;
        buf.get_mut(off..off + len).ok_or_else(|| "device buffer write out of bounds".into())
    }

    fn slice(&self, off: usize, len: usize) -> Result<&[u8], String> {
        let buf = self.as_bytes().ok_or("cannot read from private device buffer")?;
        buf.get(off..off + len).ok_or_else(|| "device buffer read out of bounds".into())
    }

    pub(crate) fn write_bytes(&mut self, byte_off: usize, bytes: &[u8]) -> Result<(), String> {
        self.slice_mut(byte_off, bytes.len())?.copy_from_slice(bytes);
        Ok(())
    }

    pub(crate) fn write_f32(&mut self, byte_off: usize, vals: &[f32]) -> Result<(), String> {
        let n = std::mem::size_of_val(vals);
        // SAFETY: `vals` is an initialized f32 slice of byte length `n`.
        let src = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), n) };
        self.slice_mut(byte_off, n)?.copy_from_slice(src);
        Ok(())
    }

    pub(crate) fn read_f32(&self, byte_off: usize, count: usize) -> Result<Vec<f32>, String> {
        let n = count * 4;
        let src = self.slice(byte_off, n)?;
        let mut out = vec![0.0f32; count];
        // SAFETY: `out` is valid writable f32 storage of byte length `n`.
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n) }.copy_from_slice(src);
        Ok(out)
    }

    pub(crate) fn write_u32(&mut self, byte_off: usize, val: u32) -> Result<(), String> {
        self.slice_mut(byte_off, 4)?.copy_from_slice(&val.to_le_bytes());
        Ok(())
    }

    pub(crate) fn read_u32(&self, byte_off: usize) -> Result<u32, String> {
        let b = self.slice(byte_off, 4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(crate) fn read_u32_slice(&self, byte_off: usize, count: usize) -> Result<Vec<u32>, String> {
        Ok(self.slice(byte_off, count * 4)?.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    pub(crate) fn write_slots(&mut self, byte_off: usize, slots: &[PrimExpertSlot]) -> Result<(), String> {
        let n = std::mem::size_of_val(slots);
        // SAFETY: `PrimExpertSlot` is `#[repr(C)]` tightly packed 32-byte plain data.
        let src = unsafe { std::slice::from_raw_parts(slots.as_ptr().cast::<u8>(), n) };
        self.slice_mut(byte_off, n)?.copy_from_slice(src);
        Ok(())
    }
}

/// Opaque device-side snapshot of mutable decoder state buffers.
pub(crate) struct StateSnapshot(Box<dyn Any>);

impl StateSnapshot {
    pub(crate) fn new<T: Any + 'static>(inner: T) -> Self { Self(Box::new(inner)) }
    pub(crate) fn downcast_ref<T: Any + 'static>(&self) -> Option<&T> { self.0.downcast_ref::<T>() }
}

/// Standard accelerator backend seam (Metal today; CUDA/ROCm/Vulkan/CPU plug in here).
pub(crate) trait ComputeBackend {
    #[allow(dead_code)]
    fn name(&self) -> &'static str;
    fn alloc_private(&self, bytes: usize) -> Result<DeviceBuf, String>;
    fn alloc_shared(&self, bytes: usize) -> Result<DeviceBuf, String>;
    fn zero_buf(&self, buf: &DeviceBuf) -> Result<(), String>;
    fn copy_buf(&self, src: &DeviceBuf, src_off: usize, dst: &DeviceBuf, dst_off: usize, bytes: usize) -> Result<(), String>;
    fn capture_snapshot(&self, bufs: &[&DeviceBuf]) -> Option<StateSnapshot>;
    fn restore_snapshot(&self, snap: &StateSnapshot, bufs: &[&DeviceBuf]) -> bool;
    fn exec(&self, bufs: &[&DeviceBuf], slabs: &[SlabRef], stop_buf: BufRef, ops: &[PrimOp]) -> Result<(), String>;
}

/// 256-byte-aligned linear bump allocator for packing tensors inside one [`DeviceBuf`].
#[derive(Default)]
pub(crate) struct ArenaLayout {
    cursor: usize,
}

impl ArenaLayout {
    pub(crate) fn alloc(&mut self, bytes: usize) -> usize {
        let off = self.cursor;
        self.cursor += (bytes.max(1) + 255) & !255;
        off
    }
    pub(crate) fn alloc_f32(&mut self, count: usize) -> usize { self.alloc(count * 4) }
    pub(crate) fn total_bytes(&self) -> usize { self.cursor.max(256) }
}

/// Reduce tiled greedy-argmax `(peak_key, token_id)` pairs into the winning token ID.
pub(crate) fn reduce_greedy_tiles(shared_buf: &DeviceBuf, byte_off: usize, vocab: usize) -> Result<u32, String> {
    let tiles = vocab.div_ceil(512);
    let raw = shared_buf.slice(byte_off, tiles * 8)?;
    let (mut best_key, mut best_tok) = (0u32, vocab as u32);
    for ch in raw.chunks_exact(8) {
        let key = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        let tok = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
        if key == u32::MAX {
            return Err("non-finite logit in GPU greedy argmax".into());
        }
        if key > best_key || (key == best_key && tok < best_tok) {
            best_key = key;
            best_tok = tok;
        }
    }
    if (best_tok as usize) >= vocab {
        return Err("invalid GPU greedy argmax token".into());
    }
    Ok(best_tok)
}
