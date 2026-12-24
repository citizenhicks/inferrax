//! Apple Silicon Metal implementation of [`ComputeBackend`].

use super::{BufRef, ComputeBackend, DeviceBuf, DeviceBuffer, PrimOp, SlabRef, StateSnapshot};
use crate::linear::Linear;
use crate::metal_error;
use std::any::Any;
use std::cell::RefCell;
use std::ffi::{c_char, c_void};
use std::ptr::{self, NonNull};

/// Exact C ABI mirror of `PrimOp` in `native/primitives.inc`.
#[repr(C)]
#[derive(Clone, Copy)]
struct NativePrimOp {
    op: u32,
    u: [u32; 13],
    f: [f32; 4],
    b: [u16; 8],
    o: [usize; 8],
    w0: *mut c_void,
    wo0: usize,
}

impl NativePrimOp {
    #[inline]
    fn with(op: u32, u: &[u32], f: &[f32], bufs: &[BufRef]) -> Self {
        let mut n = Self {
            op, u: [0; 13], f: [0.0; 4], b: [u16::MAX; 8], o: [0; 8],
            w0: ptr::null_mut(), wo0: 0,
        };
        n.u[..u.len()].copy_from_slice(u);
        n.f[..f.len()].copy_from_slice(f);
        for (i, r) in bufs.iter().enumerate() {
            n.b[i] = r.idx;
            n.o[i] = r.off;
        }
        n
    }

    fn lower(op: &PrimOp) -> Self {
        match *op {
            PrimOp::Barrier => Self::with(0, &[], &[], &[]),
            PrimOp::RmsNorm { rows, dim, w_stride, n_slices, mode, flags, eps, scale_mul, x, res_in, weight, out, res_out, out_f16 } =>
                Self::with(1, &[rows, dim, w_stride, n_slices, mode as u32, flags], &[eps, scale_mul], &[x, res_in, weight, out, res_out, out_f16]),
            PrimOp::Vec { count, op, flags, p0, p1, a, b, c, d, dst, dst_f16 } =>
                Self::with(2, &[count, op as u32, flags], &[p0, p1], &[a, b, c, d, dst, dst_f16]),
            PrimOp::L2Clip { tokens, n_heads, slice_dim, base_pos, flags, threshold, log_n_floor, log_alpha, x, scale } =>
                Self::with(3, &[tokens, n_heads, slice_dim, u32::from(scale.idx != u16::MAX), base_pos, flags], &[threshold, log_n_floor, log_alpha], &[x, scale]),
            PrimOp::RopeNeoX { tokens, n_heads, head_dim, base_pos, flags, theta, x } =>
                Self::with(4, &[tokens, n_heads, head_dim, base_pos, flags], &[theta], &[x]),
            PrimOp::CausalConv1d { tokens, channels, kernel_size, num_heads, base_pos, is_dynamic, flags, ring_slots, x, weight, dyn_w, ring } =>
                Self::with(5, &[tokens, channels, kernel_size, num_heads, base_pos, u32::from(is_dynamic), flags, ring_slots], &[], &[x, weight, dyn_w, ring]),
            PrimOp::BlockAttnRes { tokens, dim, n_blocks, n_queries, block_stride_floats, out_q_stride_floats, eps, blocks, partial, queries, out } =>
                Self::with(6, &[tokens, dim, n_blocks, n_queries, block_stride_floats, out_q_stride_floats], &[eps], &[blocks, partial, queries, out]),
            PrimOp::KvWrite { tokens, num_kv_heads, head_dim, base_pos, sliding_window, kv_cap, kv_fp16, k_in, v_in, kv_buf } =>
                Self::with(7, &[tokens, 0, num_kv_heads, head_dim, base_pos, sliding_window, kv_cap, u32::from(kv_fp16)], &[], &[k_in, v_in, kv_buf]),
            PrimOp::GqaAttn { tokens, num_heads, num_kv_heads, head_dim, base_pos, sliding_window, kv_cap, kv_fp16, d_rel, rel_extent, flags, attn_scale, q_in, kv_buf, rel_states, rel_proj_t, sinks, gate, out } =>
                Self::with(8, &[tokens, num_heads, num_kv_heads, head_dim, base_pos, sliding_window, kv_cap, u32::from(kv_fp16), d_rel, rel_extent, u32::from(sinks.idx != u16::MAX), u32::from(gate.idx != u16::MAX), flags], &[attn_scale], &[q_in, kv_buf, rel_states, rel_proj_t, sinks, gate, out]),
            PrimOp::Linear { inputs, x_f16, out_f16, x, y, weight } => {
                let mut n = Self::with(9, &[weight.cols as u32, weight.rows as u32, inputs, weight.format as u32, u32::from(x_f16), u32::from(out_f16)], &[weight.tensor_scale], &[x, y]);
                n.w0 = weight.raw_handle as *mut c_void;
                n.wo0 = weight.offset;
                n
            }
            PrimOp::RouterTopK { tokens, num_experts, top_k, layer_id, max_misses, route_scale, logits, bias, table, selected, weights, selected_ids, miss_buf } =>
                Self::with(10, &[tokens, num_experts, top_k, layer_id, max_misses], &[route_scale], &[logits, bias, table, selected, weights, selected_ids, miss_buf]),
            PrimOp::MoeW13Act { tokens, top_k, hidden, inter, act_mode, flags, format, beta_gate, beta_up, selected, x_in, act_out, lora } =>
                Self::with(11, &[tokens, top_k, hidden, inter, act_mode as u32, flags, format as u32, lora.w1_rank, lora.w3_rank, lora.flags], &[beta_gate, beta_up, lora.w1_scale, lora.w3_scale], &[selected, x_in, act_out, lora.selected_ids, lora.h1, lora.w1_b, lora.h3, lora.w3_b]),
            PrimOp::MoeW2Combine { tokens, top_k, hidden, inter, flags, format, selected, weights, act_in, out, selected_ids } =>
                Self::with(12, &[tokens, top_k, hidden, inter, 0, flags, format as u32], &[], &[selected, weights, act_in, out, selected_ids]),
            PrimOp::GreedyArgmax { vocab, tokens, logits, tiles_out } =>
                Self::with(13, &[vocab, tokens], &[], &[logits, tiles_out]),
            PrimOp::LoraAdd { tokens, in_dim, out_dim, rank, flags, scale, x, a_bf16, b_bf16, tmp, y } =>
                Self::with(14, &[tokens, in_dim, out_dim, rank, flags], &[scale], &[x, a_bf16, b_bf16, tmp, y]),
            PrimOp::MoeLoraA { tokens, top_k, in_dim, rank, shared_a, per_slot_in, x_in, selected_ids, a_bf16, h_out } =>
                Self::with(15, &[tokens, top_k, in_dim, rank, u32::from(shared_a) | (u32::from(per_slot_in) << 1)], &[], &[x_in, selected_ids, a_bf16, h_out]),
            PrimOp::MoeLoraW2Add { tokens, top_k, hidden, rank, shared_b, flags, scale, weights, selected_ids, h2, w2_b, out } =>
                Self::with(16, &[tokens, top_k, hidden, rank, u32::from(shared_b), flags], &[scale], &[weights, selected_ids, h2, w2_b, out]),
        }
    }
}

struct MetalDeviceBuf {
    handle: NonNull<c_void>,
    contents: Option<NonNull<u8>>,
    bytes: usize,
    gpu_addr: u64,
}

impl Drop for MetalDeviceBuf {
    fn drop(&mut self) {
        // SAFETY: `self.handle` is uniquely owned by this `MetalDeviceBuf`.
        unsafe { emlx_prim_drop_buf(self.handle.as_ptr()) };
    }
}

impl DeviceBuffer for MetalDeviceBuf {
    fn bytes(&self) -> usize { self.bytes }
    fn gpu_addr(&self) -> u64 { self.gpu_addr }
    fn as_bytes(&self) -> Option<&[u8]> {
        // SAFETY: shared-storage MTLBuffer of length `self.bytes`; no GPU command active.
        self.contents.map(|p| unsafe { std::slice::from_raw_parts(p.as_ptr(), self.bytes) })
    }
    fn as_bytes_mut(&mut self) -> Option<&mut [u8]> {
        // SAFETY: exclusive `&mut self` guarantees no concurrent GPU or CPU access.
        self.contents.map(|p| unsafe { std::slice::from_raw_parts_mut(p.as_ptr(), self.bytes) })
    }
    fn as_any(&self) -> &dyn Any { self }
}

struct MetalSnapshot { handle: NonNull<c_void>, count: usize }

impl Drop for MetalSnapshot {
    fn drop(&mut self) {
        // SAFETY: uniquely owned snapshot handle returned by `emlx_clone_buffers`.
        unsafe { crate::linear::emlx_drop_snapshot(self.handle.as_ptr()) };
    }
}

#[derive(Default)]
struct LowerScratch {
    ops: Vec<NativePrimOp>,
    bufs: Vec<*mut c_void>,
    slabs: Vec<*mut c_void>,
}

pub(crate) struct MetalBackend<'a> {
    linear: &'a Linear,
    scratch: RefCell<LowerScratch>,
}

impl<'a> MetalBackend<'a> {
    pub(crate) fn new(linear: &'a Linear) -> Self {
        Self { linear, scratch: RefCell::new(LowerScratch::default()) }
    }

    fn alloc(&self, bytes: usize, shared: bool) -> Result<DeviceBuf, String> {
        let alloc_bytes = bytes.max(256);
        // SAFETY: `self.linear.handle_ptr()` is a live `EmlxLinear *`.
        let handle = NonNull::new(unsafe { emlx_prim_alloc_buf(self.linear.handle_ptr(), alloc_bytes, shared) })
            .ok_or_else(|| format!("failed to allocate {alloc_bytes} byte Metal device buffer"))?;
        // SAFETY: `handle` is a valid retained `id<MTLBuffer>`.
        let contents = if shared {
            NonNull::new(unsafe { emlx_prim_buf_contents(handle.as_ptr()) }.cast::<u8>())
        } else { None };
        let gpu_addr = unsafe { emlx_prim_buf_gpu_addr(handle.as_ptr()) };
        Ok(DeviceBuf::from_impl(MetalDeviceBuf { handle, contents, bytes: alloc_bytes, gpu_addr }))
    }

    #[inline]
    fn metal_ptr(buf: &DeviceBuf) -> Result<*mut c_void, String> {
        buf.inner().as_any().downcast_ref::<MetalDeviceBuf>()
            .map(|b| b.handle.as_ptr())
            .ok_or_else(|| "DeviceBuf does not belong to MetalBackend".to_owned())
    }
}

impl ComputeBackend for MetalBackend<'_> {
    fn name(&self) -> &'static str { "metal" }
    fn alloc_private(&self, bytes: usize) -> Result<DeviceBuf, String> { self.alloc(bytes, false) }
    fn alloc_shared(&self, bytes: usize) -> Result<DeviceBuf, String> { self.alloc(bytes, true) }

    fn zero_buf(&self, buf: &DeviceBuf) -> Result<(), String> {
        let ptr = Self::metal_ptr(buf)?;
        // SAFETY: `self.linear` and `ptr` are live Metal objects.
        unsafe { emlx_prim_zero_buf(self.linear.handle_ptr(), ptr, 0, buf.bytes()) }
            .then_some(()).ok_or_else(|| "MetalBackend::zero_buf failed".into())
    }

    fn copy_buf(&self, src: &DeviceBuf, src_off: usize, dst: &DeviceBuf, dst_off: usize, bytes: usize) -> Result<(), String> {
        let (sp, dp) = (Self::metal_ptr(src)?, Self::metal_ptr(dst)?);
        // SAFETY: all handles are live; bounds checked inside `emlx_prim_copy_buf`.
        unsafe { emlx_prim_copy_buf(self.linear.handle_ptr(), sp, src_off, dp, dst_off, bytes) }
            .then_some(()).ok_or_else(|| "MetalBackend::copy_buf failed".into())
    }

    fn capture_snapshot(&self, bufs: &[&DeviceBuf]) -> Option<StateSnapshot> {
        if bufs.is_empty() { return None; }
        let ptrs: Vec<*mut c_void> = bufs.iter().map(|b| Self::metal_ptr(b).ok()).collect::<Option<_>>()?;
        // SAFETY: all handles stay live during synchronous GPU blit clone.
        let raw = unsafe { crate::linear::emlx_clone_buffers(self.linear.handle_ptr(), ptrs.as_ptr(), ptrs.len()) };
        NonNull::new(raw).map(|handle| StateSnapshot::new(MetalSnapshot { handle, count: ptrs.len() }))
    }

    fn restore_snapshot(&self, snap: &StateSnapshot, bufs: &[&DeviceBuf]) -> bool {
        let Some(ms) = snap.downcast_ref::<MetalSnapshot>() else { return false };
        if bufs.len() != ms.count { return false; }
        let Some(ptrs) = bufs.iter().map(|b| Self::metal_ptr(b).ok()).collect::<Option<Vec<_>>>() else { return false };
        // SAFETY: all handles stay live during synchronous GPU blit restore.
        unsafe { crate::linear::emlx_restore_buffers(self.linear.handle_ptr(), ms.handle.as_ptr(), ptrs.as_ptr(), ptrs.len()) }
    }

    fn exec(&self, bufs: &[&DeviceBuf], slabs: &[SlabRef], stop_buf: BufRef, ops: &[PrimOp]) -> Result<(), String> {
        let mut sc = self.scratch.borrow_mut();
        sc.bufs.clear();
        for b in bufs { sc.bufs.push(Self::metal_ptr(b)?); }
        sc.slabs.clear();
        sc.slabs.extend(slabs.iter().map(|s| s.raw_handle as *mut c_void));
        sc.ops.clear();
        sc.ops.extend(ops.iter().map(NativePrimOp::lower));

        let mut error = [0u8; 4096];
        // SAFETY: all buffers, slabs, and ops remain alive until `emlx_prim_exec` completes.
        let ok = unsafe {
            emlx_prim_exec(
                self.linear.handle_ptr(), sc.bufs.as_ptr(), sc.bufs.len(),
                sc.slabs.as_ptr(), sc.slabs.len(), stop_buf.idx, stop_buf.off,
                sc.ops.as_ptr(), sc.ops.len(), error.as_mut_ptr().cast(), error.len(),
            )
        };
        if ok { Ok(()) } else { Err(metal_error(&error)) }
    }
}

unsafe extern "C" {
    fn emlx_prim_alloc_buf(handle: *mut c_void, bytes: usize, shared: bool) -> *mut c_void;
    fn emlx_prim_buf_contents(buf: *mut c_void) -> *mut c_void;
    fn emlx_prim_buf_gpu_addr(buf: *mut c_void) -> u64;
    fn emlx_prim_drop_buf(buf: *mut c_void);
    fn emlx_prim_zero_buf(handle: *mut c_void, buf: *mut c_void, offset: usize, bytes: usize) -> bool;
    fn emlx_prim_copy_buf(handle: *mut c_void, src: *mut c_void, src_off: usize, dst: *mut c_void, dst_off: usize, bytes: usize) -> bool;
    fn emlx_prim_exec(handle: *mut c_void, bufs: *const *mut c_void, n_bufs: usize, slabs: *const *mut c_void, n_slabs: usize, stop_buf_idx: u16, stop_off: usize, ops: *const NativePrimOp, n_ops: usize, error: *mut c_char, capacity: usize) -> bool;
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;
    use crate::primitives::attention::{GqaCache, GqaConfig, RelBiasInput};
    use crate::primitives::attn_res::{AttnResScratch, block_attn_res_into, mix_message_gate_into};
    use crate::primitives::conv::CausalConv1dState;
    use crate::primitives::moe::{apply_situ_glu_interleaved, route_biased_sigmoid};
    use crate::primitives::norm::{apply_rope_neox_in_place, bf16_round_in_place, rms_norm_unit_offset, rms_norm_weighted, scaled_l2_clip_in_place};

    #[test]
    fn metal_backend_matches_cpu_primitives_through_compute_backend_seam() {
        let linear = Linear::new().expect("metal");
        let backend: &dyn ComputeBackend = &MetalBackend::new(&linear);
        assert_eq!(backend.name(), "metal");

        let mut io = backend.alloc_shared(65536).expect("io");
        let ring = backend.alloc_private(4096).expect("ring");
        let kv = backend.alloc_private(32768).expect("kv");
        backend.zero_buf(&ring).unwrap();
        backend.zero_buf(&kv).unwrap();

        // 1. RMSNorm (weighted + unit-offset) + L2Clip + RoPE
        let x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect();
        let w: Vec<f32> = (0..64).map(|i| 0.5 + (i as f32) * 0.01).collect();
        let (mut cpu_w, mut cpu_u) = (vec![0.0; 64], vec![0.0; 64]);
        rms_norm_weighted(&x, &w, 1e-6, &mut cpu_w).unwrap();
        rms_norm_unit_offset(&x, &w, 1e-5, &mut cpu_u).unwrap();
        let (mut cpu_clip, mut cpu_rope) = (x.clone(), x.clone());
        scaled_l2_clip_in_place(&mut cpu_clip, &w, 4.0).unwrap();
        bf16_round_in_place(&mut cpu_clip);
        apply_rope_neox_in_place(&mut cpu_rope, 17, 500_000.0);

        for (off, data) in [(0, &x), (512, &w), (2048, &x), (2560, &x)] { io.write_f32(off, data).unwrap(); }
        let mut ops = OpStream::default();
        ops.rms_norm(1, 64, NormMode::Weighted, 0, 1e-6, BufRef::new(0, 0), BufRef::new(0, 512), BufRef::new(0, 1024));
        ops.rms_norm(1, 64, NormMode::UnitOffset, 0, 1e-5, BufRef::new(0, 0), BufRef::new(0, 512), BufRef::new(0, 1536));
        ops.l2_clip(1, 1, 64, 0, PRIM_FLAG_BF16_ROUND, 4.0, 0.0, 0.0, BufRef::new(0, 2048), BufRef::new(0, 512));
        ops.rope(1, 1, 64, 17, 0, 500_000.0, BufRef::new(0, 2560));
        backend.exec(&[&io, &ring, &kv], &[], BufRef::NONE, ops.as_slice()).unwrap();
        for (got, want, tol) in [
            (io.read_f32(1024, 64).unwrap(), &cpu_w, 1e-5),
            (io.read_f32(1536, 64).unwrap(), &cpu_u, 1e-5),
            (io.read_f32(2048, 64).unwrap(), &cpu_clip, 0.0),
            (io.read_f32(2560, 64).unwrap(), &cpu_rope, 1e-5),
        ] {
            for (g, &wt) in got.iter().zip(want) { assert!((g - wt).abs() <= tol); }
        }

        // 2. Idempotent CausalConv1d + StateSnapshot + BlockAttnRes + MsgGateMix + GQA
        let w_conv: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.21).cos() * 0.5).collect();
        let mut cpu_conv = CausalConv1dState::new(8, 4).unwrap();
        io.write_f32(0, &w_conv).unwrap();
        for pos in 0..5usize {
            let inp: Vec<f32> = (0..8).map(|c| ((pos * 8 + c) as f32 * 0.3).sin()).collect();
            let mut want = inp.clone();
            cpu_conv.step_static_residual(&mut want, &w_conv).unwrap();
            for _ in 0..2 {
                io.write_f32(512, &inp).unwrap();
                ops.clear();
                ops.conv1d(1, 8, 4, 1, pos, false, 0, 24, BufRef::new(0, 512), BufRef::new(0, 0), BufRef::NONE, BufRef::new(1, 0));
                backend.exec(&[&io, &ring, &kv], &[], BufRef::NONE, ops.as_slice()).unwrap();
                for (g, &wt) in io.read_f32(512, 8).unwrap().iter().zip(&want) { assert!((g - wt).abs() < 1e-5); }
            }
        }
        let snap = backend.capture_snapshot(&[&ring]).expect("snap");
        backend.zero_buf(&ring).unwrap();
        assert!(backend.restore_snapshot(&snap, &[&ring]));

        let b0: Vec<f32> = (0..64).map(|i| (i as f32 * 0.13).sin()).collect();
        let b1: Vec<f32> = (0..64).map(|i| (i as f32 * 0.27).cos()).collect();
        let partial: Vec<f32> = (0..64).map(|i| (i as f32 * 0.41).sin() * 2.0).collect();
        let queries: Vec<f32> = (0..192).map(|i| (i as f32 * 0.19).cos()).collect();
        let f_v: Vec<f32> = (0..64).map(|i| (i as f32 * 0.05) - 1.5).collect();
        let g_v: Vec<f32> = (0..64).map(|i| 1.2 - (i as f32 * 0.04)).collect();
        let (mut scratch, mut want_ar, mut want_mg) = (AttnResScratch::default(), vec![0.0; 192], vec![0.0; 64]);
        block_attn_res_into(&[b0.clone(), b1.clone()], &partial, &queries, 3, 1e-6, &mut scratch, &mut want_ar).unwrap();
        mix_message_gate_into(&b0, &b1, &f_v, &g_v, &mut want_mg).unwrap();
        for (off, data) in [(1024, &b0), (1280, &b1), (2048, &partial), (3072, &queries), (5120, &f_v), (5632, &g_v)] {
            io.write_f32(off, data).unwrap();
        }
        ops.clear();
        ops.attn_res(1, 64, 2, 3, 64, 64, 1e-6, BufRef::new(0, 1024), BufRef::new(0, 2048), BufRef::new(0, 3072), BufRef::new(0, 4096));
        ops.msg_mix(64, BufRef::new(0, 1024), BufRef::new(0, 1280), BufRef::new(0, 5120), BufRef::new(0, 5632), BufRef::new(0, 6144));
        backend.exec(&[&io], &[], BufRef::NONE, ops.as_slice()).unwrap();
        for (g, &wt) in io.read_f32(4096, 192).unwrap().iter().zip(&want_ar) { assert!((g - wt).abs() < 1e-5); }
        for (g, &wt) in io.read_f32(6144, 64).unwrap().iter().zip(&want_mg) { assert!((g - wt).abs() < 1e-5); }

        let cfg = GqaConfig::with_rel_bias(4, 2, 32, 8, 4, Some(4), false);
        let mut cpu_gqa = GqaCache::new(cfg).unwrap();
        let rel_proj: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.31).sin() * 0.25).collect();
        let mut rel_proj_t = vec![0.0f32; 32];
        for r in 0..8 { for d in 0..4 { rel_proj_t[d * 8 + r] = rel_proj[r * 4 + d]; } }
        io.write_f32(8192, &rel_proj_t).unwrap();
        let (mut sc, mut rl, mut want_o) = (Vec::new(), Vec::new(), vec![0.0f32; 128]);
        for pos in 0..6usize {
            let q: Vec<f32> = (0..128).map(|i| ((pos * 13 + i) as f32 * 0.11).sin()).collect();
            let k: Vec<f32> = (0..64).map(|i| ((pos * 7 + i) as f32 * 0.17).cos()).collect();
            let v: Vec<f32> = (0..64).map(|i| ((pos * 19 + i) as f32 * 0.09).sin()).collect();
            let r: Vec<f32> = (0..32).map(|i| ((pos * 5 + i) as f32 * 0.23).cos()).collect();
            let sinks: Vec<f32> = (0..4).map(|h| -0.5 + h as f32 * 0.3).collect();
            cpu_gqa.step_into(pos, &q, &k, &v, Some(RelBiasInput { states: &r, proj: &rel_proj }), Some(&sinks), &mut sc, &mut rl, &mut want_o).unwrap();
            for (off, data) in [(9216, &q), (10240, &k), (11264, &v), (12288, &r), (13312, &sinks)] { io.write_f32(off, data).unwrap(); }
            ops.clear();
            ops.kv_write(1, 2, 32, pos, 4, 8, false, BufRef::new(0, 10240), BufRef::new(0, 11264), BufRef::new(2, 0));
            ops.barrier();
            ops.gqa_attn(1, 4, 2, 32, pos, 4, 8, false, 8, 4, 0, cfg.attn_scale, BufRef::new(0, 9216), BufRef::new(2, 0), BufRef::new(0, 12288), BufRef::new(0, 8192), BufRef::new(0, 13312), BufRef::NONE, BufRef::new(0, 14336));
            backend.exec(&[&io, &ring, &kv], &[], BufRef::NONE, ops.as_slice()).unwrap();
            for (g, &wt) in io.read_f32(14336, 128).unwrap().iter().zip(&want_o) { assert!((g - wt).abs() < 1e-5); }
        }
    }

    #[test]
    fn metal_backend_indirect_moe_matches_cpu() {
        let linear = Linear::new().expect("metal");
        let backend: &dyn ComputeBackend = &MetalBackend::new(&linear);
        let mut io = backend.alloc_shared(16384).expect("io");
        let (hidden, inter) = (32usize, 16usize);
        let (logits, bias) = ([0.2f32, -0.5, 1.3, 0.7], [0.0f32, 2.0, -0.1, 0.5]);
        let routed = route_biased_sigmoid(&logits, &bias, 2, 8.0).unwrap();
        let (mut w13_bufs, mut w2_bufs, mut w13_f32, mut w2_f32) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut slots = [PrimExpertSlot::default(); 4];
        for (e, slot) in slots.iter_mut().enumerate() {
            let mut b13 = backend.alloc_shared(2 * inter * hidden * 2).unwrap();
            let mut b2 = backend.alloc_shared(hidden * inter * 2).unwrap();
            let v13: Vec<f32> = (0..2 * inter * hidden).map(|i| half::bf16::from_f32((((e * 17 + i) as f32) * 0.13).sin() * 0.5).to_f32()).collect();
            let v2: Vec<f32> = (0..hidden * inter).map(|i| half::bf16::from_f32((((e * 29 + i) as f32) * 0.19).cos() * 0.5).to_f32()).collect();
            let to_bf16 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()).collect() };
            b13.write_bytes(0, &to_bf16(&v13)).unwrap();
            b2.write_bytes(0, &to_bf16(&v2)).unwrap();
            *slot = PrimExpertSlot { w13_addr: b13.gpu_addr(), w2_addr: b2.gpu_addr(), w13_tscale: 1.0, w2_tscale: 1.0, w13_sc_off: 0, w2_sc_off: 0 };
            w13_bufs.push(b13); w2_bufs.push(b2); w13_f32.push(v13); w2_f32.push(v2);
        }
        let x: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.27).sin()).collect();
        let mut want = vec![0.0f32; hidden];
        for &(eid, weight) in &routed {
            let gu: Vec<f32> = (0..2 * inter).map(|r| (0..hidden).map(|c| w13_f32[eid][r * hidden + c] * x[c]).sum()).collect();
            let mut act = vec![0.0f32; inter];
            apply_situ_glu_interleaved(&gu, 4.0, 25.0, &mut act).unwrap();
            for (r, dst) in want.iter_mut().enumerate() {
                *dst += weight * (0..inter).map(|c| w2_f32[eid][r * inter + c] * act[c]).sum::<f32>();
            }
        }
        io.write_f32(0, &logits).unwrap();
        io.write_f32(256, &bias).unwrap();
        io.write_slots(512, &slots).unwrap();
        io.write_f32(1024, &x).unwrap();
        io.write_u32(4096, 0).unwrap();
        io.write_u32(4608, 0).unwrap();
        let slabs: Vec<SlabRef> = w13_bufs.iter().chain(&w2_bufs)
            .map(|b| SlabRef { raw_handle: MetalBackend::metal_ptr(b).unwrap() as usize }).collect();
        backend.exec(&[&io], &slabs, BufRef::new(0, 4608), &[
            PrimOp::RouterTopK {
                tokens: 1, num_experts: 4, top_k: 2, layer_id: 0, max_misses: 16, route_scale: 8.0,
                logits: BufRef::new(0, 0), bias: BufRef::new(0, 256), table: BufRef::new(0, 512),
                selected: BufRef::new(0, 2048), weights: BufRef::new(0, 2560),
                selected_ids: BufRef::new(0, 3072), miss_buf: BufRef::new(0, 4096),
            },
            PrimOp::Barrier,
            PrimOp::MoeW13Act {
                tokens: 1, top_k: 2, hidden: hidden as u32, inter: inter as u32,
                act_mode: MoeActMode::SiTuInterleaved, flags: 0, format: QuantFormat::Bf16,
                beta_gate: 4.0, beta_up: 25.0,
                selected: BufRef::new(0, 2048), x_in: BufRef::new(0, 1024), act_out: BufRef::new(0, 5120),
                lora: MoeW13Lora::NONE,
            },
            PrimOp::Barrier,
            PrimOp::MoeW2Combine {
                tokens: 1, top_k: 2, hidden: hidden as u32, inter: inter as u32,
                flags: 0, format: QuantFormat::Bf16,
                selected: BufRef::new(0, 2048), weights: BufRef::new(0, 2560),
                act_in: BufRef::new(0, 5120), out: BufRef::new(0, 6144),
                selected_ids: BufRef::new(0, 3072),
            },
        ]).unwrap();
        assert_eq!(io.read_u32(4608).unwrap(), 0);
        for (g, &wt) in io.read_f32(6144, hidden).unwrap().iter().zip(&want) { assert!((g - wt).abs() < 1e-4); }
    }

    #[test]
    fn metal_backend_lora_dense_and_moe_match_cpu() {
        let linear = Linear::new().expect("metal");
        let backend: &dyn ComputeBackend = &MetalBackend::new(&linear);
        let mut io = backend.alloc_shared(65536).expect("io");
        let mut ops = OpStream::default();
        let to_bf16_vals = |v: &[f32]| -> (Vec<f32>, Vec<u8>) {
            let q: Vec<f32> = v.iter().map(|&x| half::bf16::from_f32(x).to_f32()).collect();
            let b: Vec<u8> = q.iter().flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()).collect();
            (q, b)
        };

        // 1. Dense LoraAdd (2 tokens)
        let (r_d, in_d, out_d, sc_d) = (4usize, 32usize, 24usize, 0.75f32);
        let dx: Vec<f32> = (0..2 * in_d).map(|i| ((i as f32) * 0.23).sin()).collect();
        let dy0: Vec<f32> = (0..2 * out_d).map(|i| ((i as f32) * 0.17).cos()).collect();
        let (da_q, da_b) = to_bf16_vals(&(0..r_d * in_d).map(|i| ((i as f32) * 0.11).sin() * 0.4).collect::<Vec<_>>());
        let (db_q, db_b) = to_bf16_vals(&(0..out_d * r_d).map(|i| ((i as f32) * 0.31).cos() * 0.4).collect::<Vec<_>>());
        let mut want_dy = dy0.clone();
        for t in 0..2 {
            let h_vec: Vec<f32> = (0..r_d).map(|r| (0..in_d).map(|c| dx[t * in_d + c] * da_q[r * in_d + c]).sum()).collect();
            for o in 0..out_d {
                want_dy[t * out_d + o] += sc_d * (0..r_d).map(|r| h_vec[r] * db_q[o * r_d + r]).sum::<f32>();
            }
        }
        io.write_f32(8192, &dx).unwrap();
        io.write_f32(8704, &dy0).unwrap();
        io.write_bytes(9216, &da_b).unwrap();
        io.write_bytes(9728, &db_b).unwrap();
        ops.lora_add(2, in_d, out_d, r_d, 0, sc_d, BufRef::new(0, 8192), BufRef::new(0, 9216), BufRef::new(0, 9728), BufRef::new(0, 10240), BufRef::new(0, 8704));
        backend.exec(&[&io], &[], BufRef::NONE, ops.as_slice()).unwrap();
        for (g, &wt) in io.read_f32(8704, 2 * out_d).unwrap().iter().zip(&want_dy) { assert!((g - wt).abs() < 1e-4); }

        // 2. Stacked-MoE LoRA (shared-A/per-expert-B w1, per-expert-A/shared-B w3 & w2)
        let (hidden, inter, rm, sc1, sc3, sc2) = (32usize, 16usize, 4usize, 0.5f32, 0.8f32, 0.6f32);
        let (logits, bias) = ([0.2f32, -0.5, 1.3, 0.7], [0.0f32, 2.0, -0.1, 0.5]);
        let routed = route_biased_sigmoid(&logits, &bias, 2, 8.0).unwrap();
        let (mut w13_bufs, mut w2_bufs, mut w13_f32, mut w2_f32) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut slots = [PrimExpertSlot::default(); 4];
        for (e, slot) in slots.iter_mut().enumerate() {
            let mut b13 = backend.alloc_shared(2 * inter * hidden * 2).unwrap();
            let mut b2 = backend.alloc_shared(hidden * inter * 2).unwrap();
            let (v13, r13) = to_bf16_vals(&(0..2 * inter * hidden).map(|i| (((e * 17 + i) as f32) * 0.13).sin() * 0.5).collect::<Vec<_>>());
            let (v2, r2) = to_bf16_vals(&(0..hidden * inter).map(|i| (((e * 29 + i) as f32) * 0.19).cos() * 0.5).collect::<Vec<_>>());
            b13.write_bytes(0, &r13).unwrap();
            b2.write_bytes(0, &r2).unwrap();
            *slot = PrimExpertSlot { w13_addr: b13.gpu_addr(), w2_addr: b2.gpu_addr(), w13_tscale: 1.0, w2_tscale: 1.0, w13_sc_off: 0, w2_sc_off: 0 };
            w13_bufs.push(b13); w2_bufs.push(b2); w13_f32.push(v13); w2_f32.push(v2);
        }
        let x: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.27).sin()).collect();
        let (w1a_q, w1a_b) = to_bf16_vals(&(0..rm * hidden).map(|i| ((i as f32) * 0.13).sin() * 0.3).collect::<Vec<_>>());
        let (w1b_q, w1b_b) = to_bf16_vals(&(0..4 * inter * rm).map(|i| ((i as f32) * 0.19).cos() * 0.3).collect::<Vec<_>>());
        let (w3a_q, w3a_b) = to_bf16_vals(&(0..4 * rm * hidden).map(|i| ((i as f32) * 0.29).sin() * 0.3).collect::<Vec<_>>());
        let (w3b_q, w3b_b) = to_bf16_vals(&(0..inter * rm).map(|i| ((i as f32) * 0.37).cos() * 0.3).collect::<Vec<_>>());
        let (w2a_q, w2a_b) = to_bf16_vals(&(0..4 * rm * inter).map(|i| ((i as f32) * 0.41).sin() * 0.3).collect::<Vec<_>>());
        let (w2b_q, w2b_b) = to_bf16_vals(&(0..hidden * rm).map(|i| ((i as f32) * 0.43).cos() * 0.3).collect::<Vec<_>>());
        let mut want_moe = vec![0.0f32; hidden];
        for &(eid, weight) in &routed {
            let mut gu: Vec<f32> = (0..2 * inter).map(|r| (0..hidden).map(|c| w13_f32[eid][r * hidden + c] * x[c]).sum()).collect();
            let h1v: Vec<f32> = (0..rm).map(|r| (0..hidden).map(|c| x[c] * w1a_q[r * hidden + c]).sum()).collect();
            let h3v: Vec<f32> = (0..rm).map(|r| (0..hidden).map(|c| x[c] * w3a_q[(eid * rm + r) * hidden + c]).sum()).collect();
            for j in 0..inter {
                gu[2 * j] += sc1 * (0..rm).map(|r| h1v[r] * w1b_q[(eid * inter + j) * rm + r]).sum::<f32>();
                gu[2 * j + 1] += sc3 * (0..rm).map(|r| h3v[r] * w3b_q[j * rm + r]).sum::<f32>();
            }
            let mut act = vec![0.0f32; inter];
            apply_situ_glu_interleaved(&gu, 4.0, 25.0, &mut act).unwrap();
            let h2v: Vec<f32> = (0..rm).map(|r| (0..inter).map(|c| act[c] * w2a_q[(eid * rm + r) * inter + c]).sum()).collect();
            for (r, dst) in want_moe.iter_mut().enumerate() {
                let base_v: f32 = (0..inter).map(|c| w2_f32[eid][r * inter + c] * act[c]).sum();
                let lora_v: f32 = sc2 * (0..rm).map(|k| h2v[k] * w2b_q[r * rm + k]).sum::<f32>();
                *dst += weight * (base_v + lora_v);
            }
        }
        bf16_round_in_place(&mut want_moe);
        io.write_f32(0, &logits).unwrap();
        io.write_f32(256, &bias).unwrap();
        io.write_slots(512, &slots).unwrap();
        io.write_f32(1024, &x).unwrap();
        for (off, bytes) in [(16384, &w1a_b), (17408, &w1b_b), (18432, &w3a_b), (20480, &w3b_b), (21504, &w2a_b), (23552, &w2b_b)] {
            io.write_bytes(off, bytes).unwrap();
        }
        let slabs: Vec<SlabRef> = w13_bufs.iter().chain(&w2_bufs)
            .map(|b| SlabRef { raw_handle: MetalBackend::metal_ptr(b).unwrap() as usize }).collect();
        ops.clear();
        ops.push(PrimOp::RouterTopK {
            tokens: 1, num_experts: 4, top_k: 2, layer_id: 0, max_misses: 16, route_scale: 8.0,
            logits: BufRef::new(0, 0), bias: BufRef::new(0, 256), table: BufRef::new(0, 512),
            selected: BufRef::new(0, 2048), weights: BufRef::new(0, 2560),
            selected_ids: BufRef::new(0, 3072), miss_buf: BufRef::new(0, 4096),
        });
        ops.barrier();
        ops.moe_lora_a(1, 2, hidden, rm, true, false, BufRef::new(0, 1024), BufRef::new(0, 3072), BufRef::new(0, 16384), BufRef::new(0, 24576));
        ops.moe_lora_a(1, 2, hidden, rm, false, false, BufRef::new(0, 1024), BufRef::new(0, 3072), BufRef::new(0, 18432), BufRef::new(0, 25088));
        ops.barrier();
        ops.push(PrimOp::MoeW13Act {
            tokens: 1, top_k: 2, hidden: hidden as u32, inter: inter as u32,
            act_mode: MoeActMode::SiTuInterleaved, flags: 0, format: QuantFormat::Bf16,
            beta_gate: 4.0, beta_up: 25.0,
            selected: BufRef::new(0, 2048), x_in: BufRef::new(0, 1024), act_out: BufRef::new(0, 5120),
            lora: MoeW13Lora {
                w1_rank: rm as u32, w3_rank: rm as u32, flags: 1 | 8,
                w1_scale: sc1, w3_scale: sc3, selected_ids: BufRef::new(0, 3072),
                h1: BufRef::new(0, 24576), w1_b: BufRef::new(0, 17408),
                h3: BufRef::new(0, 25088), w3_b: BufRef::new(0, 20480),
            },
        });
        ops.barrier();
        ops.push(PrimOp::MoeW2Combine {
            tokens: 1, top_k: 2, hidden: hidden as u32, inter: inter as u32,
            flags: 0, format: QuantFormat::Bf16,
            selected: BufRef::new(0, 2048), weights: BufRef::new(0, 2560),
            act_in: BufRef::new(0, 5120), out: BufRef::new(0, 6144),
            selected_ids: BufRef::new(0, 3072),
        });
        ops.moe_lora_a(1, 2, inter, rm, false, true, BufRef::new(0, 5120), BufRef::new(0, 3072), BufRef::new(0, 21504), BufRef::new(0, 25600));
        ops.barrier();
        ops.moe_lora_w2_add(1, 2, hidden, rm, true, PRIM_FLAG_BF16_ROUND, sc2, BufRef::new(0, 2560), BufRef::new(0, 3072), BufRef::new(0, 25600), BufRef::new(0, 23552), BufRef::new(0, 6144));
        backend.exec(&[&io], &slabs, BufRef::new(0, 4608), ops.as_slice()).unwrap();
        for (g, &wt) in io.read_f32(6144, hidden).unwrap().iter().zip(&want_moe) { assert!((g - wt).abs() < 1e-4, "moe_lora: {g} vs {wt}"); }
    }

    #[test]
    fn metal_backend_split_kv_gqa_matches_cpu() {
        let linear = Linear::new().expect("metal");
        let backend: &dyn ComputeBackend = &MetalBackend::new(&linear);
        // Exercise both HPT=3/hd=128 (with rel_bias + sinks + gate + bf16) and HPT=4/hd=256 (with gate)
        // at n_kv = 260 (triggers Split-KV prim_gqa_split + prim_gqa_reduce!).
        for &(nh, nkv, hd, d_rel, rel_ext, kv_fp16) in &[(6usize, 2usize, 128usize, 16usize, 64usize, false), (8, 2, 256, 0, 0, true)] {
            let n_steps = 260usize;
            let cfg = if d_rel > 0 {
                GqaConfig::with_rel_bias(nh, nkv, hd, d_rel, rel_ext, None, kv_fp16)
            } else {
                GqaConfig::standard(nh, nkv, hd, None, 1.0 / (hd as f32).sqrt(), kv_fp16)
            };
            let mut cpu_gqa = GqaCache::new(cfg).unwrap();
            let rel_proj: Vec<f32> = (0..d_rel * rel_ext).map(|i| ((i as f32) * 0.29).sin() * 0.15).collect();
            let mut rel_proj_t = vec![0.0f32; d_rel * rel_ext];
            for r in 0..d_rel { for d in 0..rel_ext { rel_proj_t[d * d_rel + r] = rel_proj[r * rel_ext + d]; } }

            let kv_dim = nkv * hd;
            let q_dim = nh * hd;
            let kv_elem = if kv_fp16 { 2 } else { 4 };
            let kv = backend.alloc_private(2 * 512 * kv_dim * kv_elem).unwrap();
            backend.zero_buf(&kv).unwrap();
            let mut io = backend.alloc_shared(262_144).unwrap();
            if !rel_proj_t.is_empty() { io.write_f32(0, &rel_proj_t).unwrap(); }

            let (mut sc, mut rl, mut want) = (Vec::new(), Vec::new(), vec![0.0f32; q_dim]);
            let mut ops = OpStream::default();
            // Fill KV cache up to pos = n_steps - 1; compare at last position (n_kv = 260 >= 128 -> Split-KV!).
            let (q_off, k_off, v_off, r_off, s_off, g_off, o_off) = (16384, 32768, 49152, 65536, 81920, 98304, 114688);
            for pos in 0..n_steps {
                let k: Vec<f32> = (0..kv_dim).map(|i| ((pos * 7 + i) as f32 * 0.13).cos() * 0.6).collect();
                let v: Vec<f32> = (0..kv_dim).map(|i| ((pos * 11 + i) as f32 * 0.17).sin() * 0.6).collect();
                let q: Vec<f32> = (0..q_dim).map(|i| ((pos * 5 + i) as f32 * 0.11).sin() * 0.6).collect();
                let r: Vec<f32> = (0..nh * d_rel).map(|i| ((pos * 3 + i) as f32 * 0.21).cos() * 0.4).collect();
                let sinks: Vec<f32> = (0..nh).map(|h| -0.4 + h as f32 * 0.2).collect();
                let gate: Vec<f32> = (0..q_dim).map(|i| ((i as f32) * 0.07).sin()).collect();
                let rb = (d_rel > 0).then_some(RelBiasInput { states: &r, proj: &rel_proj });
                let sk = (d_rel > 0).then_some(sinks.as_slice());
                cpu_gqa.step_into(pos, &q, &k, &v, rb, sk, &mut sc, &mut rl, &mut want).unwrap();
                if pos == n_steps - 1 {
                    bf16_round_in_place(&mut want);
                    for (a, &gl) in want.iter_mut().zip(&gate) { *a *= 1.0 / (1.0 + (-gl).exp()); }
                    bf16_round_in_place(&mut want);
                }
                io.write_f32(k_off, &k).unwrap();
                io.write_f32(v_off, &v).unwrap();
                ops.clear();
                ops.kv_write(1, nkv, hd, pos, 0, 512, kv_fp16, BufRef::new(0, k_off), BufRef::new(0, v_off), BufRef::new(1, 0));
                if pos == n_steps - 1 {
                    io.write_f32(q_off, &q).unwrap();
                    if !r.is_empty() { io.write_f32(r_off, &r).unwrap(); }
                    io.write_f32(s_off, &sinks).unwrap();
                    io.write_f32(g_off, &gate).unwrap();
                    ops.barrier();
                    ops.gqa_attn(
                        1, nh, nkv, hd, pos, 0, 512, kv_fp16, d_rel, rel_ext, PRIM_FLAG_BF16_ROUND, cfg.attn_scale,
                        BufRef::new(0, q_off), BufRef::new(1, 0),
                        if d_rel > 0 { BufRef::new(0, r_off) } else { BufRef::NONE },
                        if d_rel > 0 { BufRef::new(0, 0) } else { BufRef::NONE },
                        if d_rel > 0 { BufRef::new(0, s_off) } else { BufRef::NONE },
                        BufRef::new(0, g_off), BufRef::new(0, o_off),
                    );
                }
                backend.exec(&[&io, &kv], &[], BufRef::NONE, ops.as_slice()).unwrap();
            }
            let got = io.read_f32(o_off, q_dim).unwrap();
            let tol = if kv_fp16 { 5e-3 } else { 2e-3 };
            for (g, &wt) in got.iter().zip(&want) {
                assert!((g - wt).abs() <= tol, "split-KV GQA (nh={nh}, hd={hd}, fp16={kv_fp16}): {g} vs {wt}");
            }
        }
    }

    #[test]
    fn metal_backend_grouped_moe_mxfp4_matches_cpu() {
        use crate::quant::{QuantFormat, QuantMatrix};
        let linear = Linear::new().expect("metal");
        let backend: &dyn ComputeBackend = &MetalBackend::new(&linear);
        // 6 tokens x top_k=2 across 3 experts -> guarantees multi-token shared expert buckets
        // (exercises prim_moe_bucket_slots + prim_moe_w13_grouped_mxfp4 + prim_moe_w2_grouped_mxfp4 + reduce!).
        let (tokens, num_exp, top_k, hidden, inter) = (6usize, 3usize, 2usize, 256usize, 256usize);
        let mut io = backend.alloc_shared(262_144).unwrap();
        let (mut w13_bufs, mut w2_bufs, mut w13_deq, mut w2_deq) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut slots = [PrimExpertSlot::default(); 3];
        for (e, slot) in slots.iter_mut().enumerate() {
            let f13: Vec<f32> = (0..2 * inter * hidden).map(|i| (((e * 31 + i) as f32) * 0.07).sin() * 0.25).collect();
            let f2: Vec<f32> = (0..hidden * inter).map(|i| (((e * 47 + i) as f32) * 0.11).cos() * 0.25).collect();
            let q13 = QuantMatrix::from_f32(QuantFormat::MxFp4, 2 * inter, hidden, &f13).unwrap();
            let q2 = QuantMatrix::from_f32(QuantFormat::MxFp4, hidden, inter, &f2).unwrap();
            let mut b13 = backend.alloc_shared(q13.as_bytes().len()).unwrap();
            let mut b2 = backend.alloc_shared(q2.as_bytes().len()).unwrap();
            b13.write_bytes(0, q13.as_bytes()).unwrap();
            b2.write_bytes(0, q2.as_bytes()).unwrap();
            *slot = PrimExpertSlot {
                w13_addr: b13.gpu_addr(), w2_addr: b2.gpu_addr(),
                w13_tscale: 1.0, w2_tscale: 1.0,
                w13_sc_off: q13.layout().scales_offset as u32, w2_sc_off: q2.layout().scales_offset as u32,
            };
            w13_deq.push(q13.dequantize_f32());
            w2_deq.push(q2.dequantize_f32());
            w13_bufs.push(b13);
            w2_bufs.push(b2);
        }
        let logits: Vec<f32> = (0..tokens * num_exp).map(|i| ((i as f32) * 0.61).sin()).collect();
        let bias = [0.1f32, -0.2, 0.3];
        let x: Vec<f32> = (0..tokens * hidden).map(|i| ((i as f32) * 0.19).sin() * 0.8).collect();
        let mut want = vec![0.0f32; tokens * hidden];
        for t in 0..tokens {
            let routed = route_biased_sigmoid(&logits[t * num_exp..(t + 1) * num_exp], &bias, top_k, 4.0).unwrap();
            let xt = &x[t * hidden..(t + 1) * hidden];
            for &(eid, weight) in &routed {
                let gu: Vec<f32> = (0..2 * inter).map(|r| (0..hidden).map(|c| w13_deq[eid][r * hidden + c] * xt[c]).sum()).collect();
                let mut act = vec![0.0f32; inter];
                apply_situ_glu_interleaved(&gu, 4.0, 25.0, &mut act).unwrap();
                for r in 0..hidden {
                    want[t * hidden + r] += weight * (0..inter).map(|c| w2_deq[eid][r * inter + c] * act[c]).sum::<f32>();
                }
            }
        }
        let (o_log, o_bias, o_tbl, o_x, o_sel, o_wt, o_ids, o_miss, o_stop, o_act, o_out) =
            (0, 256, 512, 1024, 16384, 17408, 18432, 19456, 20480, 24576, 49152);
        io.write_f32(o_log, &logits).unwrap();
        io.write_f32(o_bias, &bias).unwrap();
        io.write_slots(o_tbl, &slots).unwrap();
        io.write_f32(o_x, &x).unwrap();
        io.write_u32(o_miss, 0).unwrap();
        io.write_u32(o_stop, 0).unwrap();
        let slabs: Vec<SlabRef> = w13_bufs.iter().chain(&w2_bufs)
            .map(|b| SlabRef { raw_handle: MetalBackend::metal_ptr(b).unwrap() as usize }).collect();
        let mut w13_lora = MoeW13Lora::NONE;
        w13_lora.selected_ids = BufRef::new(0, o_ids);
        backend.exec(&[&io], &slabs, BufRef::new(0, o_stop), &[
            PrimOp::RouterTopK {
                tokens: tokens as u32, num_experts: num_exp as u32, top_k: top_k as u32,
                layer_id: 0, max_misses: 32, route_scale: 4.0,
                logits: BufRef::new(0, o_log), bias: BufRef::new(0, o_bias), table: BufRef::new(0, o_tbl),
                selected: BufRef::new(0, o_sel), weights: BufRef::new(0, o_wt),
                selected_ids: BufRef::new(0, o_ids), miss_buf: BufRef::new(0, o_miss),
            },
            PrimOp::Barrier,
            PrimOp::MoeW13Act {
                tokens: tokens as u32, top_k: top_k as u32, hidden: hidden as u32, inter: inter as u32,
                act_mode: MoeActMode::SiTuInterleaved, flags: 0, format: QuantFormat::MxFp4,
                beta_gate: 4.0, beta_up: 25.0,
                selected: BufRef::new(0, o_sel), x_in: BufRef::new(0, o_x), act_out: BufRef::new(0, o_act),
                lora: w13_lora,
            },
            PrimOp::Barrier,
            PrimOp::MoeW2Combine {
                tokens: tokens as u32, top_k: top_k as u32, hidden: hidden as u32, inter: inter as u32,
                flags: 0, format: QuantFormat::MxFp4,
                selected: BufRef::new(0, o_sel), weights: BufRef::new(0, o_wt),
                act_in: BufRef::new(0, o_act), out: BufRef::new(0, o_out),
                selected_ids: BufRef::new(0, o_ids),
            },
        ]).unwrap();
        assert_eq!(io.read_u32(o_stop).unwrap(), 0);
        for (g, &wt) in io.read_f32(o_out, tokens * hidden).unwrap().iter().zip(&want) {
            assert!((g - wt).abs() < 1e-4, "grouped MXFP4 MoE: {g} vs {wt}");
        }
    }
}
