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
            PrimOp::MoeW13Act { tokens, top_k, hidden, inter, act_mode, flags, format, beta_gate, beta_up, selected, x_in, act_out } =>
                Self::with(11, &[tokens, top_k, hidden, inter, act_mode as u32, flags, format as u32], &[beta_gate, beta_up], &[selected, x_in, act_out]),
            PrimOp::MoeW2Combine { tokens, top_k, hidden, inter, flags, format, selected, weights, act_in, out } =>
                Self::with(12, &[tokens, top_k, hidden, inter, 0, flags, format as u32], &[], &[selected, weights, act_in, out]),
            PrimOp::GreedyArgmax { vocab, tokens, logits, tiles_out } =>
                Self::with(13, &[vocab, tokens], &[], &[logits, tiles_out]),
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

        // 3. Router + Indirect Resident MoE (BF16)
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
            let (r13, r2) = (to_bf16(&v13), to_bf16(&v2));
            b13.as_bytes_mut().unwrap()[..r13.len()].copy_from_slice(&r13);
            b2.as_bytes_mut().unwrap()[..r2.len()].copy_from_slice(&r2);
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
            },
            PrimOp::Barrier,
            PrimOp::MoeW2Combine {
                tokens: 1, top_k: 2, hidden: hidden as u32, inter: inter as u32,
                flags: 0, format: QuantFormat::Bf16,
                selected: BufRef::new(0, 2048), weights: BufRef::new(0, 2560),
                act_in: BufRef::new(0, 5120), out: BufRef::new(0, 6144),
            },
        ]).unwrap();
        assert_eq!(io.read_u32(4608).unwrap(), 0);
        for (g, &wt) in io.read_f32(6144, hidden).unwrap().iter().zip(&want) { assert!((g - wt).abs() < 1e-4); }
    }
}
